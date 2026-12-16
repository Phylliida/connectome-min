//! Stateless Responses requests for ChatGPT plan usage. The compiled context stays
//! on disk and is serialized one block at a time, like the Messages transport.
use crate::{
    chatgpt::{API, Plan},
    llm::{Failed, Llm, Piece, Usage},
};
use connectome::{emit::Reader, json::Json, turns::Turn};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{self, BufRead, BufReader, BufWriter, Write},
    time::Duration,
};

const NAMESPACE: &str = "connectome";
const TURN_STATE: &str = "x-codex-turn-state";

/// The optional routing token belongs to one chat turn, including its stream
/// retries and tool follow-ups. Never persist it with the conversation.
#[derive(Default)]
pub struct TurnState {
    session_id: String,
    model: String,
    token: Option<ureq::http::HeaderValue>,
}

impl TurnState {
    pub fn bind(&mut self, session_id: &str, model: &str) {
        // Settings are reloaded between steps and may select another account or model.
        if self.session_id != session_id || self.model != model {
            *self = Self { session_id: session_id.into(), model: model.into(), token: None };
        }
    }
}

fn head(fields: &Value) -> Value {
    let mut out = json!({"model":fields["model"],"stream":true,"store":false,"include":["reasoning.encrypted_content"]});
    if let Some(effort) = fields["output_config"]["effort"].as_str() {
        out["reasoning"] = json!({"effort": effort});
    }
    if let Some(prompt) = fields["system"].as_str() {
        out["instructions"] = prompt.into()
    }
    if let Some(tools) = fields["tools"].as_array().filter(|t| !t.is_empty()) {
        let functions: Vec<_> = tools.iter().map(|t| json!({"type":"function","name":t["name"],
            "description":t["description"].as_str().unwrap_or(""),"parameters":t["input_schema"],"strict":false})).collect();
        out["tools"] = json!([{"type":"namespace","name":NAMESPACE,"description":"Tools provided by Connectome","tools":functions}]);
        if fields["tool_choice"]["type"] == "none" {
            out["tool_choice"] = "none".into();
        }
    }
    out
}

fn input_part(b: &Value) -> Option<Value> {
    match b.kind() {
        "text" => Some(json!({"type":"input_text","text":b["text"]})),
        "image" => Some(
            json!({"type":"input_image","image_url":format!("data:{};base64,{}", b["source"]["mediaType"].as_str()?, b["source"]["data"].as_str()?)}),
        ),
        _ => None,
    }
}
fn item(mut b: Value, role: &str, provider: &str, model: &Value) -> Option<Value> {
    match b.kind() {
        "tool_use" => Some(
            json!({"type":"function_call","namespace":NAMESPACE,"call_id":b["id"],"name":b["name"],"arguments":b["input"].to_string()}),
        ),
        "tool_result" => {
            let mut output = b["content"].take();
            if let Value::Array(blocks) = output {
                output = Value::Array(blocks.iter().filter_map(input_part).collect());
            }
            if b["isError"] == true {
                if let Some(parts) = output.as_array_mut() {
                    parts.insert(0, json!({"type":"input_text","text":"Tool error:"}));
                } else {
                    output = format!("Tool error: {}", output.as_str().unwrap_or("")).into();
                }
            }
            Some(json!({"type":"function_call_output","call_id":b["toolUseId"],"output":output}))
        }
        "openai_reasoning"
            if role == "assistant"
                && b["provider"] == provider
                && &b["model"] == model
                && b["item"]["encrypted_content"].as_str().is_some_and(|text| !text.is_empty()) =>
        {
            Some(b["item"].take())
        }
        "text" => {
            let mut msg = json!({"role":role,"content":b["text"].take()});
            if role == "assistant" && b["phase"].is_string() {
                msg["phase"] = b["phase"].take();
            }
            Some(msg)
        }
        "image" if role == "user" => Some(json!({"role":role,"content":[input_part(&b)?]})),
        _ => None,
    }
}
#[allow(clippy::too_many_arguments)]
fn write_body(
    mut out: impl Write,
    images: &crate::tools::image::Sources,
    fields: &Value,
    turns: &[Turn],
    reader: &mut Reader,
    provider: &str,
    prefix: &[Value],
    cache_key: &str,
) -> io::Result<()> {
    let mut header = head(fields);
    header["prompt_cache_key"] = cache_key.into(); // as Codex and Hermes send it, the session's routing ID
    let header = header.to_string();
    write!(out, "{},\"input\":[", &header[..header.len() - 1])?;
    let mut first = true;
    let mut send = |b, role: &str| -> io::Result<()> {
        if let Some(i) = item(b, role, provider, &fields["model"]) {
            if !first {
                out.write_all(b",")?
            }
            serde_json::to_writer(&mut out, &i)?;
            first = false;
        }
        Ok(())
    };
    for t in turns {
        let role = if t.participant == "assistant" { "assistant" } else { "user" };
        for b in &t.content {
            if b.blank
                || !matches!(
                    b.kind.as_str(),
                    "text" | "image" | "openai_reasoning" | "tool_use" | "tool_result"
                )
            {
                continue;
            }
            send(images.wire(b, reader.load(b)), role)?;
        }
    }
    for block in prefix {
        send(block.clone(), "assistant")?
    }
    out.write_all(b"]}")?;
    out.flush()
}

/// The waits before each retry of a request that failed in a way that may pass: ChatGPT is often
/// overloaded for a while, so every 3 s, 10 times.
const RETRIES: [Duration; 10] = [Duration::from_secs(3); 10];

fn failed(why: impl Into<String>, passing: bool) -> Failed {
    Failed { why: why.into(), passing }
}
fn http_error(code: u16, mut body: ureq::Body) -> Failed {
    let raw = body.with_config().limit(128 << 10).read_to_string().unwrap_or_default();
    let v: Value = serde_json::from_str(&raw).unwrap_or_default();
    let kind = v["error"]["code"].as_str().unwrap_or("");
    let reason = v["error"]["message"].as_str().or(v["detail"].as_str()).unwrap_or("ChatGPT request failed");
    failed(
        format!("ChatGPT HTTP {code} {kind}: {reason}"),
        kind != "subscription_sharing_usage_limit_exceeded"
            && matches!(code, 408 | 409 | 425 | 429 | 500..=599),
    )
}

/// A stateless retry can reuse the completed reasoning and commentary before the
/// first unfinished item or tool call. Only a completed response may dispatch tools.
#[allow(clippy::too_many_arguments)]
pub fn messages(
    llm: &Llm,
    plan: &Plan,
    fields: &Value,
    turns: &[Turn],
    reader: &mut Reader,
    keep: bool,
    routing: &mut TurnState,
    show: &mut impl FnMut(Piece) -> bool,
    stopped: &dyn Fn() -> bool,
    retrying: impl FnMut(usize, &str),
) -> Result<Value, String> {
    let mut prefix = Vec::new();
    let mut draft = Vec::new();
    let stamp = |blocks: &mut [Value]| {
        for block in blocks {
            if block.kind() == "openai_reasoning" {
                block["provider"] = plan.provider().into();
                block["model"] = fields["model"].clone();
            }
        }
    };
    let result = crate::llm::retried(
        &RETRIES,
        || {
            let mut stream = Stream::default();
            let result = request(llm, plan, fields, turns, reader, &prefix, routing).and_then(|body| {
                read_stream(
                    BufReader::new(body.into_reader()),
                    &mut stream,
                    fields["max_tokens"].as_f64(),
                    show,
                    stopped,
                )
            });
            if keep && result.is_err() {
                let (mut completed, partial) = stream.take_parts();
                if !completed.is_empty() || !partial.is_empty() {
                    stamp(&mut completed);
                    prefix.append(&mut completed);
                    draft = partial;
                }
            }
            result
        },
        stopped,
        retrying,
        std::thread::sleep,
    );
    let (mut reply, used) = match result {
        Ok(done) => done,
        Err(_) if keep && stopped() && !(prefix.is_empty() && draft.is_empty()) => {
            answer("stopped", draft, Usage::default(), None)
        }
        Err(why) if keep && !(prefix.is_empty() && draft.is_empty()) => {
            answer("cut", draft, Usage::default(), Some(why))
        }
        Err(why) => return Err(why),
    };
    let content = reply["content"].as_array_mut().expect("Responses reply content");
    stamp(content);
    if !prefix.is_empty() {
        prefix.append(content);
        *content = prefix;
    }
    let mut meter = llm.spent.borrow_mut();
    meter.add(used);
    if let Some(account) = plan.usage_id.get() {
        meter.record(account, fields["model"].as_str().unwrap_or_default(), used);
    }
    Ok(reply)
}

fn request(
    llm: &Llm,
    plan: &Plan,
    fields: &Value,
    turns: &[Turn],
    reader: &mut Reader,
    prefix: &[Value],
    routing: &mut TurnState,
) -> Result<ureq::Body, Failed> {
    let mut token = plan.access(&llm.agent, None).map_err(|e| failed(e, false))?;
    for attempt in 0..2 {
        let mut req = llm
            .agent
            .post(format!("{API}/responses"))
            .header("Authorization", format!("Bearer {token}"))
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .header("session-id", &routing.session_id);
        if let Some(state) = &routing.token {
            req = req.header(TURN_STATE, state.clone());
        }
        let req = req.config()
            .max_redirects(0)
            .build();
        let (body, out) = io::pipe().map_err(|e| failed(e.to_string(), false))?;
        let response = std::thread::scope(|s| {
            let wire = s.spawn(move || req.send(ureq::SendBody::from_owned_reader(body)));
            let written = write_body(BufWriter::new(out), &llm.images, fields, turns, reader, plan.provider(), prefix, &routing.session_id);
            let response = wire.join().expect("Responses sender").map_err(|e| failed(e.to_string(), true))?;
            if response.status().is_success() {
                written.map_err(|e| failed(e.to_string(), false))?;
            }
            Ok::<_, Failed>(response)
        })?;
        let code = response.status().as_u16();
        if code == 401 && attempt == 0 {
            token = plan.access(&llm.agent, Some(&token)).map_err(|e| failed(e, false))?;
            continue;
        }
        if code != 200 {
            return Err(http_error(code, response.into_body()));
        }
        // Save the first token before reading the stream, which may be interrupted.
        if routing.token.is_none() {
            routing.token = response.headers().get(TURN_STATE).filter(|v| !v.is_empty()).cloned();
        }
        return Ok(response.into_body());
    }
    unreachable!()
}

pub(crate) fn counted(response: &Value) -> Usage {
    let u = &response["usage"];
    Usage {
        cost: None,
        input: u["input_tokens"].as_f64().unwrap_or_default(),
        cached: u["input_tokens_details"]["cached_tokens"].as_f64().unwrap_or_default(),
        output: u["output_tokens"].as_f64().unwrap_or_default(),
    }
}
fn logged(i: &Value, content: &mut Vec<Value>) -> Result<(), Failed> {
    match i.kind() {
        "message" => {
            for part in i["content"].arr() {
                if let Some(text) = part["text"].as_str().or(part["refusal"].as_str()) {
                    let mut block = json!({"type":"text","text":text});
                    if i["phase"].is_string() {
                        block["phase"] = i["phase"].clone();
                    }
                    content.push(block);
                }
            }
        }
        "reasoning" => {
            let summary =
                i["summary"].arr().iter().filter_map(|s| s["text"].as_str()).collect::<Vec<_>>().join("\n");
            if i["encrypted_content"].as_str().is_some_and(|text| !text.is_empty()) {
                // Replay only fields supported on reasoning input items.
                let mut replay = json!({"type":"reasoning","summary":i["summary"].arr(),"encrypted_content":i["encrypted_content"]});
                if i["id"].is_string() {
                    replay["id"] = i["id"].clone()
                }
                content.push(json!({"type":"openai_reasoning","thinking":summary,"item":replay}));
            } else if !summary.is_empty() {
                content.push(json!({"type":"thinking","thinking":summary}));
            }
        }
        "function_call" => {
            if i["namespace"].as_str().is_some_and(|ns| ns != NAMESPACE) {
                return Err(failed("Unexpected tool namespace", false));
            }
            let id = i["call_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| failed("Tool call missing call_id", false))?;
            let name = i["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| failed("Tool call missing name", false))?;
            let args: Value = serde_json::from_str(i["arguments"].as_str().unwrap_or(""))
                .map_err(|_| failed("Invalid tool arguments in completed response", false))?;
            if !args.is_object() {
                return Err(failed("Expected a tool argument object", false));
            }
            content.push(json!({"type":"tool_use","id":id,"name":name,"input":args}));
        }
        _ => {}
    }
    Ok(())
}
fn answer(reason: &str, content: Vec<Value>, usage: Usage, cut: Option<String>) -> (Value, Usage) {
    let mut reply = json!({"stopReason":reason,"content":content,"usage":{"inputTokens":usage.input,"outputTokens":usage.output}});
    if let Some(why) = cut {
        reply["cut"] = why.into();
    }
    (reply, usage)
}
#[derive(Default)]
struct Stream {
    partial: BTreeMap<(u64, u64), (bool, String)>,
    phases: BTreeMap<u64, String>,
    completed: BTreeMap<u64, Vec<Value>>,
    visible_chars: usize,
}
impl Stream {
    fn remember(&mut self, index: u64, item: &Value) -> Result<(), Failed> {
        if let Some(phase) = item["phase"].as_str() {
            self.phases.insert(index, phase.to_owned());
        }
        let mut blocks = Vec::new();
        if item.kind() == "message" || item.kind() == "reasoning" {
            logged(item, &mut blocks)?;
        }
        if !blocks.is_empty()
            && blocks.iter().all(|b| b.kind() == "openai_reasoning" || b["phase"] == "commentary")
            && item["status"].as_str().is_none_or(|status| status == "completed")
        {
            self.completed.insert(index, blocks);
        } else {
            for (part, block) in blocks.iter().enumerate() {
                if let Some(text) = block["text"].as_str() {
                    self.partial.insert((index, part as u64), (false, text.to_owned()));
                }
            }
        }
        Ok(())
    }
    fn take_parts(&mut self) -> (Vec<Value>, Vec<Value>) {
        let mut prefix = Vec::new();
        let mut next = 0;
        while let Some(mut blocks) = self.completed.remove(&next) {
            prefix.append(&mut blocks);
            next += 1;
        }
        let draft = std::mem::take(&mut self.partial)
            .into_iter()
            .filter(|((index, _), _)| *index >= next)
            .map(|((index, _), (thinking, text))| {
                if thinking {
                    json!({"type":"thinking","thinking":text})
                } else {
                    let mut block = json!({"type":"text","text":text});
                    if let Some(phase) = self.phases.get(&index) {
                        block["phase"] = phase.as_str().into()
                    }
                    block
                }
            })
            .collect();
        (prefix, draft)
    }
    fn partial(&mut self, why: &str, used: Usage) -> (Value, Usage) {
        let (mut prefix, mut draft) = self.take_parts();
        prefix.append(&mut draft);
        answer(why, prefix, used, None)
    }
    fn event(
        &mut self,
        e: Value,
        cap: Option<f64>,
        show: &mut impl FnMut(Piece) -> bool,
    ) -> Result<Option<(Value, Usage)>, Failed> {
        let kind = e.kind();
        let response = &e["response"];
        let piece = match kind {
            "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_summary_text.delta" => {
                let thinking = kind == "response.reasoning_summary_text.delta";
                let text = e["delta"].as_str().unwrap_or_default();
                let index = (
                    e["output_index"].as_u64().unwrap_or(0),
                    e[if thinking { "summary_index" } else { "content_index" }].as_u64().unwrap_or(0),
                );
                self.partial.entry(index).or_insert_with(|| (thinking, String::new())).1.push_str(text);
                self.visible_chars += text.chars().count();
                if thinking { Piece::Thinking(text.into()) } else { Piece::Text(text.into()) }
            }
            "response.output_item.added" if e["item"]["type"] == "function_call" => {
                Piece::Calling(e["item"]["name"].as_str().unwrap_or_default().into())
            }
            "response.output_item.added" if e["item"]["type"] == "reasoning" => Piece::Reasoning {},
            "response.output_item.added" => {
                if let (Some(index), Some(phase)) = (e["output_index"].as_u64(), e["item"]["phase"].as_str())
                {
                    self.phases.insert(index, phase.to_owned());
                }
                return Ok(None);
            }
            "response.output_item.done" => {
                if let Some(index) = e["output_index"].as_u64() {
                    self.remember(index, &e["item"])?
                }
                return Ok(None);
            }
            "response.function_call_arguments.delta" => {
                let delta = e["delta"].as_str().unwrap_or_default();
                self.visible_chars += delta.chars().count();
                Piece::Input(delta.into())
            }
            "response.completed" => {
                let mut content = vec![];
                let items = response["output"]
                    .as_array()
                    .ok_or_else(|| failed("Missing completed response output", false))?;
                for item in items {
                    logged(item, &mut content)?;
                }
                let refused = items.iter().any(|i| i["content"].arr().iter().any(|p| p.kind() == "refusal"));
                let reason = if content.iter().any(|b| b.kind() == "tool_use") {
                    "tool_use"
                } else if refused {
                    "refusal"
                } else {
                    "end_turn"
                };
                return Ok(Some(answer(reason, content, counted(response), None)));
            }
            "response.failed" | "error" => {
                let err = if kind == "error" { e.get("error").unwrap_or(&e) } else { &response["error"] };
                let code = err["code"].as_str().unwrap_or("error");
                return Err(failed(
                    format!("ChatGPT {code}: {}", err["message"].as_str().unwrap_or("request failed")),
                    matches!(
                        code,
                        "server_error"
                            | "server_is_overloaded"
                            | "rate_limit_exceeded"
                            | "subscription_sharing_usage_unavailable"
                            | "subscription_sharing_user_unavailable"
                    ),
                ));
            }
            "response.incomplete" => {
                let why = response["incomplete_details"]["reason"].as_str().unwrap_or("incomplete");
                for (index, item) in response["output"].arr().iter().enumerate() {
                    self.remember(index as u64, item)?;
                }
                if why == "max_output_tokens" {
                    return Ok(Some(self.partial("max_tokens", counted(response))));
                }
                return Err(failed(format!("Incomplete ChatGPT response: {why}"), false));
            }
            _ => return Ok(None),
        };
        if !show(piece) {
            return Ok(Some(self.partial("stopped", Usage::default())));
        }
        // Plan usage exposes exact usage only at completion and rejects a wire-level cap.
        if cap.is_some_and(|n| self.visible_chars as f64 / 4.0 >= n) {
            return Ok(Some(self.partial("max_tokens", Usage::default())));
        }
        Ok(None)
    }
}

fn read_stream(
    mut r: impl BufRead,
    stream: &mut Stream,
    cap: Option<f64>,
    show: &mut impl FnMut(Piece) -> bool,
    stopped: &dyn Fn() -> bool,
) -> Result<(Value, Usage), Failed> {
    let mut data = String::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = match r.read_line(&mut line) {
            Ok(n) => n,
            Err(e) => break Err(failed(e.to_string(), true)),
        };
        let l = line.trim_end_matches(['\r', '\n']);
        if stopped() {
            break Ok(stream.partial("stopped", Usage::default()));
        }
        if let Some(value) = l.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
        } else if l.is_empty() && !data.is_empty() {
            let e = match serde_json::from_str(&data) {
                Ok(v) => v,
                Err(_) => break Err(failed("Malformed ChatGPT event", true)),
            };
            data.clear();
            match stream.event(e, cap, show) {
                Ok(Some(done)) => break Ok(done),
                Ok(None) => {}
                Err(e) => break Err(e),
            }
        }
        if n == 0 {
            break Err(failed("ChatGPT stream ended before response.completed", true));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routing_is_reset_if_the_session_or_model_changes() {
        let mut turn = TurnState::default();
        turn.bind("a", "model");
        turn.token = Some("first".parse().unwrap());
        turn.bind("a", "other");
        assert!(turn.token.is_none());
        turn.token = Some("second".parse().unwrap());
        turn.bind("b", "other");
        assert!(turn.token.is_none());
    }

    fn stream(events: &[Value]) -> String {
        events.iter().map(|v| format!("data: {v}\r\n\r\n")).collect()
    }
    #[test]
    fn stateless_replay_handles_encrypted_reasoning_images_and_tool_results() {
        let model = json!("model");
        let mut content = vec![];
        logged(&json!({"type":"reasoning","id":"rs_1","encrypted_content":"encrypted","summary":[{"text":"Summary","type":"summary_text"}]}),&mut content).unwrap();
        let mut b = content.pop().unwrap();
        b["provider"] = "account".into();
        b["model"] = model.clone();
        assert!(item(b.clone(), "assistant", "different", &model).is_none());
        assert_eq!(item(b, "assistant", "account", &model).unwrap()["encrypted_content"], "encrypted");
        let output = json!({"type":"tool_result","toolUseId":"c","isError":true,"content":[{"type":"text","text":"Failed"},{"type":"image","source":{"mediaType":"image/png","data":"aGVsbG8="}}]});
        let result = item(output, "user", "account", &model).unwrap();
        assert_eq!(result["call_id"], "c");
        assert_eq!(result["output"][2]["image_url"], "data:image/png;base64,aGVsbG8=");
        let memory = head(
            &json!({"model":"model","max_tokens":20,"system":"remember","tool_choice":{"type":"none"},"tools":[{"name":"lookup","input_schema":{"type":"object"}}]}),
        );
        assert_eq!(memory["tools"][0]["type"], "namespace");
        assert_eq!(memory["tools"][0]["tools"][0]["parameters"]["type"], "object");
        assert_eq!(memory["tool_choice"], "none");
        assert_eq!(memory["instructions"], "remember");
        assert_eq!((memory["stream"].as_bool(), memory["store"].as_bool()), (Some(true), Some(false)));
        assert!(memory.get("max_output_tokens").is_none() && memory.get("max_tokens").is_none());
    }

    #[test]
    fn an_output_limit_preserves_completed_hidden_reasoning_without_exposing_it() {
        let reasoning = json!({"type":"reasoning","id":"rs_saved","encrypted_content":"opaque","summary":[]});
        let incomplete = stream(&[
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}),
            json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
            json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},
                "usage":{"output_tokens":1024},"output":[reasoning,{"type":"function_call","status":"incomplete"}]}}),
        ]);
        let mut pieces = Vec::new();
        let (reply, usage) = read_stream(
            incomplete.as_bytes(),
            &mut Stream::default(),
            None,
            &mut |p| {
                pieces.push(serde_json::to_value(p).unwrap());
                true
            },
            &|| false,
        )
        .unwrap();
        assert_eq!(pieces, [json!({"reasoning":{}})]);
        assert_eq!(reply["stopReason"], "max_tokens");
        assert_eq!(usage.output, 1024.0);
        let blocks = reply["content"].arr();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["item"], reasoning);
        assert_eq!(crate::api::brief(blocks[0].clone()), json!({"type":"hidden_reasoning"}));
    }

    #[test]
    fn partial_streams_never_execute_tools() {
        let text = json!({"type":"response.output_text.delta","delta":"Starting"});
        let calling =
            json!({"type":"response.output_item.added","item":{"type":"function_call","name":"lookup"}});
        let events = stream(&[text.clone(), calling.clone()]);
        let mut pending = Stream::default();
        let err = read_stream(events.as_bytes(), &mut pending, None, &mut |_| true, &|| false).err().unwrap();
        assert!(err.passing);
        assert_eq!(pending.take_parts(), (vec![], vec![json!({"type":"text","text":"Starting"})]));
        let (canceled, _) =
            read_stream(events.as_bytes(), &mut Stream::default(), None, &mut |_| false, &|| false).unwrap();
        assert_eq!(canceled["stopReason"], "stopped");
        let (capped, _) =
            read_stream(events.as_bytes(), &mut Stream::default(), Some(2.0), &mut |_| true, &|| false)
                .unwrap();
        assert_eq!(capped["stopReason"], "max_tokens");

        let failed = stream(&[
            calling,
            json!({"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"Plan limit reached"}}}),
        ]);
        let err = read_stream(failed.as_bytes(), &mut Stream::default(), None, &mut |_| true, &|| false)
            .err()
            .unwrap();
        assert!(!err.passing && err.why.contains("Plan limit reached"));
        let overloaded = stream(&[
            json!({"type":"response.failed","response":{"error":{"code":"server_is_overloaded","message":"Our servers are currently overloaded. Please try again later."}}}),
        ]);
        let err = read_stream(overloaded.as_bytes(), &mut Stream::default(), None, &mut |_| true, &|| false).err().unwrap();
        assert!(err.passing, "{}", err.why);
        let tries = std::cell::Cell::new(0);
        let waited = std::cell::Cell::new(Duration::ZERO);
        let gave_up = crate::llm::retried(&RETRIES, || { tries.set(tries.get() + 1); Err::<(), _>(super::failed("ChatGPT server_is_overloaded", true)) }, &|| false, |_, _| {}, |d| waited.set(waited.get() + d));
        assert_eq!((tries.get(), waited.get(), gave_up), (11, Duration::from_secs(30), Err("ChatGPT server_is_overloaded (tried 11 times)".into())));
        let refused = stream(&[
            json!({"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"refusal","refusal":"Declined"}]}],"usage":{"input_tokens":23,"input_tokens_details":{"cached_tokens":11},"output_tokens":4}}}),
        ]);
        let (reply, u) =
            read_stream(refused.as_bytes(), &mut Stream::default(), None, &mut |_| true, &|| false).unwrap();
        assert_eq!((u.input, u.cached, u.output), (23., 11., 4.));
        assert_eq!(reply["stopReason"], "refusal");
        assert!(connectome::memory::usable(&reply).is_none());
    }
}
