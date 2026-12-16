//! An Anthropic Messages API client, for Anthropic or any provider that serves the format (DeepSeek's
//! https://api.deepseek.com/anthropic, OpenRouter's https://openrouter.ai/api/v1, a local mock), over
//! ureq with rustls and Mozilla's roots compiled in. The request body is written as it's produced and
//! goes out in HTTP chunks, so a context streams from the session's files to the socket one block at a
//! time; the reply streams back as server-sent events. A request that fails in a way that may pass is
//! tried again (RETRIES).

use connectome::{blocks::Block, emit::Reader, json::{self, sparse, Json, Value}, obj, turns::Turn};
use serde::{Deserialize, Serialize};
use crate::tools::POLL;
#[cfg(test)]
use std::cell::Cell;
use std::{io::{self, BufRead, BufReader, BufWriter, Write}, iter::Sum, ops::Add, time::Duration};
use ureq::tls::{PemItem, TlsConfig};

pub struct Llm {
    pub images: crate::tools::image::Sources,
    pub chatgpt: Option<(crate::chatgpt::Plan, String)>,
    pub base: String, // e.g. https://api.anthropic.com
    pub key: String,
    pub agent: ureq::Agent,
    pub spent: std::cell::RefCell<crate::plan_usage::Meter>, // what its replies used since it was last taken
}

impl crate::settings::SessionSettings {
    /// The fields shared by a chat step and a memory request. Responses translates
    /// the Messages API effort override to its own wire format.
    pub fn request_head(&self, model: &str, max_tokens: f64, system: Option<&str>, tools: Option<&Value>) -> Value {
        let effort = self.reasoning_effort.as_deref().map(str::trim).filter(|e| !e.is_empty());
        sparse(obj! {"model" => model, "max_tokens" => max_tokens, "system" => system,
            "tools" => tools.cloned(), "output_config" => effort.map(|e| obj! {"effort" => e})})
    }
}

/// What replies used, as their providers report it: dollars, if a provider prices them (OpenRouter
/// does), and tokens: the prompts', of those the ones read from the provider's cache, and the replies'.
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub struct Usage { pub cost: Option<f64>, pub input: f64, pub cached: f64, pub output: f64 }

impl Add for Usage {
    type Output = Usage;

    fn add(self, more: Usage) -> Usage {
        let cost = self.cost.map_or(more.cost, |cost| Some(cost + more.cost.unwrap_or(0.0)));
        Usage { cost, input: self.input + more.input, cached: self.cached + more.cached, output: self.output + more.output }
    }
}

impl Sum for Usage {
    fn sum<I: Iterator<Item = Usage>>(all: I) -> Usage {
        all.fold(Usage::default(), Usage::add)
    }
}

impl From<Usage> for Value {
    fn from(used: Usage) -> Value {
        serde_json::to_value(used).expect("usage is JSON")
    }
}

/// An HTTP client that trusts Mozilla's roots, or instead only the certificates in `ca` (PEM): a
/// company proxy's, a test server's.
pub fn agent(ca: Option<&[u8]>) -> Result<ureq::Agent, String> {
    let certs = ca.map(|pem| ureq::tls::parse_pem(pem).filter_map(|item| match item { Ok(PemItem::Certificate(c)) => Some(c), _ => None }).collect::<Vec<_>>());
    if certs.as_ref().is_some_and(Vec::is_empty) {
        return Err("no certificates in the PEM".into());
    }
    let tls = certs.map_or(TlsConfig::builder(), |certs| TlsConfig::builder().root_certs(certs.into()));
    // buffers of a request's chunks and the response's headers, below ureq's 128 KB each per connection
    let config = ureq::Agent::config_builder().http_status_as_error(false).input_buffer_size(64 * 1024).output_buffer_size(16 * 1024);
    Ok(config.tls_config(tls.build()).build().into())
}

/// The waits before trying a request again, after a failure that may pass (Failed): 500 ms twice,
/// then 2 s; so a request is tried six times at most.
pub const RETRIES: [Duration; 5] = [Duration::from_millis(500), Duration::from_millis(500), Duration::from_secs(2), Duration::from_secs(2), Duration::from_secs(2)];

/// Why a request failed, and whether the same request may yet get a reply (`passing`): it does after
/// no answer, a stream cut off or garbled, an HTTP 408, 409, 425, 429 or 5xx, and an error event of
/// overload, rate limit, timeout or the API's own; not after another HTTP status (a bad key, a request
/// the API rejects), another error event, or a request this side couldn't write.
#[derive(Debug, PartialEq)]
pub struct Failed { pub why: String, pub passing: bool }

impl From<String> for Failed {
    fn from(why: String) -> Failed { Failed { why, passing: true } }
}

impl From<&str> for Failed {
    fn from(why: &str) -> Failed { why.to_string().into() }
}

/// The error events after which a request may yet get a reply.
const PASSING: [&str; 4] = ["overloaded_error", "rate_limit_error", "timeout_error", "api_error"];

impl Llm {
    /// POSTs to {base}/v1/messages (or {base}/messages for a base that ends in /v1) `head`'s fields
    /// and `turns` as the messages, read through `reader` as they're written out, asking for a stream.
    /// Hands `piece` each piece of the reply as it arrives (Piece), and gives the whole reply as the
    /// library takes it: {stopReason, content, usage: {inputTokens, outputTokens}}. Once `piece`
    /// answers false, the reply stops there: its stop reason "stopped", its calls left out. A failure
    /// that may pass is tried again (retried) while none of the reply's text or reasoning has come;
    /// what the attempt handed `piece` is then void, which `retrying` hears first. Once some has, if
    /// the caller supplied a chat turn, a failure ends the reply there instead, its stop reason "cut", why in
    /// `cut`, its calls left out: a turn's reply keeps what came (a local model may have reasoned for
    /// an hour), where a memory's, which must come whole, is tried again from the start. Only a reply
    /// that comes, whole or cut, counts toward what was spent.
    #[allow(clippy::too_many_arguments)]
    pub fn messages(&self, mut head: Value, turns: &[Turn], reader: &mut Reader, turn: Option<&mut crate::responses::TurnState>, mut piece: impl FnMut(Piece) -> bool, stopped: &dyn Fn() -> bool, retrying: impl FnMut(usize, &str)) -> Result<Value, String> {
        head["stream"] = true.into();
        let keep = turn.is_some();
        if let Some((plan, session_id)) = &self.chatgpt {
            // Each memory request is a separate turn, even between two tool calls.
            let mut memory = crate::responses::TurnState::default();
            let routing = turn.unwrap_or(&mut memory);
            routing.bind(session_id, head["model"].as_str().unwrap_or_default());
            return crate::responses::messages(self, plan, &head, turns, reader, keep, routing, &mut piece, stopped, retrying);
        }
        retried(&RETRIES, || self.attempt(&head, turns, reader, keep, &mut piece), stopped, retrying, std::thread::sleep)
    }

    /// One try of a request (messages).
    fn attempt(&self, head: &Value, turns: &[Turn], reader: &mut Reader, keep: bool, piece: &mut impl FnMut(Piece) -> bool) -> Result<Value, Failed> {
        let base = self.base.trim_end_matches('/');
        let url = if base.ends_with("/v1") { format!("{base}/messages") } else { format!("{base}/v1/messages") };
        let request = self.agent.post(&url).header("x-api-key", &self.key).header("anthropic-version", "2023-06-01").header("content-type", "application/json");
        let lasting = |why: String| Failed { why, passing: false };
        // the reader holds the session, so the body is written on this thread while ureq sends it on another
        let (body, out) = io::pipe().map_err(|e| lasting(e.to_string()))?;
        let response = std::thread::scope(|scope| {
            let sent = scope.spawn(|| request.send(ureq::SendBody::from_owned_reader(body)));
            let written = write_body(BufWriter::new(out), head, turns, reader, &self.images); // the pipe closes as it returns
            match (sent.join().expect("the sending thread"), written) {
                (Err(e), _) => Err(Failed::from(format!("{url}: {e}"))),
                (_, Err(e)) => Err(lasting(format!("{url}: writing the request: {e}"))),
                (Ok(response), _) => Ok(response),
            }
        })?;
        let status = response.status().as_u16();
        let mut body = response.into_body();
        if status != 200 {
            let text = body.read_to_string().unwrap_or_default();
            let error = serde_json::from_str::<Value>(&text).ok().map(|mut v| v["error"].take()).filter(|e| e["message"].is_string());
            let said = error.map_or_else(|| text.chars().take(500).collect(), |e| format!("{}: {}", e["type"].as_str().unwrap_or("error"), e["message"].as_str().unwrap_or("")));
            let why = format!("HTTP {status}: {said}");
            return Err(Failed { why, passing: matches!(status, 408 | 409 | 425 | 429 | 500..=599) });
        }
        // each event's data, until OpenRouter's [DONE] (it ends the stream as OpenAI's does, past message_stop)
        let lines = BufReader::new(body.into_reader()).lines().map(|line| line.map_err(|e| e.to_string()));
        let data = lines.filter_map(|line| line.map(|l| l.strip_prefix("data:").map(|d| d.trim().to_string())).transpose());
        let (mut reply, mut failed) = (Reply::default(), None);
        for d in data.take_while(|d| d.as_deref() != Ok("[DONE]")) {
            let event = d.and_then(|d| serde_json::from_str(&d).map_err(|e| e.to_string()));
            if let Err(why) = event.map_err(Failed::from).and_then(|e| reply.event(e, piece)) {
                failed = Some(why);
                break;
            }
            if reply.halted { break } // the connection goes with the response
        }
        let used = reply.used;
        let done = reply.ended(failed, keep)?;
        self.spent.borrow_mut().add(used);
        Ok(done)
    }

    /// POSTs to {base}/kv/splice (a base's trailing /v1 left off) the request of `head`'s fields and
    /// `turns`, for the server to build its cache from `pieces` of the cached conversations `sources`
    /// (KV-SPLICE.md): each piece its source's index and the text it starts with. The server's answer,
    /// or why there's none; tried once, since a request goes the same without it.
    pub fn splice(&self, head: &Value, turns: &[Turn], sources: &[Source], pieces: &[(usize, String)], reader: &mut Reader) -> Result<Value, String> {
        let base = self.base.trim_end_matches('/');
        let url = format!("{}/kv/splice", base.strip_suffix("/v1").unwrap_or(base));
        let mut body = b"{\"format\":\"anthropic\",\"request\":".to_vec();
        write_body(&mut body, head, turns, reader, &self.images).map_err(|e| e.to_string())?;
        body.extend(b",\"sources\":[");
        for (i, source) in sources.iter().enumerate() {
            body.extend(if i > 0 { &b","[..] } else { b"" });
            match source {
                Source::Request(head, turns) => {
                    body.extend(b"{\"request\":");
                    write_body(&mut body, head, turns, reader, &self.images).map_err(|e| e.to_string())?;
                    body.extend(b"}");
                }
                Source::Reply(text) => body.extend(json::to_string(&obj! {"reply" => text.as_str()}).as_bytes()),
            }
        }
        let pieces: Vec<Value> = pieces.iter().map(|(source, anchor)| obj! {"src" => *source, "anchor" => anchor.as_str()}).collect();
        body.extend(format!("],\"pieces\":{}}}", json::to_string(&Value::from(pieces))).as_bytes());
        let response = self.agent.post(&url).header("x-api-key", &self.key).header("content-type", "application/json").send(&body[..]).map_err(|e| format!("{url}: {e}"))?;
        let status = response.status().as_u16();
        let text = response.into_body().read_to_string().map_err(|e| format!("{url}: {e}"))?;
        if status != 200 {
            return Err(format!("HTTP {status}: {}", text.chars().take(300).collect::<String>()));
        }
        serde_json::from_str(&text).map_err(|e| format!("{url}: {e}"))
    }
}

/// A cached conversation a splice copies pieces from: a request's, by its fields and turns as it was
/// sent, or the one that generated a reply, by the reply's text.
pub enum Source<'a> { Request(&'a Value, &'a [Turn]), Reply(String) }

/// `attempt`, tried until it succeeds, fails in a way that won't pass, or has failed once more than
/// `waits` has waits (RETRIES, or a provider's own); `retrying` hears each retry (from 1) and why, then
/// `wait` waits for it, a POLL at a time, and the user's stop (`stopped`) ends the waiting, failed.
pub(crate) fn retried<T>(waits: &[Duration], mut attempt: impl FnMut() -> Result<T, Failed>, stopped: &dyn Fn() -> bool, mut retrying: impl FnMut(usize, &str), wait: impl Fn(Duration)) -> Result<T, String> {
    for (n, &pause) in waits.iter().enumerate() {
        match attempt() {
            Err(Failed { why, passing: true }) => {
                retrying(n + 1, &why);
                let mut left = pause;
                while !left.is_zero() {
                    if stopped() { return Err(why) }
                    let slice = left.min(POLL);
                    wait(slice);
                    left -= slice;
                }
            }
            done => return done.map_err(|f| f.why),
        }
    }
    attempt().map_err(|f| if f.passing { format!("{} (tried {} times)", f.why, waits.len() + 1) } else { f.why })
}

/// A piece of a reply as it streams in: of its reasoning or its text, a call's tool as the call starts,
/// or a piece of the call's input (JSON). Serialized as {"thinking": piece} and so on.
#[derive(Clone, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Piece { Reasoning {}, Thinking(String), Text(String), Calling(String), Input(String) }

/// The server-sent events that build a reply; any other passes. Claude Code passes them on too (claude.rs).
/// A block's events name it by its index: llama.cpp's server starts each call and streams its input,
/// then stops them all at the end.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Streamed {
    MessageStart { message: Started },
    ContentBlockStart { index: Option<usize>, content_block: Content },
    ContentBlockDelta { index: Option<usize>, delta: Delta },
    ContentBlockStop { index: Option<usize> },
    MessageDelta { delta: Stopped, #[serde(default)] usage: Counted },
    Error { error: Failure },
    #[serde(other)] Other, // ping, message_stop
}

#[derive(Deserialize)]
pub struct Started { #[serde(default)] pub usage: Counted }

#[derive(Deserialize)]
pub struct Stopped { stop_reason: Option<String> }

#[derive(Deserialize)]
pub struct Failure { #[serde(rename = "type", default)] kind: String, #[serde(default)] message: String }

/// The tokens and dollars an event reports; any of them may be missing.
#[derive(Deserialize, Default)]
pub struct Counted {
    pub input_tokens: Option<f64>,
    pub cache_read_input_tokens: Option<f64>,
    pub cache_creation_input_tokens: Option<f64>,
    output_tokens: Option<f64>,
    cost: Option<f64>,
}

/// A content block as its events build it: started, then extended by deltas of its kind.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Content {
    Text { text: String },
    Thinking { thinking: String, signature: Option<String> },
    RedactedThinking { data: Value },
    // the input's JSON, parsed once whole; a call starts with input {}, or (llama.cpp's server) with none
    ToolUse { id: String, name: String, #[serde(default = "no_input")] input: Value, #[serde(skip)] json: String },
    #[serde(other)] Other,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
pub enum Delta {
    #[serde(rename = "text_delta")] Text { text: String },
    #[serde(rename = "thinking_delta")] Thinking { thinking: String },
    #[serde(rename = "signature_delta")] Signature { signature: String },
    #[serde(rename = "input_json_delta")] InputJson { partial_json: String },
    #[serde(other)] Other,
}

fn no_input() -> Value { obj! {} }

/// A streamed reply as its events build it, each block with its index, and whether its caller stopped it.
#[derive(Default)]
struct Reply { blocks: Vec<(Option<usize>, Content)>, stop: Option<String>, used: Usage, halted: bool }

impl Reply {
    /// The block an event names by `index` (none named: the newest).
    fn block(&mut self, index: Option<usize>) -> Option<&mut Content> {
        let found = match index {
            Some(_) => self.blocks.iter_mut().rev().find(|(at, _)| *at == index),
            None => self.blocks.last_mut(),
        };
        found.map(|(_, block)| block)
    }

    fn event(&mut self, e: Streamed, show: &mut impl FnMut(Piece) -> bool) -> Result<(), Failed> {
        match e {
            Streamed::MessageStart { message } => self.used(&message.usage),
            Streamed::ContentBlockStart { index, content_block } => {
                if let Content::ToolUse { name, .. } = &content_block {
                    self.halted |= !show(Piece::Calling(name.clone()));
                }
                self.blocks.push((index, content_block));
            }
            Streamed::ContentBlockDelta { index, delta } => match (self.block(index).ok_or("a delta before its block")?, delta) {
                (Content::Text { text }, Delta::Text { text: more }) => {
                    text.push_str(&more);
                    self.halted |= !show(Piece::Text(more));
                }
                (Content::Thinking { thinking, .. }, Delta::Thinking { thinking: more }) => {
                    thinking.push_str(&more);
                    self.halted |= !show(Piece::Thinking(more));
                }
                (Content::Thinking { signature, .. }, Delta::Signature { signature: more }) => signature.get_or_insert_default().push_str(&more),
                (Content::ToolUse { json, .. }, Delta::InputJson { partial_json }) => {
                    json.push_str(&partial_json);
                    self.halted |= !show(Piece::Input(partial_json));
                }
                _ => {} // a delta this app doesn't keep
            },
            Streamed::ContentBlockStop { index } => {
                if let Some(Content::ToolUse { input, json, .. }) = self.block(index)
                    && !json.is_empty()
                {
                    *input = json::parse(json.as_bytes())?;
                }
            }
            Streamed::MessageDelta { delta, usage } => {
                self.stop = delta.stop_reason;
                self.used(&usage);
            }
            Streamed::Error { error } => {
                let why = format!("{}: {}", if error.kind.is_empty() { "error" } else { &error.kind }, error.message);
                return Err(Failed { why, passing: PASSING.contains(&error.kind.as_str()) });
            }
            Streamed::Other => {}
        }
        Ok(())
    }

    /// The usage an event reports. Counts only grow over a stream, which reports them at its start
    /// (Anthropic), at its end (OpenRouter, 0 at the start), or at both; the cost comes at its end.
    fn used(&mut self, c: &Counted) {
        let n = |count: Option<f64>| count.unwrap_or(0.0);
        let (prompt, cached) = (n(c.input_tokens) + n(c.cache_read_input_tokens) + n(c.cache_creation_input_tokens), n(c.cache_read_input_tokens));
        let used = &mut self.used;
        (used.input, used.cached, used.output) = (used.input.max(prompt), used.cached.max(cached), used.output.max(n(c.output_tokens)));
        used.cost = c.cost.or(used.cost);
    }

    /// Whether any of its text or reasoning has come.
    fn began(&self) -> bool {
        self.blocks.iter().any(|(_, b)| match b {
            Content::Text { text } => !text.is_empty(),
            Content::Thinking { thinking, .. } => !thinking.is_empty(),
            Content::RedactedThinking { .. } => true,
            _ => false,
        })
    }

    /// The reply, once its stream has ended, or `failed` (one that ends before its stop reason was cut
    /// off). One its caller stopped keeps its text and reasoning so far, not its calls, which may be
    /// half written; so does one that failed once its text or reasoning began, if the caller `keep`s
    /// it: its stop reason "cut", and why (`cut`).
    fn ended(self, failed: Option<Failed>, keep: bool) -> Result<Value, Failed> {
        let failed = failed.or_else(|| (self.stop.is_none() && !self.halted).then(|| "the reply's stream ended before the reply did".into()));
        let (stop, cut) = match failed {
            None if self.halted => ("stopped".to_string(), None),
            None => (self.stop.clone().unwrap_or_default(), None),
            Some(failed) if keep && self.began() => ("cut".to_string(), Some(failed.why)),
            Some(failed) => return Err(failed),
        };
        let whole = stop != "stopped" && cut.is_none();
        let kept = self.blocks.into_iter().map(|(_, b)| b).filter(|b| whole || !matches!(b, Content::ToolUse { .. }));
        Ok(sparse(obj! {
            "stopReason" => stop,
            "content" => kept.filter_map(Content::logged).collect::<Vec<_>>(),
            "usage" => obj! {"inputTokens" => self.used.input, "outputTokens" => self.used.output},
            "cut" => cut,
        }))
    }
}

impl Content {
    /// The block as the library logs it; None for a kind it doesn't keep.
    fn logged(self) -> Option<Value> {
        Some(match self {
            Content::Text { text } => obj! {"type" => "text", "text" => text},
            Content::Thinking { thinking, signature } => obj! {"type" => "thinking", "thinking" => thinking, "signature" => signature},
            Content::RedactedThinking { data } => obj! {"type" => "redacted_thinking", "data" => data},
            Content::ToolUse { id, name, input, .. } => obj! {"type" => "tool_use", "id" => id, "name" => name, "input" => input},
            Content::Other => return None,
        })
    }
}

/// A block of the library's as the API takes it, its content moved, not copied.
pub fn to_api(mut b: Value, cache: bool) -> Value {
    let reasoning = REASONING.contains(&b.kind());
    let mut out = match b.kind() {
        "tool_use" => obj! {"type" => "tool_use", "id" => b["id"].take(), "name" => b["name"].take(), "input" => b["input"].take()},
        "tool_result" => {
            let content = match b["content"].take() {
                Value::Array(blocks) => blocks.into_iter().filter(|c| SENT.contains(&c.kind())).map(|c| to_api(c, false)).collect(),
                content => content,
            };
            sparse(obj! {"type" => "tool_result", "tool_use_id" => b["toolUseId"].take(), "content" => content, "is_error" => b["isError"].take()})
        }
        "image" => {
            let source = &mut b["source"];
            obj! {"type" => "image", "source" => obj! {"type" => "base64", "media_type" => source["mediaType"].take(), "data" => source["data"].take()}}
        }
        "thinking" => {
            let thinking = match b["thinking"].take() { Value::Null => "".into(), thinking => thinking }; // a model's that shows none: its signature carries it
            sparse(obj! {"type" => "thinking", "thinking" => thinking, "signature" => b["signature"].take()})
        }
        "redacted_thinking" => obj! {"type" => "redacted_thinking", "data" => b["data"].take()},
        _ => obj! {"type" => "text", "text" => b["text"].take()},
    };
    if cache && !reasoning { // the API takes no cache_control on reasoning
        out["cache_control"] = obj! {"type" => "ephemeral"};
    }
    out
}

/// The block types a request carries; documents and the rest stay in the log.
const SENT: [&str; 4] = ["text", "tool_use", "tool_result", "image"];

/// Reasoning, which a request carries only on the assistant's turns that call tools, and on one with
/// nothing else that ends it (write_body).
const REASONING: [&str; 2] = ["thinking", "redacted_thinking"];

/// A turn's blocks a request carries: its kinds SENT, not blank, and if `reasoning` its reasoning.
pub fn carried(t: &Turn, reasoning: bool) -> Vec<&Block> {
    t.content.iter().filter(|b| if REASONING.contains(&b.kind.as_str()) { reasoning } else { SENT.contains(&b.kind.as_str()) && !b.blank }).collect()
}

/// `head`'s fields, then the turns as the API's messages: the assistant's turns speak as the assistant,
/// everyone else's (the user's, the Context Manager's) as the user; a role's consecutive turns join;
/// blocks the request doesn't carry and blank text are left out, and a turn left empty goes. An
/// assistant's turn that calls tools carries its reasoning back as the reply gave it, signatures and
/// all (as DeepSeek's thinking mode requires, and Claude's tool use), unless it's joined to another
/// turn, which would change the reply's shape (the API rejects altered reasoning). So does the
/// assistant's turn that ends the request with nothing but reasoning, a reply that stopped as it
/// reasoned (it looped, work.rs's looping, or ran out of tokens, or was cut or stopped), which
/// Continue goes on from: left empty, it would go, and Continue would send the request it came from
/// again. A turn's cache breakpoint marks its last block.
fn write_body(mut out: impl Write, head: &Value, turns: &[Turn], reader: &mut Reader, images: &crate::tools::image::Sources) -> io::Result<()> {
    let reasoned = |i: usize, t: &Turn| i + 1 == turns.len() && carried(t, false).is_empty();
    let turns: Vec<(&Turn, Vec<&Block>)> = turns.iter().enumerate().map(|(i, t)| (t, carried(t, reasoned(i, t)))).filter(|(_, blocks)| !blocks.is_empty()).collect();
    let head = json::to_string(head);
    write!(out, "{},\"messages\":[", &head[..head.len() - 1])?; // the head's fields without its closing brace
    for (i, run) in turns.chunk_by(|(a, _), (b, _)| (a.participant == "assistant") == (b.participant == "assistant")).enumerate() {
        let role = if run[0].0.participant == "assistant" { "assistant" } else { "user" };
        write!(out, "{}{{\"role\":\"{role}\",\"content\":[", if i > 0 { "," } else { "" })?;
        let calls = |t: &Turn| role == "assistant" && run.len() == 1 && t.content.iter().any(|b| b.kind == "tool_use");
        let blocks = run.iter().flat_map(|(t, blocks)| {
            let blocks = if calls(t) { carried(t, true) } else { blocks.clone() };
            let last = blocks.len();
            blocks.into_iter().enumerate().map(move |(j, b)| (b, t.mark && j + 1 == last))
        });
        for (j, (b, mark)) in blocks.enumerate() {
            out.write_all(if j > 0 { b"," } else { b"" })?;
            json::write(&to_api(images.wire(b, reader.load(b)), mark), &mut out)?;
        }
        out.write_all(b"]}")?;
    }
    out.write_all(b"]}").and_then(|()| out.flush())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn messages_presets_only_override_effort_when_set() {
        let mut settings = crate::settings::Settings::first();
        let body = |s: &crate::settings::SessionSettings| s.request_head("@preset/coding", 4096.0, None, None);
        assert!(body(&settings.presets["default"]).get("output_config").is_none());
        settings.preset(&serde_json::json!({"name":"custom","from":"default","set":{"reasoning_effort":"high"}})).unwrap();
        assert_eq!(body(&settings.presets["custom"])["output_config"], serde_json::json!({"effort":"high"}));
        for clear in [Value::Null, " ".into()] {
            settings.preset(&serde_json::json!({"name":"custom","set":{"reasoning_effort": clear}})).unwrap();
            assert!(body(&settings.presets["custom"]).get("output_config").is_none());
        }
    }

    /// What retried makes of attempts that fail `fails` times (in a way that may pass, or not), the
    /// user stopping after `stop` retries: the outcome, the retries heard, and the time waited after each.
    fn tried(fails: usize, passing: bool, stop: Option<usize>) -> (Result<usize, String>, Vec<usize>, Vec<Duration>) {
        let (tries, heard, waits) = (Cell::new(0), RefCell::new(vec![]), RefCell::new(vec![]));
        let attempt = || {
            tries.set(tries.get() + 1);
            if tries.get() <= fails { Err(Failed { why: format!("no {}", tries.get()), passing }) } else { Ok(tries.get()) }
        };
        let stopped = || stop.is_some_and(|n| heard.borrow().len() >= n);
        let outcome = retried(&RETRIES, attempt, &stopped, |n, _| { heard.borrow_mut().push(n); waits.borrow_mut().push(Duration::ZERO) }, |d| *waits.borrow_mut().last_mut().expect("a retry") += d);
        (outcome, heard.into_inner(), waits.into_inner())
    }

    #[test]
    fn a_failure_that_may_pass_is_tried_again() {
        let (half, two) = (Duration::from_millis(500), Duration::from_secs(2));
        assert_eq!(tried(0, true, None), (Ok(1), vec![], vec![]));
        assert_eq!(tried(2, true, None), (Ok(3), vec![1, 2], vec![half, half]));
        assert_eq!(tried(9, true, None), (Err("no 6 (tried 6 times)".into()), vec![1, 2, 3, 4, 5], vec![half, half, two, two, two]));
        assert_eq!(tried(9, false, None), (Err("no 1".into()), vec![], vec![]));
        assert_eq!(tried(9, true, Some(1)), (Err("no 1".into()), vec![1], vec![Duration::ZERO])); // a stop ends the wait
    }

    /// A reply built from a stream's events, how its stream failed, if it did, and the pieces it showed.
    fn streamed(events: &[&str]) -> (Reply, Option<Failed>, Vec<String>) {
        let (mut reply, mut pieces) = (Reply::default(), vec![]);
        for e in events {
            let shown = reply.event(serde_json::from_str(e).expect("an event"), &mut |p| {
                pieces.push(json::to_string(&p));
                true
            });
            if let Err(failed) = shown { return (reply, Some(failed), pieces) }
        }
        (reply, None, pieces)
    }

    #[test]
    fn a_stream_builds_its_reply() {
        let (reply, failed, pieces) = streamed(&[
            r#"{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"usage":{"input_tokens":10,"cache_read_input_tokens":5,"cache_creation_input_tokens":null,"output_tokens":1}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Hm."}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"c2ln"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"ping"}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"","citations":null}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":{"cited_text":"x"}}}"#,
            r#"{"type":"content_block_stop","index":1}"#,
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"server_tool_use","id":"s1","name":"web_search","input":{}}}"#,
            r#"{"type":"content_block_stop","index":2}"#,
            r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"t1","name":"bash","input":{}}}"#,
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"command\":"}}"#,
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"\"ls\"}"}}"#,
            r#"{"type":"content_block_stop","index":3}"#,
            // as llama.cpp's server starts a call: no input
            r#"{"type":"content_block_start","index":4,"content_block":{"type":"tool_use","id":"t2","name":"bash"}}"#,
            r#"{"type":"content_block_delta","index":4,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"pwd\"}"}}"#,
            r#"{"type":"content_block_stop","index":4}"#,
            r#"{"type":"content_block_start","index":5,"content_block":{"type":"tool_use","id":"t3","name":"date"}}"#,
            r#"{"type":"content_block_stop","index":5}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":7,"cost":0.5}}"#,
            r#"{"type":"message_stop"}"#,
        ]);
        assert!(failed.is_none());
        assert_eq!((reply.used.cost, reply.used.input, reply.used.cached, reply.used.output), (Some(0.5), 15.0, 5.0, 7.0));
        assert_eq!(pieces, [r#"{"thinking":"Hm."}"#, r#"{"text":"Hi"}"#, r#"{"calling":"bash"}"#, r#"{"input":"{\"command\":"}"#, r#"{"input":"\"ls\"}"}"#,
            r#"{"calling":"bash"}"#, r#"{"input":"{\"command\":\"pwd\"}"}"#, r#"{"calling":"date"}"#]);
        let content = vec![
            obj! {"type" => "thinking", "thinking" => "Hm.", "signature" => "c2ln"},
            obj! {"type" => "text", "text" => "Hi"},
            obj! {"type" => "tool_use", "id" => "t1", "name" => "bash", "input" => obj! {"command" => "ls"}},
            obj! {"type" => "tool_use", "id" => "t2", "name" => "bash", "input" => obj! {"command" => "pwd"}},
            obj! {"type" => "tool_use", "id" => "t3", "name" => "date", "input" => obj! {}},
        ];
        assert_eq!(reply.ended(None, true), Ok(obj! {"stopReason" => "tool_use", "content" => content, "usage" => obj! {"inputTokens" => 15.0, "outputTokens" => 7.0}}));
    }

    #[test]
    fn calls_stopped_together_each_keep_their_input() {
        // as llama.cpp's server streams calls: each started and its input streamed, then all stopped at the end
        let (reply, failed, _) = streamed(&[
            r#"{"type":"message_start","message":{"usage":{"input_tokens":3}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Two."}}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"bash"}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"ls\"}"}}"#,
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"t2","name":"bash"}}"#,
            r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"pwd\"}"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"c2ln"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"content_block_stop","index":1}"#,
            r#"{"type":"content_block_stop","index":2}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}"#,
        ]);
        assert!(failed.is_none());
        let content = vec![
            obj! {"type" => "thinking", "thinking" => "Two.", "signature" => "c2ln"},
            obj! {"type" => "tool_use", "id" => "t1", "name" => "bash", "input" => obj! {"command" => "ls"}},
            obj! {"type" => "tool_use", "id" => "t2", "name" => "bash", "input" => obj! {"command" => "pwd"}},
        ];
        assert_eq!(reply.ended(None, true), Ok(obj! {"stopReason" => "tool_use", "content" => content, "usage" => obj! {"inputTokens" => 3.0, "outputTokens" => 9.0}}));
    }

    #[test]
    fn a_stream_its_caller_stops_keeps_what_came() {
        let (mut shown, mut reply) = (0, Reply::default());
        for e in [
            r#"{"type":"message_start","message":{"usage":{"input_tokens":5}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"bash","input":{}}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"comm"}}"#,
        ] {
            reply.event(serde_json::from_str(e).expect("an event"), &mut |_| {
                shown += 1;
                shown < 3 // the third piece is where its caller stops it
            }).expect("an event it takes");
        }
        assert!(reply.halted);
        assert_eq!(reply.ended(None, false), Ok(obj! {"stopReason" => "stopped", "content" => vec![obj! {"type" => "text", "text" => "Hel"}], "usage" => obj! {"inputTokens" => 5.0, "outputTokens" => 0.0}}));
    }

    #[test]
    fn a_stream_can_fail() {
        let start = r#"{"type":"message_start","message":{"usage":{"input_tokens":3}}}"#;
        let (reply, failed, _) = streamed(&[start, r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#]);
        assert_eq!(reply.ended(failed, true), Err(Failed { why: "overloaded_error: Overloaded".into(), passing: true })); // nothing came: tried again
        let (reply, failed, _) = streamed(&[start, r#"{"type":"error","error":{"type":"invalid_request_error","message":"Too long"}}"#]);
        assert_eq!(reply.ended(failed, true), Err(Failed { why: "invalid_request_error: Too long".into(), passing: false }));
        let (reply, failed, _) = streamed(&[start, r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#]);
        assert_eq!(reply.ended(failed, true), Err("the reply's stream ended before the reply did".into()));
        // once its reasoning or text has begun, a failure ends the reply there: what came is kept, but a call, maybe half written
        let began = [start, r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"An hour of it."}}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"bash"}}"#];
        let cut = |why: &str| obj! {"stopReason" => "cut", "content" => vec![obj! {"type" => "thinking", "thinking" => "An hour of it.", "signature" => Value::Null}],
            "usage" => obj! {"inputTokens" => 3.0, "outputTokens" => 0.0}, "cut" => why};
        let (reply, failed, _) = streamed(&[&began[..], &[r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"co"}}"#, r#"{"type":"content_block_stop","index":1}"#]].concat());
        assert_eq!(reply.ended(failed, true), Ok(cut("EOF while parsing a string at line 1 column 4")));
        let (reply, failed, _) = streamed(&began);
        assert_eq!(reply.ended(failed, true), Ok(cut("the reply's stream ended before the reply did")));
        let (reply, failed, _) = streamed(&began); // a memory's must come whole
        assert_eq!(reply.ended(failed, false), Err("the reply's stream ended before the reply did".into()));
    }
}
