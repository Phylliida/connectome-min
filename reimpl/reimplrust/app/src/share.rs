//! Read the conversation embedded in a public ChatGPT share page.
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

const LIMIT: usize = 32 * 1024 * 1024;
pub const SOURCE: &str = "chatgpt-share";
type Result<T> = std::result::Result<T, String>;

fn url(link: &str) -> Result<String> {
    let path = link.trim().split(['?', '#']).next().unwrap_or("").trim_end_matches('/');
    let id = path.strip_prefix("https://chatgpt.com/share/").unwrap_or("");
    if id.len() != 36
        || !id
            .bytes()
            .enumerate()
            .all(|(i, b)| if matches!(i, 8 | 13 | 18 | 23) { b == b'-' } else { b.is_ascii_hexdigit() })
    {
        return Err("Enter a public https://chatgpt.com/share/ conversation link.".into());
    }
    Ok(format!("https://chatgpt.com/share/{id}"))
}

pub fn fetch(agent: &ureq::Agent, link: &str) -> Result<Vec<Value>> {
    parse(&fetch_page(agent, link)?)
}

pub fn fetch_page(agent: &ureq::Agent, link: &str) -> Result<String> {
    let url = url(link)?;
    let get = || {
        agent
            .get(&url)
            .header("Accept", "text/html")
            .config()
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(45)))
            .build()
            .call()
            .map_err(|e| {
                format!(
                    "Could not fetch the ChatGPT share page: {e}. You can also import a saved ChatGPT page."
                )
            })
    };
    let mut response = get()?;
    for pause in [1, 2] {
        if !matches!(response.status().as_u16(), 502 | 503 | 504) || browser_check(&response) {
            break;
        }
        let delay = match response.headers().get("retry-after") {
            None => pause,
            Some(h) => match h.to_str().ok().and_then(|s| s.trim().parse::<u64>().ok()) {
                Some(seconds @ 0..=5) => seconds,
                _ => break,
            },
        };
        drop(response);
        std::thread::sleep(Duration::from_secs(delay));
        response = get()?;
    }
    let status = response.status().as_u16();
    if browser_check(&response) {
        return Err(format!(
            "ChatGPT requested browser verification (HTTP {status}). Open the link in your browser and import a saved ChatGPT page."
        ));
    }
    if !response.status().is_success() {
        let message = match status {
            404 | 410 => "The shared conversation could not be found. Check the link.",
            502..=504 => {
                "ChatGPT is unavailable to the harness. Try again later or import a saved ChatGPT page."
            }
            _ => {
                "Open the link in your browser. If the conversation loads there, import a saved ChatGPT page."
            }
        };
        return Err(format!("ChatGPT returned HTTP {status}. {message}"));
    }
    response
        .body_mut()
        .with_config()
        .limit(LIMIT as u64)
        .read_to_string()
        .map_err(|e| format!("Could not read the ChatGPT share page: {e}"))
}

fn browser_check(response: &ureq::http::Response<ureq::Body>) -> bool {
    response.headers().get("cf-mitigated").is_some_and(|v| v == "challenge")
}

fn read_page(page: &Value) -> Result<(Vec<Value>, bool)> {
    if let Some(chat) = page.get("conversation") {
        return Data { pool: &[] }
            .conversation(chat)
            .ok_or("No readable messages in this conversation JSON.")?
            .map(|messages| (messages, false));
    }
    let scripts = page["scripts"].as_str().ok_or("Choose a saved ChatGPT HTML page.")?;
    if scripts.len() > LIMIT {
        return Err("Saved conversation data exceeds 32 MiB.".into());
    }
    if let Some(result) = embedded(scripts) {
        return result.map(|messages| (messages, false));
    }
    Data { pool: &[] }.conversation(&page["transcript"]).ok_or("No readable conversation found. Choose a conversation JSON export or save the open conversation as HTML.")?
        .map(|messages| (messages, true))
}

pub fn preview(page: &Value) -> Result<Value> {
    let (messages, visible_only) = read_page(page)?;
    let replies = messages.iter().filter(|m| m["participant"] == "assistant").count();
    Ok(json!({"questions": messages.len() - replies, "replies": replies, "visible_only": visible_only}))
}

pub fn saved(page: &Value) -> Result<Vec<Value>> {
    let (messages, visible_only) = read_page(page)?;
    if visible_only && page["accept_visible"] != true {
        return Err(
            "Only the messages rendered on the page are available. Review their count before importing."
                .into(),
        );
    }
    Ok(messages)
}

// In streamed route data, object keys like "_17" and numeric field/array values
// reference a flat string/object table. Resolve fields on demand, without expanding
// a potentially cyclic graph or duplicating every referenced message.
struct Data<'a> {
    pool: &'a [Value],
}
impl<'a> Data<'a> {
    fn key(&self, k: &'a str) -> &'a str {
        k.strip_prefix('_')
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|i| self.pool.get(i))
            .and_then(Value::as_str)
            .unwrap_or(k)
    }
    fn value(&self, v: &'a Value) -> &'a Value {
        if self.pool.is_empty() {
            return v;
        }
        v.as_u64().and_then(|n| self.pool.get(n as usize)).unwrap_or(v)
    }
    fn field(&self, v: &'a Value, k: &str) -> &'a Value {
        let Some(map) = v.as_object() else { return &Value::Null };
        map.get(k)
            .or_else(|| map.iter().find(|(key, _)| self.key(key) == k).map(|(_, v)| v))
            .map(|v| self.value(v))
            .unwrap_or(&Value::Null)
    }

    fn conversation(&self, v: &'a Value) -> Option<Result<Vec<Value>>> {
        let linear = self.field(v, "linear_conversation").as_array();
        let mapping = self.field(v, "mapping").as_object();
        if linear.is_none() && mapping.is_none() {
            return None;
        }
        let map: HashMap<_, _> =
            mapping.into_iter().flatten().map(|(k, v)| (self.key(k), self.value(v))).collect();
        let mut nodes = Vec::new();
        if let Some(list) = linear.filter(|l| !l.is_empty()) {
            for entry in list {
                let entry = self.value(entry);
                let id = entry.as_str().or_else(|| self.field(entry, "id").as_str());
                nodes.push(if self.field(entry, "message").is_object() {
                    entry
                } else {
                    id.and_then(|s| map.get(s).copied()).unwrap_or(entry)
                });
            }
        } else {
            // Walk the selected branch back to its root. Older snapshots without a
            // current node expose their displayed branch via the last child.
            let tip = self.field(v, "current_node").as_str();
            let mut id = tip.or_else(|| {
                map.iter().filter(|(_, n)| self.field(n, "parent").is_null()).map(|(k, _)| *k).min()
            });
            let mut seen = HashSet::new();
            while let Some(key) = id {
                if !seen.insert(key) {
                    return Some(Err("The shared conversation contains a cyclic message tree.".into()));
                }
                let Some(node) = map.get(key).copied() else {
                    return Some(Err("The shared conversation has a missing message.".into()));
                };
                nodes.push(node);
                id = if tip.is_some() {
                    self.field(node, "parent").as_str()
                } else {
                    self.field(node, "children")
                        .as_array()
                        .and_then(|a| a.last())
                        .and_then(|c| self.value(c).as_str())
                };
            }
            if tip.is_some() {
                nodes.reverse()
            }
        }
        let mut out = Vec::new();
        let mut bytes = 0;
        for node in nodes {
            let m = self.field(node, "message");
            let role = self.field(self.field(m, "author"), "role").as_str();
            if !matches!(role, Some("user" | "assistant"))
                || self.field(self.field(m, "metadata"), "is_visually_hidden_from_conversation") == true
                || self.field(m, "recipient").as_str().is_some_and(|r| r != "all")
                || self.field(m, "channel") == "analysis"
            {
                continue;
            }
            let c = self.field(m, "content");
            if !matches!(self.field(c, "content_type").as_str(), Some("text" | "multimodal_text")) {
                continue;
            }
            let mut texts = Vec::new();
            for value in self.field(c, "parts").as_array().into_iter().flatten() {
                let part = self.value(value);
                let text = part.as_str().or_else(|| self.field(part, "text").as_str());
                if let Some(s) = text.filter(|s| !s.is_empty()) {
                    bytes += s.len() + 1;
                    if bytes > LIMIT {
                        return Some(Err("Shared conversation exceeds the 32 MiB import limit.".into()));
                    }
                    texts.push(s);
                }
            }
            let text = texts.join("\n");
            if !text.trim().is_empty() {
                out.push(json!({"id":out.len(),"participant":role,"source":SOURCE,"content":[{"type":"text","text":text}]}));
            }
        }
        if out.is_empty() { None } else { Some(Ok(out)) }
    }
}

fn nested(v: &Value) -> Option<Result<Vec<Value>>> {
    let d = Data { pool: &[] };
    d.conversation(v).or_else(|| match v {
        Value::Object(o) => o.values().find_map(nested),
        Value::Array(a) => a.iter().find_map(nested),
        _ => None,
    })
}

fn parse(page: &str) -> Result<Vec<Value>> {
    embedded(page).unwrap_or_else(|| Err("No readable conversation found. If the link opens in your browser, import a saved ChatGPT page.".into()))
}

fn embedded(page: &str) -> Option<Result<Vec<Value>>> {
    let mut html = page;
    let mut chunks = String::new();
    while let Some((_, after)) = html.split_once("<script") {
        let Some((attrs, body)) = after.split_once('>') else { break };
        let Some((script, rest)) = body.split_once("</script>") else { break };
        html = rest;
        if (attrs.contains("application/json") || attrs.contains("__NEXT_DATA__"))
            && let Ok(v) = serde_json::from_str(script)
            && let Some(result) = nested(&v)
        {
            return Some(result);
        }
        let mut js = script;
        while let Some((_, arg)) = js.split_once("streamController.enqueue(") {
            let arg = arg.trim_start();
            let mut strings = serde_json::Deserializer::from_str(arg).into_iter::<String>();
            if let Some(Ok(s)) = strings.next() {
                chunks.push_str(&s);
                js = &arg[strings.byte_offset()..];
            } else {
                js = arg
            }
        }
    }
    // The router may split a single newline-delimited table across script tags.
    for line in chunks.lines() {
        if let Ok(pool) = serde_json::from_str::<Vec<Value>>(line)
            && let Some(result) =
                pool.iter().filter(|v| v.is_object()).find_map(|v| Data { pool: &pool }.conversation(v))
        {
            return Some(result);
        }
    }
    None
}

// Publish the profile and transcript together. A fetch or write failure leaves
// the requested name available, and a second import cannot append duplicate turns.
pub fn publish(
    root: &std::path::Path,
    name: &str,
    settings: &crate::settings::SessionSettings,
    messages: &[Value],
) -> Result<()> {
    use std::{
        fs,
        io::{BufWriter, Write},
        sync::atomic::{AtomicU64, Ordering},
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dest = root.join(name);
    let stage = loop {
        let stage =
            root.join(format!(".share-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match fs::create_dir(&stage) {
            Ok(()) => break stage,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    };
    let written = (|| -> Result<()> {
        if !messages.is_empty() {
            let mut log =
                BufWriter::new(fs::File::create(stage.join("messages.jsonl")).map_err(|e| e.to_string())?);
            for m in messages {
                serde_json::to_writer(&mut log, m).map_err(|e| e.to_string())?;
                log.write_all(b"\n").map_err(|e| e.to_string())?;
            }
            log.flush().map_err(|e| e.to_string())?;
        }
        crate::settings::write(&stage.join("session_settings.json"), settings)?;
        if dest.exists() {
            return Err(format!("Choose a new name. {name} already exists."));
        }
        fs::rename(&stage, &dest).map_err(|e| format!("Could not create {name}: {e}"))
    })();
    if written.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str, text: &str) -> Value {
        json!({"author":{"role":role},"content":{"content_type":"text","parts":[text]}})
    }
    #[test]
    fn legacy_page_chooses_the_displayed_branch_and_skips_tools() {
        let data = json!({"props":{"pageProps":{"data":{"current_node":"b","mapping":{
            "a":{"parent":null,"message":message("user","Question")},
            "z":{"parent":"a","message":message("assistant","Other branch")},
            "c":{"parent":"a","message":message("tool","Discard")},
            "b":{"parent":"c","message":message("assistant","Answer\nwith math")}
        }}}}});
        let html = format!("<script id=\"__NEXT_DATA__\" type=\"application/json\">{data}</script>");
        let m = parse(&html).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0]["participant"], "user");
        assert_eq!(m[1]["content"][0]["text"], "Answer\nwith math");
    }

    #[test]
    fn streamed_route_table_resolves_fields_in_split_scripts() {
        let pool = json!([{"_1":2},"linear_conversation",[3,11],{"_4":5},"message",{"_6":7,"_8":9},"author",{"role":10},"content",{"content_type":12,"parts":13},"user",{"_4":14},"text",[15],{"author":16,"content":17},"Hello",{"role":18},{"content_type":12,"parts":19},"assistant",[20],"World"]);
        let s = pool.to_string();
        let html = [&s[..17], &s[17..]]
            .map(|part| {
                format!(
                    "<script>window.__reactRouterContext.streamController.enqueue({})</script>",
                    json!(part)
                )
            })
            .concat();
        let m = parse(&html).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0]["content"][0]["text"], "Hello");
        assert_eq!(m[1]["content"][0]["text"], "World");
    }

    #[test]
    fn rendered_import_requires_review_and_structured_data_takes_precedence() {
        let node = |role, text| json!({"message":message(role,text)});
        let visible = json!({"linear_conversation":[node("user","Q"),node("assistant","A")]});
        let mut page = json!({"scripts":"","transcript":visible});
        assert_eq!(preview(&page).unwrap(), json!({"questions":1,"replies":1,"visible_only":true}));
        assert!(saved(&page).is_err());
        page["accept_visible"] = true.into();
        assert_eq!(saved(&page).unwrap().len(), 2);
        let all = json!({"linear_conversation":[node("user","older"),node("assistant","earlier reply"),node("user","Q"),node("assistant","A")]});
        page["scripts"] = format!("<script id=\"__NEXT_DATA__\">{all}</script>").into();
        assert_eq!(preview(&page).unwrap(), json!({"questions":2,"replies":2,"visible_only":false}));
        assert_eq!(saved(&json!({"conversation":all})).unwrap()[1]["content"][0]["text"], "earlier reply");
    }

    #[test]
    fn only_fetch_canonical_share_pages() {
        let good = "https://chatgpt.com/share/12345678-1234-1234-1234-123456789abc";
        assert_eq!(url(&format!("{good}/?ref=x#anchor")).unwrap(), good);
        for invalid in [
            "http://localhost/",
            "https://chatgpt.com/share/../../admin",
            "https://chatgpt.com.example/share/test",
        ] {
            assert!(url(invalid).is_err());
        }
        assert!(parse("<html>Sign in</html>").is_err());
    }
}
