//! The tools connectome-web gives a Claude Code session of its own, which Claude Code doesn't have:
//! its channels' (message_channel, channels.rs), its jobs' (run_job, jobs, stop_job: jobs.rs), and
//! web_search, as settings.json's search has it (tools/search.rs). This server serves them to it as an MCP server named
//! `connectome` (the Model Context Protocol's streamable HTTP: a JSON-RPC message per POST, answered
//! with JSON) at /mcp/SESSION, which a turn gives Claude Code with --mcp-config, headed as a POST to this
//! server must be, and with the session's token (token), without which it isn't answered, so one
//! session's commands can't call another's tools. Claude Code calls a tool there as
//! mcp__connectome__NAME, and runs one that doesn't ask the user first without asking (--allowedTools),
//! as a session of connectome-web's own does.

use crate::{channels, jobs, tools::{search, Toolbox}, App};
use connectome::{json::{self, sparse, Value}, obj};
use std::hash::{BuildHasher, Hasher};

/// The server's name in Claude Code's config.
const SERVER: &str = "connectome";

/// The session's tools served to its Claude Code.
fn tools(app: &App, name: &str) -> Toolbox {
    let web = app.settings().map_or_else(|why| search::unavailable(&why), |all| search::toolbox(app, name, &all));
    channels::tools(app, name) + jobs::tools(app, name) + web
}

/// What Claude Code calls tool `tool` of the server.
pub fn called(tool: &str) -> String { format!("mcp__{SERVER}__{tool}") }

/// Session `name`'s token for its server: a keyed hash (SipHash, keyed by the server's random key,
/// made at its start) of its name, so it's the same for the server's life and needs nothing kept.
/// It's in Claude Code's arguments, which the session's own commands can read (ISSUES.md).
pub fn token(app: &App, name: &str) -> String {
    let half = |part: u8| {
        let mut h = app.mcp_key.build_hasher();
        h.write_u8(part);
        h.write(name.as_bytes());
        h.finish()
    };
    format!("{:016x}{:016x}", half(0), half(1))
}

/// Whether `given` is session `name`'s token, compared in time that doesn't depend on where they differ.
pub fn admits(app: &App, name: &str, given: &str) -> bool {
    let token = token(app, name);
    token.len() == given.len() && token.bytes().zip(given.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// Claude Code's config for session `name`'s server, as JSON.
pub fn config(app: &App, name: &str) -> String {
    let headers = obj! {"x-connectome" => "1", "x-connectome-token" => token(app, name)};
    let server = obj! {"type" => "http", "url" => format!("http://{}/mcp/{name}", app.addr), "headers" => headers};
    json::to_string(&obj! {"mcpServers" => obj! {SERVER => server}})
}

/// The server's tools Claude Code runs without asking: those that don't ask the user first.
pub fn allowed(app: &App, name: &str) -> Vec<String> {
    let tools = tools(app, name);
    tools.0.iter().filter(|t| !t.asks).map(|t| called(t.name())).collect()
}

/// The answer to a JSON-RPC message to session `name`'s server; None for a notification, which has no
/// answer.
pub fn answer(app: &App, name: &str, message: &Value) -> Option<Value> {
    let id = message.get("id").cloned()?;
    let params = &message["params"];
    let outcome = match message["method"].as_str().unwrap_or("") {
        "initialize" => Ok(obj! {
            "protocolVersion" => params["protocolVersion"].as_str().unwrap_or("2025-06-18"),
            "capabilities" => obj! {"tools" => obj! {}},
            "serverInfo" => obj! {"name" => "connectome-web", "version" => env!("CARGO_PKG_VERSION")},
        }),
        "ping" => Ok(obj! {}),
        "tools/list" => {
            let listed: Vec<Value> = tools(app, name).0.iter().map(|t| {
                let d = &t.definition;
                obj! {"name" => d["name"].clone(), "description" => d["description"].clone(), "inputSchema" => d["input_schema"].clone()}
            }).collect();
            Ok(obj! {"tools" => listed})
        }
        "tools/call" => {
            let call = obj! {"id" => "", "name" => params["name"].clone(), "input" => params["arguments"].clone()};
            let result = tools(app, name).call(&call, &|| false);
            let content = match &result["content"] {
                Value::Array(blocks) => blocks.clone(),
                said => vec![obj! {"type" => "text", "text" => said.as_str().unwrap_or("")}],
            };
            Ok(sparse(obj! {"content" => content, "isError" => result["isError"].as_bool()}))
        }
        method => Err(obj! {"code" => -32601, "message" => format!("no method {method}")}),
    };
    Some(match outcome {
        Ok(result) => obj! {"jsonrpc" => "2.0", "id" => id, "result" => result},
        Err(error) => obj! {"jsonrpc" => "2.0", "id" => id, "error" => error},
    })
}
