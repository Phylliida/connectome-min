//! The tools connectome-web gives a Claude Code session of its own, which Claude Code doesn't have:
//! its channels' (message_channel, channels.rs). This server serves them to it as an MCP server named
//! `connectome` (the Model Context Protocol's streamable HTTP: a JSON-RPC message per POST, answered
//! with JSON) at /mcp/SESSION, which a turn gives Claude Code with --mcp-config, headed as a POST to this
//! server must be. Claude Code calls a tool there as mcp__connectome__NAME, and runs one that doesn't ask
//! the user first without asking (--allowedTools), as a session of connectome-web's own does.

use crate::{channels, tools::Toolbox, App};
use connectome::{json::{self, sparse, Value}, obj};

/// The server's name in Claude Code's config.
const SERVER: &str = "connectome";

/// The session's tools served to its Claude Code.
fn tools(app: &App, name: &str) -> Toolbox { channels::tools(app, name) }

/// What Claude Code calls tool `tool` of the server.
pub fn called(tool: &str) -> String { format!("mcp__{SERVER}__{tool}") }

/// Claude Code's config for session `name`'s server, as JSON.
pub fn config(app: &App, name: &str) -> String {
    let server = obj! {"type" => "http", "url" => format!("http://{}/mcp/{name}", app.addr), "headers" => obj! {"x-connectome" => "1"}};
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
