//! What a session's requests carry besides its log, kept as its first request sent it, and what has
//! changed since, which the model hears in the log instead. A session's prompt, its system prompt and
//! its tools' definitions, is recorded in its log `prompt` as its first request sends it, and every
//! request after, memory requests too, sends that, so no change of settings has a provider read the
//! conversation again; a fork starts with its parent's. Every tool is declared from the first request,
//! each the same in every session (no workspace, partner or channel in its description): one that can't
//! run now fails, saying why. What is true of the session now and isn't in its prompt (its name, where
//! it was forked from, its workspace and sandbox, its boards, channels and partner, the tools it can't
//! use, a system prompt the user changed) is the context message (`said`): a message of the participant
//! `context` in the log, appended only when it says what the last one didn't: before a message joins the
//! log (the user's, the partner's, a notice), so the model reads it before what it's told, or as a step
//! starts, when it changed with no message to go before. A memory
//! taking the last one doesn't append it again: the model keeps what it said through the memory, and
//! the same message again mid-conversation reads as news, as of a fork. A tool the server has that the prompt
//! doesn't declare (an MCP server's, added since) isn't the session's; one it declares that the server
//! no longer has stays declared, and a call to it fails, saying why.

use crate::{boards, channels, schedules, settings::{Sandbox, SessionSettings, Settings}, tools::{self, Toolbox}, App};
use connectome::{json::{Json, Value}, obj, store::Session};
use itertools::Itertools;
use std::path::Path;

/// The participant of the context message.
pub const CONTEXT: &str = "context";

/// Why a declared tool doesn't run now, as its calls fail and the context message lists it.
pub const IMAGES_OFF: &str = "the user has turned images off";
pub const QUESTIONS_OFF: &str = "the user has turned questions off";
pub const NO_PARTNER: &str = "you have no partner";
pub const NOT_COMPANION: &str = "only a companion turns Auto off";
pub const NO_SEARCH: &str = "no search server is set";
pub const JOBS_OFF: &str = "the user has turned background jobs off";
const NO_CHANNEL: &str = "you're in no channel";
const GONE: &str = "the server no longer has it";

/// The prompt a session's requests carry, {system, tools}: as recorded, with the definitions of the
/// `tools` the server has gained since appended (a step records it so again: one re-read, once), or,
/// before its first request, what that records: its `system` prompt and the definitions of its `tools`.
pub fn prompt(s: &Session, system: Option<&str>, tools: &Toolbox) -> Value {
    let Some(mut prompt) = s.last("prompt") else { return obj! {"system" => system, "tools" => tools.definitions()} };
    let declared: Vec<String> = prompt["tools"].arr().iter().filter_map(|d| d["name"].as_str().map(str::to_string)).collect();
    let gained: Vec<Value> = tools.0.iter().filter(|t| !declared.iter().any(|d| d == t.name())).map(|t| t.definition.clone()).collect();
    if !gained.is_empty() {
        let mut all = prompt["tools"].arr().to_vec();
        all.extend(gained);
        prompt["tools"] = Value::Array(all);
    }
    prompt
}

/// The tools `prompt` declares that the server no longer has (`tools` are those it has), each failing,
/// saying so.
pub fn gone(prompt: &Value, tools: &Toolbox) -> Toolbox {
    let have = tools.names();
    let missing = prompt["tools"].arr().iter().filter(|d| !have.contains(&d["name"].as_str().unwrap_or("")));
    Toolbox(missing.flat_map(|d| tools::unavailable(d.clone(), GONE.into()).0).collect())
}

/// What session `s`'s last context message says, read back from its log's end; "" before its first.
pub fn last(s: &Session) -> String {
    let last = (0..s.count("messages")).rev().map(|i| s.read("messages", i)).find(|m| m["participant"] == CONTEXT);
    last.and_then(|m| m["content"].arr().first().and_then(|b| b["text"].as_str()).map(String::from)).unwrap_or_default()
}

/// What a session reads outside its workspace besides the sandbox's paths, read-only: the channels it's
/// in, and its own logs if the user lets it read them (`logs`): its directory and, a fork, its parents'.
/// The files aren't the settings' (ROOT/settings.json, which holds the keys, is in none of them).
pub fn readable(app: &App, s: &Session, settings: &SessionSettings) -> Vec<String> {
    let channels = settings.channels.keys().map(|c| app.channel_path(c));
    let logs = if settings.logs { s.lineage() } else { vec![] };
    channels.chain(logs).map(|p| p.to_string_lossy().into_owned()).collect()
}

/// What a session's commands see in its sandbox: settings.json's `sandbox`, with the boards it's on
/// read-write and what it reads and writes outside its workspace (readable, writable). Its bash
/// (work.rs), a Claude Code session's whole run (claude.rs, which adds Claude Code's own files) and its
/// jobs (jobs.rs) run in it.
pub fn sandbox(app: &App, name: &str, s: &Session, all: &Settings, settings: &SessionSettings) -> Sandbox {
    let mut sandbox = all.sandbox.clone();
    sandbox.rw.extend(boards::of(app, settings).iter().map(|b| app.board_path(b).to_string_lossy().into_owned()));
    sandbox.ro.extend(readable(app, s, settings));
    sandbox.rw.extend(writable(app, name, settings));
    if settings.jobs { // its jobs' logs, which only the server writes (made as its first job starts: bound only if they're there)
        sandbox.ro.extend(std::fs::canonicalize(&app.root).ok().map(|root| root.join(".jobs").join(name).to_string_lossy().into_owned()));
    }
    sandbox
}

/// What a session writes outside its workspace besides the sandbox's paths: its schedule's directory,
/// if it has a schedule (made here, so it can be bound).
pub fn writable(app: &App, name: &str, settings: &SessionSettings) -> Vec<String> {
    if !settings.schedule { return vec![] }
    schedules::make(app, name);
    vec![app.schedule_dir(name).to_string_lossy().into_owned()]
}

/// What a session's context says of its own logs, if the user lets it read them.
pub fn logs(s: &Session, settings: &SessionSettings) -> Option<String> {
    if !settings.logs { return None }
    let dirs = s.lineage();
    let forked = if dirs.len() > 1 { format!(" A fork, you share the start of your history with {}, whose logs you can read too.", dirs[1..].iter().map(|d| d.display().to_string()).join(", then ")) } else { String::new() };
    Some(format!("You can read (not write) your own logs, in {}: messages.jsonl is your whole conversation, a JSON object a message, as it was before \
        memories took the place of its older part; layer1.jsonl and up are your memories, by level.{forked}", dirs[0].display()))
}

/// The context message for session `name` now: what it is and has that its `prompt` doesn't say, from
/// its `settings`, the `sandbox` its commands run in, if any, the `boards` it's on, whether the server
/// has a search server (`searching`), and the `tools` the server has.
#[allow(clippy::too_many_arguments)]
pub fn said(app: &App, name: &str, s: &Session, settings: &SessionSettings, sandbox: Option<&Sandbox>, boards: &[String], searching: bool, tools: &Toolbox, prompt: &Value) -> String {
    let parent = s.fork["parent"].as_str().map(|path| Path::new(path).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
    let forked = parent.map_or(String::new(), |parent| format!(", a fork of {parent} from its message {}", s.fork["at"]));
    let mut lines = vec![format!("You are the session {name}{forked}.")];
    let reaching = if settings.images { "bash, edit and read_image" } else { "bash and edit" };
    lines.push(match (&settings.workspace, sandbox) {
        (None, _) => format!("You have no workspace: {reaching} fail until the user gives you one."),
        (Some(dir), None) => format!("Your workspace is {}: {reaching} work there.", dir.display()),
        (Some(dir), Some(b)) => format!("Your workspace is {}: {reaching} work there, in a sandbox: outside it they can write only {:?} and read {:?}{}.",
            dir.display(), b.rw, b.ro, if b.network { "" } else { ", and have no network" }),
    });
    lines.extend(boards::note(app, boards, name));
    lines.extend(channels::note(app, settings, "message_channel"));
    lines.extend(logs(s, settings));
    if settings.schedule { lines.push(schedules::note(app, name, app.schedule_gap)) }
    match (&settings.companion, &settings.accompanies) {
        (Some(companion), _) => lines.push(format!("Your partner is {companion}, your companion on this work: another AI, in a session of its own, which keeps the user's goal \
            for it in mind; talk to it as a collaborator. The message tool reaches it.")),
        (None, Some(worker)) => lines.push(format!("Your partner is {worker}, the AI doing the work toward the goal you share, in a session of its own. The message \
            tool reaches it; finish turns Auto off.")),
        (None, None) => {}
    }
    let partnered = settings.partner().is_some();
    let have = tools.names();
    let mut off: Vec<String> = [(!settings.images, "read_image", IMAGES_OFF), (!settings.questions, "ask_user", QUESTIONS_OFF), (!partnered, "message and finish", NO_PARTNER),
        (partnered && settings.accompanies.is_none(), "finish", NOT_COMPANION), (settings.channels.is_empty(), "message_channel", NO_CHANNEL), (!searching, "web_search", NO_SEARCH),
        (!settings.jobs, "run_job, jobs and stop_job", JOBS_OFF)]
        .into_iter().filter(|&(on, ..)| on).map(|(_, tool, why)| format!("{tool} ({why})")).collect();
    off.extend(prompt["tools"].arr().iter().filter_map(|d| d["name"].as_str()).filter(|n| !have.contains(n)).map(|n| format!("{n} ({GONE})")));
    if !off.is_empty() {
        lines.push(format!("Tools you can't use now: {}.", off.join(", ")));
    }
    let system = settings.system.as_deref().filter(|s| !s.is_empty());
    match (system, prompt["system"].as_str()) {
        (Some(now), Some(first)) if now == first => {}
        (None, None) => {}
        (Some(now), _) => lines.push(format!("The user has changed your system prompt. It now reads:\n\n{now}")),
        (None, Some(_)) => lines.push("The user has removed your system prompt: disregard it.".into()),
    }
    format!("Current context (it replaces any earlier one):\n\n{}", lines.join("\n\n"))
}
