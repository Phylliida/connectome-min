//! What a session's requests carry besides its log, kept as its first request sent it, and what has
//! changed since, which the model hears in the log instead. A session's prompt, its system prompt and
//! its tools' definitions, is recorded in its log `prompt` as its first request sends it, and every
//! request after, memory requests too, sends that, so no change of settings has a provider read the
//! conversation again; a fork starts with its parent's. Every tool is declared from the first request,
//! each the same in every session (no workspace, partner or channel in its description): one that can't
//! run now fails, saying why. What is true of the session now and isn't in its prompt (its name, where
//! it was forked from, its workspace and sandbox, its boards, channels and partner, the tools it can't
//! use, a system prompt the user changed) is the context message (`said`, in sections): a message of the
//! participant `context` in the log, appended only when it says what the last one didn't: before a
//! message joins the log (the user's, the partner's, a notice), so the model reads it before what it's
//! told, or as a step starts, when it changed with no message to go before. Only the first gives the
//! whole context. Each carries a snapshot of all sections in a private block (STATE), so even after
//! a fold, restart or fork, the next update says only what changed since the latest one. A memory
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

/// The kind of a context message's block that holds its sections, which no request carries.
pub const STATE: &str = "context_state";

/// A context message in sections, each its key and text, in order.
pub type Sections = Vec<(String, String)>;

/// Why a declared tool doesn't run now, as its calls fail and the context message lists it.
pub const IMAGES_OFF: &str = "the user has turned images off";
pub const QUESTIONS_OFF: &str = "the user has turned questions off";
pub const NO_PARTNER: &str = "you have no partner";
pub const NOT_COMPANION: &str = "only a companion turns Auto off";
pub const NO_SEARCH: &str = "no search server is set";
pub const JOBS_OFF: &str = "the user has turned background jobs off";
const NO_CHANNEL: &str = "you're in no channel";
const TOOL_PREFIX: &str = "Tools you can't use now: ";
const EXTRA_FOLDERS: &str = ", besides the folders named below";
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

/// The most recent snapshot in the log, including the part inherited from a parent. The model's
/// compiled context and the state of its memories have no bearing on what changed.
pub fn last(s: &Session) -> Sections {
    let Some(last) = (0..s.count("messages")).rev().map(|i| s.read("messages", i)).find(|m| m["participant"] == CONTEXT)
        else { return vec![] };
    if let Some(state) = last["content"].arr().iter().find(|b| b["type"] == STATE) {
        return state["sections"].arr().iter().filter_map(|p| Some((p[0].as_str()?.into(), p[1].as_str()?.into()))).collect();
    }
    legacy(last["content"][0]["text"].as_str().unwrap_or_default())
}

/// Before context_state, each message was a complete set of paragraphs. The system prompt was last
/// and can itself contain arbitrary paragraphs; never interpret them as settings.
fn legacy(text: &str) -> Sections {
    let mut parts = vec![];
    let mut rest = text;
    while !rest.is_empty() {
        if rest.starts_with("The user has changed your system prompt") || rest.starts_with("The user has removed your system prompt") {
            parts.push(("system".into(), rest.into()));
            break;
        }
        let (line, next) = rest.split_once("\n\n").unwrap_or((rest, ""));
        rest = next;
        let key = [ ("You are the session ", "who"), ("Your workspace is ", "workspace"), ("You have no workspace", "workspace"),
            ("You're on the kanban board", "boards"), ("You're in the channels ", "channels"), ("You can read (not write) your own logs", "logs"),
            ("Your schedule is ", "schedule"), ("Your partner is ", "partner"), (TOOL_PREFIX, "tools") ];
        if let Some((_, key)) = key.iter().find(|(prefix, _)| line.starts_with(prefix)) {
            parts.push((key.to_string(), line.into()));
        }
    }
    parts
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
/// has a search server (`all.search`), and the `tools` the server has.
#[allow(clippy::too_many_arguments)]
pub fn said(app: &App, name: &str, s: &Session, settings: &SessionSettings, sandbox: Option<&Sandbox>, boards: &[String], all: &Settings, tools: &Toolbox, prompt: &Value) -> Sections {
    let parent = s.fork["parent"].as_str().map(|path| Path::new(path).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
    let forked = parent.map_or(String::new(), |parent| format!(", a fork of {parent} from its message {}", s.fork["at"]));
    let mut lines: Vec<(&str, String)> = vec![("who", format!("You are the session {name}{forked}."))];
    lines.extend(boards::note(app, boards, name).map(|n| ("boards", n)));
    lines.extend(channels::note(app, settings, "message_channel").map(|n| ("channels", n)));
    lines.extend(logs(s, settings).map(|n| ("logs", n)));
    if settings.schedule { lines.push(("schedule", schedules::note(app, name, app.schedule_gap))) }
    match (&settings.companion, &settings.accompanies) {
        (Some(companion), _) => lines.push(("partner", format!("Your partner is {companion}, your companion on this work: another AI, in a session of its own, which keeps the user's goal \
            for it in mind; talk to it as a collaborator. The message tool reaches it."))),
        (None, Some(worker)) => lines.push(("partner", format!("Your partner is {worker}, the AI doing the work toward the goal you share, in a session of its own. The message \
            tool reaches it; finish turns Auto off."))),
        (None, None) => {}
    }
    // the sandbox's folders but those a section after says what they are (a channel's, its logs, its schedule's)
    let named = |p: &String| lines.iter().any(|(_, line)| line.contains(p.as_str()));
    let reaching = if settings.images { "bash, edit and read_image" } else { "bash and edit" };
    lines.insert(1, ("workspace", match (&settings.workspace, sandbox) {
        (None, _) => format!("You have no workspace: {reaching} fail until the user gives you one."),
        (Some(dir), None) => format!("Your workspace is {}: {reaching} work there.", dir.display()),
        (Some(dir), Some(b)) => {
            // Only the extra bindings appended by sandbox() can be described by other sections. A
            // base path such as /tmp mustn't disappear just because a channel's log is under it.
            let paths = |paths: &[String], base: usize| paths.iter().take(base).chain(paths.iter().skip(base).filter(|p| !named(p))).cloned().collect_vec();
            let (rw, ro) = (paths(&b.rw, all.sandbox.rw.len()), paths(&b.ro, all.sandbox.ro.len()));
            let below = if rw.len() < b.rw.len() || ro.len() < b.ro.len() { EXTRA_FOLDERS } else { "" };
            format!("Your workspace is {}: {reaching} work there, in a sandbox: outside it they can write only {rw:?} and read {ro:?}{below}{}.",
                dir.display(), if b.network { "" } else { ", and have no network" })
        }
    }));
    let partnered = settings.partner().is_some();
    let have = tools.names();
    let mut off: Vec<String> = [(!settings.images, "read_image", IMAGES_OFF), (!settings.questions, "ask_user", QUESTIONS_OFF), (!partnered, "message and finish", NO_PARTNER),
        (partnered && settings.accompanies.is_none(), "finish", NOT_COMPANION), (settings.channels.is_empty(), "message_channel", NO_CHANNEL), (all.search.is_none(), "web_search", NO_SEARCH),
        (!settings.jobs, "run_job, jobs and stop_job", JOBS_OFF)]
        .into_iter().filter(|&(on, ..)| on).map(|(_, tool, why)| format!("{tool} ({why})")).collect();
    off.extend(prompt["tools"].arr().iter().filter_map(|d| d["name"].as_str()).filter(|n| !have.contains(n)).map(|n| format!("{n} ({GONE})")));
    if !off.is_empty() {
        lines.push(("tools", format!("{TOOL_PREFIX}{}.", off.join(", "))));
    }
    let system = settings.system.as_deref().filter(|s| !s.is_empty());
    match (system, prompt["system"].as_str()) {
        (Some(now), Some(first)) if now == first => {}
        (None, None) => {}
        (Some(now), _) => lines.push(("system", format!("The user has changed your system prompt. It now reads:\n\n{now}"))),
        (None, Some(_)) => lines.push(("system", "The user has removed your system prompt: disregard it.".into())),
    }
    lines.into_iter().map(|(key, line)| (key.to_string(), line)).collect()
}

/// What a section that's gone says: what's no longer so.
fn gone_section(key: &str) -> &'static str {
    match key {
        "boards" => "You're on no board now.",
        "channels" => "You're in no channel now: message_channel is unavailable.",
        "logs" => "You can't read your logs now.",
        "schedule" => "You have no schedule now.",
        "partner" => "You have no partner now.",
        "system" => "Your system prompt is the one you started with again.",
        _ => "",
    }
}

/// The tool list in existing snapshots is a sentence. Its entries end in a parenthesized reason;
/// splitting on commas alone would split "run_job, jobs and stop_job". A change of channel already
/// explains message_channel. A new partner likewise says how to talk to it.
fn disabled(parts: &Sections) -> Vec<&str> {
    let line = parts.iter().find(|(k, _)| k == "tools").map_or("", |(_, t)| t.as_str());
    line.strip_prefix(TOOL_PREFIX).unwrap_or(line).trim_end_matches('.').split_inclusive(')')
        .map(|entry| entry.trim_start_matches(", ")).filter(|entry| !entry.starts_with("message_channel (")).collect()
}

/// A sandbox's cross-reference to separate notices isn't a workspace change. Nor is the spelling
/// of the list of file tools: read_image is covered by the tool changes.
fn workspace(text: &str) -> String {
    let mut line = text.to_string();
    if let Some((paths, end)) = text.rsplit_once(']') && let Some(end) = end.strip_prefix(EXTRA_FOLDERS) {
        line = format!("{paths}]{end}");
    }
    line.replace(": bash, edit and read_image ", ": bash and edit ")
}

/// The sections that changed and explicit notices for settings that went away. Tool entries are
/// compared individually, so changing one doesn't repeat every unrelated restriction.
fn changes(was: &Sections, now: &Sections) -> Vec<String> {
    let mut lines = vec![];
    for (key, text) in now {
        if key == "tools" { continue }
        let old = was.iter().find(|(k, _)| k == key);
        if old.is_some_and(|(_, t)| t == text || (key == "workspace" && workspace(t) == workspace(text))) { continue }
        lines.push(text.clone());
    }
    for (key, _) in was {
        if key != "tools" && !now.iter().any(|(k, _)| k == key) {
            lines.push(gone_section(key).into());
        }
    }
    let (before, after) = (disabled(was), disabled(now));
    let off = after.iter().filter(|item| !before.contains(item)).join(", ");
    if !off.is_empty() { lines.push(format!("Newly unavailable: {off}.")); }
    let enabled = before.iter().filter(|item| !after.contains(item)).filter_map(|item| {
        let (name, _) = item.split_once(" (")?;
        match name {
            // A new partner's own notice covers message/finish. Losing one disables both together.
            "message and finish" => None,
            "finish" if after.iter().any(|t| t.starts_with("message and finish (")) => None,
            _ => Some(name),
        }
    }).join(", ");
    if !enabled.is_empty() { lines.push(format!("Now enabled: {enabled}.")); }
    lines
}

/// The first message introduces the session. From then on, only changes are visible; the complete
/// snapshot is saved alongside the text, not sent to the model.
pub fn message(was: &Sections, now: &Sections) -> Option<Value> {
    if was == now { return None }
    let first = was.is_empty();
    let text = if first {
        format!("Current context (it replaces any earlier one):\n\n{}", now.iter().map(|(_, t)| t).join("\n\n"))
    } else {
        let delta = changes(was, now);
        if delta.is_empty() { return None }
        format!("What's changed in your context since the last context message (the rest of it still holds):\n\n{}", delta.join("\n\n"))
    };
    let state = obj! {"type" => STATE, "whole" => first, "sections" => serde_json::to_value(now).expect("pairs of strings")};
    Some(obj! {"participant" => CONTEXT, "content" => vec![obj! {"type" => "text", "text" => text}, state]})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sections(pairs: &[(&str, &str)]) -> Sections { pairs.iter().map(|(k, t)| (k.to_string(), t.to_string())).collect() }

    #[test]
    fn only_the_first_message_is_whole_even_when_a_memory_took_it() {
        let dir = std::env::temp_dir().join(format!("connectome-deltas-test-{}", std::process::id()));
        let s = Session::open(&dir);
        let who = ("who", "You are the session wren.");
        let work = ("workspace", "Your workspace is /w: bash and edit work there.");
        let first = sections(&[who, work, ("logs", "You can read your logs.")]);
        let msg = message(&last(&s), &first).unwrap();
        assert_eq!(msg["content"][1]["whole"], true);
        s.append("messages", msg);
        s.append("layer1", obj! {"first" => 0, "last" => 0});
        s.append("compiles", obj! {"frontier" => vec![vec![1, 0]]});
        let reopened = Session::open(&dir);
        assert!(message(&last(&reopened), &first).is_none());
        let next = sections(&[who, work, ("schedule", "Your schedule is ready.")]);
        let delta = message(&last(&reopened), &next).unwrap();
        assert_eq!(delta["content"][1]["whole"], false);
        assert_eq!(delta["content"][0]["text"].as_str().unwrap().split("\n\n").skip(1).collect_vec(), ["Your schedule is ready.", "You can't read your logs now."]);
        reopened.append("messages", delta);
        assert_eq!(last(&Session::open(&dir)), next);
        assert_eq!(changes(&next, &sections(&[who, work])), ["You have no schedule now."]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn channel_and_tool_changes_dont_repeat_other_settings() {
        let who = ("who", "You are the session wren.");
        let before = sections(&[who, ("workspace", "Sandbox: read [], and have no network."),
            ("tools", "Tools you can't use now: message and finish (you have no partner), message_channel (you're in no channel), run_job, jobs and stop_job (the user has turned background jobs off).")]);
        let joined = sections(&[who, ("workspace", "Sandbox: read [], besides the folders named below, and have no network."),
            ("channels", "You're in #lounge: message_channel posts there."),
            ("tools", "Tools you can't use now: message and finish (you have no partner), run_job, jobs and stop_job (the user has turned background jobs off).")]);
        assert_eq!(changes(&before, &joined), [joined[2].1.as_str()]);
        assert_eq!(changes(&joined, &before), [gone_section("channels")]);
        let mut mixed = joined.clone();
        mixed[1].1 = "Sandbox: read [], besides the folders named below.".into();
        mixed[3].1 = "Tools you can't use now: message and finish (you have no partner), ask_user (the user has turned questions off).".into();
        assert_eq!(changes(&before, &mixed), [mixed[1].1.as_str(), &mixed[2].1,
            "Newly unavailable: ask_user (the user has turned questions off).", "Now enabled: run_job, jobs and stop_job."]);
    }

    #[test]
    fn a_pre_snapshot_message_is_also_a_baseline() {
        let was = sections(&[("who", "You are the session wren."), ("workspace", "Your workspace is /w: bash and edit work there."),
            ("system", "The user has changed your system prompt. It now reads:\n\nKeep going.\n\nYou're in the channels #not-a-setting.")]);
        let text = message(&vec![], &was).unwrap()["content"][0]["text"].as_str().unwrap().to_string();
        let restored = legacy(&text);
        assert_eq!(restored, was);
        let mut fork = was;
        fork[0].1 = "You are the session wren-2, a fork of wren from its message 2.".into();
        assert_eq!(changes(&restored, &fork), [fork[0].1.as_str()]);
    }
}
