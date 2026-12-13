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
//! told, or as a step starts, when it changed with no message to go before. It says only the sections
//! that changed (`message`), while the last whole one is still in the context raw, not yet in a memory;
//! else it says all of it again. Each holds every section as it now reads in a block of its own
//! (STATE), which no request carries, so the server knows them again after a restart. A memory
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

/// What session `s`'s context messages have said, read back from its log's end (Told::default before its first).
pub fn last(s: &Session) -> Told {
    let mut said = (0..s.count("messages")).rev().map(|i| s.read("messages", i)).filter(|m| m["participant"] == CONTEXT);
    let state = |m: &Value| m["content"].arr().iter().find(|b| b["type"] == STATE).cloned();
    let Some(last) = said.next() else { return Told::default() };
    let sections = state(&last).map(|st| st["sections"].arr().iter().map(|p| (p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string())).collect());
    let text = last["content"].arr().first().and_then(|b| b["text"].as_str()).unwrap_or("").to_string();
    let is_whole = |m: &Value| state(m).is_none_or(|st| st["whole"] == true); // one from before sections were kept says all of it
    let whole = std::iter::once(last.clone()).chain(said).find(is_whole).and_then(|m| m["id"].as_u64());
    Told { sections, text, whole }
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
pub fn said(app: &App, name: &str, s: &Session, settings: &SessionSettings, sandbox: Option<&Sandbox>, boards: &[String], searching: bool, tools: &Toolbox, prompt: &Value) -> Sections {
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
            let (rw, ro): (Vec<&String>, Vec<&String>) = (b.rw.iter().filter(|p| !named(p)).collect(), b.ro.iter().filter(|p| !named(p)).collect());
            let below = if rw.len() < b.rw.len() || ro.len() < b.ro.len() { ", besides the folders named below" } else { "" };
            format!("Your workspace is {}: {reaching} work there, in a sandbox: outside it they can write only {rw:?} and read {ro:?}{below}{}.",
                dir.display(), if b.network { "" } else { ", and have no network" })
        }
    }));
    let partnered = settings.partner().is_some();
    let have = tools.names();
    let mut off: Vec<String> = [(!settings.images, "read_image", IMAGES_OFF), (!settings.questions, "ask_user", QUESTIONS_OFF), (!partnered, "message and finish", NO_PARTNER),
        (partnered && settings.accompanies.is_none(), "finish", NOT_COMPANION), (settings.channels.is_empty(), "message_channel", NO_CHANNEL), (!searching, "web_search", NO_SEARCH),
        (!settings.jobs, "run_job, jobs and stop_job", JOBS_OFF)]
        .into_iter().filter(|&(on, ..)| on).map(|(_, tool, why)| format!("{tool} ({why})")).collect();
    off.extend(prompt["tools"].arr().iter().filter_map(|d| d["name"].as_str()).filter(|n| !have.contains(n)).map(|n| format!("{n} ({GONE})")));
    if !off.is_empty() {
        lines.push(("tools", format!("Tools you can't use now: {}.", off.join(", "))));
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
        "channels" => "You're in no channel now.",
        "logs" => "You can't read your logs now.",
        "schedule" => "You have no schedule now.",
        "partner" => "You have no partner now.",
        "tools" => "You can use all your tools now.",
        "system" => "Your system prompt is the one you started with again.",
        _ => "",
    }
}

/// The context message that says all of `now`.
pub fn whole(now: &Sections) -> String {
    format!("Current context (it replaces any earlier one):\n\n{}", now.iter().map(|(_, line)| line.as_str()).join("\n\n"))
}

/// The context message that says how `now` differs from `was`: each section that's new or changed, then
/// what's no longer so of each that's gone; None if nothing has.
pub fn changes(was: &Sections, now: &Sections) -> Option<String> {
    let changed = now.iter().filter(|s| !was.contains(s)).map(|(_, line)| line.as_str());
    let gone = was.iter().filter(|(key, _)| !now.iter().any(|(k, _)| k == key)).map(|(key, _)| gone_section(key));
    let said: Vec<&str> = changed.chain(gone).collect();
    (!said.is_empty()).then(|| format!("What's changed in your context since the last context message (the rest of it still holds):\n\n{}", said.join("\n\n")))
}

/// What a session's context messages have said, as its log has it: the last one's sections (None for one
/// from before sections were kept) and its text, and which message is the last whole one.
#[derive(Clone, Default)]
pub struct Told { pub sections: Option<Sections>, pub text: String, pub whole: Option<u64> }

/// The context message `told` leads to now that its sections are `now`: None if it says nothing new; the
/// changes alone if the last whole one is still raw, past every message a memory in the last compile
/// took (`folded`); else the whole of it. Its sections ride along in a STATE block.
pub fn message(told: &Told, now: &Sections, folded: Option<u64>) -> Option<Value> {
    let whole_now = whole(now);
    let unchanged = match &told.sections { Some(was) => was == now, None => told.text == whole_now };
    if unchanged { return None }
    let raw = told.whole.is_some_and(|w| folded.is_none_or(|f| w > f));
    let (text, is_whole) = match (&told.sections, raw) {
        (Some(was), true) => (changes(was, now)?, false),
        _ => (whole_now, true),
    };
    let sections: Vec<Value> = now.iter().map(|(k, t)| Value::from(vec![Value::from(k.as_str()), Value::from(t.as_str())])).collect();
    let state = obj! {"type" => STATE, "whole" => is_whole, "sections" => sections};
    Some(obj! {"participant" => CONTEXT, "content" => vec![obj! {"type" => "text", "text" => text}, state]})
}

/// The last message a memory in session `s`'s last compile took the place of, if one did.
pub fn folded(s: &Session) -> Option<u64> {
    let last = s.last("compiles")?;
    last["frontier"].arr().iter().map(|n| (n.arr()[0].as_u64().unwrap_or(0), n.arr()[1].as_u64().unwrap_or(0)))
        .filter(|&(level, _)| level >= 1).filter_map(|(level, p)| s.read(&format!("layer{level}"), p)["last"].as_u64()).max()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sections(pairs: &[(&str, &str)]) -> Sections { pairs.iter().map(|(k, t)| (k.to_string(), t.to_string())).collect() }

    #[test]
    fn a_context_message_says_only_what_changed_while_the_last_whole_one_is_raw() {
        let was = sections(&[("who", "You are a."), ("workspace", "Your workspace is /w."), ("channels", "You're in #chat."), ("tools", "Tools you can't use now: x.")]);
        let now = sections(&[("who", "You are a."), ("workspace", "Your workspace is /v."), ("tools", "Tools you can't use now: x."), ("schedule", "Your schedule is s.")]);
        let told = Told { sections: Some(was.clone()), text: whole(&was), whole: Some(10) };
        let said = |folded| message(&told, &now, folded).map(|m| (m["content"][0]["text"].as_str().unwrap().to_string(), m["content"][1]["whole"] == true));
        let (text, is_whole) = said(Some(9)).unwrap(); // the last whole one, message 10, is past what memories took
        assert!(!is_whole);
        assert_eq!(text.split("\n\n").skip(1).collect::<Vec<_>>(), ["Your workspace is /v.", "Your schedule is s.", "You're in no channel now."]);
        assert_eq!(said(None).unwrap().1, false); // nothing folded yet
        assert_eq!(said(Some(10)), Some((whole(&now), true))); // a memory took it: all of it again
        assert!(message(&Told { sections: Some(now.clone()), ..told.clone() }, &now, None).is_none()); // nothing new
        // one from before sections were kept: unchanged if its text is the whole message now, else all of it
        let legacy = Told { sections: None, text: whole(&now), whole: Some(3) };
        assert!(message(&legacy, &now, None).is_none());
        assert_eq!(message(&Told { text: "old".into(), ..legacy }, &now, None).unwrap()["content"][1]["whole"], true);
        assert_eq!(message(&Told::default(), &now, None).unwrap()["content"][0]["text"], whole(&now).as_str()); // the first
    }

    #[test]
    fn folded_is_the_last_message_a_memory_in_the_last_compile_took() {
        let dir = std::env::temp_dir().join(format!("connectome-context-test-{}", std::process::id()));
        let s = Session::open(dir.clone());
        assert_eq!(folded(&s), None); // no compile yet
        s.append("layer1", obj! {"first" => 0, "last" => 9});
        s.append("layer1", obj! {"first" => 10, "last" => 19});
        s.append("layer2", obj! {"first" => 0, "last" => 19});
        s.append("compiles", obj! {"frontier" => vec![vec![1, 0], vec![0, 2], vec![0, 3]]});
        assert_eq!(folded(&s), Some(9));
        s.append("compiles", obj! {"frontier" => vec![vec![2, 0], vec![0, 2]]});
        assert_eq!(folded(&s), Some(19));
        s.append("compiles", obj! {"frontier" => vec![vec![0, 0], vec![0, 1]]}); // all raw
        assert_eq!(folded(&s), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
