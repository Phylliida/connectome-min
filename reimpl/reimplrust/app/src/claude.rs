//! Claude Code sessions: a session whose provider names a `command`, how to run Claude Code, takes
//! each turn in Claude Code rather than in requests of its own. connectome-web runs that command
//! headless, speaking JSON lines on its stdin and stdout as the Agent SDK does (stream-json, and the
//! SDK's control requests, which ask before a tool runs), so all it needs is a Claude Code install:
//!
//!   claude --print --input-format stream-json --output-format stream-json --verbose
//!          --include-partial-messages --replay-user-messages --permission-prompt-tool stdio --setting-sources ""
//!          --settings '{"sandbox":{"enabled":false}}' --strict-mcp-config --mcp-config OWN [MCP]
//!          --allowedTools mcp__connectome__message_channel,mcp__connectome__jobs,mcp__connectome__stop_job --model MODEL
//!          [--effort EFFORT] [--append-system-prompt SYSTEM]
//!          (--session-id ID | --resume ID)
//!
//! in the session's workspace, with this server's tools for the session (claude_mcp.rs: its channels' and jobs')
//! besides mcp.json's, its requests sent to this server's gateway (ANTHROPIC_BASE_URL), with
//! x-connectome-session naming the session, which folds them (claude_fold.rs; Claude Code's own
//! compaction off: DISABLE_COMPACT), and in the session's sandbox if it has one: bubblewrap
//! around all of Claude Code, the same as bash's, with Claude Code's own files (its command's, and
//! ~/.claude: its login and sessions) and the network, which reaching the gateway takes. Claude Code's own
//! sandbox stays off. A turn sends what was said, then streams the reply to the pages,
//! logs it, block by block as Claude Code finishes them, asks the pages before a call Claude Code
//! asks about (unless the session always allows its tool; a subagent's call, which stays in Claude
//! Code and out of the log, the pages are shown whole), logs the results, and ends at Claude
//! Code's result, whose cost joins the session's costs. What the user, the session's partner, a channel
//! or a board says meanwhile goes to Claude Code at once, which takes it in after the step it's on (a
//! call's result), or once its reply is done, as a turn of its own in the same run; it echoes each as
//! it does, and the log has it there, so the turn ends once Claude Code has taken in all it was told,
//! and once the tasks it runs in the background (a subagent, a command) have ended, each in a turn of
//! its own on what it came to, since they end with Claude Code.
//! Claude Code keeps the conversation (its session, ID, in ~/.claude), so each turn starts it again,
//! resuming that session. After a turn, memories form, each written by a run of Claude Code of its
//! own (claude_memory.rs).

use crate::{work::Setup, api::brief, boards, channels, claude_fold, claude_mcp, context, guard, jobs, companion::Heard, costs::{self, For}, hub::{Asking, Event, Job, Msg, Routed}, llm::{Content, Delta, Piece, Streamed, Usage}, settings::Sandbox, tools::{ask, bash, POLL}, work::{said, Worker, DENIED, STOPPED}, App};
use connectome::{drive::append, json::{self, sparse, Json, Value}, obj};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, hash::{BuildHasher, Hasher}, io::{BufRead, BufReader, Read, Write}, path::Path, process::{Child, ChildStdin, Command, Stdio}, sync::mpsc::{channel, Receiver, RecvTimeoutError}, time::Duration};
use wait_timeout::ChildExt;

/// Claude Code's tool that asks the user questions: the page shows them, and the call runs with the
/// user's answers in its input ({answers, annotations}, keyed by question), as an Agent SDK host gives them.
const QUESTIONS: &str = "AskUserQuestion";

/// Why a Claude Code session can't go on without a message: Claude Code takes a turn from one.
pub const NO_CONTINUE: &str = "a Claude Code session goes on from a message: say what it should do";

/// Claude Code's own settings for a session: its sandbox off, whatever the defaults, since the
/// session's sandbox is bubblewrap around all of Claude Code (with its own on, Claude Code would also
/// run Bash without asking, sandbox.autoAllowBashIfSandboxed). The user's settings files don't load
/// (--setting-sources "").
pub const SETTINGS: &str = r#"{"sandbox":{"enabled":false}}"#;

/// How long Claude Code has to exit once its input closes after a turn.
const EXIT_WAIT: Duration = Duration::from_secs(10);

/// The characters kept of what Claude Code writes on stderr, its end, for a turn that fails.
const STDERR_KEPT: usize = 4000;

/// How long a turn waits for the rest of Claude Code's stderr once it has exited.
const STDERR_WAIT: Duration = Duration::from_secs(1);

/// Claude Code's tools that ask before they run, as the page offers them to allow before a session's
/// first run has said which it has.
const ASKING: [&str; 6] = ["Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch"];

/// The tools the page offers a Claude Code session to allow ahead of their calls: those Claude Code said
/// it has (ASKING, before it has said), but its questions, which only the user answers, and this server's
/// own (claude_mcp.rs), which it runs without asking but for run_job, which asks at its calls; then any
/// the session allows that aren't among them.
pub fn offered(own: &crate::settings::SessionSettings) -> Vec<String> {
    let said: Vec<String> = if own.claude_tools.is_empty() { ASKING.map(String::from).into() } else { own.claude_tools.clone() };
    let mut offered: Vec<String> = said.into_iter().filter(|t| t != QUESTIONS && !t.starts_with(&claude_mcp::called(""))).collect();
    offered.extend(own.allow.iter().filter(|t| !offered.contains(t)).cloned().collect::<Vec<_>>());
    offered
}

/// How session `name` runs Claude Code, if its provider is a Claude Code one.
pub fn command(app: &App, name: &str) -> Result<Option<Vec<String>>, String> {
    let (all, own) = (app.settings()?, app.profile(name)?);
    let provider = all.providers.get(&own.provider).ok_or(format!("no provider {} in settings.json", own.provider))?;
    Ok(provider.command.clone())
}

/// What Claude Code writes, a JSON line each; what connectome-web doesn't use passes (Other). A
/// subagent's messages and stream (parent_tool_use_id) stay in Claude Code.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Said {
    System { #[serde(default)] subtype: String, #[serde(default)] claude_code_version: String, #[serde(default)] tools: Vec<String>, #[serde(default)] tasks: Vec<Value>, #[serde(default)] session_id: String },
    StreamEvent { event: Value, parent_tool_use_id: Option<String> },
    Assistant { message: Message, parent_tool_use_id: Option<String>, #[serde(default)] uuid: Option<String> },
    User { message: Message, parent_tool_use_id: Option<String>, #[serde(default, rename = "isReplay")] is_replay: bool, #[serde(default)] uuid: Option<String> },
    ControlRequest { request_id: String, request: Value },
    RateLimitEvent { rate_limit_info: RateLimitInfo },
    Result { #[serde(default)] subtype: String, #[serde(default)] is_error: bool, result: Option<String>, stop_reason: Option<String>, total_cost_usd: Option<f64>, #[serde(default)] usage: Used },
    #[serde(other)] Other,
}

/// What Claude Code says of the plan's limits as a run starts; its windows, if it's on a plan.
#[derive(Deserialize)]
pub struct RateLimitInfo { #[serde(rename = "unifiedWindows")] pub unified_windows: Option<Limits> }

/// The plan's limits as Claude Code last said them: how much of the 5-hour and the 7-day windows is
/// used, and when each resets; and when it said so (`at`), each in seconds since 1970.
#[derive(Clone, Serialize, Deserialize)]
pub struct Limits { pub five_hour: Option<Window>, pub seven_day: Option<Window>, #[serde(default)] pub at: u64 }

/// A window of the plan's limits: the share of it used (0 to 1), and when it resets.
#[derive(Clone, Serialize, Deserialize)]
pub struct Window { pub utilization: f64, #[serde(rename = "resetsAt")] pub resets_at: u64 }

impl RateLimitInfo {
    /// The limits it says, heard now.
    pub fn heard(self) -> Option<Limits> {
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.unified_windows.map(|limits| Limits { at, ..limits })
    }
}

/// An API message as Claude Code passes it on: an assistant's holds one block (its content), each
/// block of a reply coming once it's finished, all with the reply's id; a user's holds tool results.
#[derive(Deserialize)]
pub struct Message { #[serde(default)] pub id: String, pub content: Value }

/// A control request of Claude Code's that connectome-web answers; others get an error.
#[derive(Deserialize)]
#[serde(tag = "subtype", rename_all = "snake_case")]
enum Asked {
    CanUseTool { tool_name: String, input: Value, #[serde(default)] tool_use_id: String, agent_id: Option<String> },
    #[serde(other)] Other,
}

/// A turn's tokens, all its requests', as Claude Code's result counts them.
#[derive(Deserialize, Default)]
pub struct Used {
    #[serde(default)] pub input_tokens: f64,
    #[serde(default)] pub cache_read_input_tokens: f64,
    #[serde(default)] pub cache_creation_input_tokens: f64,
    #[serde(default)] pub output_tokens: f64,
}

impl Worker<'_> {
    /// A turn in Claude Code on `message`, which the log has: Claude Code started on the session
    /// it keeps (claude_session; a new one, the first time, kept once Claude Code has started it), told
    /// it, and heard until its result, or until the user stops the turn, when it's killed and what came
    /// of the reply joins the log as it is.
    pub fn claude_turn(&self, command: &[String], message: &Value) -> Result<(), String> {
        let own = self.app.profile(self.name)?;
        let boards = boards::of(self.app, &own);
        // 1) Claude Code, as the provider's command runs it
        // its own session; or a fork's first turn, which resumes its parent's where it was forked, as a session
        // of its own (Claude Code says which as it starts: init); or a new one
        // (a fork keeps where it starts until its first run's conversation has a message: a run stopped before then
        // forks again)
        let (mut id, resuming) = match (&own.claude_fork, &own.claude_session) {
            (Some(fork), _) => (fork.session.clone(), false),
            (None, Some(id)) => (id.clone(), true),
            (None, None) => (new_uuid(), false),
        };
        let mut forking = own.claude_fork.is_some();
        let mut args: Vec<String> = ["--print", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
            "--replay-user-messages", "--permission-prompt-tool", "stdio", "--setting-sources", "", "--settings", SETTINGS, "--strict-mcp-config"].map(String::from).into();
        // its own tools, this server's (claude_mcp.rs), then the MCP servers of mcp.json
        args.extend(["--mcp-config".into(), claude_mcp::config(self.app, self.name)]);
        args.extend(self.app.mcp_config.clone());
        args.extend(["--allowedTools".into(), claude_mcp::allowed(self.app, self.name).join(",")]);
        args.extend(["--model".into(), own.model.clone()]);
        args.extend(effort(&own).into_iter().flatten());
        if !own.questions { // the session's questions are off: Claude Code has no tool to ask them
            args.extend(["--disallowedTools".into(), QUESTIONS.into()]);
        }
        let channels = channels::note(self.app, &own, &claude_mcp::called("message_channel"));
        let system: Vec<String> = [own.system.clone().filter(|s| !s.is_empty()), boards::note(self.app, &boards, self.name), channels, context::logs(&self.s, &own), own.schedule.then(|| crate::schedules::note(self.app, self.name, self.app.schedule_gap))].into_iter().flatten().collect();
        if !system.is_empty() {
            args.extend(["--append-system-prompt".into(), system.join("\n\n")]);
        }
        match &own.claude_fork {
            Some(fork) => args.extend(["--resume".into(), fork.session.clone(), "--resume-session-at".into(), fork.at.clone(), "--fork-session".into()]),
            None => args.extend([if resuming { "--resume" } else { "--session-id" }.into(), id.clone()]),
        }
        // its requests name the session, so the gateway folds them (claude_fold.rs); its own compaction off
        let headers = format!("x-connectome: 1\nx-connectome-session: {}", self.name);
        // a request the gateway holds while memories form (claude_fold.rs) waits for them: an hour, not Claude Code's 10 minutes;
        // and Claude Code never refuses a request as too long itself, judging by the prompt it last heard of (before a
        // fold, past its model's window, it would refuse every one, so none reached the gateway to fold): the window
        // is the session's, and the API's own limit stands
        let env = [("ANTHROPIC_CUSTOM_HEADERS", headers), ("DISABLE_COMPACT", "1".into()), ("API_TIMEOUT_MS", "3600000".into()), ("CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE", "1000000000".into())];
        let mut claude = self.start_claude(command, &args, &env)?;
        // 2) what was said, then what Claude Code says, until its result
        let initialize = obj! {"type" => "control_request", "request_id" => "initialize", "request" => obj! {"subtype" => "initialize"}};
        let mut first = told_line(message);
        if !resuming && !forking && self.s.count("messages") > 1 && self.s.read("messages", 0)["source"] == crate::share::SOURCE { // a fork's conversation has it
            // Native Claude Code starts with an empty transcript. Give it the imported
            // history once, before the live user message; subsequent turns use --resume.
            let mut history = String::from("Conversation imported from ChatGPT (prior messages in order):\n");
            for m in self.s.span("messages", 0, self.s.count("messages") - 2) {
                if m["source"] == crate::share::SOURCE {
                    history.push_str(&serde_json::json!({"role":m["participant"],"text":m["content"][0]["text"]}).to_string());
                    history.push('\n');
                }
            }
            first["message"]["content"].as_array_mut().expect("message blocks")
                .insert(0, obj! {"type" => "text", "text" => history});
        }
        let started = claude.send(&initialize).and_then(|()| claude.send(&first));
        let mut told = VecDeque::from([Told { message: message.clone(), logged: true, job: None }]);
        self.tell(Msg::Taking); // what the user says from now on comes here, at once
        let mut version = String::new();
        let mut reply = Reply::default();
        let (mut last_prompt, mut unlearnt) = (None, None); // the latest request's prompt, and it until a compile learns from it
        let mut limits = None; // the plan's, as Claude Code said them
        let mut requests = VecDeque::new(); // Claude Code's requests the gateway holds until they're compiled
        let mut background = 0; // the tasks Claude Code runs in the background (subagents, commands), which outlive its reply
        let turn_text = message["content"][0]["text"].as_str().unwrap_or("").to_string();
        let ended = match started { Err(e) => Err(format!("telling Claude Code what was said: {e}")), Ok(()) => 'turn: loop {
            if self.stopped() { break Err(STOPPED.into()) }
            // what's said meanwhile goes to Claude Code as it comes; a fork, or a turn that continues
            // the log, waits for the turn
            while let Ok((job, heard)) = self.jobs.try_recv() {
                self.taken.set(self.taken.get() + 1);
                let (message, users) = match heard {
                    Job::Say { text: Some(text) } => (said("user", text), Some(job)),
                    Job::Hear(Heard { from, text }) | Job::Notice(Heard { from, text }) => (said(&from, text), None),
                    Job::Fold { claude_session, body, answer } => {
                        requests.push_back((claude_session, body, answer));
                        continue;
                    }
                    other => {
                        self.later.borrow_mut().push_back((job, other));
                        continue;
                    }
                };
                if let Err(e) = claude.send(&told_line(&message)) {
                    break 'turn Err(format!("telling Claude Code what was said: {e}"));
                }
                told.push_back(Told { message, logged: false, job: users });
            }
            // a request compiles once the log has what Claude Code wrote before it: the lines it has written
            let wait = if requests.is_empty() { POLL } else { Duration::ZERO };
            let line = match claude.lines.recv_timeout(wait) {
                Ok(Ok(line)) => line,
                Ok(Err(e)) => break Err(format!("reading Claude Code's output: {e}")),
                Err(RecvTimeoutError::Timeout) => {
                    if let Some((claude_session, body, answer)) = requests.pop_front() {
                        // the conversation of this turn's: a side request of Claude Code's has messages of its own
                        let ours = claude_session == id && body["messages"].arr().iter().any(|m| m["role"] == "user" && claude_fold::says(m, &turn_text));
                        let _ = answer.send(if ours { self.fold(&body, unlearnt.take().or_else(|| costs::unlearnt(&self.s))) } else { Ok(None) });
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break Err("Claude Code stopped before its turn ended".into()),
            };
            if line.trim().is_empty() { continue }
            let said: Said = match serde_json::from_str(&line) {
                Ok(said) => said,
                Err(e) => break Err(format!("Claude Code {version} wrote a line connectome-web can't read ({e}): {}", line.chars().take(300).collect::<String>())),
            };
            match said {
                Said::System { subtype, tasks, .. } if subtype == "background_tasks_changed" => background = tasks.len(),
                Said::System { subtype, claude_code_version, tools, session_id, .. } if subtype == "init" => {
                    version = claude_code_version;
                    // Claude Code has started the session: later turns resume it (a fork's, the one it made: --fork-session);
                    // and the tools it has, which the page offers to allow
                    let mut kept = obj! {};
                    if forking {
                        if session_id.is_empty() || Some(&session_id) == own.claude_fork.as_ref().map(|f| &f.session) {
                            break Err(format!("Claude Code {version} didn't fork its parent's session (--fork-session)"));
                        }
                        id = session_id;
                    }
                    if !resuming { kept["claude_session"] = id.as_str().into() }
                    if tools != own.claude_tools { kept["claude_tools"] = tools.into() }
                    if kept.as_object().is_some_and(|k| !k.is_empty()) && let Err(e) = self.app.ask_session(self.name, |answer| Msg::Tune(kept, answer)) {
                        break Err(format!("keeping Claude Code's session {id}: {e}"));
                    }
                }
                Said::StreamEvent { event, parent_tool_use_id: None } => match serde_json::from_value(event) {
                    // a request starts: its prompt is the context Claude Code has now (the result's tokens sum the turn's requests)
                    Ok(Streamed::MessageStart { message }) => {
                        let counted = |n: Option<f64>| n.unwrap_or(0.0);
                        let prompt = counted(message.usage.input_tokens) + counted(message.usage.cache_read_input_tokens) + counted(message.usage.cache_creation_input_tokens);
                        self.event(Event::Prompt(prompt));
                        (last_prompt, unlearnt) = (Some(prompt), Some(prompt));
                    }
                    Ok(event) => {
                        if let Some(piece) = piece(event) { self.event(Event::Piece(piece)) }
                    }
                    Err(_) => {} // an event the stream's types don't cover passes
                },
                Said::Assistant { message, parent_tool_use_id: None, uuid } => {
                    if reply.id != message.id { self.log_reply(&mut reply) }
                    reply.id = message.id;
                    reply.blocks.extend(message.content.arr().iter().cloned());
                    reply.entry = uuid;
                }
                Said::User { parent_tool_use_id: None, is_replay: true, uuid, .. } => {
                    // Claude Code takes in what it was told: the log has it here, where Claude Code's conversation does
                    self.log_reply(&mut reply);
                    if forking { // the fork's conversation has a message: later runs resume it
                        if let Err(e) = self.app.ask_session(self.name, |answer| Msg::Tune(obj! {"claude_fork" => Value::Null}, answer)) {
                            break Err(format!("keeping Claude Code's fork {id}: {e}"));
                        }
                        forking = false;
                    }
                    if let Some(taken) = told.pop_front() && !taken.logged {
                        append(&self.s, &entered(taken.message, uuid), &own.config);
                        self.logged();
                        if let Some(job) = taken.job { self.tell(Msg::Taken(job)) }
                    }
                }
                Said::User { message, parent_tool_use_id: None, uuid, .. } => {
                    self.log_reply(&mut reply);
                    let results: Vec<Value> = message.content.arr().iter().filter(|b| b.kind() == "tool_result").map(logged_result).collect();
                    if results.is_empty() { continue }
                    for result in &results { self.event(Event::Result(brief(result.clone()))) }
                    append(&self.s, &entered(obj! {"participant" => "user", "content" => results}, uuid), &own.config);
                    self.logged();
                    if !boards.is_empty() { // what its calls changed on its boards is its doing
                        self.app.hub.send(Routed::Stepped(self.name.into())).expect("the hub runs");
                    }
                    // memories form between steps, as a step's do, so a fold past fold_above has them (claude_fold.rs);
                    // Claude Code's next request waits for them in the gateway
                    if let Ok(setup) = Setup::new(self.app, self.name) { self.form(&setup); }
                }
                Said::ControlRequest { request_id, request } => {
                    self.log_reply(&mut reply); // the call Claude Code asks about is in the log, where the pages answer it
                    let response = match serde_json::from_value(request) {
                        Ok(Asked::CanUseTool { tool_name, input, tool_use_id, agent_id }) => {
                            let call = Asking { id: tool_use_id.clone(), tool: tool_name.clone(), input: input.clone(), agent: agent_id, why: None };
                            let (by_subagent, questions) = (call.agent.is_some(), tool_name == QUESTIONS);
                            let decided = match self.allowed(call) {
                                Ok(given) => {
                                    if !by_subagent && !questions { // a subagent's call runs in it, out of the page's sight
                                        self.event(Event::Running { id: tool_use_id.clone(), tool: tool_name });
                                    }
                                    // questions run with the answers the user gave: {answers, annotations}, by question
                                    let mut input = input;
                                    if let (Value::Object(fields), Value::Object(given)) = (&mut input, given) { fields.extend(given) }
                                    obj! {"behavior" => "allow", "updatedInput" => input, "toolUseID" => tool_use_id}
                                }
                                Err(why) => {
                                    let why = if questions && why == DENIED { ask::DECLINED.to_string() } else { why };
                                    obj! {"behavior" => "deny", "message" => why, "toolUseID" => tool_use_id}
                                }
                            };
                            obj! {"subtype" => "success", "request_id" => request_id, "response" => decided}
                        }
                        _ => obj! {"subtype" => "error", "request_id" => request_id, "error" => "connectome-web doesn't answer this request"},
                    };
                    if let Err(e) = claude.send(&obj! {"type" => "control_response", "response" => response}) {
                        break Err(format!("answering Claude Code: {e}"));
                    }
                }
                Said::RateLimitEvent { rate_limit_info } => {
                    limits = rate_limit_info.heard();
                    if let Some(heard) = &limits { self.event(Event::Limits(heard.clone())) }
                }
                Said::Result { subtype, is_error, result, total_cost_usd, usage, .. } => {
                    self.log_reply(&mut reply);
                    let prompts = usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens;
                    let used = Usage { cost: total_cost_usd, input: prompts, cached: usage.cache_read_input_tokens, output: usage.output_tokens };
                    if let Some(spent) = costs::spend(&self.s, For::Reply, used, last_prompt, limits.clone(), vec![]) { self.event(Event::Spent(spent)) }
                    if is_error { break Err(result.unwrap_or(subtype)) }
                    // what Claude Code was told after its reply ends it takes in next, as a turn of its own in the same run; and
                    // a task it runs in the background ends in a turn of its own too, on what the task came to, so the run
                    // goes on till none is left (closing its input would end them)
                    if told.iter().all(|t| t.logged) && background == 0 { break Ok(()) }
                }
                _ => {}
            }
        } };
        self.log_reply(&mut reply); // a reply cut short joins the log as far as it came
        // what Claude Code was told but didn't take in, the session's thread takes next, each a turn of its own
        for left in told.into_iter().filter(|t| !t.logged) {
            let text = left.message["content"][0]["text"].as_str().unwrap_or("").to_string();
            let job = match left.message["participant"].as_str() {
                Some("user") => Job::Say { text: Some(text) },
                from => Job::Notice(Heard { from: from.unwrap_or("").into(), text }),
            };
            self.later.borrow_mut().push_back((left.job.unwrap_or(0), job));
        }
        // 3) Claude Code done with, killed at once if the turn failed
        let errors = claude.finish(ended.is_err());
        match ended {
            Err(why) if why != STOPPED && !errors.trim().is_empty() => Err(format!("{why}. Claude Code said: {}", errors.trim())),
            ended => ended,
        }
    }

    /// Claude Code, as `command` runs it with `args` (and `env`), in the session's workspace, its
    /// requests sent to this server's gateway, and in the session's sandbox if it has one: bubblewrap
    /// around all of it, with bash's paths, Claude Code's own files and the network the gateway takes.
    /// A turn runs it so, and so does each memory a Claude Code session forms (claude_memory.rs).
    pub fn start_claude(&self, command: &[String], args: &[String], env: &[(&str, String)]) -> Result<Claude, String> {
        let (all, own) = (self.app.settings()?, self.app.profile(self.name)?);
        let workspace = own.workspace.clone().ok_or("a Claude Code session runs in its workspace: set one in the session's settings")?;
        let mut claude = if own.sandbox {
            if !cfg!(target_os = "linux") {
                return Err("the session's sandbox is bubblewrap, which runs only on Linux: turn the sandbox off in its settings".into());
            }
            let mut sandbox: Sandbox = context::sandbox(self.app, self.name, &self.s, &all, &own);
            sandbox.ro.extend(command.iter().filter(|c| Path::new(c).is_absolute()).cloned()); // the program, and a script or loader it names
            sandbox.ro.push(jobs::logs(self.app, self.name)?.to_string_lossy().into_owned()); // its jobs' logs, which only the server writes
            // its login and sessions; not ~/.claude.json, its global settings, which a headless run does without,
            // and which Claude Code saves by putting a new file in its place, so a bind of it can go stale
            sandbox.rw.push(config_dir().map_or("~/.claude".into(), |dir| dir.to_string_lossy().into_owned())); // or where CLAUDE_CONFIG_DIR puts them
            sandbox.network = true; // the gateway is this server, on the network's loopback
            let mut wrapped = Command::new("bwrap");
            wrapped.args(bash::bwrap(&workspace, &sandbox)).args(command);
            wrapped
        } else {
            let mut plain = Command::new(&command[0]);
            plain.args(&command[1..]);
            plain
        };
        claude.args(args).current_dir(&workspace).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        claude.env("ANTHROPIC_BASE_URL", format!("http://{}/gateway", self.app.addr));
        claude.env("ANTHROPIC_CUSTOM_HEADERS", "x-connectome: 1"); // which a POST to this server needs; a turn's name its session too
        for (name, value) in env {
            claude.env(name, value);
        }
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut claude, 0); // so a stop kills what it started too
        let provider = &own.provider;
        let mut child = claude.spawn().map_err(|e| format!("can't start Claude Code ({}): {e}; provider {provider}'s command in settings.json says how to run it", command.join(" ")))?;
        // its output a line at a time, and the end of its stderr, each read by a thread of its own, so
        // neither pipe fills while the other is read
        let (stdout, mut stderr) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
        let (line_sender, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if line_sender.send(line).is_err() { break }
            }
        });
        let (error_sender, errors) = channel();
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text); // till every process holding the pipe has gone
            let cut = text.chars().count().saturating_sub(STDERR_KEPT);
            let _ = error_sender.send(text.chars().skip(cut).collect::<String>());
        });
        let stdin = child.stdin.take();
        Ok(Claude { child, stdin, lines, errors })
    }

    /// The reply streaming in, its blocks so far, joins the log, if it has any.
    fn log_reply(&self, reply: &mut Reply) {
        if reply.blocks.is_empty() { return }
        let Ok(own) = self.app.profile(self.name) else { return };
        append(&self.s, &entered(obj! {"participant" => "assistant", "content" => std::mem::take(&mut reply.blocks)}, reply.entry.take()), &own.config);
        self.logged();
    }

    /// Whether the user lets `call` run, and what they gave it (Claude Code's questions their answers;
    /// null otherwise): never if the guard refuses it, a Bash command (guard.rs); at once if the session
    /// always allows its tool, but for questions, which only the user can answer, and a command the
    /// guard finds risky; otherwise the hub asks the pages and decides by a page's answer, however long
    /// that takes, or until the user stops the turn.
    fn allowed(&self, mut call: Asking) -> Result<Value, String> {
        let own = self.app.profile(self.name)?;
        // a command the guard refuses is denied, saying why; one it finds risky asks, whatever the session allows
        match guard::judge(&own, &call.tool, &call.input) {
            Some(v) if v.decision == guard::Decision::Deny => return Err(v.reason()),
            Some(v) if v.decision == guard::Decision::Ask => call.why = Some(v.reason()),
            _ => {}
        }
        if call.why.is_none() && call.tool != QUESTIONS && own.allow.contains(&call.tool) { return Ok(Value::Null) }
        let (answer, answered) = channel();
        self.tell(Msg::Ask { call, answer });
        answered.recv().unwrap_or_else(|_| Err(DENIED.into()))
    }
}

/// A message Claude Code was told and hasn't taken in yet (it echoes each as it does): the message as
/// the log keeps it, whether the log has it already (the turn's own, logged before Claude Code starts),
/// and, for the user's, its job, which the pages show as handed over until then.
struct Told { message: Value, logged: bool, job: Option<u64> }

/// How hard the session's model thinks, as Claude Code is told it (--effort), if the session sets it;
/// its turns and its memories' runs alike.
pub fn effort(own: &crate::settings::SessionSettings) -> Option<[String; 2]> {
    own.reasoning_effort.as_deref().map(str::trim).filter(|e| !e.is_empty()).map(|e| ["--effort".into(), e.into()])
}

/// A message as Claude Code takes it on its stdin.
pub fn told_line(message: &Value) -> Value {
    obj! {"type" => "user", "message" => obj! {"role" => "user", "content" => message["content"].clone()}, "parent_tool_use_id" => Value::Null, "session_id" => ""}
}

/// The reply streaming in: its id, and the blocks it has that the log doesn't yet. A call Claude Code
/// asks about, or a call's result, comes before the reply's later blocks, which then join the log
/// after it, as a message of their own.
#[derive(Default)]
struct Reply { id: String, blocks: Vec<Value>, entry: Option<String> }

/// A message as the log keeps it, with the entry of Claude Code's conversation it ends at (a uuid), if
/// Claude Code said it, as its `source` (the library's: where a message came from, given as its id), so
/// a fork can start there (fork_point).
fn entered(mut message: Value, entry: Option<String>) -> Value {
    if let Some(entry) = entry { message["id"] = entry.into() }
    message
}

/// A piece for the pages from an event of the reply's stream.
fn piece(event: Streamed) -> Option<Piece> {
    match event {
        Streamed::ContentBlockStart { content_block: Content::ToolUse { name, .. }, .. } => Some(Piece::Calling(name)),
        Streamed::ContentBlockDelta { delta: Delta::Text { text }, .. } => Some(Piece::Text(text)),
        Streamed::ContentBlockDelta { delta: Delta::Thinking { thinking }, .. } => Some(Piece::Thinking(thinking)),
        Streamed::ContentBlockDelta { delta: Delta::InputJson { partial_json }, .. } => Some(Piece::Input(partial_json)),
        _ => None,
    }
}

/// A tool result as the API has it (Claude Code's), as the library logs it: toolUseId, isError only
/// when true, an image's source as {mediaType, data}.
fn logged_result(b: &Value) -> Value {
    let content = match &b["content"] {
        Value::Array(parts) => {
            let mut logged = vec![];
            for part in parts {
                if part.kind() == "image" {
                    logged.push(obj! {"type" => "image", "source" => obj! {"mediaType" => part["source"]["media_type"].clone(), "data" => part["source"]["data"].clone()}});
                } else {
                    logged.push(part.clone());
                }
            }
            Value::Array(logged)
        }
        content => content.clone(),
    };
    sparse(obj! {"type" => "tool_result", "toolUseId" => b["tool_use_id"].clone(), "content" => content, "isError" => b["is_error"].as_bool().filter(|&e| e)})
}

/// A Claude Code running (Worker::start_claude): its stdout's lines come on `lines`, as a thread reads
/// them, and the end of its stderr on `errors`, once it has gone.
pub struct Claude { child: Child, stdin: Option<ChildStdin>, pub lines: Receiver<std::io::Result<String>>, errors: Receiver<String> }

impl Claude {
    /// A line to Claude Code.
    pub fn send(&mut self, line: &Value) -> std::io::Result<()> {
        let mut text = json::to_string(line);
        text.push('\n');
        let stdin = self.stdin.as_mut().expect("open until finish");
        stdin.write_all(text.as_bytes()).and_then(|()| stdin.flush())
    }

    /// Claude Code done with: its input closed, so it exits, killed at once if the work `failed`, or
    /// if it doesn't exit within EXIT_WAIT; the end of what it wrote on stderr.
    pub fn finish(mut self, failed: bool) -> String {
        drop(self.stdin.take());
        if failed { kill(&mut self.child) }
        if !matches!(self.child.wait_timeout(EXIT_WAIT), Ok(Some(_))) { kill(&mut self.child) }
        // a process Claude Code started outside a sandbox may hold its stderr open after it exits
        self.errors.recv_timeout(STDERR_WAIT).unwrap_or_default()
    }
}

/// Claude Code killed, with what it started (its process group; bubblewrap's PID namespace goes with it).
fn kill(child: &mut Child) {
    #[cfg(unix)]
    unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
    let _ = child.kill();
    let _ = child.wait();
}

/// Where a fork of Claude Code session `own` at its log's message `at` starts in its conversation: the
/// entry of Claude Code's that the message ends at (ClaudeFork); None if it has no conversation yet. A
/// fork that hasn't run yet has its parent's, up to where it was forked. The entry is found in the
/// conversation's file, ~/.claude/projects/*/SESSION.jsonl (or under CLAUDE_CONFIG_DIR: locate).
pub fn fork_point(own: &crate::settings::SessionSettings, s: &connectome::store::Session, at: u64) -> Result<Option<crate::settings::ClaudeFork>, String> {
    let (session, end) = match (&own.claude_fork, &own.claude_session) {
        (Some(fork), _) => (fork.session.clone(), Some(fork.at.clone())),
        (None, Some(session)) => (session.clone(), None),
        (None, None) => return Ok(None),
    };
    let cant = |why: &str| format!("can't fork at message {at}: {why}");
    let projects = config_dir().ok_or_else(|| cant("no HOME, where Claude Code keeps its conversations"))?.join("projects");
    let file = std::fs::read_dir(&projects).into_iter().flatten().flatten().map(|d| d.path().join(format!("{session}.jsonl"))).find(|f| f.is_file())
        .ok_or_else(|| cant(&format!("Claude Code's conversation {session} isn't in {}", projects.display())))?;
    let text = std::fs::read_to_string(&file).map_err(|e| cant(&e.to_string()))?;
    let entries: Vec<Value> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let log: Vec<Value> = s.span("messages", 0, s.count("messages") - 1).collect();
    let entry = locate(&log, at as usize, &entries, end.as_deref()).map_err(|why| cant(&why))?;
    Ok(Some(crate::settings::ClaudeFork { session, at: entry }))
}

/// Where Claude Code keeps its login and conversations: its CLAUDE_CONFIG_DIR, as this server's
/// environment gives it (Claude Code's runs have the same), or ~/.claude.
fn config_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("CLAUDE_CONFIG_DIR").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|home| Path::new(&home).join(".claude")))
}

/// The entry of Claude Code's conversation (its file's `entries`) that log message `at` ends at. A message
/// a turn logged keeps it as its source (entered): an entry's uuid, or, for one Claude Code took in
/// mid-turn, its queued_command attachment's source_uuid. Otherwise (a turn's first message, logged before
/// Claude Code started, or any from before this) it's found by walking back along the conversation's
/// chain (parentUuid) from the nearest later message whose entry is known, or from the conversation's end
/// (`end`, an unrun fork's start, or its last entry), pairing each logged message, newest first, with the
/// next entry back that is it (a key: its last block's call or result id, reasoning's signature, or
/// text). Replies and results come from Claude Code, so it has each: an entry they don't pair with is
/// one the log doesn't have, passed over. What the log says to Claude Code it may not have had (a turn
/// that failed before it began): one that doesn't pair is passed over, and if it's `at`, refused.
fn locate(log: &[Value], at: usize, entries: &[Value], end: Option<&str>) -> Result<String, String> {
    let by_uuid: std::collections::HashMap<&str, &Value> = entries.iter().filter_map(|e| Some((e["uuid"].as_str()?, e))).collect();
    let queued = |e: &Value| e["type"] == "attachment" && e["attachment"]["type"] == "queued_command";
    let known = |source: &Value| -> Option<&Value> {
        let source = source.as_str()?;
        by_uuid.get(source).copied().or_else(|| entries.iter().find(|e| queued(e) && e["attachment"]["source_uuid"] == source))
    };
    let uuid = |e: &Value| e["uuid"].as_str().map(str::to_string);
    if let Some(e) = known(&log[at]["source"]) { return uuid(e).ok_or_else(|| "its entry has no uuid".into()) }
    let never = || "Claude Code never took that message in (a turn that failed before it began): fork at another".to_string();
    let parent = |e: &Value| e["parentUuid"].as_str().and_then(|p| by_uuid.get(p).copied());
    // an entry that is a message, and its key: the user's (or one queued mid-turn), or a block of the assistant's
    let message_key = |e: &Value| -> Option<(bool, String)> {
        if queued(e) { return Some((false, told(&e["attachment"]["prompt"]))) }
        if !matches!(e["type"].as_str(), Some("user" | "assistant")) || e["isSidechain"] == true || e["isMeta"] == true { return None }
        entry_key(e)
    };
    let reply_of = |e: &Value| (e["type"] == "assistant").then(|| e["message"]["id"].as_str().map(str::to_string)).flatten();
    // from the nearest later message whose entry is known, or the conversation's end
    let anchored = (at + 1..log.len()).find_map(|j| Some((j, known(&log[j]["source"])?)));
    let (mut k, mut cursor, mut reply) = match anchored {
        Some((j, e)) => (j - 1, parent(e), reply_of(e)), // an earlier block of that reply is its own
        None => {
            let leaf = match end {
                Some(end) => by_uuid.get(end).copied(),
                None => entries.iter().rev().find(|e| message_key(e).is_some()),
            };
            (log.len() - 1, leaf, None)
        }
    };
    loop {
        while let Some(e) = cursor && message_key(e).is_none() { cursor = parent(e) } // the next message entry back
        let Some(e) = cursor else { return Err(if k == at { never() } else { "it isn't in Claude Code's conversation".into() }) };
        let (from_claude, wanted) = (log[k]["participant"] == "assistant" || log[k]["content"].arr().iter().any(|b| b.kind() == "tool_result"), block_key(&log[k]));
        if wanted.is_some() && message_key(e) == wanted {
            if k == at { return uuid(e).ok_or_else(|| "its entry has no uuid".into()) }
            (k, cursor, reply) = (k - 1, parent(e), reply_of(e));
        } else if reply.is_some() && reply_of(e) == reply {
            cursor = parent(e); // an earlier block of the reply just paired
        } else if from_claude {
            cursor = parent(e); // an entry the log doesn't have
        } else if k == at {
            return Err(never());
        } else {
            k -= 1; // what the log told Claude Code that it never had
        }
    }
}

/// What finds a logged message in Claude Code's conversation: whether it's the assistant's, and its last
/// block's call id (a call's or a result's), reasoning's signature, or text; or for anyone else's told
/// to Claude Code, its texts, as one.
fn block_key(message: &Value) -> Option<(bool, String)> {
    let (assistant, content) = (message["participant"] == "assistant", message["content"].arr());
    if !assistant && content.iter().all(|b| b.kind() == "text") { return Some((false, told(&message["content"]))) }
    Some((assistant, key_of(content.last()?, |b| b["toolUseId"].as_str())?))
}

/// What the user (or anyone else) told Claude Code: its texts, as one (a string, or text blocks).
fn told(content: &Value) -> String {
    let text = content.as_str().map(str::to_string).unwrap_or_else(|| content.arr().iter().filter_map(|b| b["text"].as_str()).collect());
    format!("text:{text}")
}

/// The same of an entry of Claude Code's conversation: an assistant's holds one block; a user's, a
/// result or what it was told.
fn entry_key(entry: &Value) -> Option<(bool, String)> {
    let assistant = entry["type"] == "assistant";
    let content = &entry["message"]["content"];
    if !assistant && (content.is_string() || content.arr().iter().all(|b| b.kind() == "text")) { return Some((false, told(content))) }
    Some((assistant, key_of(content.arr().last()?, |b| b["tool_use_id"].as_str())?))
}

/// A block's key: a call's or a result's call id, reasoning's signature, or text.
fn key_of<'a>(b: &'a Value, result_id: impl Fn(&'a Value) -> Option<&'a str>) -> Option<String> {
    match b.kind() {
        "tool_use" => b["id"].as_str().map(|id| format!("call:{id}")),
        "tool_result" => result_id(b).map(|id| format!("result:{id}")),
        "thinking" => b["signature"].as_str().filter(|s| !s.is_empty()).map(|s| format!("thinking:{s}")),
        "text" => b["text"].as_str().map(|t| format!("text:{t}")),
        _ => None,
    }
}

/// A random UUID (version 4), a new Claude Code session's id: from the standard library's hasher
/// keys, which it seeds from the system's randomness.
fn new_uuid() -> String {
    let half = || std::collections::hash_map::RandomState::new().build_hasher().finish() as u128;
    let mut n = (half() << 64) | half();
    n = (n & !(0xf << 76)) | (0x4 << 76); // version 4: byte 6's high nibble
    n = (n & !(0x3 << 62)) | (0x2 << 62); // the RFC 9562 variant: byte 8's two high bits 10
    let h = format!("{n:032x}");
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation as Claude Code's file has it, a chain of entries: (uuid, kind, what) each, its
    /// parent the one before; kinds "user" (text), "result" (call id), "call" and "text" (an assistant's
    /// block, of reply `what` after a '/'), "queued" (text, its source_uuid "cmd-" and its uuid), or
    /// anything else (an attachment the walk passes).
    fn conversation(chain: &[(&str, &str, &str)]) -> Vec<Value> {
        let mut parent = Value::Null;
        chain.iter().map(|&(uuid, kind, what)| {
            let (what, reply) = what.split_once('/').unwrap_or((what, ""));
            let mut e = match kind {
                "user" => obj! {"type" => "user", "message" => obj! {"role" => "user", "content" => what}},
                "result" => obj! {"type" => "user", "message" => obj! {"role" => "user", "content" => vec![obj! {"type" => "tool_result", "tool_use_id" => what}]}},
                "call" => obj! {"type" => "assistant", "message" => obj! {"id" => reply, "content" => vec![obj! {"type" => "tool_use", "id" => what}]}},
                "text" => obj! {"type" => "assistant", "message" => obj! {"id" => reply, "content" => vec![obj! {"type" => "text", "text" => what}]}},
                "queued" => obj! {"type" => "attachment", "attachment" => obj! {"type" => "queued_command", "prompt" => vec![obj! {"type" => "text", "text" => what}], "source_uuid" => format!("cmd-{uuid}")}},
                _ => obj! {"type" => "attachment", "attachment" => obj! {"type" => kind}},
            };
            e["uuid"] = uuid.into();
            e["parentUuid"] = std::mem::replace(&mut parent, uuid.into());
            e
        }).collect()
    }

    /// A log's message: who, its blocks (as conversation's kinds), and its source, if any.
    fn logged(who: &str, blocks: &[(&str, &str)], source: Option<&str>) -> Value {
        let content: Vec<Value> = blocks.iter().map(|&(kind, what)| match kind {
            "call" => obj! {"type" => "tool_use", "id" => what},
            "result" => obj! {"type" => "tool_result", "toolUseId" => what},
            _ => obj! {"type" => "text", "text" => what},
        }).collect();
        sparse(obj! {"participant" => who, "content" => content, "source" => source})
    }

    #[test]
    fn a_fork_starts_where_claude_codes_conversation_has_its_message() {
        // a turn that calls Bash, "ok" told mid-turn (queued), its reply; "ok" as a turn of its own, the reply;
        // "ok" whose turn failed before Claude Code began; "ok" again, its reply
        let file = conversation(&[("u1", "user", "run it"), ("a0", "environment", ""), ("c1", "call", "toolu_1/m1"), ("r1", "result", "toolu_1"),
            ("q1", "queued", "ok"), ("t1", "text", "done/m2"), ("u2", "user", "ok"), ("t2a", "text", "thinking/m3"), ("t2", "text", "yes/m3"),
            ("u3", "user", "ok"), ("t3", "text", "again/m4")]);
        let old = |log: &[Value], at| locate(log, at, &file, None); // a log from before entries were kept
        let log = [logged("user", &[("text", "run it")], None), logged("assistant", &[("call", "toolu_1")], None), logged("user", &[("result", "toolu_1")], None),
            logged("user", &[("text", "ok")], None), logged("assistant", &[("text", "done")], None), logged("user", &[("text", "ok")], None),
            logged("assistant", &[("text", "yes")], None), logged("user", &[("text", "ok")], None), logged("user", &[("text", "ok")], None),
            logged("assistant", &[("text", "again")], None)];
        let found: Vec<Result<String, String>> = (0..log.len()).map(|at| old(&log, at)).collect();
        let expected = ["u1", "c1", "r1", "q1", "t1", "u2", "t2", "", "u3", "t3"];
        for (at, (got, want)) in found.iter().zip(expected).enumerate() {
            match want {
                "" => assert!(got.as_ref().is_err_and(|e| e.contains("never took")), "message {at}: {got:?}"),
                want => assert_eq!(got.as_deref(), Ok(want), "message {at}"),
            }
        }
        // a log since: what Claude Code said each message is (a queued one's, its source_uuid)
        let log: Vec<Value> = log.into_iter().zip([None, Some("c1"), Some("r1"), Some("cmd-q1"), Some("t1"), Some("u2"), Some("t2"), None, None, Some("t3")])
            .map(|(mut m, source)| { if let Some(s) = source { m["source"] = s.into() } m }).collect();
        assert_eq!(locate(&log, 3, &file, None).as_deref(), Ok("q1"));
        assert_eq!(locate(&log, 8, &file, None).as_deref(), Ok("u3")); // found back from the reply after it
        assert_eq!(locate(&log, 5, &file, None).as_deref(), Ok("u2"));
        assert!(locate(&log, 7, &file, None).is_err());
        // an unrun fork, forked at t2: its log is the parent's to there, then its own message, whose turn failed
        let fork: Vec<Value> = log[..7].iter().cloned().chain([logged("user", &[("text", "hello")], None)]).collect();
        assert_eq!(locate(&fork, 5, &file, Some("t2")).as_deref(), Ok("u2"));
        assert!(locate(&fork, 7, &file, Some("t2")).is_err());
    }

    #[test]
    fn a_new_session_id_is_a_version_4_uuid() {
        let (a, b) = (new_uuid(), new_uuid());
        assert_ne!(a, b);
        let parts: Vec<&str> = a.split('-').collect();
        assert_eq!(parts.iter().map(|p| p.len()).collect::<Vec<_>>(), [8, 4, 4, 4, 12]);
        assert!(parts[2].starts_with('4') && "89ab".contains(&parts[3][..1]), "{a}");
    }

    #[test]
    fn results_are_logged_as_the_library_logs_them() {
        let image = obj! {"type" => "image", "source" => obj! {"type" => "base64", "media_type" => "image/png", "data" => "iVBO"}};
        let api = obj! {"type" => "tool_result", "tool_use_id" => "t1", "content" => vec![obj! {"type" => "text", "text" => "hi"}, image], "is_error" => false};
        let logged = obj! {"type" => "tool_result", "toolUseId" => "t1", "content" => vec![obj! {"type" => "text", "text" => "hi"}, obj! {"type" => "image", "source" => obj! {"mediaType" => "image/png", "data" => "iVBO"}}]};
        assert_eq!(logged_result(&api), logged);
        assert_eq!(logged_result(&obj! {"type" => "tool_result", "tool_use_id" => "t2", "content" => "no", "is_error" => true}), obj! {"type" => "tool_result", "toolUseId" => "t2", "content" => "no", "isError" => true});
    }
}
