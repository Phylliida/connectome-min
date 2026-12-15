//! Jobs: commands a Claude Code session runs past its turn. What it starts with its own Bash ends with
//! the turn: closing Claude Code's input ends Claude Code, and in a sandbox its PID namespace takes
//! everything started in it (claude.rs); a native session's bash call is the same in a sandbox, its
//! PID namespace going when the call returns (tools/bash.rs). A job is a command this server starts
//! instead, in bash in the session's workspace, in the same sandbox as the session's (context::sandbox)
//! but a PID namespace of its own, so it runs till it ends, the session stops it, or the server stops:
//! the thread that keeps jobs starts them, and bubblewrap's --die-with-parent ties them to that thread,
//! which lives as long as the server (outside a sandbox a job is its own process group, which outlives
//! the server). A job is its command: it ends when the command does, taking what the command left in
//! the background. Its output goes to ROOT/.jobs/SESSION/NAME.log, which the server makes and writes and
//! the session's sandbox binds read-only (claude.rs), so nothing the session writes is ever opened by
//! the server (a link or a FIFO at a log's path in the workspace would have been), and when it ends the
//! session hears so from `jobs`, with the log's end, the way a channel's post comes: between the steps
//! of a turn running, or in a turn of its own. The tools, served to a Claude Code session as this
//! server's MCP tools (claude_mcp.rs): run_job, which asks the user first and which the guard judges as
//! it does Bash (guard.rs), here as well as when it asks, since the MCP server can be called other than
//! through Claude Code's prompt; jobs, which lists them; stop_job, which kills one and its process group.

use crate::{companion::Heard, context, guard, hub::Routed, settings::{Sandbox, SessionSettings}, tools::{bash, Tool, Toolbox}, App};
use connectome::{json::Value, obj};
use std::{collections::BTreeMap, fs::{File, OpenOptions}, io::{Read, Seek, SeekFrom, Write}, path::{Path, PathBuf}, process::{Child, Command, ExitStatus, Stdio}, sync::{mpsc::{channel, RecvTimeoutError, Sender}, OnceLock}, time::{Duration, SystemTime}};

/// Who a job's end comes from.
pub const FROM: &str = "jobs";

/// The tool that starts a job, which asks first and which the guard judges (guard.rs).
pub const RUN: &str = "run_job";

/// How often the keeper looks for jobs that have ended.
const TICK: Duration = Duration::from_secs(1);

/// Bytes of a log's end that a job's end is told with.
const TAIL: u64 = 2_000;

/// Ended jobs a session's list keeps, the latest.
const KEPT: usize = 20;

/// A request to the thread that keeps jobs.
enum Ask {
    Run { session: String, name: String, command: String, dir: PathBuf, logs: PathBuf, sandbox: Option<Sandbox>, reply: Sender<Result<String, String>> },
    List { session: String, reply: Sender<String> },
    Running(Sender<Value>),
    Stop { session: String, name: String, reply: Sender<Result<String, String>> },
}

/// Where the keeper takes requests, once it runs (keep).
static KEEPER: OnceLock<Sender<Ask>> = OnceLock::new();

/// A job: running while it has a child, ended once it has how.
struct Job {
    name: String,
    command: String,
    log: PathBuf,
    started: SystemTime,
    child: Option<Child>,
    stopped: bool,
    ended: Option<(SystemTime, String)>,
}

/// Every session's jobs, in the order they started.
#[derive(Default)]
struct Jobs(BTreeMap<String, Vec<Job>>);

impl Jobs {
    /// Job `name` of `session` started: `command` in bash in `dir`, in `sandbox` if given, its log in
    /// `logs` (the server's: logs).
    fn run(&mut self, session: &str, name: &str, command: &str, dir: &Path, logs: &Path, sandbox: Option<&Sandbox>) -> Result<String, String> {
        named(name)?;
        if command.trim().is_empty() { return Err("run_job needs a command".into()) }
        let jobs = self.0.entry(session.into()).or_default();
        if jobs.iter().any(|j| j.name == name && j.child.is_some()) {
            return Err(format!("job {name} is still running: stop it (stop_job) or give the new one another name"));
        }
        let log = logs.join(format!("{name}.log"));
        let mut out = OpenOptions::new().create(true).append(true).open(&log).map_err(|e| format!("opening {}: {e}", log.display()))?;
        let started = SystemTime::now();
        let _ = writeln!(out, "=== {} started: {command}", clock(started));
        let mut shell = match sandbox {
            Some(b) => {
                let mut wrapped = Command::new("bwrap");
                wrapped.args(bash::bwrap(dir, b)).args(["bash", "-c", command]);
                wrapped
            }
            None => {
                let mut plain = Command::new("bash");
                plain.args(["-c", command]);
                plain
            }
        };
        let err = out.try_clone().map_err(|e| format!("{}: {e}", log.display()))?;
        shell.current_dir(dir).stdin(Stdio::null()).stdout(out).stderr(err);
        std::os::unix::process::CommandExt::process_group(&mut shell, 0); // so stop_job kills what it started too
        let child = shell.spawn().map_err(|e| format!("starting job {name} ({}): {e}", shell.get_program().to_string_lossy()))?;
        jobs.retain(|j| j.name != name); // an ended job of the same name leaves the list; its log goes on
        jobs.push(Job { name: name.into(), command: command.into(), log: log.clone(), started, child: Some(child), stopped: false, ended: None });
        let mut excess = jobs.iter().filter(|j| j.ended.is_some()).count().saturating_sub(KEPT); // the oldest ended ones go
        jobs.retain(|j| if excess > 0 && j.ended.is_some() { excess -= 1; false } else { true });
        Ok(format!("Started job {name}. Its output goes to {}, which you can read. You'll hear from {FROM} when it ends, with the log's end; jobs lists your jobs, stop_job stops one.", log.display()))
    }

    /// The jobs that have ended since the last look, each told to its session: (session, what to tell).
    fn poll(&mut self) -> Vec<(String, String)> {
        let mut told = vec![];
        for (session, jobs) in &mut self.0 {
            for job in jobs.iter_mut() {
                let Some(child) = &mut job.child else { continue };
                let Ok(Some(status)) = child.try_wait() else { continue };
                job.child = None;
                let now = SystemTime::now();
                let how = if job.stopped { format!("stopped ({})", exited(status)) } else { exited(status) };
                if let Ok(mut out) = OpenOptions::new().append(true).open(&job.log) {
                    let _ = writeln!(out, "=== {} ended: {how}", clock(now));
                }
                let took = how_long(now.duration_since(job.started).unwrap_or_default());
                told.push((session.clone(), format!("Job {} ended: {how}, after {took} (started {}). Its log is {}; its end:\n\n{}",
                    job.name, clock(job.started), job.log.display(), tail(&job.log))));
                job.ended = Some((now, how));
            }
        }
        told
    }

    /// Just the running jobs for the page. Neither commands (which can hold secrets) nor logs go out.
    fn running(&self) -> Value {
        let mut running = vec![];
        for (session, jobs) in &self.0 {
            for job in jobs.iter().filter(|j| j.child.is_some()) {
                let started = job.started.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_secs();
                running.push(obj! {"session" => session.as_str(), "name" => job.name.as_str(), "started" => started});
            }
        }
        Value::Array(running)
    }

    /// Session `session`'s jobs, running and ended, a line each.
    fn list(&self, session: &str) -> String {
        let now = SystemTime::now();
        let lines: Vec<String> = self.0.get(session).into_iter().flatten().map(|j| match &j.ended {
            None => format!("{}: running for {} (since {}), log {}: {}", j.name, how_long(now.duration_since(j.started).unwrap_or_default()), clock(j.started), j.log.display(), j.command),
            Some((at, how)) => format!("{}: ended at {}, {how}, after {}, log {}: {}", j.name, clock(*at), how_long(at.duration_since(j.started).unwrap_or_default()), j.log.display(), j.command),
        }).collect();
        if lines.is_empty() { "No jobs.".into() } else { lines.join("\n") }
    }

    /// Job `name` of `session` stopped: its process group killed (in a sandbox, bubblewrap's PID
    /// namespace goes with it, so everything the job started). Its end is told as any job's.
    fn stop(&mut self, session: &str, name: &str) -> Result<String, String> {
        let job = self.0.get_mut(session).and_then(|jobs| jobs.iter_mut().find(|j| j.name == name && j.child.is_some()))
            .ok_or_else(|| format!("no running job {name}"))?;
        let child = job.child.as_mut().expect("running");
        unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
        let _ = child.kill();
        job.stopped = true;
        Ok(format!("Stopped job {name}: its processes are killed. You'll hear from {FROM} as it ends."))
    }
}

/// A job's name, as its log's file takes it: letters, digits, `.`, `_` and `-`, not starting with `.`.
fn named(name: &str) -> Result<(), String> {
    let fine = !name.is_empty() && name.len() <= 64 && !name.starts_with('.') && name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    if fine { Ok(()) } else { Err(format!("a job's name is up to 64 letters, digits, '.', '_' or '-', not starting with '.': not {name:?}")) }
}

/// How a job's process ended.
fn exited(status: ExitStatus) -> String {
    use std::os::unix::process::ExitStatusExt;
    match (status.code(), status.signal()) {
        (Some(code), _) => format!("exit code {code}"),
        (None, Some(signal)) => format!("killed by signal {signal}"),
        _ => "ended".into(),
    }
}

/// A time of day, local, as HH:MM.
fn clock(t: SystemTime) -> String {
    let secs = t.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&secs, &mut tm) };
    format!("{:02}:{:02}", tm.tm_hour, tm.tm_min)
}

/// A duration as hours and minutes, or seconds under a minute.
fn how_long(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..=59 => format!("{s} s"),
        60..=3599 => format!("{} min", s / 60),
        _ => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// The end of a log, TAIL bytes at most, from a line's start.
fn tail(path: &Path) -> String {
    let Ok(mut file) = File::open(path) else { return String::new() };
    let size = file.metadata().map_or(0, |m| m.len());
    let mut bytes = vec![];
    let _ = file.seek(SeekFrom::Start(size.saturating_sub(TAIL))).and_then(|_| file.read_to_end(&mut bytes));
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if size > TAIL { text.split_once('\n').map_or(text.clone(), |(_, rest)| rest.to_string()) } else { text }
}

/// Session `name`'s jobs' logs: ROOT/.jobs/NAME, made here, as an absolute path (bound into its
/// sandbox read-only, and named to it in run_job's answers). Session names don't start with '.', so no
/// session's directory is this.
pub fn logs(app: &App, name: &str) -> Result<PathBuf, String> {
    let dir = app.root.join(".jobs").join(name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("making {}: {e}", dir.display()))?;
    std::fs::canonicalize(&dir).map_err(|e| format!("{}: {e}", dir.display()))
}

/// The thread that keeps jobs, for the server's life: it starts each (so bubblewrap's --die-with-parent
/// ties a job to this thread, not to the call or the turn that asked for it), looks every TICK for those
/// that have ended, and tells their sessions through the hub.
pub fn keep(hub: Sender<Routed>) {
    let (ask, asked) = channel();
    if KEEPER.set(ask).is_err() { return } // one keeper
    let mut jobs = Jobs::default();
    loop {
        match asked.recv_timeout(TICK) {
            Ok(Ask::Run { session, name, command, dir, logs, sandbox, reply }) => drop(reply.send(jobs.run(&session, &name, &command, &dir, &logs, sandbox.as_ref()))),
            Ok(Ask::Running(reply)) => drop(reply.send(jobs.running())),
            Ok(Ask::List { session, reply }) => drop(reply.send(jobs.list(&session))),
            Ok(Ask::Stop { session, name, reply }) => drop(reply.send(jobs.stop(&session, &name))),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        for (session, text) in jobs.poll() {
            if hub.send(Routed::Notice(session, Heard { from: FROM.into(), text })).is_err() { return }
        }
    }
}

/// All sessions' running background jobs, including those outliving the turn they started in.
pub fn running() -> Result<Value, String> { ask(Ask::Running) }

/// A request to the keeper, answered.
fn ask<T>(make: impl FnOnce(Sender<T>) -> Ask) -> Result<T, String> {
    let keeper = KEEPER.get().ok_or("the server keeps no jobs")?;
    let (reply, answer) = channel();
    keeper.send(make(reply)).map_err(|_| "the server's jobs have stopped")?;
    answer.recv().map_err(|_| "the server's jobs have stopped".into())
}

/// A native session's job tools: tools' (the same as Claude Code's), declared whatever its settings say,
/// and failing, saying why, unless its `jobs` is on (`own`) and the server has bash; run_job looks again
/// as it's called, so turning jobs off while a call waits for the user stops it.
pub fn native(app: &App, me: &str, own: &SessionSettings) -> Toolbox {
    let why = if !app.bash { Some("the server runs without bash (--no-bash)") } else if !own.jobs { Some(context::JOBS_OFF) } else { None };
    if let Some(why) = why { // from the definitions alone, reading nothing and making nothing
        return Toolbox(definitions().into_iter().flat_map(|d| crate::tools::unavailable(d, why.into()).0).collect());
    }
    let profile = app.profile_path(me);
    Toolbox(tools(app, me).0.into_iter().map(|t| match t.name() {
        RUN => {
            let (profile, run) = (profile.clone(), t.run);
            Tool { run: Box::new(move |input, stopped| {
                let now: SessionSettings = crate::settings::read(&profile)?;
                if !now.jobs { return Err(context::JOBS_OFF.into()) }
                run(input, stopped)
            }), ..t }
        }
        _ => t,
    }).collect())
}

/// The job tools' definitions: run_job's, jobs' and stop_job's, the same in every session.
fn definitions() -> [Value; 3] {
    let run_description = "Run a command that should outlive your turn: a long computation, a fit, a server. It runs in bash in your workspace, in the same sandbox \
        as your commands (but with the network only if the sandbox's settings give it) and a process namespace of its own, so it keeps running after your turn \
        ends, till it ends, stop_job stops it, or the server stops. The job is its command: run it in the foreground (no trailing &), since what it leaves \
        in the background ends with it. Its output (stdout and stderr) goes to a log the server keeps, which the answer names and you can read but not write. \
        When it ends you hear so from jobs, with the log's end: between your steps, or in a turn of your own. Your own commands can't see or signal its \
        processes; stop it with stop_job.";
    let run_properties = obj! {
        "name" => obj! {"type" => "string", "description" => "The job's name, also its log's: letters, digits, '.', '_' or '-'"},
        "command" => obj! {"type" => "string", "description" => "The command, as bash -c takes it"},
    };
    let run_definition = obj! {"name" => RUN, "description" => run_description, "input_schema" => obj! {"type" => "object", "properties" => run_properties, "required" => vec!["name", "command"]}};
    let list_definition = obj! {"name" => "jobs", "description" => "List your jobs: those running, and those that ended lately with how they ended, each with its log and command.",
        "input_schema" => obj! {"type" => "object", "properties" => obj! {}}};
    let stop_definition = obj! {"name" => "stop_job", "description" => "Stop one of your running jobs: its processes are killed at once (in a sandbox, everything it started).",
        "input_schema" => obj! {"type" => "object", "properties" => obj! {"name" => obj! {"type" => "string", "description" => "The job's name"}}, "required" => vec!["name"]}};
    [run_definition, list_definition, stop_definition]
}

/// Session `me`'s job tools, made from its settings as they are now: its workspace, its sandbox and
/// its logs' directory. Working those out reads the session's settings and log (a broken one panics),
/// so a run_job call that finds them broken fails, saying so.
pub fn tools(app: &App, me: &str) -> Toolbox {
    let setup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(PathBuf, PathBuf, Option<Sandbox>, bool), String> {
        let (all, own) = (app.settings()?, app.profile(me)?);
        let dir = own.workspace.clone().ok_or("a job runs in the session's workspace, and it has none")?;
        let sandbox = own.sandbox.then(|| context::sandbox(app, me, &app.session(me), &all, &own));
        Ok((dir, logs(app, me)?, sandbox, own.guard))
    })).unwrap_or_else(|_| Err("the session's settings or log can't be read, as the server's stderr says".into()));
    let session = me.to_string();
    let [run_definition, list_definition, stop_definition] = definitions();
    let s = session.clone();
    let run = move |input: &Value, _: &dyn Fn() -> bool| {
        let name = input["name"].as_str().ok_or("run_job needs a name")?.to_string();
        let command = input["command"].as_str().ok_or("run_job needs a command")?.to_string();
        let (dir, logs, sandbox, guarded) = setup.clone()?;
        // judged here too: Claude Code's prompt, where the guard judges it first (Worker::allowed), isn't the only way to this server
        if guarded && let verdict = guard::check(&command, &guard::Roots::here()) && verdict.decision == guard::Decision::Deny {
            return Err(verdict.reason().into());
        }
        Ok(ask(|reply| Ask::Run { session: s.clone(), name, command, dir, logs, sandbox, reply })??.into())
    };
    let s = session.clone();
    let list = move |_: &Value, _: &dyn Fn() -> bool| Ok(ask(|reply| Ask::List { session: s.clone(), reply })?.into());
    let s = session;
    let stop = move |input: &Value, _: &dyn Fn() -> bool| {
        let name = input["name"].as_str().ok_or("stop_job needs the job's name")?.to_string();
        Ok(ask(|reply| Ask::Stop { session: s.clone(), name, reply })??.into())
    };
    Toolbox(vec![
        Tool { definition: run_definition, asks: true, run: Box::new(run) },
        Tool { definition: list_definition, asks: false, run: Box::new(list) },
        Tool { definition: stop_definition, asks: false, run: Box::new(stop) },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn ended(jobs: &mut Jobs, within: Duration) -> Vec<(String, String)> {
        let by = Instant::now() + within;
        loop {
            let told = jobs.poll();
            if !told.is_empty() || Instant::now() > by { return told }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn a_job_runs_past_its_call_and_its_end_is_told() {
        let dir = std::env::temp_dir().join(format!("connectome-jobs-test-{}-a", std::process::id()));
        let logs = dir.join("logs");
        std::fs::create_dir_all(&logs).unwrap();
        let mut jobs = Jobs::default();
        let started = jobs.run("s", "count", "echo one; sleep 0.3; echo two; exit 3", &dir, &logs, None).unwrap();
        assert!(started.contains("logs/count.log"), "{started}");
        assert!(jobs.list("s").starts_with("count: running"), "{}", jobs.list("s"));
        assert!(jobs.run("s", "count", "true", &dir, &logs, None).unwrap_err().contains("still running"));
        let told = ended(&mut jobs, Duration::from_secs(5));
        assert_eq!(told.len(), 1);
        assert_eq!(told[0].0, "s");
        assert!(told[0].1.starts_with("Job count ended: exit code 3"), "{}", told[0].1);
        assert!(told[0].1.contains("one\ntwo\n"), "{}", told[0].1);
        assert!(jobs.list("s").starts_with("count: ended at"), "{}", jobs.list("s"));
        assert_eq!(jobs.list("other"), "No jobs.");
        let log = std::fs::read_to_string(logs.join("count.log")).unwrap();
        assert!(log.contains("started: echo one") && log.contains("ended: exit code 3"), "{log}");
    }

    #[test]
    fn a_stopped_job_takes_what_it_started_with_it() {
        let dir = std::env::temp_dir().join(format!("connectome-jobs-test-{}-b", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut jobs = Jobs::default();
        jobs.run("s", "long", "sleep 30 & echo $! > child.pid; wait", &dir, &dir, None).unwrap();
        let running = jobs.running();
        assert_eq!(running[0]["session"], "s");
        assert_eq!(running[0]["name"], "long");
        assert!(running[0]["started"].is_u64());
        assert_eq!(running[0].as_object().unwrap().len(), 3);
        std::thread::sleep(Duration::from_millis(300));
        let child: i32 = std::fs::read_to_string(dir.join("child.pid")).unwrap().trim().parse().unwrap();
        assert!(jobs.stop("s", "long").unwrap().starts_with("Stopped job long"));
        let told = ended(&mut jobs, Duration::from_secs(5));
        assert_eq!(jobs.running(), Value::Array(vec![]));
        assert!(told[0].1.starts_with("Job long ended: stopped (killed by signal 9)"), "{}", told[0].1);
        std::thread::sleep(Duration::from_millis(100));
        assert!(!Path::new(&format!("/proc/{child}")).exists() || std::fs::read_to_string(format!("/proc/{child}/stat")).unwrap().contains(") Z "), "the job's child outlived it");
        assert!(jobs.stop("s", "long").unwrap_err().contains("no running job"));
    }

    #[test]
    fn names_are_file_names() {
        assert!(named("fit-2_b.v1").is_ok());
        for bad in ["", ".hidden", "a/b", "../x", "a b", &"x".repeat(65)] {
            assert!(named(bad).is_err(), "{bad:?}");
        }
    }
}
