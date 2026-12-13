//! Schedules: messages a session sends itself at times it chooses, kept in a file it edits with the
//! tools it has, so there's no tool for them. A session with `schedule` on has ROOT/.schedules/NAME/,
//! bound read-write into its sandbox, whose `crontab` says when, a line each:
//!
//!   */30 9-17 * * 1-5  check the CI dashboard     (minute hour day month weekday, as cron reads them)
//!   @every 2h          look at the training run   (s, m, h or d)
//!   @at 2026-12-08T09:00  remind the user         (once, local time)
//!
//! At each time the line's message comes to the session from `cron`, the way a channel's post comes:
//! between the steps of a turn running, or in a turn of its own. A line fires at most once every
//! `gap` (5 min; --schedule-gap), and a time missed while the server was down fires once, as it comes
//! back. What fired is logged in the session's own directory (ROOT/NAME/fired.jsonl: {line, at}),
//! which the sandbox can't write; a line is known by its text, so an edited line is a new one.
//!
//! The hub keeps when each line fires next and waits for the soonest (Schedules::deadline), so nothing
//! polls: a thread blocked on inotify tells it when a crontab changes, whoever changed it (the session,
//! the page, or the user's editor), and it reads that file again, telling the session the lines it
//! can't read.

use crate::{companion::Heard, hub::Routed, App};
use connectome::{json::Value, obj};
use std::{collections::{BTreeMap, HashMap}, ffi::CString, panic::AssertUnwindSafe, os::unix::ffi::OsStrExt, path::PathBuf, sync::mpsc::Sender, time::{SystemTime, UNIX_EPOCH}};

/// Who a schedule's messages come from.
pub const FROM: &str = "cron";

/// Seconds since 1970.
pub fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

impl App {
    fn schedules_path(&self) -> PathBuf { self.root.join(".schedules") }

    /// Session `name`'s schedule's directory, which its sandbox binds read-write.
    pub fn schedule_dir(&self, name: &str) -> PathBuf { self.schedules_path().join(name) }

    pub(crate) fn crontab_path(&self, name: &str) -> PathBuf { self.schedule_dir(name).join("crontab") }
}

/// When a line fires: cron's five fields, every so many seconds, or once.
#[derive(Debug, PartialEq)]
enum When { Cron(Cron), Every(u64), At(u64) }

/// A line of a crontab: its text (which names it), when, and its message.
#[derive(Debug)]
struct Line { text: String, when: When, message: String }

/// Cron's fields as bit sets: minute 0-59, hour 0-23, day 1-31, month 1-12, weekday 0-6 (Sunday 0);
/// whether the day and the weekday were `*`, since cron fires on either when both are restricted.
#[derive(Debug, PartialEq)]
struct Cron { minute: u64, hour: u64, day: u64, month: u64, weekday: u64, any_day: bool, any_weekday: bool }

/// A crontab read: its lines, and why each line it can't read can't be read, by its number (from 1).
fn read(text: &str) -> (Vec<Line>, Vec<String>) {
    let (mut lines, mut errors) = (vec![], vec![]);
    for (n, raw) in text.lines().enumerate() {
        let text = raw.trim();
        if text.is_empty() || text.starts_with('#') { continue }
        match line(text) {
            Ok(line) => lines.push(line),
            Err(why) => errors.push(format!("line {}, {text:?}: {why}", n + 1)),
        }
    }
    (lines, errors)
}

fn line(text: &str) -> Result<Line, String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let (when, rest) = match words[0] {
        "@every" => (When::Every(every(words.get(1).ok_or("@every needs how often, say 30m")?)?), 2),
        "@at" => (When::At(at(words.get(1).ok_or("@at needs when, say 2026-12-08T09:00")?)?), 2),
        _ if words.len() >= 5 => (When::Cron(cron(&words[..5])?), 5),
        _ => return Err("a line is five cron fields, @every or @at, then its message".into()),
    };
    let message = words[rest..].join(" ");
    if message.is_empty() { return Err("no message after when".into()) }
    Ok(Line { text: text.to_string(), when, message })
}

/// `30m` and the like, in seconds.
fn every(s: &str) -> Result<u64, String> {
    let (n, unit) = s.split_at(s.len().saturating_sub(1));
    let n: u64 = n.parse().map_err(|_| format!("{s}: how often is a number and s, m, h or d"))?;
    let unit = match unit { "s" => 1, "m" => 60, "h" => 3600, "d" => 86_400, _ => return Err(format!("{s}: the unit is s, m, h or d")) };
    if n == 0 { return Err("@every 0 is never".into()) }
    Ok(n * unit)
}

/// A local time, `2026-12-08T09:00` (seconds optional), in seconds since 1970.
fn at(s: &str) -> Result<u64, String> {
    let bad = || format!("{s}: say when as 2026-12-08T09:00");
    let (date, time) = s.split_once('T').ok_or_else(bad)?;
    let d: Vec<i32> = date.split('-').map(str::parse).collect::<Result<_, _>>().map_err(|_| bad())?;
    let t: Vec<i32> = time.split(':').map(str::parse).collect::<Result<_, _>>().map_err(|_| bad())?;
    let ([year, month, day], [hour, minute, rest @ ..]) = (d.as_slice(), t.as_slice()) else { return Err(bad()) };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    (tm.tm_year, tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, tm.tm_isdst) = (year - 1900, month - 1, *day, *hour, *minute, rest.first().copied().unwrap_or(0), -1);
    let t = unsafe { libc::mktime(&mut tm) };
    if t < 0 { Err(bad()) } else { Ok(t as u64) }
}

fn cron(fields: &[&str]) -> Result<Cron, String> {
    let set = |field: &str, low: u64, high: u64, what: &str| -> Result<u64, String> {
        let mut bits = 0u64;
        for part in field.split(',') {
            let (range, step) = match part.split_once('/') {
                Some((range, step)) => (range, step.parse::<u64>().ok().filter(|&s| s > 0).ok_or(format!("{what} {part}: a step is a number"))?),
                None => (part, 1),
            };
            let (from, to) = match range {
                "*" => (low, high),
                _ => {
                    let number = |n: &str| n.parse::<u64>().ok().filter(|n| (low..=high).contains(n)).ok_or(format!("{what} {part}: a number from {low} to {high}"));
                    match range.split_once('-') {
                        Some((a, b)) => (number(a)?, number(b)?),
                        None if step > 1 => (number(range)?, high),
                        None => (number(range)?, number(range)?),
                    }
                }
            };
            for n in (from..=to).step_by(step as usize) { bits |= 1 << n }
        }
        Ok(bits)
    };
    let weekday = set(fields[4], 0, 7, "weekday")?;
    Ok(Cron {
        minute: set(fields[0], 0, 59, "minute")?, hour: set(fields[1], 0, 23, "hour")?, day: set(fields[2], 1, 31, "day")?,
        month: set(fields[3], 1, 12, "month")?, weekday: (weekday | weekday >> 7) & 0x7f, // 7 is Sunday too
        any_day: fields[2] == "*", any_weekday: fields[4] == "*",
    })
}

/// A time's local fields.
fn local(t: u64) -> libc::tm {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&(t as libc::time_t), &mut tm) };
    tm
}

/// Local fields made a time again, out-of-range ones carried (the 32nd day is the next month's 1st).
fn made(mut tm: libc::tm) -> u64 {
    tm.tm_isdst = -1;
    unsafe { libc::mktime(&mut tm) as u64 }
}

impl Cron {
    /// The first minute after `t` it fires in, within four years.
    fn after(&self, t: u64) -> Option<u64> {
        let has = |bits: u64, n: i32| bits >> n & 1 == 1;
        let mut t = t - t % 60 + 60;
        let end = t + 4 * 366 * 86_400;
        while t < end {
            let tm = local(t);
            let day = match (self.any_day, self.any_weekday) {
                (false, false) => has(self.day, tm.tm_mday) || has(self.weekday, tm.tm_wday),
                _ => has(self.day, tm.tm_mday) && has(self.weekday, tm.tm_wday),
            };
            t = if !has(self.month, tm.tm_mon + 1) || !day {
                made(libc::tm { tm_mday: tm.tm_mday + 1, tm_hour: 0, tm_min: 0, tm_sec: 0, ..tm })
            } else if !has(self.hour, tm.tm_hour) {
                made(libc::tm { tm_hour: tm.tm_hour + 1, tm_min: 0, tm_sec: 0, ..tm })
            } else if !has(self.minute, tm.tm_min) {
                t + 60
            } else {
                return Some(t);
            };
        }
        None
    }
}

impl When {
    /// When it fires next, counting from `since` (when it last fired, or was first seen).
    fn after(&self, since: u64) -> Option<u64> {
        match self {
            When::Cron(cron) => cron.after(since),
            When::Every(every) => Some(since + every),
            When::At(at) => (*at > since).then_some(*at),
        }
    }
}

/// A session's schedule as the hub keeps it: its lines, when each first came (an anchor for those
/// that haven't fired), the errors it was last told, and when each line fires next.
#[derive(Default)]
struct Schedule { lines: Vec<Line>, seen: HashMap<String, u64>, told: Vec<String>, next: BTreeMap<String, u64> }

/// Every session's schedule.
pub struct Schedules { gap: u64, all: HashMap<String, Schedule> }

impl Schedules {
    /// Every session's with schedules on, as their crontabs and logs have them; lines due while the
    /// server was down fire at once, once.
    pub fn new(app: &App, gap: u64) -> Schedules {
        let mut schedules = Schedules { gap, all: HashMap::new() };
        for (name, s) in app.profiles() {
            if s.schedule { schedules.changed(app, &name); }
        }
        schedules
    }

    /// Session `name`'s crontab read again (or its schedule dropped, if it's off): what to tell it,
    /// the lines it can't read, if they're news.
    pub fn changed(&mut self, app: &App, name: &str) -> Option<Heard> {
        if !app.profile(name).is_ok_and(|s| s.schedule) {
            self.all.remove(name);
            return None;
        }
        let text = std::fs::read_to_string(app.crontab_path(name)).unwrap_or_default();
        let (lines, errors) = read(&text);
        let fired = last_fired(app, name);
        let (gap, now) = (self.gap, now());
        let schedule = self.all.entry(name.to_string()).or_default();
        schedule.seen.retain(|text, _| lines.iter().any(|l| &l.text == text));
        schedule.next = lines.iter().filter_map(|l| {
            let since = *fired.get(&l.text).unwrap_or_else(|| schedule.seen.entry(l.text.clone()).or_insert(now));
            let floor = fired.get(&l.text).map_or(0, |last| last + gap);
            l.when.after(since).map(|at| (l.text.clone(), at.max(floor)))
        }).collect();
        schedule.lines = lines;
        if errors == schedule.told { return None }
        schedule.told = errors.clone();
        (!errors.is_empty()).then(|| Heard { from: FROM.into(), text: format!("Your crontab, {}, has lines that can't be read, which don't fire:\n\n{}",
            app.crontab_path(name).display(), errors.join("\n")) })
    }

    /// When the soonest line fires, if any does.
    pub fn deadline(&self) -> Option<u64> { self.all.values().flat_map(|s| s.next.values()).min().copied() }

    /// The lines due by now fired, each logged and its message for its session, then their next times.
    pub fn due(&mut self, app: &App) -> Vec<(String, Heard)> {
        let now = now();
        let mut told = vec![];
        for (name, schedule) in &mut self.all {
            let due: Vec<String> = schedule.next.iter().filter(|&(_, &at)| at <= now).map(|(text, _)| text.clone()).collect();
            for text in due {
                let Some(line) = schedule.lines.iter().find(|l| l.text == text) else { continue };
                // it fires even if its log can't take the record (a hand edit), so the line still waits its gap
                if std::panic::catch_unwind(AssertUnwindSafe(|| app.session(name).append("fired", obj! {"line" => text.as_str(), "at" => now}))).is_err() {
                    eprintln!("schedules: {name}'s fired.jsonl can't be added to, as the panic above says");
                }
                let when = local(now);
                told.push((name.clone(), Heard { from: FROM.into(), text: format!("{}\n\n(From your crontab at {:02}:{:02}: {text})", line.message, when.tm_hour, when.tm_min) }));
                match line.when.after(now) {
                    Some(at) => schedule.next.insert(text, at.max(now + self.gap)),
                    None => schedule.next.remove(&text),
                };
            }
        }
        told
    }

    /// Session `name`'s schedule for the page: its crontab's text, its lines with when each fires next
    /// (null: never again), and the lines it can't read.
    pub fn shown(&self, app: &App, name: &str) -> Value {
        let text = std::fs::read_to_string(app.crontab_path(name)).unwrap_or_default();
        let (lines, errors) = read(&text);
        let next = self.all.get(name).map(|s| &s.next);
        let lines: Vec<Value> = lines.iter().map(|l| obj! {"line" => l.text.as_str(), "next" => next.and_then(|n| n.get(&l.text).copied())}).collect();
        obj! {"text" => text, "lines" => lines, "errors" => errors}
    }
}

/// When each line of session `name`'s last fired, by its text; none if its log can't be read (a hand
/// edit), so the schedule goes on as if nothing had fired.
fn last_fired(app: &App, name: &str) -> HashMap<String, u64> {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        let s = app.session(name);
        let n = s.count("fired");
        if n == 0 { return HashMap::new() }
        s.span("fired", 0, n - 1).filter_map(|r| Some((r["line"].as_str()?.to_string(), r["at"].as_u64()?))).collect()
    })).unwrap_or_else(|_| {
        eprintln!("schedules: {name}'s fired.jsonl can't be read, as the panic above says; its lines go on as if none had fired");
        HashMap::new()
    })
}

/// What a session's context says of its schedule, if it has one on.
pub fn note(app: &App, name: &str, gap: u64) -> String {
    format!("Your schedule is the file {}, which you can edit: each line `MINUTE HOUR DAY MONTH WEEKDAY message` as cron reads it, `@every 30m message` \
        (s, m, h or d) or `@at 2026-12-08T09:00 message` (once), in local time; # starts a comment. At each time its message comes to you from {FROM}, in a turn \
        of its own if none runs. A line fires at most once every {}.", app.crontab_path(name).display(),
        if gap % 60 == 0 { format!("{} min", gap / 60) } else { format!("{gap} s") })
}

/// Session `name`'s schedule's directory made, so its sandbox can bind it.
pub fn make(app: &App, name: &str) {
    let _ = std::fs::create_dir_all(app.schedule_dir(name));
}

/// The thread that tells the hub when a crontab changes (Routed::Crontab), blocked on inotify till one
/// does: it watches ROOT/.schedules for sessions' directories, and each directory for its crontab
/// written or replaced, an editor's rename too.
pub fn watch(app: &App, hub: Sender<Routed>) {
    let root = app.schedules_path();
    let _ = std::fs::create_dir_all(&root);
    let fd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC) };
    if fd < 0 { return eprintln!("schedules: inotify: {}; a crontab is read again only as its session's settings change", std::io::Error::last_os_error()) }
    let add = |dir: &PathBuf, mask: u32| {
        let path = CString::new(dir.as_os_str().as_bytes()).expect("a path");
        unsafe { libc::inotify_add_watch(fd, path.as_ptr(), mask) }
    };
    const FILES: u32 = libc::IN_CLOSE_WRITE | libc::IN_MOVED_TO | libc::IN_DELETE | libc::IN_MOVED_FROM;
    let top = add(&root, libc::IN_CREATE | libc::IN_MOVED_TO | libc::IN_ONLYDIR);
    let mut dirs: HashMap<i32, String> = HashMap::new();
    let watch_dir = |name: String, dirs: &mut HashMap<i32, String>| {
        let wd = add(&root.join(&name), FILES);
        if wd >= 0 { dirs.insert(wd, name); }
    };
    for entry in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        if let Ok(name) = entry.file_name().into_string() { watch_dir(name, &mut dirs) }
    }
    let mut buf = [0u8; 16 << 10];
    loop {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 { return eprintln!("schedules: reading inotify: {}", std::io::Error::last_os_error()) }
        let mut at = 0;
        while at < n as usize {
            let event: libc::inotify_event = unsafe { std::ptr::read_unaligned(buf[at..].as_ptr().cast()) };
            let named = &buf[at + size_of::<libc::inotify_event>()..][..event.len as usize];
            let file = String::from_utf8_lossy(named.split(|&b| b == 0).next().unwrap_or(&[])).into_owned();
            at += size_of::<libc::inotify_event>() + event.len as usize;
            let session = if event.wd == top {
                watch_dir(file.clone(), &mut dirs); // a session's directory, new: a crontab may be in it already
                Some(file)
            } else {
                dirs.get(&event.wd).filter(|_| file == "crontab").cloned()
            };
            if let Some(name) = session && hub.send(Routed::Crontab(name)).is_err() { return }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crontabs_are_read_line_by_line() {
        let (lines, errors) = read("# a comment\n\n*/15 9-17 * * 1-5 check the dashboard\n@every 2h look\n@at 2026-12-08T09:00 once\n61 * * * * no\n@every 3x no\n* * * * *\nfoo bar");
        assert_eq!(lines.iter().map(|l| l.message.as_str()).collect::<Vec<_>>(), ["check the dashboard", "look", "once"]);
        assert_eq!(lines[1].when, When::Every(7200));
        let When::Cron(cron) = &lines[0].when else { panic!("cron") };
        assert_eq!((cron.minute, cron.hour, cron.weekday), (1 | 1 << 15 | 1 << 30 | 1 << 45, (9..=17).map(|h| 1 << h).sum(), 0b111110));
        assert_eq!(errors.len(), 4, "{errors:?}");
        assert!(errors[0].starts_with("line 6") && errors[0].contains("a number from 0 to 59"), "{errors:?}");
    }

    #[test]
    fn cron_finds_its_next_minute_in_local_time() {
        let start = now();
        let When::Cron(cron) = line("30 9 * * * x").unwrap().when else { panic!("cron") };
        let next = cron.after(start).unwrap();
        let tm = local(next);
        assert!((tm.tm_hour, tm.tm_min, tm.tm_sec) == (9, 30, 0) && next > start && next - start <= 25 * 3600, "{next} after {start}");
        assert_eq!(cron.after(next), Some(made(libc::tm { tm_mday: tm.tm_mday + 1, ..tm }))); // the day after
        let When::Cron(sundays) = line("0 0 * * 7 x").unwrap().when else { panic!("cron") };
        assert_eq!(local(sundays.after(start).unwrap()).tm_wday, 0);
        let When::Cron(either) = line("0 12 1 * 3 x").unwrap().when else { panic!("cron") }; // the 1st, or a Wednesday
        let tm = local(either.after(start).unwrap());
        assert!(tm.tm_mday == 1 || tm.tm_wday == 3);
        assert_eq!(When::At(start + 5).after(start), Some(start + 5));
        assert_eq!(When::At(start).after(start), None); // once, then never again
    }
}
