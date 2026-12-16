//! A session as one file, to carry it to another server: exported (GET /api/s/NAME/export) and imported
//! (POST /api/import). The file is JSON lines, written and read a line at a time, never held whole:
//! first a head, {connectome_session: 1, name, settings, draft?, crontab?}, the session's settings, the
//! message being written to it and its schedule; then each of its logs, a line {file, records: N} and
//! its N records as the session reads them. A fork's records come whole, those it shares with its
//! parents too, so the file is a session of its own. What ties a session to this server stays behind:
//! imported, it has no partner, Claude Code's session (which Claude Code keeps on this computer), nor
//! channels or boards this server hasn't; its jobs, uploads and workspace are where they were.

use crate::{api::named, tools::image, settings::{self, SessionSettings}, App};
use connectome::{json::{self, Value}, obj, store::Session};
use std::{collections::BTreeSet, fs, io::{self, BufRead, Write}, path::Path};

/// What the head says the file is, and its format's version.
const KIND: &str = "connectome_session";
const VERSION: u64 = 1;

/// Session `name` written to `out` as the file it's exported as, its logs as they are now.
pub fn write(app: &App, name: &str, out: &mut dyn Write) -> io::Result<()> {
    let s = app.session(name);
    let settings = json::parse(&fs::read(app.profile_path(name)).unwrap_or_default()).unwrap_or(Value::Null);
    let draft: Option<String> = settings::read(&app.draft_path(name)).ok();
    let crontab = fs::read_to_string(app.crontab_path(name)).ok();
    let head = obj! {KIND => VERSION, "name" => name, "settings" => settings, "draft" => draft, "crontab" => crontab};
    writeln!(out, "{}", json::to_string(&connectome::json::sparse(head)))?;
    for file in logs(&s) {
        let n = s.count(&file);
        if n == 0 { continue }
        writeln!(out, "{}", json::to_string(&obj! {"file" => file.as_str(), "records" => n}))?;
        for mut record in s.span(&file, 0, n - 1) {
            image::redact(&mut record); // older sessions may still have embedded images
            writeln!(out, "{}", json::to_string(&record))?;
        }
    }
    out.flush()
}

/// The logs a session reads: those of its own folder and its parents'.
fn logs(s: &Session) -> BTreeSet<String> {
    let files = s.lineage().into_iter().flat_map(|dir| fs::read_dir(dir).into_iter().flatten().flatten());
    files.filter_map(|f| f.file_name().into_string().ok()?.strip_suffix(".jsonl").map(str::to_string)).filter(|f| log_name(f)).collect()
}

/// A log's name as a file can give it: lowercase letters, digits and _, not starting with a digit.
fn log_name(file: &str) -> bool {
    file.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && file.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// What imports left behind when the server stopped mid-way (`.import-*` folders, which only an import
/// running writes), removed as the server starts.
pub fn sweep(root: &Path) {
    for left in fs::read_dir(root).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(".import-")) {
        let _ = fs::remove_dir_all(left.path());
    }
}

/// A session made from an exported file read from `from`, named `wanted` if given, else as it was
/// exported, or, that name taken, NAME-2 and so on: its name. It's made in a hidden folder and moved
/// into place whole, so a file that's cut short or wrong leaves nothing behind.
pub fn import(app: &App, wanted: Option<&str>, from: &mut dyn BufRead) -> Result<String, String> {
    let made = app.root.join(format!(".import-{}-{:?}", std::process::id(), std::thread::current().id()));
    fs::create_dir(&made).map_err(|e| format!("can't make {}: {e}", made.display()))?;
    let read = read_into(app, &made, from);
    let placed = read.and_then(|head| place(app, &made, wanted, head));
    if placed.is_err() { let _ = fs::remove_dir_all(&made); }
    placed
}

/// The exported file's head and logs, into folder `dir`: its head, once every log is there whole.
fn read_into(app: &App, dir: &Path, from: &mut dyn BufRead) -> Result<Value, String> {
    let mut lines = from.split(b'\n').map(|line| line.map_err(|e| format!("reading the file: {e}")));
    let head = lines.next().ok_or("the file is empty")??;
    let head = json::parse(&head).map_err(|_| "this isn't a session exported from connectome-web: its first line isn't JSON")?;
    match head[KIND].as_u64() {
        Some(VERSION) => {}
        Some(v) => return Err(format!("the file is of version {v} of the export, and this server reads version {VERSION}: update it")),
        None => return Err("this isn't a session exported from connectome-web".into()),
    }
    let mut seen = BTreeSet::new();
    while let Some(line) = lines.next() {
        let line = line?;
        if line.trim_ascii().is_empty() { continue }
        let log = json::parse(&line).map_err(|e| format!("a log's head: {e}"))?;
        let (Some(file), Some(n)) = (log["file"].as_str(), log["records"].as_u64()) else { return Err("a log's head names no file, or no count of records".into()) };
        if !log_name(file) || !seen.insert(file.to_string()) {
            return Err(format!("the log {file:?} can't be imported: its name is wrong, or it comes twice"));
        }
        let mut out = io::BufWriter::new(fs::File::create(dir.join(format!("{file}.jsonl"))).map_err(|e| format!("can't write {file}: {e}"))?);
        for id in 0..n {
            let record = lines.next().ok_or(format!("the file ends {id} records into {file}'s {n}: it was cut short"))??;
            let mut value = json::parse(&record).ok().filter(|r| r["id"].as_u64() == Some(id))
                .ok_or_else(|| format!("{file}'s record {id} isn't one: the file was changed or cut short"))?;
            let record = if image::redact(&mut value) { json::to_string(&value).into_bytes() } else { record };
            out.write_all(&record).and_then(|()| out.write_all(b"\n")).map_err(|e| format!("can't write {file}: {e}"))?;
        }
        out.flush().map_err(|e| format!("can't write {file}: {e}"))?;
    }
    let mut own: SessionSettings = serde_json::from_value(head["settings"].clone()).map_err(|e| format!("the session's settings: {e}"))?;
    // what ties it to the server it came from: its partner, Claude Code's session, and the channels and boards this one hasn't
    (own.companion, own.accompanies, own.auto, own.claude_session) = (None, None, false, None);
    own.channels.retain(|c, _| app.channel_exists(c));
    own.boards.retain(|b| app.board_exists(b));
    settings::write(&dir.join("session_settings.json"), &own)?;
    if let Some(draft) = head["draft"].as_str() {
        settings::write(&dir.join("draft.json"), &draft.to_string())?;
    }
    Ok(head)
}

/// The imported session moved from folder `made` to its name, and its schedule beside it: its name.
fn place(app: &App, made: &Path, wanted: Option<&str>, head: Value) -> Result<String, String> {
    let base = wanted.or(head["name"].as_str()).filter(|n| named(n)).ok_or("the session needs a name of letters, digits, - and _")?;
    let mut n = 1;
    let name = loop {
        let name = if n == 1 { base.to_string() } else { format!("{base}-{n}") };
        // claimed by making its folder, which no other import or session can then take (an empty folder
        // there, which rename would replace, is someone's); the session moved onto the folder it claimed
        match fs::create_dir(app.root.join(&name)) {
            Ok(()) => match fs::rename(made, app.root.join(&name)) {
                Ok(()) => break name,
                Err(e) => {
                    let _ = fs::remove_dir(app.root.join(&name));
                    return Err(format!("can't put the session in place: {e}"));
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => n += 1,
            Err(e) => return Err(format!("can't put the session in place: {e}")),
        }
    };
    if let Some(crontab) = head["crontab"].as_str() {
        let at = app.crontab_path(&name);
        let written = at.parent().map_or(Ok(()), fs::create_dir_all).and_then(|()| fs::write(&at, crontab));
        if let Err(e) = written { eprintln!("{name}: its imported schedule wasn't written: {e}") }
    }
    Ok(name)
}
