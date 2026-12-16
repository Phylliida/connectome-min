//! The files of the sessions' workspaces, at their own paths: a link a model writes to
//! /home/me/project/README.md:271 opens that file, at that line, and an HTML file opens as a page,
//! with what it loads beside it. Only a file in some session's workspace (links resolved) is served;
//! any other path is not found, whether it exists or not. A folder lists what's in it.
//!
//! Each file comes sandboxed (Content-Security-Policy: sandbox, without allow-same-origin): its
//! scripts run, but in an origin of their own, so a page a model wrote can't use this server's API as
//! the page can (approving calls, turning the guard off), since a request from it carries no
//! x-connectome header without a CORS preflight, which this server never answers.

use crate::{work::Setup, App};
use connectome::{json::Json, store::Session};
use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use std::{fs::File, io::{self, Read, Write}, path::{Path, PathBuf}};

/// A file's line view (:N) holds at most this many bytes; a bigger one comes as it is.
const VIEWED: u64 = 8 << 20;

/// What a link's path keeps of itself, percent-encoded: its slashes and the characters a path holds.
const KEPT: &AsciiSet = &NON_ALPHANUMERIC.remove(b'/').remove(b'.').remove(b'-').remove(b'_').remove(b'~');

/// Every file served is a page of its own origin, its scripts unable to reach this server's API.
const SANDBOX: &str = "sandbox allow-scripts allow-forms allow-popups allow-modals allow-downloads";

/// GET of `path` (as the request has it, percent-encoded), with its `query`: the file or folder, if
/// it's in a session's workspace. A path ending :N (and :N:M) whose file has no such name is that
/// file at line N, which the line view shows (?line=N, scrolled to it).
pub fn serve(app: &App, path: &str, query: &str, stream: &mut dyn Write) -> io::Result<()> {
    serve_with(path, query, stream, |file| within(app, file))
}

/// Chat links keep the session name, not a copy of the workspace at render time. Resolve them on
/// each request, including a previously rendered link clicked in another tab. A leading slash in
/// Markdown can also denote a real absolute path already served at its own URL (paths, not files).
pub fn workspace(app: &App, name: &str, mode: &str, path: &str, query: &str, stream: &mut dyn Write) -> io::Result<()> {
    let prefix = format!("/api/s/{name}/{mode}/");
    let Ok(profile) = app.profile(name) else { return refuse(stream, "404 Not Found", "no such session") };
    let root = profile.workspace.and_then(|w| w.canonicalize().ok());
    serve_with(path, query, stream, |url| {
        let child = url.strip_prefix(&prefix)?;
        if Path::new(child).components().any(|c| !matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) {
            return None;
        }
        let local = root.as_ref().and_then(|base| base.join(child).canonicalize().ok().filter(|p| p.starts_with(base)));
        local.or_else(|| if mode == "paths" { within(app, &format!("/{child}")) } else { None })
    })
}

fn serve_with(path: &str, query: &str, stream: &mut dyn Write, resolve: impl Fn(&str) -> Option<PathBuf>) -> io::Result<()> {
    let asked = percent_decode_str(path).decode_utf8_lossy().into_owned();
    let line_at = |p: &str| p.rsplit_once(':').and_then(|(file, n)| Some((file.to_string(), n.parse::<u64>().ok()?)));
    let (file, line) = match line_at(&asked) {
        Some(_) if resolve(&asked).is_some() => (asked.clone(), None),
        Some((rest, n)) => match line_at(&rest) { // file:N:M, a column after the line
            Some((file, line)) if resolve(&rest).is_none() => (file, Some(line)),
            _ => (rest, Some(n)),
        },
        None => (asked.clone(), None),
    };
    let Some(real) = resolve(&file) else { return refuse(stream, "404 Not Found", "not a file in any session's workspace") };
    if let Some(n) = line {
        let to = format!("{}?line={n}#L{n}", utf8_percent_encode(&file, KEPT));
        return stream.write_all(format!("HTTP/1.1 302 Found\r\nlocation: {to}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").as_bytes());
    }
    if real.is_dir() {
        return page(stream, &listing(&file, &real));
    }
    if !real.is_file() { return refuse(stream, "404 Not Found", "not a regular file") }
    let shown = query.split('&').find_map(|kv| kv.strip_prefix("line=")).and_then(|n| n.parse::<u64>().ok());
    let size = std::fs::metadata(&real).map_or(0, |m| m.len());
    if let Some(n) = shown && size <= VIEWED && let Ok(text) = std::fs::read_to_string(&real) {
        return page(stream, &lines(&file, &text, n));
    }
    let mut f = File::open(&real)?;
    let kind = kind(&real, &mut f)?;
    stream.write_all(head("200 OK", &kind, Some(size)).as_bytes())?;
    io::copy(&mut f, stream).map(drop)
}

/// Reopen only a successful call's original file, with the current sandbox and image settings.
/// The request never supplies a file path. A change of contents or permissions is a missing preview.
pub fn preview(app: &App, name: &str, s: &Session, message: u64, block: usize, stream: &mut dyn Write) -> io::Result<()> {
    let missing = |out: &mut dyn Write| refuse(out, "404 Not Found", "no image in this result");
    if message >= s.count("messages") { return missing(stream) }
    let record = s.read("messages", message);
    let result = &record["content"][block];
    if result.kind() != "tool_result" || result["isError"] == true { return missing(stream) }
    let Some(part) = result["content"].arr().iter().find(|p| p.kind() == "image" && p["source"].kind() == "file")
        else { return missing(stream) };
    let Some((kind, bytes)) = Setup::new(app, name).ok().and_then(|setup| setup.llm.images.original(&part["source"]))
        else { return missing(stream) };
    stream.write_all(head("200 OK", kind, Some(bytes.len() as u64)).as_bytes())?;
    stream.write_all(&bytes)
}

/// The file at `path`, resolved, if it's in a session's workspace (resolved too).
fn within(app: &App, path: &str) -> Option<PathBuf> {
    let real = Path::new(path).canonicalize().ok()?;
    let workspaces = app.profiles().into_iter().filter_map(|(_, s)| s.workspace?.canonicalize().ok());
    workspaces.into_iter().any(|w| real.starts_with(&w)).then_some(real)
}

fn head(status: &str, kind: &str, length: Option<u64>) -> String {
    let length = length.map_or(String::new(), |n| format!("content-length: {n}\r\n"));
    let cache = if kind.starts_with("image/") { "no-store" } else { "no-cache" };
    format!("HTTP/1.1 {status}\r\ncontent-type: {kind}\r\n{length}content-security-policy: {SANDBOX}\r\nx-content-type-options: nosniff\r\ncache-control: {cache}\r\nconnection: close\r\n\r\n")
}

fn page(stream: &mut dyn Write, html: &str) -> io::Result<()> {
    stream.write_all(head("200 OK", "text/html; charset=utf-8", Some(html.len() as u64)).as_bytes())?;
    stream.write_all(html.as_bytes())
}

fn refuse(stream: &mut dyn Write, status: &str, why: &str) -> io::Result<()> {
    stream.write_all(head(status, "text/plain; charset=utf-8", Some(why.len() as u64)).as_bytes())?;
    stream.write_all(why.as_bytes())
}

/// A file's type, by its extension, else text if its start holds no NUL.
fn kind(path: &Path, f: &mut File) -> io::Result<String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let known = match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "pdf" => "application/pdf",
        "wasm" => "application/wasm",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        "woff2" => "font/woff2",
        _ => "",
    };
    if !known.is_empty() { return Ok(known.into()) }
    let mut start = [0; 8192];
    let n = f.read(&mut start)?;
    std::io::Seek::rewind(f)?;
    Ok(if start[..n].contains(&0) { "application/octet-stream" } else { "text/plain; charset=utf-8" }.into())
}

fn escape(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;") }

const STYLE: &str = "body{font:13px ui-monospace,monospace;margin:0;background:#fff;color:#222}h1{font-size:14px;margin:0;padding:10px 12px;border-bottom:1px solid #ddd;position:sticky;top:0;background:#fafafa}\
    a{color:#06c;text-decoration:none}a:hover{text-decoration:underline}ul{list-style:none;margin:0;padding:8px 12px}li{padding:2px 0}\
    table{border-collapse:collapse}td{padding:0 10px;white-space:pre-wrap;vertical-align:top}td.n{color:#999;text-align:right;user-select:none}td.n a{color:inherit}tr.at{background:#fff3b0}:target{background:#fff3b0}";

/// A file's text, each line numbered and anchored (#LN), line `at` marked.
fn lines(path: &str, text: &str, at: u64) -> String {
    let rows: String = text.lines().zip(1..).map(|(l, n)| format!("<tr id=\"L{n}\"{}><td class=\"n\"><a href=\"#L{n}\">{n}</a></td><td>{}</td></tr>", if n == at { " class=\"at\"" } else { "" }, escape(l))).collect();
    let raw = utf8_percent_encode(path, KEPT);
    format!("<!doctype html><meta charset=utf-8><title>{t}:{at}</title><style>{STYLE}</style><h1>{t}:{at} · <a href=\"{raw}\">raw</a></h1><table>{rows}</table>", t = escape(path))
}

/// A folder's entries, folders first, each a link.
fn listing(path: &str, real: &Path) -> String {
    let mut entries: Vec<(bool, String)> = std::fs::read_dir(real).into_iter().flatten().flatten()
        .filter_map(|e| Some((e.path().is_dir(), e.file_name().into_string().ok()?))).collect();
    entries.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let base = path.trim_end_matches('/');
    let parent = Path::new(base).parent().map(|p| format!("<li><a href=\"{}\">..</a></li>", utf8_percent_encode(&p.to_string_lossy(), KEPT))).unwrap_or_default();
    let items: String = entries.iter().map(|(dir, name)| {
        let href = utf8_percent_encode(&format!("{base}/{name}"), KEPT).to_string();
        format!("<li><a href=\"{href}\">{}{}</a></li>", escape(name), if *dir { "/" } else { "" })
    }).collect();
    format!("<!doctype html><meta charset=utf-8><title>{t}</title><style>{STYLE}</style><h1>{t}</h1><ul>{parent}{items}</ul>", t = escape(base))
}
