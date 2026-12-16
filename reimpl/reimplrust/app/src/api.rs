//! The server: the page, its libraries and its API, one HTTP/1.1 request per connection, each on a
//! thread of its own. Only this server's own page gets an answer: a request must name this server as
//! its Host (another site's page reaching it through a DNS name it controls doesn't), and a POST must
//! carry an x-connectome header (another site's page can't send one without a CORS preflight, which
//! this server never approves), since a POST can change where the key goes.

use crate::{activity, files, boards, export, channels::{self, Post}, claude::{self, Limits}, claude_mcp, companion, costs::{self, Compile, Fold, Spent}, gateway, hub::{Event, Job, Msg, Queued, Routed}, settings::{self, Formed, SessionSettings}, transcription, work::Setup, App};
use connectome::{config::Config, json::{self, sparse, Json, Value}, memory::Recorded, obj, planner::chunks, store::Session};
use serde::{Serialize, Serializer};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, net::TcpStream, path::Path, sync::mpsc::{channel, RecvTimeoutError}, time::Duration};
use std::{any::Any, panic::{catch_unwind, AssertUnwindSafe}};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};

const PAGE: &str = include_str!("ui.html");

/// The page's libraries, as published (vendor/): Preact, which draws the page from what it shows, and
/// htm, its templates; marked, which turns the assistant's markdown into HTML, DOMPurify, which cleans
/// that HTML, KaTeX, which sets its math, jsdiff, which finds the lines an edit changes, and
/// highlight.js, which colors code; with KaTeX's stylesheet and the fonts it names (fonts/NAME.woff2).
const LIBS: &str = concat!(
    include_str!("../vendor/preact/preact.min.umd.js"), "\n;", include_str!("../vendor/htm/htm.umd.js"), "\n;",
    include_str!("../vendor/marked.umd.js"), "\n;", include_str!("../vendor/purify.min.js"), "\n;", include_str!("../vendor/katex/katex.min.js"),
    "\n;", include_str!("../vendor/diff/diff.min.js"), "\n;", include_str!("../vendor/highlight/highlight.min.js"),
);
const KATEX_CSS: &str = include_str!("../vendor/katex/katex.min.css");
static FONTS: include_dir::Dir = include_dir::include_dir!("$CARGO_MANIFEST_DIR/vendor/katex/fonts");

/// The largest request body: a message pasted whole; or, to the gateway, Claude Code's whole
/// conversation, which its requests carry each time until the gateway folds it (claude_fold.rs), its
/// screenshots and pasted files with it.
const BODY_LIMIT: u64 = 32 << 20;
const GATEWAY_BODY_LIMIT: u64 = 1 << 30;

/// The largest file uploaded into a session's workspace (upload), written as it comes, never held whole.
const UPLOAD_LIMIT: u64 = 512 << 20;

/// The largest session imported (export.rs), read as it comes, never held whole.
const IMPORT_LIMIT: u64 = 4 << 30;

/// How long a page may keep a write waiting before it's left behind.
const PAGE_WAIT: Duration = Duration::from_secs(30);

/// How long a page following a session goes without a line before it gets a blank one, which keeps
/// the connection open and finds a page that has gone.
const HEARTBEAT: Duration = Duration::from_secs(5);

/// A route's answer: the JSON to answer with, or None once the route has answered, streaming.
type Route = Result<Option<Value>, String>;

/// A request's numeric query parameters.
type Query<'a> = HashMap<&'a str, u64>;

/// A page's connection: plain TCP (--addr), or TLS over it (--https, https.rs).
pub trait Conn: Read + Write {
    fn tcp(&self) -> &TcpStream;
}

impl Conn for TcpStream {
    fn tcp(&self) -> &TcpStream { self }
}

impl Conn for rustls::StreamOwned<rustls::ServerConnection, TcpStream> {
    fn tcp(&self) -> &TcpStream { &self.sock }
}

pub fn handle(app: &App, mut stream: impl Conn) -> io::Result<()> {
    let mut reader = BufReader::new(&mut stream);
    let mut lines = (&mut reader).lines().map_while(Result::ok);
    let line = lines.next().unwrap_or_default();
    let mut words = line.split_whitespace();
    let (method, target) = (words.next().unwrap_or(""), words.next().unwrap_or("/"));
    let field = |h: String| h.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()));
    let headers: HashMap<String, String> = lines.take_while(|h| !h.is_empty()).filter_map(field).collect();
    let header = |name: &str| headers.get(name).map_or("", String::as_str);
    let length = header("content-length").parse().unwrap_or(0u64);
    let names = |addr: &String| [addr.clone(), format!("localhost:{}", addr.rsplit(':').next().unwrap_or(""))];
    let ours = [Some(&app.addr), app.https.as_ref()].into_iter().flatten().flat_map(names).any(|host| host == header("host")) && (method != "POST" || headers.contains_key("x-connectome"));
    let (path, raw_query) = target.split_once('?').unwrap_or((target, ""));
    if let ("POST", ["api", "s", name, "upload"]) = (method, path.split('/').filter(|p| !p.is_empty()).collect::<Vec<_>>().as_slice()) {
        let mut body = (&mut reader).take(length);
        let saved = match () {
            _ if !ours => Err(("403 Forbidden", "this server answers only its own page".to_string())),
            _ if length > UPLOAD_LIMIT => Err(("413 Content Too Large", format!("an upload takes {} MiB at most", UPLOAD_LIMIT >> 20))),
            _ => upload(app, name, raw_query, length, &mut body).map_err(|why| ("400 Bad Request", why)),
        };
        io::copy(&mut body, &mut io::sink())?; // read whole even when refused, as below
        return match saved {
            Ok(v) => send(&mut stream, "200 OK", "application/json", json::to_string(&v).as_bytes()),
            Err((status, why)) => fail(&mut stream, status, &why),
        };
    }
    if (method, path) == ("POST", "/api/import") { // a session exported from a server, read as it comes
        let mut body = BufReader::new((&mut reader).take(length));
        let wanted = raw_query.split('&').find_map(|kv| kv.strip_prefix("name=")).filter(|n| !n.is_empty());
        let imported = match () {
            _ if !ours => Err(("403 Forbidden", "this server answers only its own page".to_string())),
            _ if length > IMPORT_LIMIT => Err(("413 Content Too Large", format!("an import takes {} GiB at most", IMPORT_LIMIT >> 30))),
            _ => export::import(app, wanted, &mut body).map_err(|why| ("400 Bad Request", why)),
        };
        io::copy(&mut body, &mut io::sink())?;
        return match imported {
            Ok(name) => send(&mut stream, "200 OK", "application/json", json::to_string(&obj! {"name" => name}).as_bytes()),
            Err((status, why)) => fail(&mut stream, status, &why),
        };
    }
    let limit = if target.starts_with("/gateway/") { GATEWAY_BODY_LIMIT } else { BODY_LIMIT };
    let mut raw = vec![];
    (&mut reader).take(length.min(limit)).read_to_end(&mut raw)?;
    // read whole even when refused: a socket closed with a request unread resets, and the refusal can be lost
    io::copy(&mut (&mut reader).take(length.saturating_sub(limit)), &mut io::sink())?;
    if !ours {
        return fail(&mut stream, "403 Forbidden", "this server answers only its own page");
    }
    if length > limit {
        return fail(&mut stream, "413 Content Too Large", &format!("a request's body takes {} MiB at most", limit >> 20));
    }
    if let Some(forwarded) = target.strip_prefix("/gateway/") { // its body goes on unparsed, or as the gateway compiles it
        return gateway::forward(app, method, &format!("/{forwarded}"), &headers, &raw, &mut stream);
    }
    let body = match json::parse(&raw) {
        Ok(body) => body,
        Err(_) if raw.is_empty() => Value::Null,
        Err(e) => return fail(&mut stream, "400 Bad Request", &format!("the request's body: {e}")),
    };
    let query: Query = raw_query.split('&').filter_map(|kv| kv.split_once('=')).filter_map(|(k, v)| Some((k, v.parse().ok()?))).collect();
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    // the page and its files, and Claude Code's MCP server for a session (claude_mcp.rs), answered as they are
    match (method, parts.as_slice()) {
        ("GET", []) => return send(&mut stream, "200 OK", "text/html; charset=utf-8", PAGE.as_bytes()),
        ("GET", ["tiles.js"]) => return send(&mut stream, "200 OK", "text/javascript; charset=utf-8", include_str!("tiles.js").as_bytes()),
        ("GET", ["libs.js"]) => return send(&mut stream, "200 OK", "text/javascript; charset=utf-8", LIBS.as_bytes()),
        ("GET", ["katex.css"]) => return send(&mut stream, "200 OK", "text/css; charset=utf-8", KATEX_CSS.as_bytes()),
        ("GET", ["fonts", font]) if FONTS.get_file(font).is_some() => return send(&mut stream, "200 OK", "font/woff2", FONTS.get_file(font).expect("there").contents()),
        ("POST", ["mcp", name]) if named(name) && app.root.join(name).is_dir() && !claude_mcp::admits(app, name, header("x-connectome-token")) =>
            return fail(&mut stream, "403 Forbidden", "the session's MCP server answers only its own Claude Code (x-connectome-token)"),
        ("POST", ["mcp", name]) if named(name) && app.root.join(name).is_dir() => return match claude_mcp::answer(app, name, &body) {
            Some(answer) => send(&mut stream, "200 OK", "application/json", json::to_string(&answer).as_bytes()),
            None => send(&mut stream, "202 Accepted", "application/json", b""), // a notification
        },
        (_, ["mcp", _]) => return fail(&mut stream, "405 Method Not Allowed", "the session's MCP server takes only POSTs"),
        ("GET", ["api", "s", name, mode @ ("files" | "paths"), ..]) if named(name) =>
            return files::workspace(app, name, mode, path, raw_query, &mut stream),
        // any other path is a file of a session's workspace, at its own path (files.rs)
        ("GET", [first, ..]) if !["api", "gateway", "mcp"].contains(first) => return files::serve(app, path, raw_query, &mut stream),
        _ => {}
    }
    // a route that panics (a session's files the library can't read, as a hand can leave them) fails
    // this request alone, said as its error, unless it had begun to answer
    let reply = catch_unwind(AssertUnwindSafe(|| match (method, parts.as_slice()) {
        ("GET", ["api", "tiles"]) => crate::tiles::layouts(app).map(Some),
        ("POST", ["api", "tiles"]) => app.ask(|reply| Routed::Tiles(body, reply)).map(Some),
        ("POST", ["api", "tiles", "stream"]) => {
            let names: Vec<_> = body["sessions"].arr().iter().filter_map(Value::as_str).collect();
            if names.is_empty() || names.len() > crate::tiles::LIMIT || names.len() != body["sessions"].arr().len()
                || names.iter().collect::<BTreeSet<_>>().len() != names.len() || names.iter().any(|n| !named(n)) {
                return Err(format!("choose 1 to {} distinct sessions", crate::tiles::LIMIT));
            }
            follow(app, &names, None, true, &mut stream)
        }
        ("GET", ["api", "sessions"]) => Ok(Some(sessions(app))),
        ("GET", ["api", "settings"]) => app.settings().map(|all| Some(all.shown())),
        ("POST", ["api", "status"]) => { // each session that isn't settled or seen, and what it's doing; the session the page shows, and one it just left, are seen
            let viewing: Vec<&str> = [&body["viewing"], &body["left"]].into_iter().filter_map(|v| v.as_str()).collect();
            let status = statuses(app, &viewing);
            // Include the keeper's snapshot on request, without another polling loop or changing older pages' replies.
            Ok(Some(if body["jobs"] == true { obj! {"status" => status, "jobs" => crate::jobs::running()?} } else { status }))
        }
        ("POST", ["api", "activity"]) => { // the user did something on a page (activity.rs), in the session it shows, if it shows one
            let shown = body["session"].as_str().filter(|n| named(n)).and_then(|n| app.profile(n).ok());
            activity::ping(&app.root, !shown.is_some_and(|s| s.not_coding)).map(|at| Some(obj! {"at" => at}))
        }
        ("GET", ["api", "activity"]) => { // the stretches worked from `from` to `to` (milliseconds since 1970), here and on the linked harnesses
            let (from, to) = (query.get("from").copied().unwrap_or(0), query.get("to").copied().unwrap_or(u64::MAX));
            let addresses = app.settings().map(|all| all.linked).unwrap_or_default();
            let asked: Vec<_> = std::thread::scope(|scope| { // all at once, so one that doesn't answer holds the rest up only its own while
                let asking: Vec<_> = addresses.iter().map(|a| scope.spawn(|| activity::linked(&app.agent, a, from, to))).collect();
                asking.into_iter().map(|t| t.join().unwrap_or_else(|_| Err("asking it failed".into()))).collect()
            });
            let (mut others, mut missing, mut skewed) = (vec![], vec![], vec![]);
            for (address, answer) in addresses.iter().zip(asked) {
                match answer {
                    Ok((pings, skew)) => {
                        if skew.abs() > activity::SKEW { skewed.push(obj! {"address" => address.as_str(), "ms" => skew}) }
                        others.push(pings);
                    }
                    Err(why) => { missing.push(obj! {"address" => address.as_str(), "why" => why}); others.push(vec![]) }
                }
            }
            let now = activity::ping_time();
            let stretches = activity::between(&app.root, others, from, to, now);
            let kind = |coding: bool| stretches.iter().filter(|s| s.2 == coding).map(|&(a, b, _, whose)| vec![a, b, whose as u64]).collect::<Vec<_>>();
            Ok(Some(obj! {"now" => now, "window" => activity::WINDOW, "harnesses" => addresses, "stretches" => kind(true), "other" => kind(false), "missing" => missing, "skewed" => skewed}))
        }
        ("GET", ["api", "activity", "pings"]) => { // this harness's own pings that can count in [from, to), for a harness it's linked to: never its links'
            let (from, to) = (query.get("from").copied().unwrap_or(0), query.get("to").copied().unwrap_or(u64::MAX));
            let pings: Vec<Value> = activity::own(&app.root, from, to).into_iter().map(|(at, coding)| Value::from(vec![Value::from(at), Value::from(coding)])).collect();
            Ok(Some(obj! {"now" => activity::ping_time(), "pings" => pings}))
        }
        ("POST", ["api", "activity", "linked"]) => app.ask(|reply| Routed::Linked(body.clone(), reply)).map(|all| Some(all.shown())),
        ("GET", ["api", "chatgpt", "usage"]) => crate::plan_usage::report(app).map(Some),
        ("POST", ["api", "settings"]) => app.ask(|reply| Routed::Provide(body.clone(), reply)).map(|all| Some(all.shown())),
        ("POST", ["api", "chatgpt", "share-page"]) => crate::share::fetch_page(&app.agent, body["link"].as_str().unwrap_or("")).map(|html| Some(Value::String(html))),
        ("POST", ["api", "chatgpt", "preview-import"]) => crate::share::preview(&body).map(Some),
        ("POST", ["api", "chatgpt", action]) => crate::chatgpt::route(app, action, &body).map(Some),
        ("POST", ["api", "presets"]) => app.ask(|reply| Routed::Preset(body.clone(), reply)).map(|all| Some(all.shown())),
        ("POST", ["api", "transcription"]) => app.ask(|reply| Routed::Transcription(body.clone(), reply)).map(|all| Some(all.shown())),
        ("POST", ["api", "sandbox"]) => app.ask(|reply| Routed::Sandbox(body.clone(), reply)).map(|all| Some(all.shown())),
        ("POST", ["api", "search"]) => app.ask(|reply| Routed::Search(body.clone(), reply)).map(|all| Some(all.shown())),
        ("POST", ["api", "transcription", "open"]) => transcription::open(app).map(Some),
        ("POST", ["api", "sessions"]) => create(app, &body).map(Some),
        ("POST", ["api", "folders"]) => Ok(Some(Value::from(folders(body["path"].as_str().unwrap_or(""))))),
        ("GET", ["api", "channels"]) => Ok(Some(channels::listing(app))),
        ("POST", ["api", "channels"]) => founded(app, &body).map(Some),
        ("GET", ["api", "boards"]) => Ok(Some(boards::listing(app))),
        ("POST", ["api", "boards"]) => set_up(app, &body).map(Some),
        (_, ["api", "s", name, rest @ ..]) if named(name) && app.root.join(name).is_dir() => session(app, method, name, rest, &body, &query, &mut stream),
        (_, ["api", "s", name, ..]) => Err(format!("no session {name}")),
        (_, ["api", "c", name, rest @ ..]) if named(name) && app.channel_exists(name) => in_channel(app, method, name, rest, &body, &query, &mut stream),
        (_, ["api", "c", name, ..]) => Err(format!("no channel {name}")),
        (_, ["api", "b", name, rest @ ..]) if named(name) && app.board_exists(name) => on_board(app, method, name, rest, &body),
        (_, ["api", "b", name, ..]) => Err(format!("no board {name}")),
        _ => Err("not found".into()),
    })).unwrap_or_else(|why| Err(format!("the session's files can't be read as they are: {}", said(why))));
    match reply {
        Ok(None) => Ok(()),
        Ok(Some(v)) => send(&mut stream, "200 OK", "application/json", json::to_string(&v).as_bytes()),
        Err(e) => fail(&mut stream, "400 Bad Request", &e),
    }
}

/// A file uploaded into session `name`'s workspace, its body `length` bytes: WORKSPACE/uploads/NAME, NAME
/// the query's `name` (its last part only), or, taken, NAME-2 and so on before its extension; answered
/// with {path, bytes}, the path relative to the workspace. One cut short isn't kept.
fn upload(app: &App, name: &str, query: &str, length: u64, body: &mut impl Read) -> Result<Value, String> {
    if !named(name) || !app.root.join(name).is_dir() { return Err(format!("no session {name}")) }
    let workspace = app.profile(name)?.workspace.ok_or("the session has no workspace to upload into: give it one in its settings")?;
    let given = query.split('&').find_map(|kv| kv.strip_prefix("name=")).map(|n| percent_encoding::percent_decode_str(n).decode_utf8_lossy().into_owned()).unwrap_or_default();
    let file_name = Path::new(&given).file_name().and_then(|n| n.to_str()).filter(|n| !n.trim().is_empty()).ok_or("an upload needs a file name")?.to_string();
    let dir = workspace.join("uploads");
    std::fs::create_dir_all(&dir).map_err(|e| format!("can't make {}: {e}", dir.display()))?;
    let (stem, extension) = match file_name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => (stem.to_string(), format!(".{ext}")),
        _ => (file_name.clone(), String::new()),
    };
    let (kept, mut file) = (1..).map(|n| if n == 1 { file_name.clone() } else { format!("{stem}-{n}{extension}") }).find_map(|kept| {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&kept)) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => None,
            opened => Some((kept, opened)),
        }
    }).expect("a free name");
    let path = dir.join(&kept);
    let written = file.as_mut().map_err(|e| e.to_string()).and_then(|f| io::copy(body, f).map_err(|e| e.to_string()));
    match written {
        Ok(n) if n == length => Ok(obj! {"path" => format!("uploads/{kept}"), "bytes" => n}),
        cut => {
            let _ = std::fs::remove_file(&path);
            Err(match cut { Ok(n) => format!("the upload stopped after {n} of its {length} bytes"), Err(e) => format!("can't write {}: {e}", path.display()) })
        }
    }
}

/// A session's routes.
fn session(app: &App, method: &str, name: &str, rest: &[&str], body: &Value, query: &Query, stream: &mut dyn Conn) -> Route {
    let s = app.session(name);
    match (method, rest) {
        ("GET", []) => Ok(Some(state(app, name, &s))),
        ("GET", ["export"]) => { // the session as a file to import elsewhere (export.rs), as it's read
            let head = format!("HTTP/1.1 200 OK\r\ncontent-type: application/jsonl\r\ncontent-disposition: attachment; filename=\"{name}.connectome.jsonl\"\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n");
            if stream.write_all(head.as_bytes()).is_ok() {
                let _ = export::write(app, name, &mut BufWriter::new(&mut *stream));
            }
            Ok(None)
        }
        ("GET", ["image"]) => {
            let id = *query.get("message").ok_or("which message?")?;
            let block = query.get("block").and_then(|&n| usize::try_from(n).ok()).ok_or("which result?")?;
            files::preview(app, name, &s, id, block, stream).map_err(|e| e.to_string())?;
            Ok(None)
        }
        ("GET", ["messages"]) => {
            let (from, messages) = listing(&s, "messages", 200, query);
            let folds = costs::folds(&s, from);
            send_all(stream, messages.map(|m| Shown::of(m, &folds)))
        }
        ("GET", ["layer", n]) => send_all(stream, listing(&s, &format!("layer{n}"), u64::MAX, query).1),
        ("POST", ["fork"]) => {
            let at = body["at"].as_f64().ok_or("fork at which message?")? as u64;
            let fork = body["name"].as_str().filter(|f| named(f)).ok_or("a fork's name")?;
            if at >= s.count("messages") {
                return Err(format!("can't fork {name} at {at}: it has {} messages", s.count("messages")));
            }
            crate::work::fork(app, name, at, fork)?; // at once, whatever its session is doing
            app.hub.send(Routed::Seen(fork.to_string())).expect("the hub runs"); // seen as made, as a new session is
            Ok(Some(state(app, fork, &app.session(fork))))
        }
        ("POST", ["settings"]) => app.ask_session(name, |reply| Msg::Tune(body.clone(), reply)).map(|()| Some(state(app, name, &s))),
        ("GET", ["schedule"]) => Ok(Some(app.ask(|reply| Routed::Schedule(name.into(), reply)))),
        ("POST", ["schedule"]) => { // {text}: the crontab replaced, whole, which the hub then reads again (schedules::watch)
            let text = body["text"].as_str().ok_or("a crontab's text")?;
            crate::schedules::make(app, name);
            let (path, new) = (app.schedule_dir(name).join("crontab"), app.schedule_dir(name).join("crontab.new"));
            std::fs::write(&new, text).and_then(|()| std::fs::rename(&new, &path)).map_err(|e| format!("can't write {}: {e}", path.display()))?;
            Ok(Some(obj! {}))
        }
        ("POST", ["draft"]) => {
            let text = body["text"].as_str().ok_or("a draft's text")?.to_string();
            app.ask(|reply| Routed::Draft(name.into(), text, reply)).map(|()| Some(Value::Null))
        }
        ("POST", [said @ ("say" | "continue")]) => {
            let text = (*said == "say").then(|| body["text"].as_str().unwrap_or("").to_string());
            if text.as_ref().map_or_else(|| s.count("messages") == 0, |text| text.trim().is_empty()) {
                return Err("say something".into());
            }
            app.profile(name)?;
            Ok(Some(obj! {"job" => app.ask_session(name, |job| Msg::Job(Job::Say { text }, job))}))
        }
        ("GET", ["stream"]) => follow(app, &[name], query.get("from").copied(), false, stream),
        ("POST", ["stop"]) => app.ask_session(name, Msg::Stop).map(|()| Some(obj! {})),
        ("POST", ["companion"]) => {
            if claude::command(app, name)?.is_some() {
                return Err(format!("{name} is a Claude Code session, which has no message tool to talk with a companion yet"));
            }
            let companion = body["name"].as_str().filter(|c| named(c)).ok_or("a companion's name is letters, digits, - and _")?;
            let goal = body["goal"].as_str().map(str::trim).filter(|g| !g.is_empty()).ok_or("a companion needs the goal")?;
            companion::make(app, name, companion, goal).map(|()| Some(state(app, name, &s)))
        }
        ("POST", ["auto"]) => {
            if app.ask(|reply| Routed::Auto(name.into(), body["on"] == true, reply))? {
                companion::kick_off(app, name)?;
            }
            Ok(Some(state(app, name, &s)))
        }
        ("POST", ["queued"]) => {   // {id, text}: a queued message changed; {id, cancel: true}: taken back
            let id = body["id"].as_f64().ok_or("which queued message?")? as u64;
            let text = match body["cancel"] == true {
                true => None,
                false => Some(body["text"].as_str().map(str::trim).filter(|t| !t.is_empty()).ok_or("say something")?.to_string()),
            };
            app.ask_session(name, |reply| Msg::Queued { id, text, reply }).map(|()| Some(state(app, name, &s)))
        }
        ("POST", ["approve"]) => {
            let (id, answer) = (body["id"].as_str().unwrap_or("").into(), body["answer"].as_str().unwrap_or("deny").into());
            let given = sparse(obj! {"answers" => body["answers"].clone(), "annotations" => body["annotations"].clone()});   // a question's
            app.ask_session(name, |reply| Msg::Approve { id, answer, given, reply }).map(|()| Some(obj! {}))
        }
        ("POST", ["board"]) => {   // {board}, or {board, leave: true}
            let (board, on) = (body["board"].as_str().ok_or("which board?")?.to_string(), body["leave"] != true);
            app.ask_session(name, |reply| Msg::OnBoard { board, on, reply }).map(|()| Some(state(app, name, &s)))
        }
        ("POST", ["channel"]) => {   // {channel, inputs?, per_day?}, or {channel, leave: true}
            let channel = body["channel"].as_str().ok_or("which channel?")?.to_string();
            let change = if body["leave"] == true { Value::Null } else { obj! {"inputs" => body["inputs"].as_bool(), "per_day" => body["per_day"].as_f64()} };
            app.ask_session(name, |reply| Msg::Member { channel, change, reply }).map(|()| Some(state(app, name, &s)))
        }
        _ => Err("not found".into()),
    }
}

/// A channel's routes: its posts, a page following it, a post of the user's, and its description set
/// (answered with the channels).
fn in_channel(app: &App, method: &str, name: &str, rest: &[&str], body: &Value, query: &Query, stream: &mut dyn Conn) -> Route {
    match (method, rest) {
        ("GET", ["posts"]) => send_all(stream, listing(&app.channel(name), "posts", 200, query).1),
        ("GET", ["stream"]) => watch(app, name, query, stream),
        ("POST", ["post"]) => {
            let text = body["text"].as_str().map(str::trim).filter(|t| !t.is_empty()).ok_or("say something")?.to_string();
            app.ask(|reply| Routed::Post(Post { channel: name.into(), from: None, text }, reply)).map(|posted| Some(posted.post))
        }
        ("POST", ["describe"]) => {
            let description = body["description"].as_str().unwrap_or("").to_string();
            app.ask(|reply| Routed::Describe(name.into(), description, reply)).map(|()| Some(channels::listing(app)))
        }
        _ => Err("not found".into()),
    }
}

/// A board's routes: the board, a task, and a change to either (boards::apply) or the board's
/// description, answered with the board as it is after it.
fn on_board(app: &App, method: &str, name: &str, rest: &[&str], body: &Value) -> Route {
    let change = |change: Value| app.ask(|reply| Routed::Board(name.into(), change, reply)).map(|()| Some(boards::view(app, name)));
    match (method, rest) {
        ("GET", []) => Ok(Some(boards::view(app, name))),
        ("GET", ["t", file]) => boards::task(app, name, &unescaped(file)).map(Some),
        ("POST", ["change"]) => change(body.clone()),
        ("POST", ["describe"]) => change(obj! {"op" => "describe", "description" => body["description"].clone()}),
        _ => Err("not found".into()),
    }
}

/// A URL's path segment, its %XX escapes undone (a task's file a session named may have spaces).
fn unescaped(segment: &str) -> String {
    let (bytes, mut out, mut i) = (segment.as_bytes(), vec![], 0);
    while i < bytes.len() {
        let hex = bytes.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
        match (bytes[i], hex) {
            (b'%', Some(b)) => { out.push(b); i += 3 }
            (b, _) => { out.push(b); i += 1 }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The boards, once the one `v` names is made.
fn set_up(app: &App, v: &Value) -> Result<Value, String> {
    let name = v["name"].as_str().filter(|name| named(name)).ok_or("a board's name is letters, digits, - and _")?;
    boards::make(app, name).map(|()| boards::listing(app))
}

/// The channels, once the one `v` names is made.
fn founded(app: &App, v: &Value) -> Result<Value, String> {
    let name = v["name"].as_str().filter(|name| named(name)).ok_or("a channel's name is letters, digits, - and _")?;
    channels::make(app, name).map(|()| channels::listing(app))
}

/// A session as the page shows it, its settings, if it's new, the preset `v` names (default if none) with
/// the workspace `v` gives.
pub(super) fn create(app: &App, v: &Value) -> Result<Value, String> {
    let name = v["name"].as_str().filter(|name| named(name)).ok_or("a session's name is letters, digits, - and _")?;
    let import = match &v["import_from"] {
        Value::Null => None,
        Value::String(s) => Some(s.trim()).filter(|s| !s.is_empty()),
        _ => return Err("Import from must be a ChatGPT share link.".into()),
    };
    let page = v.get("import_page").filter(|p| !p.is_null());
    if import.is_some() && page.is_some() { return Err("Choose either a share link or a saved page.".into()) }
    let importing = import.is_some() || page.is_some();
    if importing && app.root.join(name).exists() { return Err(format!("Choose a new name. {name} already exists.")) }
    if importing || !app.profile_path(name).exists() {
        let all = app.settings()?;
        let preset_name = v["preset"].as_str().unwrap_or("default");
        let preset = all.presets.get(preset_name).ok_or(format!("no preset {preset_name}"))?;
        let first = preset.tuned(&obj! {"workspace" => v["workspace"].clone()}, Formed { chunked: false, merged: false }, &all)?;
        if importing {
            let messages = match (import, page) {
                (Some(link), _) => crate::share::fetch(&app.agent, link)?,
                (_, Some(page)) => crate::share::saved(page)?,
                _ => unreachable!(),
            };
            crate::share::publish(&app.root, name, &first, &messages)?;
        } else if !app.root.join(name).exists() {
            if let Err(e) = crate::share::publish(&app.root, name, &first, &[]) && !app.profile_path(name).exists() { return Err(e) }
        } else if !app.profile_path(name).exists() {
            settings::write(&app.profile_path(name), &first)?;
        }
    }
    app.hub.send(Routed::Seen(name.to_string())).expect("the hub runs"); // seen as made: what comes of it from now on shows (statuses)
    Ok(state(app, name, &app.session(name)))
}

/// The folders a workspace path being typed can go on to, which the page offers as it's typed: those in
/// the folder up to its last / (a leading ~/ the home folder) whose names start with what follows,
/// hidden ones only once that starts with a dot, each as the path typed reaches it with a / to go on;
/// the first 100 by name.
fn folders(typed: &str) -> Vec<String> {
    let Some((parent, start)) = typed.rsplit_once('/') else { return vec![] };
    let entries = std::fs::read_dir(settings::expand(&format!("{parent}/"))).into_iter().flatten().flatten();
    let mut names: Vec<String> = entries.filter(|e| e.path().is_dir()).filter_map(|e| e.file_name().into_string().ok()).collect();
    names.retain(|name| name.starts_with(start) && (start.starts_with('.') || !name.starts_with('.')));
    names.sort();
    names.into_iter().take(100).map(|name| format!("{parent}/{name}/")).collect()
}

/// What the page shows of a session: counts, each layer's size, the last compile's frontier and
/// calibration, its settings as its file has them, the tools that ask before they run and the tokens
/// every request carries (or the problem that keeps it from running), whether a turn runs (with its
/// memories forming after it), the turns the user asked for that wait for it, what its requests have used, and the last reply's prompt as its
/// provider counted it; and the message the user is writing to it (draft.json).
#[derive(Serialize)]
struct State<'a> {
    messages: u64,
    layers: Vec<u64>,
    #[serde(flatten)] last: Option<Compile>,
    refused: bool,
    running: bool,
    #[serde(skip_serializing_if = "Option::is_none")] turn_error: Option<String>,
    queued: Vec<Queued>,
    spent: Option<Spent>,
    prompt: Option<f64>,
    limits: Option<Limits>,
    settings: Option<SessionSettings>,
    tools: Vec<String>,
    overhead: f64,
    problem: Option<&'a str>,
    covers: Vec<Vec<(u64, u64)>>,
    draft: String,
}

/// A session's State, as JSON.
fn state(app: &App, name: &str, s: &Session) -> Value {
    let (setup, (running, queued, turn_error)) = (Setup::new(app, name), app.ask_session(name, Msg::Status));
    let state = State {
        messages: s.count("messages"),
        layers: (0..).map(|n| s.count(&format!("layer{n}"))).take_while(|&c| c > 0).collect(),
        last: s.last("compiles").and_then(|c| serde_json::from_value(c).ok()),
        refused: s.last("attempts").is_some_and(|a| a["outcome"] == "refusal"),
        running,
        turn_error,
        queued,
        spent: costs::spent(s),
        prompt: costs::prompted(s),
        limits: costs::limits(s),
        settings: app.profile(name).ok(),
        // Claude Code's tools are its own, which it asks about as it calls them: those it has, to allow ahead
        tools: match (claude::command(app, name), app.profile(name)) {
            (Ok(Some(_)), Ok(own)) => claude::offered(&own),
            _ => setup.as_ref().map_or(vec![], |x| x.tools.asking().into_iter().map(String::from).collect()),
        },
        overhead: setup.as_ref().map_or(0.0, |x| x.overhead),
        problem: setup.as_ref().err().map(String::as_str),
        covers: app.profile(name).map_or(vec![], |own| covers(s, &own.config)),
        draft: settings::read(&app.draft_path(name)).unwrap_or_default(), // none yet, or one that can't be read: the box starts empty
    };
    serde_json::to_value(state).expect("a state is JSON")
}

/// The chunks each memory above L1 covers, by layer from 2: its first, and the one after its last.
fn covers(s: &Session, cfg: &Config) -> Vec<Vec<(u64, u64)>> {
    let groups = Recorded::new(s, cfg);
    let layer = |n: u64| (0..s.count(&format!("layer{n}"))).map(|p| chunks((n, p), &groups)).map(|c| (c.start, c.end)).collect::<Vec<_>>();
    (2..).map(layer).take_while(|covered| !covered.is_empty()).collect()
}

/// Every session: its name, messages, the session it forked from, its workspace, and its companion or
/// the session it accompanies.
/// Each session the sidebar colors, by name: "asking" while a call waits for the user's answer,
/// "working" while it has jobs (the hub's), else, once settled, "failed" if its last turn failed since
/// the user last saw it, or "unseen" if its log grew since then (seen.json). The session the page shows
/// (`viewing`, which it says only while its tab is visible) is seen first. A session the user has never
/// seen has its seen.json made as it is now, so only what comes after shows.
pub(super) fn statuses(app: &App, viewing: &[&str]) -> Value {
    for name in viewing { app.hub.send(Routed::Seen(name.to_string())).expect("the hub runs") }
    let mut all = match app.ask(Routed::Statuses) { Value::Object(busy) => busy, _ => Default::default() };
    let names = std::fs::read_dir(&app.root).into_iter().flatten().flatten().filter(|e| e.path().is_dir()).filter_map(|e| e.file_name().into_string().ok()).filter(|n| named(n));
    for name in names.filter(|n| !viewing.contains(&n.as_str())).collect::<Vec<_>>() {
        let Ok(seen) = settings::read::<crate::hub::Seen>(&app.seen_path(&name)) else {
            app.hub.send(Routed::Seen(name)).expect("the hub runs"); // working too: what it does from now on shows
            continue;
        };
        if all.contains_key(&name) || unreadable(app, &name) { continue }
        let status = catch_unwind(AssertUnwindSafe(|| {
            if crate::hub::failed_at(app, &name).is_some_and(|at| at > seen.at) { Some("failed") }
            else if app.session(&name).count("messages") > seen.messages { Some("unseen") }
            else { None }
        }));
        match status {
            Ok(Some(status)) => drop(all.insert(name, status.into())),
            Ok(None) => {}
            Err(_) => drop(UNREADABLE.lock().unwrap_or_else(|e| e.into_inner()).insert(name.clone(), log_stamp(app, &name))),
        }
    }
    Value::Object(all)
}

/// The sessions whose log statuses couldn't read (the listing shows each as broken), by name, with the
/// log as it was then: not read again, nor its panic printed every few seconds, until it changes.
static UNREADABLE: std::sync::Mutex<BTreeMap<String, (u64, Option<std::time::SystemTime>)>> = std::sync::Mutex::new(BTreeMap::new());

fn log_stamp(app: &App, name: &str) -> (u64, Option<std::time::SystemTime>) {
    let meta = std::fs::metadata(app.root.join(name).join("messages.jsonl")).ok();
    (meta.as_ref().map_or(0, |m| m.len()), meta.and_then(|m| m.modified().ok()))
}

fn unreadable(app: &App, name: &str) -> bool {
    let mut known = UNREADABLE.lock().unwrap_or_else(|e| e.into_inner());
    match known.get(name) {
        Some(stamp) if *stamp == log_stamp(app, name) => true,
        Some(_) => { known.remove(name); false }
        None => false,
    }
}

fn sessions(app: &App) -> Value {
    let names: BTreeSet<String> = std::fs::read_dir(&app.root).into_iter().flatten().flatten().filter(|e| e.path().is_dir()).filter_map(|e| e.file_name().into_string().ok()).filter(|n| named(n)).collect();
    Value::Array(names.iter().map(|name| {
        // one whose files can't be read is listed as broken, the rest as they are
        catch_unwind(AssertUnwindSafe(|| {
            let (s, own) = (app.session(name), app.profile(name).ok());
            let workspace = own.as_ref().and_then(|p| p.workspace.as_ref()).map(|w| w.to_string_lossy().into_owned());
            let (companion, accompanies) = own.map_or((None, None), |p| (p.companion, p.accompanies));
            obj! {"name" => name.as_str(), "messages" => s.count("messages"), "modified" => modified(&app.root.join(name)), "parent" => parent(&s), "workspace" => workspace, "companion" => companion, "accompanies" => accompanies}
        })).unwrap_or_else(|why| obj! {"name" => name.as_str(), "messages" => 0, "broken" => said(why)})
    }).collect())
}

/// When a session last changed, in seconds since 1970: its log's last message (its directory's making,
/// for one that has none of its own yet, as a new fork), not its settings or draft.
fn modified(dir: &Path) -> f64 {
    let at = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let when = at(&dir.join("messages.jsonl")).or_else(|| at(dir));
    when.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64())
}

/// The session a fork was made from, and at which message.
fn parent(s: &Session) -> Value {
    let name = |path: &str| Path::new(path).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    s.fork["parent"].as_str().map_or(Value::Null, |path| obj! {"name" => name(path), "at" => s.fork["at"].clone()})
}

/// A file's records from the query's `from` to its `to` (by default, its newest `newest`), as they're
/// read, and `from`.
fn listing<'s>(s: &'s Session, file: &str, newest: u64, query: &Query) -> (u64, Box<dyn Iterator<Item = Value> + 's>) {
    let to = query.get("to").map_or(s.count(file), |&to| to.min(s.count(file)));
    let from = query.get("from").copied().unwrap_or(to.saturating_sub(newest));
    (from, if from < to { s.span(file, from, to - 1) } else { Box::new(std::iter::empty()) })
}

/// A message as the page shows it: its blocks brief, and how the context folded before it (costs::folds).
#[derive(Clone, Serialize)]
pub struct Shown {
    id: u64,
    participant: Value,
    content: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")] fold: Option<Fold>,
}

impl Shown {
    /// Message `m`, its content moved, not copied.
    fn of(mut m: Value, folds: &HashMap<u64, Fold>) -> Shown {
        let id = m.id();
        let content = m["content"].as_array_mut().map_or(vec![], |blocks| blocks.drain(..).enumerate().map(|(i, block)| {
            let preview = block.kind() == "tool_result" && block["isError"] != true && block["content"].arr().iter()
                .any(|part| part.kind() == "image" && part["source"].kind() == "file");
            let mut shown = brief(block);
            if preview { shown["preview"] = obj! {"message" => id, "block" => i} }
            shown
        }).collect());
        Shown { id, participant: m["participant"].take(), content, fold: folds.get(&id).cloned() }
    }
}

/// A block as the page gets it, moved: text and tool calls as they are, reasoning without its
/// signature, a tool result with its content's blocks brief, an image as its size, and anything else
/// as its type.
pub fn brief(mut b: Value) -> Value {
    match b.kind().to_string().as_str() {
        "text" | "tool_use" => b,
        "openai_reasoning" if b["thinking"].as_str().is_none_or(str::is_empty) => obj! {"type" => "hidden_reasoning"},
        "thinking" | "openai_reasoning" => obj! {"type" => "thinking", "thinking" => b["thinking"].take()},
        "tool_result" => {
            let content = match b["content"].take() {
                Value::Array(blocks) => blocks.into_iter().map(brief).collect(),
                content => content,
            };
            sparse(obj! {"type" => "tool_result", "toolUseId" => b["toolUseId"].take(), "content" => content, "isError" => b["isError"].take()})
        }
        "image" => obj! {"type" => "image", "kb" => connectome::blocks::image_bytes(&b) / 1024},
        kind => obj! {"type" => kind},
    }
}

/// A session's name: letters, digits, - and _.
pub fn named(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// An HTTP response's head; without a length, the body runs until the connection closes.
fn head(status: &str, kind: &str, length: Option<usize>) -> String {
    let length = length.map_or(String::new(), |n| format!("content-length: {n}\r\n"));
    format!("HTTP/1.1 {status}\r\ncontent-type: {kind}\r\n{length}cache-control: no-cache\r\nconnection: close\r\n\r\n")
}

pub fn send(stream: &mut dyn Write, status: &str, kind: &str, body: &[u8]) -> io::Result<()> {
    stream.write_all(head(status, kind, Some(body.len())).as_bytes())?;
    stream.write_all(body)
}

/// A refusal the page shows: {"error": why}.
fn fail(stream: &mut dyn Write, status: &str, why: &str) -> io::Result<()> {
    send(stream, status, "application/json", json::to_string(&obj! {"error" => why}).as_bytes())
}

/// A JSON array to the page as its items are read, never held whole; past the head, a failure can only
/// end it early.
fn send_all(stream: &mut dyn Write, items: impl Iterator<Item = impl Serialize>) -> Route {
    if stream.write_all(head("200 OK", "application/json", None).as_bytes()).is_ok() {
        let _ = serde_json::Serializer::with_formatter(BufWriter::new(stream), json::Js).collect_seq(items);
    }
    Ok(None)
}

/// A normal chat gets one event per line. The tile view gets [session name, event] on one connection:
/// HTTP/1.1 browsers would otherwise run out of connections, leaving no room even to send a message.
/// Follow each before reading it so no message is lost; a catch-up after Logged skips any already sent.
fn follow(app: &App, names: &[&str], from: Option<u64>, tiled: bool, page: &mut dyn Conn) -> Route {
    let (sender, events) = channel();
    let _ = (page.tcp().set_write_timeout(Some(PAGE_WAIT)), page.tcp().set_nodelay(true));
    let mut out = BufWriter::new(page);
    let mut feeds = Vec::new();
    let _ = (|| -> io::Result<()> {
        out.write_all(head("200 OK", "application/x-ndjson", None).as_bytes())?;
        for &name in names {
            let index = feeds.len();
            if !app.root.join(name).is_dir() {
                line(tiled.then_some(name), &Event::Broken(format!("no session {name}")), &mut out)?;
                continue;
            }
            let session = match catch_unwind(AssertUnwindSafe(|| app.session(name))) {
                Ok(session) => session,
                Err(why) => {
                    line(tiled.then_some(name), &Event::Broken(said(why)), &mut out)?;
                    continue;
                }
            };
            let follower = crate::hub::Follower { index, events: sender.clone() };
            app.ask_session(name, |followed| Msg::Follow(follower, followed));
            let mut feed = Feed { name, tiled, session, sent: from };
            feed.catch_up(app, &mut out, true)?;
            feeds.push(feed);
        }
        drop(sender);
        loop {
            out.flush()?;
            let event = match events.recv_timeout(HEARTBEAT) {
                Ok(event) => event,
                Err(RecvTimeoutError::Timeout) => { out.write_all(b"\n")?; continue }
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            };
            for (index, event) in std::iter::once(event).chain(events.try_iter()) {
                let feed = &mut feeds[index];
                if let Event::Logged(_) = event { feed.catch_up(app, &mut out, false)? }
                line(tiled.then_some(feed.name), &event, &mut out)?;
                if let Event::Done(_) = event { feed.catch_up(app, &mut out, true)? }
            }
        }
    })();
    Ok(None)
}

struct Feed<'a> { name: &'a str, tiled: bool, session: Session, sent: Option<u64> }

impl Feed<'_> {
    /// The newest messages first time around, then only new ones. A broken log affects just its tile.
    fn catch_up(&mut self, app: &App, out: &mut impl Write, with_state: bool) -> io::Result<()> {
        let tag = self.tiled.then_some(self.name);
        let read = catch_unwind(AssertUnwindSafe(|| -> io::Result<()> {
            let s = &self.session;
            let to = s.count("messages");
            let from = self.sent.unwrap_or_else(|| to.saturating_sub(if self.tiled { 40 } else { 200 }));
            if from < to {
                let folds = costs::folds(s, from);
                for m in s.span("messages", from, to - 1) {
                    line(tag, &Event::Message(Shown::of(m, &folds)), out)?;
                }
            }
            self.sent = Some(to);
            if with_state { line(tag, &Event::State(state(app, self.name, s)), out)? }
            Ok(())
        }));
        read.unwrap_or_else(|why| line(tag, &Event::Broken(format!("the session's files can't be read as they are: {}", said(why))), out))
    }
}

/// A channel as it goes on, to a page that follows it until it goes, a JSON line each: its posts from
/// the query's `from` (by default its newest 200), then each as it's logged ({"post"}). The page follows
/// the channel before its posts are read, so it misses none, and it takes each once.
fn watch(app: &App, name: &str, query: &Query, page: &mut dyn Conn) -> Route {
    let (sender, posts) = channel();
    app.ask(|followed| Routed::Watch(name.into(), sender, followed));
    let log = app.channel(name);
    let _ = (page.tcp().set_write_timeout(Some(PAGE_WAIT)), page.tcp().set_nodelay(true));
    let mut out = BufWriter::new(page);
    let mut next = 0; // the first post the page doesn't have
    let mut send = |post: Value, out: &mut BufWriter<&mut dyn Conn>| -> io::Result<()> {
        if post.id() < next { return Ok(()) }
        next = post.id() + 1;
        json::write(&obj! {"post" => post}, &mut *out).and_then(|()| out.write_all(b"\n"))
    };
    let _ = (|| -> io::Result<()> {
        out.write_all(head("200 OK", "application/x-ndjson", None).as_bytes())?;
        listing(&log, "posts", 200, query).1.try_for_each(|post| send(post, &mut out))?;
        loop {
            out.flush()?;
            match posts.recv_timeout(HEARTBEAT) {
                Ok(post) => send(post, &mut out)?,
                Err(RecvTimeoutError::Timeout) => out.write_all(b"\n")?,
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    })();
    Ok(None)
}

/// What a panic said.
fn said(panic: Box<dyn Any + Send>) -> String {
    panic.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_default()
}

fn line(tag: Option<&str>, event: &Event, out: &mut impl Write) -> io::Result<()> {
    match tag {
        Some(name) => json::write(&(name, event), &mut *out)?,
        None => json::write(event, &mut *out)?,
    }
    out.write_all(b"\n")
}
