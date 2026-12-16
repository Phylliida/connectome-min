//! A session's thread: it does its jobs one at a time, in the order they come (a message told
//! during a turn waits for it, but what the session's partner tells it, and a post in a channel it
//! hears, joins the turn), the only one
//! to write the session's log. A turn's chat message joins the log, then the turn takes steps until a
//! reply calls no tools and the partner has told it nothing more, each reading the settings again:
//! the context compiles and streams from disk into the request, the reply joins the log, and the tools
//! it calls run, each once the user allows it, their results joining the log, then the user's
//! messages queued meanwhile, which would otherwise wait for the turn's end. The turn's end goes to
//! the partner (companion.rs), then memories form; they form between steps too. After a step that ran
//! tools, the hub looks at the boards the session is on again (boards.rs). The thread tells the
//! hub what the pages following the job see (Msg). The user can stop a turn: it ends where it is
//! (Worker::stopped). A Claude Code session's turn is Claude Code's instead (claude.rs).

use crate::{api::brief, boards, channels, claude, guard, jobs, claude_memory::Remembering, companion::{self, Heard, How}, context, costs::{self, For}, hub::{Asking, Event, Job, Msg, Routed}, llm::{carried, Llm, Piece, Source, RETRIES}, settings::{self, Sandbox, SessionSettings}, tools::{self, ask, bash, edit, image, mcp, search, Toolbox}, App};
use connectome::{blocks::{density_tokens, raw_tokens, At}, config::Config, drive::{append, current, drive}, emit::{answer, select, Fit, Reader, Refusal}, json::{self, sparse, Json, Value}, obj};
use connectome::{memory::{l1s_due, stalled, Host, Request, INTERRUPTED}, planner::Node, store::Session, turns::Turn};
use serde::Serialize;
use std::{cell::{Cell, RefCell}, collections::{HashMap, HashSet, VecDeque}, panic::{catch_unwind, AssertUnwindSafe}, path::{Path, PathBuf}, sync::mpsc::{channel, Receiver, Sender, TryRecvError}, time::{Duration, Instant}};

/// A message from `who` of `text`, as the log keeps it.
pub fn said(who: &str, text: String) -> Value { obj! {"participant" => who, "content" => vec![obj! {"type" => "text", "text" => text}]} }

/// A denied call's result.
pub const DENIED: &str = "the user didn't allow this call";

/// ChatGPT refuses a request now and then as "Request blocked" (invalid_request_error) where nothing in
/// it should be: a user's message of "." after it, and the request again, mostly gets the reply. A turn
/// does so NUDGES times in a row at most, the "." joining the log as the user's, then fails.
const BLOCKED: &str = "Request blocked";
const NUDGES: usize = 3;

/// A stopped turn's end, and the result of each of its calls that didn't run.
pub const STOPPED: &str = "Stopped by the user.";

/// The result of a call whose step the server stopped in, its reply logged but not its results.
const UNFINISHED: &str = "No result: the server stopped before this call finished (while it ran, or waited for the user to allow it). It may or may not have run.";

/// A reply whose reasoning repeats its last LOOP bytes word for word from earlier in it is looping, and
/// stops there (looping, step), checked each time LOOP_CHECK more bytes of it have come. A model that
/// loops so goes round a cycle of thousands of tokens: two DeepSeek replies cycled through 17k and 11k
/// bytes, 5 and 8 times, until their 30k tokens ran out at 109k and 116k bytes; stopped at 1000 bytes
/// into their second time round, they'd have ended at 27.5k and 29.5k. Of 368 reasoning blocks (1 MB)
/// in the sessions here, none but those two repeats even 500 bytes.
const LOOP: usize = 1000;
const LOOP_CHECK: usize = 500;

/// The replies in a row whose reasoning may loop before their turn ends. Each goes on from the one
/// before, its reasoning carried back (llm.rs write_body), and stops once it repeats itself, so each
/// costs about one time round its loop (at 11k–17k bytes, some 3k–5k tokens) and LOOP bytes more.
/// DeepSeek V4.1 Flash on OpenRouter (Morph) takes reasoning carried back so as done, and answers from
/// it without reasoning more (asked 17 × 23 after "17 × 3 = ", it answered "391" in 3 tokens), so
/// the reply after a loop answers or calls tools rather than going round again.
const LOOPS: usize = 3;

/// A turn's end when its replies' reasoning looped LOOPS times in a row.
const LOOPED: &str = "Its reasoning repeated itself word for word, 3 times in a row, so the turn stopped there. The last reply is kept as far as it came: Continue goes on from it, its reasoning with it";

/// How a step ended: its reply called tools, or its reasoning looped and it stopped there (looping),
/// and the turn goes on; or it answered.
#[derive(PartialEq)]
enum Stepped { Called, Looped, Answered }

/// Whether reasoning has begun repeating itself: its last LOOP bytes (from a character's start) are,
/// word for word, somewhere before them.
fn looping(reasoning: &str) -> bool {
    if reasoning.len() < 2 * LOOP { return false }
    let mut start = reasoning.len() - LOOP;
    while !reasoning.is_char_boundary(start) { start += 1 }
    reasoning[..start].contains(&reasoning[start..])
}

/// What a session's step runs with: its settings, the boards it's on, the model client and tools they
/// give, the prompt its requests carry ({system, tools}: as its log records it, or as its first request
/// will, context.rs) and the tools' definitions and system prompt in it, the tokens those take, which
/// every request carries, and the context message as it reads now.
pub struct Setup {
    pub settings: SessionSettings,
    pub boards: Vec<String>,
    pub llm: Llm,
    pub tools: Toolbox,
    prompt: Value,
    definitions: Option<Value>,
    system: Option<String>,
    pub overhead: f64,
    context: context::Sections,
}

impl Setup {
    /// What a session's step runs with, from the settings as they are now. The boards it's on are bound
    /// into its sandbox, read-write, and its edit tool reaches them. Every tool is declared, one that
    /// can't run now failing, saying why (context.rs).
    pub fn new(app: &App, name: &str) -> Result<Setup, String> {
        let (all, settings) = (app.settings()?, app.profile(name)?);
        let p = all.providers.get(&settings.provider).ok_or_else(|| format!("no provider {} in settings.json", settings.provider))?;
        let chatgpt = p.chatgpt.as_ref().map(|a| (crate::chatgpt::Plan::new(app, &settings.provider), a.session_id(name)));
        let boards = boards::of(app, &settings);
        let reach: Vec<PathBuf> = boards.iter().map(|b| app.board_path(b)).collect();
        let s = app.session(name);
        let sandbox = settings.sandbox.then(|| context::sandbox(app, name, &s, &all, &settings));
        let images = image::Sources::new(settings.workspace.clone().filter(|_| settings.images), reach.clone(), app.limit, sandbox.clone());
        let llm = Llm { images, chatgpt, base: p.base.clone(), key: p.key.clone(), agent: app.agent.clone(), spent: Default::default() };
        let tools = toolbox(app, settings.workspace.as_deref(), sandbox.clone(), settings.images, search::toolbox(app, name, &all), &reach) + companion::tools(app, name, &settings) + channels::tools(app, name) + jobs::native(app, name, &settings) + ask::tool();
        let prompt = context::prompt(&s, settings.system.as_deref().filter(|s| !s.is_empty()), &tools);
        let context = context::said(app, name, &s, &settings, sandbox.as_ref(), &boards, &all, &tools, &prompt);
        let gone = context::gone(&prompt, &tools);
        let (system, definitions) = (prompt["system"].as_str().map(str::to_string), Some(prompt["tools"].clone()).filter(Value::is_array));
        Ok(Setup { overhead: overhead(system.as_deref(), &definitions), system, boards, settings, llm, tools: tools + gone, prompt, definitions, context })
    }
}

/// The summarizer, the library's host: the session's model unless the library names one, its system
/// prompt, so a memory's request starts as the session's do (and a provider's cache of their start
/// serves both), and the agent's tools, which the library sends with tool choice "none" so a memory's
/// request can carry tool blocks. On a provider that splices, the memories a request recalls are first
/// copied into its cache from the replies that wrote them (splice); what it summarizes, a chunk's
/// messages or a merge's members, is prefilled (see pieces). The pages follow each request as it goes
/// (Progress). A request its turn's user stops ends at once, as never made (INTERRUPTED).
struct Summarizer<'a, 'w> {
    setup: &'a Setup,
    worker: &'a Worker<'w>,
    ended: Option<(String, f64)>, // how its last reply ended, and the tokens it had
    spliced: Vec<Value>,          // what the splices before its requests came to
}

/// What forming memories came to: one formed (or a stub), none could, a reply without a memory in it or
/// a refusal (why), or a call that failed (why).
pub(crate) enum Formed {
    Memory,
    Nothing,
    Unused(String),
    Failed(String),
}

impl Host for Summarizer<'_, '_> {
    fn tools(&self) -> Option<&Value> { self.setup.definitions.as_ref() }

    fn system(&self) -> Option<&str> { self.setup.system.as_deref() }

    fn complete(&mut self, request: &Request, reader: &mut Reader) -> Result<Value, String> {
        let (worker, s) = (self.worker, &self.worker.s);
        let model = if request.model.is_empty() { &self.setup.settings.model } else { &request.model };
        let mut head = self.setup.settings.request_head(model, request.max_tokens, request.system.as_deref(), request.tools.as_ref());
        if request.tools.is_some() { head["tool_choice"] = obj! {"type" => "none"}; }
        // its prompt as the library prices its blocks, read on their own, and as every request's system prompt and tools
        let mut pricing = Reader::new(s, true);
        let prompt = request.messages.iter().flat_map(|t| &t.content).map(|b| raw_tokens(&pricing.load(b))).sum::<f64>() + self.setup.overhead;
        let progress = RefCell::new(Progress::new(worker, request, prompt, &self.setup.settings.config));
        self.spliced.extend(splice(self.setup, s, &head, &request.messages, 0, Copying::Memory(&request.recalled), reader));
        let piece = |piece| {
            progress.borrow_mut().piece(&piece);
            !worker.stopped()
        };
        let reply = self.setup.llm.messages(head, &request.messages, reader, None, piece, &|| worker.stopped(), |_, _| progress.borrow_mut().again());
        self.ended = reply.as_ref().ok().map(|r| (r["stopReason"].as_str().unwrap_or("nothing").to_string(), request.max_tokens));
        if worker.stopped() { Err(INTERRUPTED.into()) } else { reply }
    }
}

/// How often the pages hear a memory's tokens grow while its stage stays the same.
const TELL_EVERY: Duration = Duration::from_millis(250);

/// A memory forming, as the pages show it (Event::Memory): the kth of its job's memories, of `of`,
/// those formed in the job so far and those due now: the L1s due, this one among them, or for a merge,
/// which is due only once no L1 is, itself (a merge their memories make due adds one once it is); its
/// layer, the messages it covers, and how many memories it merges (0 for an L1); its request's prompt
/// in tokens, estimated; and where its reply is: `prefill` until any of it comes (from when the request
/// is sent, or tried again), then `thinking` while its reasoning comes and `generating` while its text
/// does, with that stage's tokens so far, estimated from its text, and the seconds since the stage
/// began, counted as a page is told, so a page that comes in counts on from there.
#[derive(Clone, Serialize)]
pub struct Memory {
    k: u64,
    of: u64,
    level: u64,
    first: u64,
    last: u64,
    merges: usize,
    prompt: f64,
    stage: &'static str,
    tokens: f64,
    #[serde(rename = "elapsed", serialize_with = "seconds_since")]
    since: Instant,
}

fn seconds_since<S: serde::Serializer>(since: &Instant, s: S) -> Result<S::Ok, S::Error> { s.serialize_f64(since.elapsed().as_secs_f64()) }

/// A memory's request as it goes, which the pages hear (Event::Memory) as it starts, as its reply's
/// stage changes, and meanwhile at most every TELL_EVERY; the text of the stage it's in, which its
/// tokens are estimated from.
pub struct Progress<'a, 'w> {
    worker: &'a Worker<'w>,
    memory: Memory,
    text: String,
    told: Instant,
}

impl<'a, 'w> Progress<'a, 'w> {
    /// `request`, whose prompt is `prompt` tokens, starting: in prefill.
    pub fn new(worker: &'a Worker<'w>, request: &Request, prompt: f64, cfg: &Config) -> Progress<'a, 'w> {
        let formed = memories(&worker.s) - worker.remembered;
        let ((level, _), (first, last)) = (request.forms, request.covers);
        let merges = if level == 1 { 0 } else { request.members.len() };
        let memory = Memory { k: formed + 1, of: formed + l1s_due(&worker.s, cfg).max(1), level, first, last, merges, prompt, stage: "prefill", tokens: 0.0, since: Instant::now() };
        let mut progress = Progress { worker, memory, text: String::new(), told: Instant::now() };
        progress.tell();
        progress
    }

    /// A piece of the reply: of its reasoning (thinking) or its text (generating); a call's pass, as a
    /// memory's request calls none.
    pub fn piece(&mut self, piece: &Piece) {
        let (stage, more): (&str, &str) = match piece {
            Piece::Reasoning {} => ("reasoning", ""),
            Piece::Thinking(more) => ("thinking", more),
            Piece::Text(more) => ("generating", more),
            Piece::Calling(_) | Piece::Input(_) => return,
        };
        let moved = stage != self.memory.stage;
        if moved {
            (self.memory.stage, self.memory.since) = (stage, Instant::now());
            self.text.clear();
        }
        self.text.push_str(more);
        if moved || self.told.elapsed() >= TELL_EVERY {
            self.memory.tokens = density_tokens(&self.text);
            self.tell();
        }
    }

    /// The request is tried again: in prefill again.
    pub fn again(&mut self) {
        (self.memory.stage, self.memory.since, self.memory.tokens) = ("prefill", Instant::now(), 0.0);
        self.text.clear();
        self.tell();
    }

    fn tell(&mut self) {
        self.told = Instant::now();
        self.worker.event(Event::Memory(self.memory.clone()));
    }
}

/// The memories a session has, of every layer.
fn memories(s: &Session) -> u64 { (1..).map(|n| s.count(&format!("layer{n}"))).take_while(|&c| c > 0).sum() }

/// The last request a session's steps sent: its fields and turns, the cached conversation a splice
/// copies the session's messages from. The session's thread keeps it while it runs, and after a restart
/// tells it again from the log (emit::sent), its fields as the next request's (its system prompt and
/// tools are the session's prompt, context.rs).
pub struct Sent { head: Value, turns: Vec<Turn> }

/// What a splice before a request came to, for the costs log: the pieces given and placed, and the
/// server's counts of the tokens built, or why it failed (the request goes all the same: so too when
/// a source has images, which the server refuses); None on a provider that doesn't splice, for a
/// request with images, which the server can't splice (nor a source with them), or one with no pieces. The request is `head`'s
/// fields and `turns`; its pieces come from turn `from` on.
fn splice(setup: &Setup, s: &Session, head: &Value, turns: &[Turn], from: usize, copying: Copying, reader: &mut Reader) -> Option<Value> {
    if setup.llm.chatgpt.is_some() || !setup.settings.splice || imaged(turns) { return None }
    let (sources, pieces) = pieces(s, turns, from, copying, reader);
    if pieces.is_empty() { return None }
    Some(match setup.llm.splice(head, turns, &sources, &pieces, reader) {
        Ok(a) => {
            let placed = a["pieces"].arr().iter().filter(|p| p["placed"] == true).count();
            sparse(obj! {"pieces" => pieces.len(), "placed" => placed, "built" => a["built"].clone(), "prefix" => a["prefix"].clone(), "copied" => a["copied"].clone(), "prefilled" => a["prefilled"].clone(), "t_ms" => a["t_ms"].clone()})
        }
        Err(why) => obj! {"pieces" => pieces.len(), "error" => why},
    })
}

/// Whether turns hold images (a tool result's too, even as placeholders).
fn imaged(turns: &[Turn]) -> bool { turns.iter().flat_map(|t| &t.content).any(|b| !b.images.is_empty()) }

/// What a splice copies: in a fold, given the session's last request, its memories and messages; in a
/// memory's request, only the memories it recalls (Request::recalled), so what it summarizes, a chunk's
/// messages or a merge's members, is prefilled. K3 writes a memory only of what its recurrent layers
/// (69 of its 93) read, and a copied piece brings none to read but its source's state: a memory of chunk
/// 2 copied from the main session, whose state read every earlier chunk raw, told of days 1-8 instead
/// of 5-8 (k3-research/kv-splice/README.md in llm-tests, 2026-11-20). A merge's members copied would
/// leave it the state of the conversation that wrote the last of them, which read that one's chunk.
enum Copying<'a> {
    Fold(&'a Sent),
    Memory(&'a [Node]),
}

/// The pieces a splice copies into a request's cache (KV-SPLICE.md), from its turn `from` on, each its
/// source's index and the text it starts with, and those sources: a piece for each text (a text block,
/// or a tool result's) that occurs once among them and that `copying` copies, from the reply that wrote
/// it, for a memory's, or, for a message's, from the session's last request (`main`) if that has the
/// message, else from the reply that wrote the L1 of its chunk, whose request showed the chunk raw.
/// Every text gets one, not a stretch's first only, since a piece ends where the two sides differ. What
/// the library writes in a request (labels, markers, instructions) and messages no source has get none.
fn pieces<'a>(s: &Session, turns: &[Turn], from: usize, copying: Copying<'a>, reader: &mut Reader) -> (Vec<Source<'a>>, Vec<(usize, String)>) {
    // a source with images the server refuses (KV-SPLICE.md): a last request that has them gives no pieces
    let main = match copying { Copying::Fold(main) if !imaged(&main.turns) => Some(main), _ => None };
    let reply = |file: &str, id: u64| answer(&s.read(file, id)).iter().filter(|b| b.kind() == "text").filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("\n");
    let shown: HashSet<(u64, usize)> = main.iter().flat_map(|m| &m.turns).flat_map(|t| &t.content).filter_map(|b| match &b.at { At::Disk(file, id, j, _) if file == "messages" => Some((*id, *j)), _ => None }).collect();
    let mut chunks: Option<Vec<(u64, u64)>> = None; // each L1's first and last message, read once a message needs them
    let mut found: Vec<(Option<String>, String)> = vec![]; // each text's source (None, the session's last request; else a reply) and itself
    for b in turns.iter().skip(from).flat_map(|t| carried(t, false)) {
        let source = match &b.at {
            At::Disk(file, id, _, _) if file.starts_with("layer") => match copying {
                Copying::Memory(recalled) if !recalled.contains(&(file["layer".len()..].parse().expect("a layer's number"), *id)) => None,
                _ => Some(Some(reply(file, *id))),
            },
            At::Disk(file, _, _, _) if file == "messages" && main.is_none() => None,
            At::Disk(file, id, j, _) if file == "messages" && shown.contains(&(*id, *j)) => Some(None),
            At::Disk(file, id, _, _) if file == "messages" => {
                let chunks = chunks.get_or_insert_with(|| (0..s.count("layer1")).map(|k| s.read("layer1", k)).map(|m| (m["first"].u64(), m["last"].u64())).collect());
                chunks.iter().position(|&(first, last)| (first..=last).contains(id)).map(|k| Some(reply("layer1", k as u64)))
            }
            _ => None,
        };
        let Some(source) = source else { continue };
        let block = reader.load(b);
        let texts = match &block["content"] {
            Value::String(text) => vec![text.clone()],
            Value::Array(nested) => nested.iter().filter(|c| c.kind() == "text").filter_map(|c| c["text"].as_str().map(str::to_string)).collect(),
            _ => block["text"].as_str().map(str::to_string).into_iter().collect(),
        };
        found.extend(texts.into_iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).map(|t| (source.clone(), t)));
    }
    let mut times: HashMap<&str, usize> = HashMap::new();
    for (_, text) in &found {
        *times.entry(text).or_default() += 1;
    }
    let (mut sources, mut indexed, mut pieces) = (vec![], HashMap::new(), vec![]);
    for (source, text) in found.iter().filter(|(_, text)| times[text.as_str()] == 1) {
        let i = *indexed.entry(source.clone()).or_insert_with(|| {
            sources.push(match (source, main) {
                (Some(reply), _) => Source::Reply(reply.clone()),
                (None, Some(m)) => Source::Request(&m.head, &m.turns),
                (None, None) => unreachable!("a message the session's last request shows, without one"),
            });
            sources.len() - 1
        });
        pieces.push((i, text.clone()));
    }
    (sources, pieces)
}

/// A session's tools: bash (unless --no-bash), edit and read_image in its `workspace`, edit and
/// read_image reaching its `boards`' folders too, all in `sandbox` if given, declared but failing
/// without a workspace, and read_image failing unless it takes `images`; web_search (`web`: search.rs's
/// toolbox); then the MCP servers'.
pub fn toolbox(app: &App, workspace: Option<&Path>, sandbox: Option<Sandbox>, images: bool, web: Toolbox, boards: &[PathBuf]) -> Toolbox {
    let why = "it has no workspace; the user can set one in the session's settings";
    let (bash, edit, image) = match workspace {
        Some(dir) => (bash::tool(dir.into(), app.limit, sandbox.clone()), edit::tool(dir.into(), boards.to_vec(), app.limit, sandbox.clone()), image::tool(dir.into(), boards.to_vec(), app.limit, sandbox)),
        None => (bash::unavailable(why), edit::unavailable(why), image::unavailable(why)),
    };
    let bash = if app.bash { bash } else { Toolbox::default() };
    let image = if images { image } else { image::unavailable(context::IMAGES_OFF) };
    bash + edit + image + web + mcp::toolbox(&app.mcp)
}

/// Why the context can't compile, as the user can do something about it: at its most folded it's
/// bigger than what the window leaves it, or (rarer) structural repair dropped the newest message.
fn refused(r: &Refusal, setup: &Setup) -> String {
    let s = &setup.settings;
    if r.actual <= r.budget {
        return format!("{} ({:.0} tokens, of {:.0})", r.stage, r.actual, r.budget);
    }
    let ((memories, remembered), (unformed, waiting)) = (r.memories, r.unformed);
    let (memories, unformed) = (if memories == 1 { "1 memory".into() } else { format!("{memories} memories") }, if unformed == 1 { "1 chunk".into() } else { format!("{unformed} chunks") });
    let head = if r.head > 0.0 { format!("the {:.0} oldest kept raw (the head, config.head_window_tokens, now {:.0}), ", r.head, s.config.head_window_tokens) } else { String::new() };
    format!("The context doesn't fit: folded as far as it can be, it takes {:.0} tokens, and the window leaves it {:.0} ({:.0}, less {:.0} for the reply and {:.0} for the tools and system prompt). \
        It holds {head}{memories} ({remembered:.0} tokens), {unformed} raw that have no memory yet ({waiting:.0}), {:.0} tokens of messages not yet in a chunk (one closes at config.target_chunk_tokens, now {:.0}, of text), \
        and the {:.0} most recent kept raw (the raw tail, config.recent_window_tokens, now {:.0}). Raise the window, lower the reply reserve, or make the head, chunks or the recent window smaller.",
        r.actual, r.budget, s.window, s.reserve, setup.overhead, r.open, s.config.target_chunk_tokens, r.tail, s.config.recent_window_tokens)
}

/// The tokens a system prompt and tool definitions take.
pub fn overhead(system: Option<&str>, definitions: &Option<Value>) -> f64 {
    density_tokens(system.unwrap_or("")) + definitions.as_ref().map_or(0.0, |d| density_tokens(&json::to_string(d)))
}

/// Session `name` forked at message `at` as `fork`, at once, even while a turn runs in it: a fork reads
/// only what its parent's logs held at its message and before (store's fork), which a turn only appends
/// to, as the page's reads of a running session do; a call it shares without a result gets one as its
/// first turn starts (mend); a Claude Code session's fork resumes its parent's conversation there, as a
/// conversation of its own (claude.rs), and Claude Code gives a call it shares without a result one. Its parent's prompt, which its requests carry (context.rs), is the one as
/// it was forked, and its settings its parent's, but with no companion, channel or board of its own.
pub fn fork(app: &App, name: &str, at: u64, fork: &str) -> Result<(), String> {
    let (parent, own) = (app.session(name), app.profile(name)?);
    // a Claude Code session's fork starts from its conversation where the message is (claude::fork_point)
    let claude_fork = match claude::command(app, name)? {
        Some(_) => Some(claude::fork_point(&own, &parent, at)?.ok_or_else(|| format!("{name} hasn't started Claude Code yet, which a fork resumes: fork it once its first turn has begun"))?),
        None => None,
    };
    let path = app.root.join(fork); // claimed here, as the fork is made
    std::fs::create_dir(&path).map_err(|e| format!("can't fork {name} as {fork}: {e}"))?;
    let child = Session::fork(&parent, at, path);
    if let Some(prompt) = parent.last("prompt") {
        child.append("prompt", prompt);
    }
    settings::write(&app.profile_path(fork), &SessionSettings { companion: None, accompanies: None, auto: false, channels: Default::default(), boards: Default::default(), claude_session: None, claude_fork, ..own })
}

/// A session's thread, which does its `jobs` (Worker), and first those a turn took from them but left
/// for after it (`later`). A job that panics (a file edited into something the library can't read)
/// fails, and the next runs. Out of jobs, it tells the hub how many it has taken (Msg::Idle), so the
/// hub sends it the user's next queued turn, if it was sent no other.
pub fn work(app: &App, name: &str, jobs: Receiver<(u64, Job)>) {
    let (later, taken, sent, told) = (RefCell::new(VecDeque::new()), Cell::new(0), RefCell::new(None), RefCell::new(None));
    let took = |job: (u64, Job)| { taken.set(taken.get() + 1); job };
    loop {
        let next = later.borrow_mut().pop_front().or_else(|| jobs.try_recv().ok().map(took));
        let next = next.or_else(|| {
            app.tell(name, Msg::Idle(taken.get()));
            jobs.recv().ok().map(took)
        });
        let Some((id, job)) = next else { return };
        let (stop, halt) = channel();
        let done = catch_unwind(AssertUnwindSafe(|| {
            let s = app.session(name);
            Worker { app, name, remembered: memories(&s), s, halt, jobs: &jobs, taken: &taken, later: &later, sent: &sent, told: &told }.run(id, job, stop)
        }));
        if done.is_err() {
            app.tell(name, Msg::Event(Event::Forming(false)));
            app.tell(name, Msg::Event(Event::End(Some("the session's thread failed; the server's output says why".into()))));
        }
        app.tell(name, Msg::Done(id));
    }
}

/// A job in a session, as it reads the session's files again; where it hears that the user has
/// stopped its turn (the hub holds the other end while the turn runs, and lets go of it to stop it);
/// and the session's jobs, from which a turn takes what the partner tells it, the rest left for later.
pub struct Worker<'a> {
    pub app: &'a App,
    pub name: &'a str,
    pub s: Session,
    halt: Receiver<()>,
    pub jobs: &'a Receiver<(u64, Job)>,
    pub taken: &'a Cell<u64>, // how many jobs the thread has taken from `jobs`
    pub later: &'a RefCell<VecDeque<(u64, Job)>>,
    sent: &'a RefCell<Option<Sent>>, // the last request the session's steps sent
    told: &'a RefCell<Option<context::Sections>>, // what the session's context messages have said, after a restart known again from the log (context::last)
    remembered: u64,                  // the memories the session had as the job began, for the pages' count of those it forms (Memory)
}

impl Worker<'_> {
    pub fn tell(&self, msg: Msg) { self.app.tell(self.name, msg) }

    /// An event for the pages following the job.
    pub fn event(&self, event: Event) { self.tell(Msg::Event(event)) }

    /// The pages told that the log has grown, and to what length.
    pub fn logged(&self) { self.tell(Msg::Logged(self.s.count("messages"))) }

    /// Whether the user has stopped the turn: then a reply streaming in stops where it is (and joins
    /// the log so), a call not yet run doesn't run (STOPPED is its result), one running ends (its
    /// tool's run hears so), a memory forming is dropped, and no step comes after.
    pub fn stopped(&self) -> bool { self.halt.try_recv() == Err(TryRecvError::Disconnected) }

    /// Job `id`; `stop` the hub holds while its turn runs.
    fn run(&self, id: u64, job: Job, stop: Sender<()>) {
        match job {
            Job::Say { text } => self.chat(id, stop, text.map(|text| said("user", text))),
            Job::Hear(Heard { from, text }) | Job::Notice(Heard { from, text }) => self.chat(id, stop, Some(said(&from, text))),
            Job::Fold { answer, .. } => drop(answer.send(Ok(None))), // no turn runs the Claude Code that sent it: it goes as it came
        }
    }

    /// A turn from message `said` (or none), as the pages hear it: its start, the turn (hub's Event),
    /// its end, which then goes to the session's partner (hand_over); then the memories after it form.
    fn chat(&self, id: u64, stop: Sender<()>, said: Option<Value>) {
        self.tell(Msg::Start(id, stop));
        let start = self.s.count("messages");
        let ended = self.turn(said);
        let auto = self.app.ask_session(self.name, Msg::Ended);
        self.event(Event::End(ended.clone().err()));
        self.hand_over(start, ended, auto);
        if let Ok(setup) = Setup::new(self.app, self.name) { self.form(&setup); }
    }

    /// A chat turn: the log mended if the server stopped in a step (mend), its message joins the log,
    /// then steps run, as many as it takes, until a reply answers (calls no tools, and its reasoning
    /// didn't loop: then the next step goes on from it) and the partner has told the session nothing
    /// more (deliver), or the user stops it, or LOOPS replies in a row loop. After a step's calls, the
    /// user's messages queued meanwhile join the turn (take_queued); those queued when it answers wait
    /// for its end, turns of their own. Without a message, the turn continues the
    /// log as it is: after an interruption the context ends with the user's message or the tool
    /// results, and after a reply cut short with that reply, which the Messages API continues (a
    /// prefill).
    fn turn(&self, said: Option<Value>) -> Result<(), String> {
        self.mend()?;
        if let Some(command) = claude::command(self.app, self.name)? {
            let said = said.ok_or(claude::NO_CONTINUE)?;
            append(&self.s, &said, &self.app.profile(self.name)?.config);
            self.logged();
            return self.claude_turn(&command, &said);
        }
        if let Some(said) = said {
            self.join(said)?;
        }
        self.deliver()?;
        self.logged();
        let mut routing = crate::responses::TurnState::default();
        let mut outgoing = image::Outgoing::new();
        let mut loops = 0; // replies in a row whose reasoning looped
        let mut nudges = 0; // requests in a row ChatGPT blocked, each answered with a "." (BLOCKED)
        loop {
            if self.stopped() { return Err(STOPPED.into()) }
            let stepped = match self.step(&mut routing, &mut outgoing) {
                Err(why) if why.starts_with("ChatGPT") && why.contains(BLOCKED) && nudges < NUDGES => {
                    nudges += 1;
                    self.event(Event::Retry { n: nudges, of: NUDGES, why: format!("{why}; sending \".\" and asking again") });
                    self.join(self::said("user", ".".into()))?;
                    self.logged();
                    continue;
                }
                stepped => { nudges = 0; stepped? }
            };
            loops = if stepped == Stepped::Looped { loops + 1 } else { 0 };
            if loops == LOOPS { return Err(LOOPED.into()) }
            if stepped == Stepped::Called { self.take_queued()? }
            if !self.deliver()? && stepped == Stepped::Answered { return Ok(()) }
        }
    }

    /// A step the server stopped in, its reply's calls logged but not their results: each call gets a
    /// failed result (UNFINISHED), so the log answers every call before a turn goes on from it.
    fn mend(&self) -> Result<(), String> {
        let n = self.s.count("messages");
        let last = if n > 0 { self.s.read("messages", n - 1) } else { Value::Null };
        let calls = last["content"].arr().iter().filter(|b| last["participant"] == "assistant" && b.kind() == "tool_use");
        let results: Vec<Value> = calls.map(|call| tools::result(call, Err(UNFINISHED.into()))).collect();
        if !results.is_empty() {
            append(&self.s, &obj! {"participant" => "user", "content" => results}, &self.app.profile(self.name)?.config);
        }
        Ok(())
    }

    /// What the session's partner has told it meanwhile, and its notices (channels' posts, boards'
    /// changes), join the log, each as its sender's message; the session's other jobs wait for the turn
    /// to end. Whether it heard anything.
    fn deliver(&self) -> Result<bool, String> {
        let mut heard = false;
        while let Ok((id, job)) = self.jobs.try_recv() {
            self.taken.set(self.taken.get() + 1);
            match job {
                Job::Hear(Heard { from, text }) | Job::Notice(Heard { from, text }) => {
                    self.join(said(&from, text))?;
                    heard = true;
                }
                job => self.later.borrow_mut().push_back((id, job)),
            }
        }
        if heard { self.logged() }
        Ok(heard)
    }

    /// A message joins the log, the user's, the partner's or a notice: after the context message, if
    /// that says what the last one didn't, so the model reads what's true now before what it's told.
    fn join(&self, message: Value) -> Result<(), String> {
        let setup = Setup::new(self.app, self.name)?;
        self.update_context(&setup);
        append(&self.s, &message, &setup.settings.config);
        Ok(())
    }

    /// The context message appended if it says what the last one didn't (context.rs); whether it was.
    fn update_context(&self, setup: &Setup) -> bool {
        let mut saved = self.told.borrow_mut();
        let last = saved.get_or_insert_with(|| context::last(&self.s));
        let Some(message) = context::message(last, &setup.context) else { return false };
        append(&self.s, &message, &setup.settings.config);
        last.clone_from(&setup.context);
        true
    }

    /// The user's messages queued while the turn ran (Msg::Take) join the log, each as its own message,
    /// after the step's calls' results, so the next step sees them rather than the turn after it.
    fn take_queued(&self) -> Result<(), String> {
        let taken: Vec<String> = self.app.ask_session(self.name, Msg::Take);
        for text in &taken {
            self.join(said("user", text.clone()))?;
        }
        if !taken.is_empty() { self.logged() }
        Ok(())
    }

    /// The turn that started at message `start` and `ended` so, to the session's partner, if it has
    /// one: if the turn ended by itself, what it said and ran, if `auto` (Auto on as it ended) or the
    /// partner is owed it (companion::owed); else Auto goes off for both, and the partner, if owed an
    /// answer, hears why there's none.
    fn hand_over(&self, start: u64, ended: Result<(), String>, auto: bool) {
        let Ok(settings) = self.app.profile(self.name) else { return };
        let Some(partner) = settings.partner() else { return };
        let n = self.s.count("messages");
        let turn: Vec<Value> = if n > start { self.s.span("messages", start, n - 1).collect() } else { vec![] };
        let told = match ended {
            Ok(()) => companion::ended(self.name, &turn),
            Err(why) => {
                if auto {
                    let _ = self.app.ask(|reply| Routed::Auto(self.name.into(), false, reply));
                }
                if !companion::owed(&turn, partner) { return }
                format!("(its turn ended before it could answer: {why})")
            }
        };
        if auto || companion::owed(&turn, partner) {
            self.app.ask_session(partner, |numbered| Msg::Job(Job::Hear(companion::heard(self.name, How::Ended, &told)), numbered));
        }
    }

    /// One step: the context compiles and streams into a request, the reply streams to the pages and
    /// joins the log, and the tools it calls run, their results joining the log; then memories form.
    /// How it ended.
    fn step(&self, routing: &mut crate::responses::TurnState, outgoing: &mut image::Outgoing) -> Result<Stepped, String> {
        let (s, mut setup) = (&self.s, Setup::new(self.app, self.name)?);
        let (cfg, reserve) = (&setup.settings.config, setup.settings.reserve);
        if s.last("prompt").as_ref() != Some(&setup.prompt) { // its first request's, which every request after carries, with the tools it gained since (context.rs)
            s.append("prompt", setup.prompt.clone());
        }
        // Only the next request has the fileless images returned by MCP. Subsequent requests
        // see lightweight placeholders, just as the log and memory requests do.
        let sending: f64 = outgoing.values().map(raw_tokens).sum();
        let mut turns = self.compile(&setup, costs::unlearnt(s), sending)?;
        if self.update_context(&setup) { // changed with no message to go before, as between a step's calls and the next
            self.logged();
            turns = self.compile(&setup, costs::unlearnt(s), sending)?;
        }
        if let Some(fold) = costs::fold(s) { self.event(Event::Fold(fold)) }
        let head = setup.settings.request_head(&setup.settings.model, reserve, setup.system.as_deref(), setup.definitions.as_ref());
        // the reply's reasoning as it streams, which stops the reply once it's looping
        let (mut reasoning, mut checked, mut looped) = (String::new(), 0, false);
        let piece = |piece| {
            if setup.llm.chatgpt.is_none() && let Piece::Thinking(more) = &piece {
                reasoning.push_str(more);
                if reasoning.len() >= checked + LOOP_CHECK {
                    checked = reasoning.len();
                    looped = looping(&reasoning);
                }
            }
            self.event(Event::Piece(piece));
            !self.stopped() && !looped
        };
        let retrying = |n, why: &str| self.event(Event::Retry { n, of: RETRIES.len(), why: why.into() });
        // the turns past those the last request had: if it goes on from that one, they're new, no source has them,
        // and nothing is spliced; if the context folded, its cache is built from pieces first. After a restart, the
        // last request is known again from the log: the last reply's compile, rendered as the log then was
        if self.sent.borrow().is_none() {
            *self.sent.borrow_mut() = costs::last_request(s).map(|(compile, end)| Sent { head: head.clone(), turns: connectome::emit::sent(s, &compile, end, cfg) });
        }
        let spliced = self.sent.borrow().as_ref().and_then(|last| {
            let kept = last.turns.iter().zip(&turns).take_while(|(a, b)| a.content == b.content).count(); // the same blocks are the same message, its marks aside
            splice(&setup, s, &head, &turns, kept, Copying::Fold(last), &mut Reader::new(s, false))
        });
        setup.llm.images.outgoing = std::mem::take(outgoing);
        let reply = setup.llm.messages(head.clone(), &turns, &mut Reader::new(s, false), Some(routing), piece, &|| self.stopped(), retrying);
        setup.llm.images.outgoing.clear();
        let reply = reply.map_err(|why| if self.stopped() { STOPPED.into() } else { why })?;
        *self.sent.borrow_mut() = Some(Sent { head, turns });
        self.spend(&setup, For::Reply, spliced.into_iter().collect());
        append(s, &obj! {"participant" => "assistant", "content" => reply["content"].clone()}, cfg);
        self.logged();
        // a reply cut short once its text or reasoning began is kept as far as it came, and the turn ends there:
        // Continue goes on from it
        if let Some(why) = reply["cut"].as_str() { return Err(format!("{why}; the reply is kept as far as it came")) }
        if setup.llm.chatgpt.is_some() && reply["stopReason"] == "max_tokens" {
            return Err("ChatGPT output reached its limit. Press Continue to resume.".into());
        }
        if looped { return Ok(Stepped::Looped) }
        let calls = reply["content"].arr().iter().filter(|b| b.kind() == "tool_use");
        let run = |call: &Value| if call["name"] == ask::NAME && setup.settings.questions { self.ask_user(call) } else { self.approve(&setup, call).map_or_else(|why| tools::result(call, Err(why.into())), |()| {
            self.event(Event::Running { id: call["id"].as_str().unwrap_or("").into(), tool: call["name"].as_str().unwrap_or("").into() });
            setup.tools.call(call, &|| self.stopped())
        }) };
        let results = calls.map(|call| if self.stopped() { tools::result(call, Err(STOPPED.into())) } else { run(call) });
        let mut results: Vec<Value> = results.inspect(|result| self.event(Event::Result(brief(result.clone())))).collect();
        let called = !results.is_empty();
        if called {
            *outgoing = image::separate(s.count("messages"), &mut results);
            append(s, &obj! {"participant" => "user", "content" => results}, cfg);
            self.logged();
            if !setup.boards.is_empty() { // what its calls changed on its boards is its doing
                self.app.hub.send(Routed::Stepped(self.name.into())).expect("the hub runs");
            }
        }
        if self.stopped() { return Err(STOPPED.into()) }
        if !called { return Ok(Stepped::Answered) }
        self.form(&setup);
        Ok(Stepped::Called)
    }

    /// The context for a request that carries `setup.overhead` besides it (the system prompt and tools)
    /// and `sending` tokens of fileless image results not kept in history,
    /// compiled from the log (its caller tells the pages how it folded, costs::fold): past `fold_above` (a prompt) it folds, down to
    /// fold_to, as many memories forming first as that takes, and never unfolds (Fit::unfolds): neither back
    /// up to fold_to when a fold went under it, nor to fill room it has (the library's config.unfold_below
    /// goes unused), since an unfold re-reads everything after it, as a fold does, for no need, and as
    /// calibration moves prices the context would unfold and fold back again and again; so a context may
    /// sit under fold_to, as its last fold left it. `reported` is the prompt the last request
    /// carried, by its provider's count, unless a compile has learnt from it. A step's request is compiled
    /// so, and a Claude Code session's (claude_fold.rs).
    pub fn compile(&self, setup: &Setup, reported: Option<f64>, sending: f64) -> Result<Vec<Turn>, String> {
        let (s, cfg, reserve) = (&self.s, &setup.settings.config, setup.settings.reserve);
        let (reported, last) = (reported.map(|prompt| prompt - setup.overhead), current(s));
        // how much bigger that context was than its compile thought, in a sample calibration learns
        // from: calibration takes steps to catch up, and the context compiles that much smaller meanwhile
        let lag = reported.map(|u| u / last.armed).filter(|r| (1.0..=1.8).contains(r)).unwrap_or(1.0);
        // what the context may take: the window less what every request carries and the reply, smaller by the
        // lag, so the request and its answer fit even at the library's grace over budget
        let room = (setup.settings.window - setup.overhead - sending - reserve) / lag / (1.0 + cfg.over_budget_grace);
        // past fold_above (a prompt, so less what every request carries, and the lag) it folds, down to fold_to
        let context = |prompt: f64| ((prompt - setup.overhead - sending) / lag).min(room);
        let over = context(setup.settings.fold_above);
        let to = context(setup.settings.fold_to).min(over);
        let fit = Fit { over, to, limit: (room * (1.0 + cfg.over_budget_grace)).floor(), reach: true, unfolds: false };
        let mut compiled = select(s, &fit, reported.map_or(last, |u| last.observe(u)), cfg);
        // a context that folds (past fold_above) short of fold_to is refused, which escalates the session, so the
        // memories it waits for form at once, as many as it takes: while one forms, and while memories can make
        // the room (the head, the messages no chunk holds yet and the tail fit without them); if they can't, it goes as it
        // is, if the window takes it, the memories it waits for forming while they can make it fit there
        // (a reply without a memory is tried again, attempt_limit times since the log grew, and then a lift goes
        // past it; a call that fails would fail again)
        let mut failed = None;
        for fit in [fit, Fit { reach: false, ..fit }] {
            if let Err(r) = &compiled && r.actual > r.budget && !fit.reach {
                compiled = select(s, &fit, current(s), cfg);
            }
            while let Err(r) = &compiled && r.actual > r.budget && r.head + r.open + r.tail <= r.budget {
                match self.form(setup) {
                    Formed::Memory => compiled = select(s, &fit, current(s), cfg),
                    Formed::Unused(why) => failed = Some(why),
                    Formed::Nothing => break,
                    Formed::Failed(why) => {
                        failed = Some(why);
                        break;
                    }
                }
            }
        }
        if self.stopped() { return Err(STOPPED.into()) } // before the request
        let explained = |r: Refusal| refused(&r, setup) + &failed.or_else(|| stalled(s, cfg)).map_or(String::new(), |why| format!(" A memory it waits for doesn't form: {why}."));
        compiled.map_err(explained)
    }

    /// Whether the user lets a call run. A shell command the guard refuses doesn't, and one it finds
    /// risky asks (guard.rs). A tool that doesn't ask, or that the session always allows,
    /// runs at once (and a call to no tool fails at once); otherwise the hub asks the pages and decides
    /// by a page's answer, however long that takes (a page that comes in later asks again), or until the
    /// user stops the turn.
    fn approve(&self, setup: &Setup, call: &Value) -> Result<(), String> {
        let (id, tool) = (call["id"].as_str().unwrap_or(""), call["name"].as_str().unwrap_or(""));
        let own = self.app.profile(self.name)?;
        // a command the guard refuses fails, saying why; one it finds risky asks, whatever the session allows
        let why = match guard::judge(&own, tool, &call["input"]) {
            Some(v) if v.decision == guard::Decision::Deny => return Err(v.reason()),
            Some(v) if v.decision == guard::Decision::Ask => Some(v.reason()),
            _ => None,
        };
        if why.is_none() && (!setup.tools.asking().contains(&tool) || own.allow.contains(tool)) {
            return Ok(());
        }
        let (answer, answered) = channel();
        self.tell(Msg::Ask { call: Asking { id: id.into(), tool: tool.into(), input: call["input"].clone(), agent: None, why }, answer });
        answered.recv().unwrap_or_else(|_| Err(DENIED.into())).map(drop)
    }

    /// Questions for the user (tools/ask.rs): the hub asks the pages, whatever the session always
    /// allows, and the result is what the user answered, or that they declined (or that the turn was
    /// stopped), however long they take.
    fn ask_user(&self, call: &Value) -> Value {
        let (answer, answered) = channel();
        let asking = Asking { id: call["id"].as_str().unwrap_or("").into(), tool: ask::NAME.into(), input: call["input"].clone(), agent: None, why: None };
        self.tell(Msg::Ask { call: asking, answer });
        let outcome = match answered.recv().unwrap_or_else(|_| Err(DENIED.into())) {
            Ok(given) => Ok(ask::told(&given).into()),
            Err(why) if why == DENIED => Err(ask::DECLINED.into()),
            Err(why) => Err(why.into()),
        };
        tools::result(call, outcome)
    }

    /// Memories form (memory::drive), the pages told while they do; none once the turn is stopped.
    pub(crate) fn form(&self, setup: &Setup) -> Formed {
        if self.stopped() { return Formed::Nothing }
        self.event(Event::Forming(true));
        let tried = self.s.count("attempts");
        // a Claude Code session's memories are written by Claude Code, a run each (claude_memory.rs); others' by requests to the session's provider
        let cfg = &setup.settings.config;
        let (drove, ended, spliced) = match claude::command(self.app, self.name).ok().flatten() {
            Some(command) => {
                let mut remembering = Remembering { worker: self, command, ended: None };
                (drive(&self.s, &mut remembering, cfg), remembering.ended, vec![])
            }
            None => {
                let mut summarizer = Summarizer { setup, worker: self, ended: None, spliced: vec![] };
                (drive(&self.s, &mut summarizer, cfg), summarizer.ended, summarizer.spliced)
            }
        };
        let formed = match drove {
            Err(why) => Formed::Failed(why),
            Ok(_) if self.s.count("attempts") > tried => Formed::Unused(match ended {
                Some((ended, _)) if ended == "refusal" => "the summarizer refused to write it, and memories stop forming until that's mended".into(),
                Some((ended, max)) if ended == "max_tokens" => format!("the summarizer's reply ran out of its {max} tokens, its reasoning included, before it wrote the memory (Memory max tokens, config.compression_max_tokens)"),
                ended => format!("the summarizer's reply ended ({}) without a memory in it", ended.map_or("nothing".into(), |(ended, _)| ended)),
            }),
            Ok(true) => Formed::Memory,
            Ok(false) => Formed::Nothing,
        };
        if let Formed::Unused(why) | Formed::Failed(why) = &formed {
            eprintln!("{}: forming a memory: {why}", self.name);
        }
        self.spend(setup, For::Memories, spliced);
        self.event(Event::Forming(false));
        formed
    }

    /// What the step's requests used since this was last told (Llm::spent), for `what`, and what the
    /// splices before them came to, join the session's costs log; the pages hear the totals, and a
    /// reply's prompt.
    fn spend(&self, setup: &Setup, what: For, spliced: Vec<Value>) {
        let meter = setup.llm.spent.take();
        let input = meter.used.input;
        if let Some(spent) = costs::spend(&self.s, what, meter, None, None, spliced) {
            self.event(Event::Spent(spent));
            if what == For::Reply { self.event(Event::Prompt(input)) }
        }
    }
}
