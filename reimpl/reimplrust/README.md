# connectome (Rust)

A port of `../reimplclean2` (a clean reimplementation of `@animalabs/context-manager` 0.10.1's
autobiographical compaction) and a web app around it.

- `connectome/`: the library, over serde_json (with smart-default and itertools). A session is
  append-only JSONL files on disk (`store.rs`), in the same format the Python port writes, so either
  can carry on from the other's files while memories merge by count. One thing differs from the
  port: by default a merge takes the fewest memories of the layer below, at least `min_merge_memories`
  (3 by default; 2 when a compile can't fold far enough without), that hold `target_chunk_tokens`, as chunks close, so a merge's request stays about the same size however
  long memories are, and its record says what it merged (`merges`). And where the library only
  merges within a layer, a compile that can't fold enough lifts: each layer keeps memories no merge
  has taken yet, short of a group, and with enough layers those and the tail outgrow the window with
  nothing left to fold, so the oldest of them past the top layer's, across layers, the fewest (again at
  least `min_merge_memories`) that hold `target_chunk_tokens`, merge into a memory one layer above the highest it takes (`memory.rs`,
  `lifted`), even past a memory that keeps failing, which would hold back any other. A merge shows an L1 it takes as the L1's recall pair, not its chunk raw as the library does, so it doesn't
  read the chunk again (15k tokens at a first run's preset). `merge_by_count` merges `merge_threshold` at a time, shows
  an L1 as its chunk raw and never lifts, as the port does
  (the differential test runs that way); a memory without `merges` is read as such a group, so a
  session that merged by count goes on by tokens from where it was. The head (`head_window_tokens`, the
  library's `headWindowTokens`; 0 in the library's settings, 10k in a first run's preset): the oldest messages, up to that many tokens, stay raw at
  the context's start, and every memory's request starts with them, their reasoning left out, so a
  memory is written in the agent's own voice and the context doesn't become all summaries. It's
  measured uncalibrated, and once a chunk has closed it is what came before it, so it never moves
  (the library's moves with calibration, and can overlap chunks). A compile plans the context from prices and block shapes only (`emit::select`), and
  an `emit::Reader` reads each block from disk as the caller writes the request, so neither a
  session nor a context is held in memory.
- `connectome/src/bin/replay.rs`: replays a scripted session, for the tests.
- `app/`: `connectome-web`, a chat with a model whose context the library manages, in one web page
  that shows the memory pyramid and what the context shows, forks a session at any message, and
  copies any bubble as written (a reply's markdown and math as the model wrote them). It
  speaks the Anthropic Messages API (Anthropic, DeepSeek at `https://api.deepseek.com/anthropic`,
  OpenRouter at `https://openrouter.ai/api/v1`), each request body streaming in chunks straight from
  the session's files, over ureq with TLS compiled in (rustls, ring, and Mozilla's root
  certificates), so the binary needs nothing from the system but sockets. Its threads share nothing
  that changes: each request has one (`api.rs`), the hub owns the settings files and what the pages
  following a session hear (`hub.rs`), and each session has one, which runs its turns and alone
  writes its log (`work.rs`).

The page draws itself with Preact, its templates written with htm, as a function of what it shows:
the session as the server has it, its log's messages, and the turn it follows, which only the page's
actions change. A turn it follows goes through phases the line under the chat shows (waiting for the
model, streaming, asking whether a call may run, running a call, which its card says too, its
request tried again, and why, forming memories: which memory of those due, the layer and messages
it covers, and where its request is, in prefill (its prompt's estimated tokens), thinking or
generating (the tokens come so far), and for how long, as in "Forming memory 2 of 5 (L1, messages
230–251): thinking · ~392 tokens · 0:41"); its reply streams in below the log and is drawn at
most once a frame, its finished markdown blocks once. Opening a session shows its log's newest 200
messages; scrolling up, two views from the top, loads the 200 before them, until the first, so
they're there before the view gets to them, and the messages in view stay where they are as they go
in above, even mid-scroll (the browser's scroll anchoring). The log follows a reply only while the
view is at its end. The sessions on the left start with Recent, every session the most recently changed first (its log's
last message), with its workspace and when, 10 at a time (More shows 10 more); then each workspace's,
newest first too, a fork under its parent and a companion under its session, a session counting as
changed when any of them did; the list is read again every 20 s while the page shows. A tab on each edge of the chat hides the side next to it, or shows it again, as
this browser remembers. The page shows the assistant's text as markdown, through marked and then
DOMPurify, which keeps only the HTML markdown makes, so a reply can neither run code on the page nor
load anything; its math (`$…$` or `\(…\)` inline, `$$…$$` or `\[…\]` displayed) KaTeX sets in its
own fonts, and highlight.js colors its code blocks. These, jsdiff for edits' diffs, Preact and htm
are in `app/vendor/` as published, built in.

**Tiles** (the pane icon next to Settings) fills the page with independent chats. The first overview
starts with the current session and recent sessions. The arrow next to a tile's name picks a session,
most recently changed first, with a search box. Picking one already on the desk swaps the two places
(or moves it to an empty tile). Changing a session saves the layout; **Edit layout** stages changes
until Save, including the name, splits into rows or columns, dragging dividers and removing tiles.
The + starts a grid up to 5 × 5, one pane above three, or a copy of the current layout. The tabs
switch layouts. The server keeps them in `ROOT/tiles.json` (`GET` and `POST /api/tiles`, with a
revision so stale pages can't overwrite newer changes); each browser remembers its last tab.

The session names take their colors from the sidebar. Displaying a grid doesn't mark all its sessions
seen: expanding a tile or focusing its chat does. Click a name to expand it, Escape to return, or
use the waiting/failed counts to visit sessions needing attention. A chat has its own scroll position,
draft, queue, approvals, questions, Send, Continue and Stop. Each tile starts with the newest 40
messages and loads earlier ones on scroll. The chats share one HTTP/1.1 connection (`POST
/api/tiles/stream` with `{sessions: [name, ...]}`, one `[name, event]` per line), leaving connections
free for actions. This uses the ordinary chat's event stream and controls, with a separate DOM root
per tile. Switching layouts doesn't stop any session or start any model request.

The page's Record button, beside Send and Continue, writes what the microphone hears into the message
box as it's heard, and never sends it: you send it, or any part of it, when you choose, and the
recording goes on into the emptied box. The page streams the microphone (16-bit samples at the
browser's rate, a tenth of a second at a time) to Speechmatics' real-time API itself, on a key that
lasts a minute, which the server asks Speechmatics for with the API key in settings.json (`POST
/api/transcription/open`, `transcription.rs`), so the API key never reaches the page; a session
started on the short key goes on past its minute. Each piece Speechmatics finishes goes on the end of
the session's draft: into the box if the page shows that session (the cursor staying where it is),
else into its draft.json, so the recording goes on into its session while the page shows another.
Each new speaker starts a paragraph with Speechmatics' label for them (`S1: …`, `UU` unknown), as
does the first piece in an empty box. A line above the box shows how long it has recorded and what
Speechmatics hears but hasn't finished. A connection that drops after working for 10 s is made
again, the audio waiting meanwhile, and its speaker labels start again; one that fails sooner, or
after an error, ends the recording, saying why. Stop turns the microphone off at once, and
Speechmatics finishes what it heard. Without a key, Record opens Settings on its Transcription tab.

The page also shows what a session's requests have used, from the session's `costs.jsonl`
(`costs.rs`): a record for each step's reply and each round of memories, `{id, for, used, total}`.
`used` is `{cost, input, cached, output}`: dollars as the provider reports them (OpenRouter does, in
each reply's usage; null while none has), the prompts' tokens, of them those read from the cache,
and the replies'. `total` is the running totals by what they were for, `{reply, memories}`, each the
same. A reply's record also says which `message` it is and which `compile` its request was built
from: its prompt, as the provider counted it, is the context the page shows (the compile's estimate
before there is one), and calibrates the compile after it. The page shows the cost of replies, of
memories and in all, from the last record. A fork's costs count only its own requests. Where the
context folded before a reply (its compile shows other chunks and memories than the reply's before
it did), the page draws a line before it: what it shows instead of what, and the tokens that saves,
priced as the planner prices them.

`.github/workflows/connectome-web.yml` builds standalone binaries on GitHub's runners: Linux
(static, x86_64 and arm64), Windows (x86_64) and macOS (arm64 and x86_64). On Linux, `make` builds the static release for the host architecture. It needs
`rustup target add "$(uname -m)-unknown-linux-musl"`, a musl C compiler (`musl-tools` on Ubuntu,
`pkgsMusl.stdenv.cc` in a Nix shell with rustup), GNU make and binutils. It checks with `readelf`
that the executable needs neither an ELF interpreter nor any shared libraries before replacing
`target/release/connectome-web` atomically. Distribute this build. A plain `cargo build --release`
on Linux can overwrite it with a host build that depends on the local loader, which Nix garbage
collection can remove. On Windows and macOS use `cargo build --release`.

The static executable still needs any external programs you configure or use (e.g. Claude Code,
bash or bubblewrap); their own dependencies are separate.

```sh
make    # Linux
./target/release/connectome-web        # opens http://127.0.0.1:8080; add a provider's key in its Settings
```

### Track ChatGPT usage

The sidebar estimates ChatGPT credits for replies, memory generation and web searches.
Open **Settings → Usage** or **All sessions** to compare sessions on each connection.
**Last 7 days** is a rolling period. **All tracked** starts with the first recorded
ChatGPT request after this update. The old token and dollar totals remain in **Context**.
Older logs lack reliable times, provider or model information and are excluded from estimates.

The session's `costs.jsonl` records the time, opaque connection ID, requested model,
token counts and estimated credits for ChatGPT requests with reported usage.
A fork counts only its own requests. The estimate uses [OpenAI's personal Standard
rates](https://learn.chatgpt.com/docs/pricing) as of December 12, 2026, pricing cached
input separately. New rates can be added in `app/src/plan_usage.rs`. Each record keeps its
original estimate. Unknown models contribute tokens only. **Share** compares priced
credits on that connection across the harness. Plan discounts, speed settings, extra
fees, usage outside the harness and requests missing usage data can affect actual charges.

When **Settings → Search** uses ChatGPT, the calling session records a separate
search row, even if the conversation uses another provider or calls through the
Connectome MCP server. SearXNG calls and searches handled directly by another
provider add no ChatGPT credits. The panel reads local logs and makes no model
or account requests. [Check plan usage](https://chatgpt.com/settings/usage) opens
the account dashboard for actual plan limits.

### Codex limits for the selected ChatGPT provider

The **Codex limits** row under the session's provider and model shows percentages used and reset
times as reported by the local Codex CLI, not calculated from tracked credits. These are Codex's
windows; the ChatGPT app may impose a separate limit on Connectome. **Manage usage** still opens
the ChatGPT dashboard. Changing the provider discards that display, even if a check is in progress.

With `codex` on the server's PATH, **Check limits** asks its signed-in account on demand. For
automatic checks when the sidebar is visible (on selection, then once a minute), set the server's
`CONNECTOME_CODEX_BIN` to the absolute executable path, or add `ROOT/codex.json` (`{}` uses PATH).
An example with optional, separate Codex profiles for two providers:

```json
{
  "binary": "/absolute/path/to/codex",
  "homes": {
    "ChatGPT (one@example.org)": "/home/user/.codex",
    "ChatGPT (two@example.org)": "/home/user/.codex-other"
  }
}
```

Only the server operator should be able to write this file. The environment variable overrides
`binary`. The `homes` keys are exact provider names, the values absolute `CODEX_HOME` directories
already signed in through Codex. Unlisted providers use the server's normal Codex profile. The
server checks email and, when supplied, workspace identity. A mismatch shows no percentages; if the
ChatGPT connection has no workspace ID the page labels the match as email only. A check uses only
`account/read` and `account/rateLimits/read` after initializing `codex app-server` over stdio.
It makes no model request, sends no conversation or Connectome credentials, and doesn't change the
provider used for inference. Recent checks are cached in memory for up to 50 seconds; manual refresh
can recheck after 5 seconds. No Codex install is needed to chat.

### Use your ChatGPT account

Open **Settings → Providers → Continue with ChatGPT**. Complete sign-in on the computer
running `connectome-web` and approve Connectome's use of your ChatGPT plan. A phone or
remote browser can use the provider after sign-in. Choose the new account and model in
the session settings, or under **Settings → Presets** for new sessions. Each connected
account has its own available models, **Refresh models**, and **Sign out**.

ChatGPT sometimes refuses a harmless request with `invalid_request_error: Request blocked.`; a user's
message of "." and the request again mostly gets the reply. A turn does that itself, up to 3 times in
a row (the line under the chat says so), each "." joining the log as yours; a fourth block ends the turn.

To continue a shared ChatGPT conversation, choose **New session → Import from → ChatGPT share link**,
paste the public link, and select the preset for the new session. **Review import** shows the message
and reply counts before creation. A **Saved ChatGPT page** can contain just the turns visible when
the browser saved it. For a long thread, use **Capture a long chat from its open tab** in the import
dialog or select **ChatGPT conversation JSON** and choose the conversation from your unzipped ChatGPT
data export. Only the selected conversation is sent to the harness. The harness imports the displayed
user and assistant text in order. It skips tools, hidden messages, and attachment data.

**Reasoning effort** in a preset or session applies to replies and memories. **Provider default**
leaves the effort field out of requests, including those sent to an OpenRouter preset. Select a level
for an explicit override, or set `"reasoning_effort": "high"` in the preset or session JSON.

Chat and memory requests both use your selected account. Connectome keeps its conversation
and tools locally and streams compiled turns to the public Responses API. The reply reserve
still guides context folding. ChatGPT plan requests use a local estimate to stop visible output;
the service does not provide an exact output cap or live counts of hidden reasoning.
While the model reasons, the page shows its activity. Completed reasoning items are stored
encrypted and replayed with the same account and model. If the ChatGPT stream drops, the
harness retries transient failures up to five times. Each retry carries forward the
completed reasoning and commentary before the first unfinished item or tool call. Tools
run once the response completes. If a turn still fails, its error is saved in the session's
`turn_status.json` and shown when the page reconnects.
Account registration and renewable credentials are stored server-side in the private
`ROOT/settings.json` file alongside provider keys. [ChatGPT plan usage](https://developers.openai.com/siwc/token-sharing-open-source)

Settings are JSON files you can edit by hand, read again at each use, and only you can read them,
since one holds the keys:

- `ROOT/settings.json`: `providers`, each a name with a `base` URL, a `key`, the `models` the page
  offers a session on it (the page's Settings edits them, adds providers and deletes them, all but
  those a preset is on); `presets`, what a new session can start with, by name, each a session's
  settings (below) that a new session's file starts as a copy of (the page's new-session dialog
  chooses one, `default` if none is named, the dialog starting on the one the last session made in this browser started from, and gives the workspace, warning that without one the
  session has no bash or edit; as a workspace's path is typed there, or in a session's settings, the
  page offers the folders it can go on to, from `POST /api/folders`); the page's Settings, on its
  Presets tab, edits a preset's main fields as a session's are edited and refused, adds one as a
  copy of another, and deletes them, all but `default`, and changing one changes no session made
  before; `sandbox`, what a sandboxed command sees besides its workspace: folders read-only (`ro`) and read-write (`rw`), absolute or from `~/`, and whether it has the `network` (the page's Settings edits them, on its Sandbox tab; read again at each command, so a change needs no restart); `search`, what the `web_search` tool asks: a SearXNG
  server's address (say `http://10.0.0.139:8288`), or a ChatGPT account's provider name (the page's Settings sets it, on its Search tab); and
  `transcription`, Speechmatics' real-time transcription, which the Record button uses (the
  paperclip below it, Attach, uploads files into the session's `WORKSPACE/uploads`, up to 512 MiB
  each, a taken name numbered, and writes where each went into the message box): its API `key`
  (the page's Settings sets it, on its Transcription tab), `keys`, where keys that last a minute come
  from (`https://mp.speechmatics.com/v1/jwts?type=rt`), `url`, the WebSocket the page opens with one
  (`wss://global.rt.speechmatics.com/v2`), and `config`, Speechmatics' `transcription_config` as it is
  (by default English, its enhanced model, speaker labels, and pieces as they're heard, each finished
  within 2 s: `{"language": "en", "model": "enhanced", "diarization": "speaker", "enable_partials":
  true, "max_delay": 2}`). The
  first run writes it with a provider named `default` for `https://api.anthropic.com` without a key,
  which the page then asks for, listing `claude-sonnet-5-5`, and a preset named `default` for a window of 210k tokens,
  30k of them reserved for the reply (and its reasoning: a reply that reaches its reserve stops
  there), a prompt that folds past 85k tokens down to 65k (`fold_above`, `fold_to`), a raw head of
  10k, a raw tail of 20k, chunks of 15k, merges of 3 memories at least, memories of up to 20k tokens
  (`config.compression_max_tokens`), and,
  on Linux, bash in the sandbox. A settings.json from before presets has its `defaults`, what every
  new session started with, made the preset `default` as the app starts.
- `ROOT/NAME/session_settings.json`: the session's `provider` (by name) and `model`, its
  `workspace`, whether bash runs in the `sandbox`, whether the model can ask you `questions` (on
  unless the file says otherwise; off, it has no tool to: no `ask_user`, and Claude Code is run with
  `--disallowedTools AskUserQuestion`), whether its model takes `images` (off unless the file says
  otherwise; on, it has `read_image`), whether its requests are spliced (`splice`, off unless the
  file says otherwise; see Splicing below), whether the model reads its own `logs` (off unless the
  file says otherwise; on, its directory and a fork's parents' are bound read-only into its sandbox,
  and its context says where), whether its shell commands go through the `guard` (on unless the file
  says otherwise; see The guard below), whether it has a `schedule` (off unless the file says otherwise; see
  Schedules below), the tools it always allows (`allow`), its
  `window`, `reserve`, the band its prompt folds in (`fold_above` and `fold_to`, always numbers: past
  `fold_above` tokens the context folds, down to `fold_to` or under it, and it never unfolds, neither
  back up to `fold_to` nor to fill room it has, so `config.unfold_below` goes unused; the band the window gives is what it leaves
  the reply, down to `config.slack`, 10%, under that), its `system` prompt, and the library's settings (`config`). A new session's
  file is a copy of a preset (its workspace given on the page), and a fork's a copy of its
  parent's; a session without one has none to run with, and the page says so. The page edits the
  main fields, the chunk size (`config.target_chunk_tokens`: the tokens of text a chunk closes at,
  and that a merge gathers memories to), the least memories a merge takes (`config.min_merge_memories`, 2 or more, though a merge takes 2 when the context can't fold down to `fold_to` otherwise; it can change at any time, since each merge records what it took), the raw head (`config.head_window_tokens`: the oldest tokens, never folded, which every memory's request starts with), the raw tail (`config.recent_window_tokens`: the newest tokens, never folded) and a
  memory's max tokens (`config.compression_max_tokens`, its reasoning included: unlike the library,
  where it only lowers the 16000 a memory gets by default, it's the max_tokens a memory asks for), each saved alone as it changes (a choice at once, typing once it pauses for 2.5 s or
  leaves the field, a number only once it is one), its model one its provider lists (or any, typed,
  for a provider that lists none); `config.head_window_tokens` can't change once a chunk has closed, `config.merge_threshold` once memories have merged,
  nor `config.merge_by_count` turn on; `fold_above` and `fold_to` can't be blank, `fold_to` stays at
  most `fold_above`, and that at most what the window leaves the reply (so a smaller window needs a
  lower band first); a chunk holds more than 0 tokens; and a merge takes 2 memories or more.
- A session's `jobs` (off unless its file says otherwise; the page's checkbox Background jobs): on, its `run_job` starts a
  command that outlives its turn, in bash in its workspace and its sandbox, asking first and judged by the guard as bash is;
  `jobs` lists them and `stop_job` stops one; each one's output goes to `ROOT/.jobs/NAME/JOB.log`, which the session's sandbox
  reads but can't write, and when one ends its exit and the end of its log come to the session as a message (`app/src/jobs.rs`).
  Off, the tools fail, saying so. Claude Code sessions always have them, through connectome's MCP server.

When a session has running background jobs (`run_job`), their names and local start times appear
above its chat, in the normal view or in its own tile. The strip updates with the session colors
(`POST /api/status` with `jobs: true`) and disappears when the last job ends. Commands and logs
aren't sent in the status response.

The timer (`app/src/activity.rs`), under New session or in the Tiles toolbar: the time you've worked in the harness this
week (from Saturday; Thursday and Friday are marked as days off) and today; clicked, a calendar of
each day's, a row a work week with its total, and a day's timeline of when you worked. While you do
something on a visible page (a key, a click, a tap, moving the mouse, using the wheel), it pings the
server at most every 15 s. One timer covers all tiles, using the session under the input for “Not
coding”. It sends only a session name or null, never coordinates or keys. Model output, automatic
scrolling and running jobs don't ping. The server stamps each ping in milliseconds since 1970 and
appends it to `ROOT/activity.jsonl` (`{"at": …}` a line, which you can edit by hand). Time worked is
read from the pings alone, never counted by a clock that runs: each ping counts until the next, at
most 2 minutes, so steady work counts whole, a pause longer than 2 minutes counts 2, and pings from
two pages at once count once. The page splits that at its local midnights, so a stretch that crosses
one goes to both days, and a day is as long as the clocks make it (23 or 25 hours when they change).
The timer can be linked to your harnesses on other computers (the calendar's "Linked harnesses",
settings.json's `linked`: addresses like `http://10.0.0.140:3001`): as the page asks for its time,
the server asks each of them for its own pings (`GET /api/activity/pings`, which never asks further,
so harnesses linked both ways don't loop) and makes the stretches from all of them together, so time
on two computers at once counts once. The calendar colors each harness's share of a day and its
stretches on the day's timeline. One that doesn't answer within 4 s is left out, and the timer says
so (⚠, and why in the calendar); nothing of another's is kept, so its time is back whole once it
answers. Each harness stamps its pings with its own clock: one whose clock is more than 30 s off
this one's, the calendar warns of. Link each to the other to see the shared time on both.

A session's settings can say it's not coding ("Not coding"): from when that's on, a ping while the page shows it is logged `{"at": …, "coding": false}`, and its time, until the next ping of either kind, goes apart, shown as "not coding" in the calendar's day and left out of the totals; turning it on or off doesn't change time already logged. Only what's done on the page counts: reading without touching anything counts 2 minutes, and work
outside the harness none.

Each session's name in the sidebar, in Recent and in its workspace's group, says what it's doing:
the context bar's blue while it works (a turn, the memories after it, or turns waiting for it),
amber while it waits for you (a call to approve, or questions to answer); once it's settled, red if
its last turn failed (after its retries, or the server stopped in it: as far as you can tell, when it
started again; a turn you stop isn't a failure) since you last looked at it,
green if its log grew since then, and as it is otherwise. Looking at it is having it open in a tab
you can see, until you open another or the tab is hidden: `ROOT/.seen/NAME.json` keeps how many messages it had then, and when (`{messages, at}`,
in milliseconds since 1970), so every page, on any device, shares it, and a restart keeps it; a
new session's is made with it, and one without one (each, the first time) is taken as seen as it is. The page asks `POST
/api/status` (`{viewing, left}`, the session it shows and one it just left) every 3 s while its tab is visible, at once when
it's shown again, and as it opens another session: `working` and `asking` the hub answers from what
it holds; `failed` and `unseen` come from each session's files, a few small reads.

Moving a session to another server (`app/src/export.rs`): **Export**, beside the Session heading,
downloads it as one file, `NAME.connectome.jsonl` (`GET /api/s/NAME/export`), and New session's
"Import from: Exported session" makes a session of it (`POST /api/import?name=NAME`, up to 4 GiB),
named as the dialog says, or NAME-2 and so on if that's taken (an empty folder of that name counts as taken). An import the server stopped in the middle of leaves a hidden folder, removed as the server starts. The file is JSON lines, written and read a
line at a time: a head, `{connectome_session: 1, name, settings, draft, crontab}`, then each log as a
line `{file, records}` and its records as the session reads them, so a fork comes whole, with what it
shares of its parents, and is a session of its own where it lands. An import is checked record by
record (a file cut short or changed is refused, and leaves nothing), made in a hidden folder and moved
into place whole. What ties a session to the server it left stays behind: its partner and Auto, the
channels and boards the new server hasn't, and a Claude Code session's own conversation, which Claude
Code keeps in ~/.claude (its log, memories and costs come; its next turn starts a new Claude Code
session). Its workspace path comes as it was, and its jobs' logs and uploads stay where they were.
To move every session at once, copy `ROOT` instead.

- `ROOT/NAME/draft.json`: the message you're writing to the session, as a JSON string, saved as you
  type it (one save at a time, the newest text next) and emptied as you send it, so each session
  keeps its own and a page opening the session, here or on another device, puts it back in the box.
- `ROOT/NAME/fork.json`, in a session forked from another (made at once, even while a turn runs in its
  parent, since a fork reads only what the parent's logs held up to its message): its parent, by its path relative to the
  fork's (so `ROOT` can be moved or copied whole), the message it was forked at, and how many of the
  parent's records it shares. One from before, naming the parent by an absolute path a move leaves
  stale, is repaired as the session is read: the parent is the session of that name beside the fork,
  else the one at that path (an empty folder there isn't one). A fork whose parent is nowhere is still
  listed, and reading it says where its parent was looked for.

Tools (`app/src/tools/`): the model can call `bash` (a command in a new shell in the session's
workspace, or `cmd` on Windows; `--no-bash` leaves it out), `edit` (a file in the workspace changed
by replacing text in it, which must occur once unless the call says `all`, or made; its paths can't
lead out of the workspace, through `..`, an absolute path or a link; in the sandbox it reads and
writes through commands run in bash's sandbox, so the kernel keeps it to what a sandboxed command
may touch), `read_image` (failing while the session's `images` is off: an image in the workspace, on
a board, or by absolute path under `/tmp` on Unix if already visible to the session. This doesn't
add any sandbox mounts or extend `edit`'s reach. It returns the path followed by the image: PNG,
JPEG and GIF, what both the Messages API and llama.cpp's server take, of up to 3.75 MB, 5 MB in
base64 as the API allows, and refuses the rest, since an image a provider can't take would fail every
request after it; off by default for the same reason, for models that take no images. Opening a successful
call's card rereads the original file without exposing `/tmp` as a web directory), `web_search` (failing unless settings.json's `search` names where to search, the same tool in every session whatever its model, and given to Claude Code sessions as `mcp__connectome__web_search`: on a SearXNG server, a query asked through its JSON
API, which its settings.yml must allow by listing `json` in `search.formats`, the pages found given
back as text, each one's title, address, date when known and excerpt, one search every 10 s at most, across all sessions, a call waiting for its turn; on a ChatGPT account, a request to its fast model (`gpt-6-luna`, else `gpt-5.6-luna`, else its first) at low effort with OpenAI's hosted web search, whose report of what the sources say comes back as text, followed by the pages it cites, on the account's plan and not in the session's costs), `ask_user` (failing while the
session's `questions` is off: one to four questions, each with two to four options to pick, one or
several, which the page shows as Claude Code's questions are shown, with Other, an answer of your own
that's picked like the options (typing there picks it; blank, it gives nothing), and notes; the call's
result is what you answered, worded as Claude Code words it, or that you declined, and the card then
shows what you gave, read back from it: the options picked, your own answer and your notes; and it
always asks, whatever the session always allows) and the tools of the MCP
servers in `ROOT/mcp.json` (or `--mcp FILE`), listed all at once at startup (one whose tools can't
be listed is stopped), in the usual format:

```json
{"mcpServers": {"NAME": {"command": "...", "args": ["..."], "env": {"KEY": "..."}}}}
```

Image handling: `read_image` records the path, media type, encoded size for the context budget and
SHA-256 fingerprint, not the bytes. There is no image cache. A request or preview that needs the image
rereads it under the session's current permissions. If the file was removed or changed, or can no
longer be read, the preview stays hidden and the model sees `[image unavailable]` instead. The page
requests the original on each opening and the response says `Cache-Control: no-store`. An inline
MCP image with no file goes to the next inference only. Connectome strips inline images from its
Claude Code logs, gateway recordings, and session imports and exports. It doesn't rewrite old logs,
remove original files (including uploads), or control what external clients or providers keep.

The prompt (`app/src/context.rs`): a session's requests carry its system prompt and every tool's
definition (those above, a partner's `message` and `finish`, `message_channel`, the jobs' `run_job`, `jobs` and `stop_job`, and the MCP servers')
as its first request sent them, recorded in its log's `prompt.jsonl`, and every request after, memory
requests too, sends that, however its settings change, so a change never has a provider read the
conversation again; a fork starts with its parent's. The definitions are the same in every session,
with no workspace, board, partner or channel in them, and the session's name is in none of it. A tool
that can't run now (no workspace, images, questions or jobs off, no partner, no channel, no search server, or
an MCP server's tool that's gone) fails at once, without asking, saying why, so turning one on or off changes nothing a provider reads; one the server gains
after the first request (a new MCP server's, or a new version's) joins the session's prompt at its next step, at the end of its tools, which has the provider read the conversation again that once. What is true of the session now and
isn't in its prompt is its context message, a message of the participant `context` in the log: its
name and what it was forked from, its workspace and sandbox, its boards, channels and partner, the
tools it can't use and why, and, if you've changed its system prompt, the new one in full (its
requests keep the first). Its sandbox line lists only the folders no later part of it names (a channel's, its logs, its schedule's). A new one is appended only when it would say what the last didn't: before a message joins the log (yours,
its partner's, a channel's post or a board's notice), so the model reads it before what it's told, or
as a step starts, when it changed with nothing to go before. Only the first context message
introduces the session in full. All updates say only what changed, including what went away,
even after a fold, fork or restart. A channel change already explains access to its posts and
`message_channel`, so it doesn't repeat the sandbox or the disabled tools. Tool updates name only
newly unavailable or enabled tools. Each message keeps the complete snapshot in a private block
(`context_state`), which no request carries and the page doesn't show. The server compares with the
last snapshot in the log, never with the subset of messages the model still sees.

In a session's sandbox (Linux's bubblewrap, `bwrap`), a command sees its workspace, read-write, and
of everything else only the paths `settings.json`'s `sandbox` lists that exist: `ro` read-only, `rw`
read-write (a leading `~/` is the home directory); a write anywhere else fails (`Read-only file
system`), so a tool that keeps a cache in the home directory needs that directory in `rw`. It has
the network if `network`, and a PID namespace of its own, so a timeout still kills everything it
started.

Each call asks first: the page shows it with Allow, Always allow and Deny, and waits for an answer
however long that takes (a page opened later shows it too), or until the turn is stopped; a denied
call gets an error result the model sees. Always allowed tools are kept
in the session's settings; the page's tool list toggles them. A call has `--tool-timeout` seconds
(600 by default): bash kills a command still running then, with what it started, and an MCP call
that runs out is cancelled without holding up the server's next call; a server that stops starts
again at its next call. Tool sources compose as a monoid: a later source's tool shadows an earlier
one of the same name.

A session can have a companion (`app/src/companion.rs`): another session, made from the page's Auto
switch with the user's goal, that talks with it as a collaborator. It starts on the session's
provider, model, window and library settings, without a workspace, its system prompt (which the
user can edit) telling it the goal and its part. Their settings name each other (`companion`, and
`accompanies` on the companion), and `auto` says whether Auto is on, which the switch sets for both.
Each has the `message` tool, which tells the other something at once, or with `wait` waits for the
answer (up to `--tool-timeout`); the companion also has `finish`, which turns Auto off when the goal
is done or the work needs the user. A turn's end goes to the other, which takes a turn on it: what
the turn last said, and what it ran (bash's commands, edit's paths, web_search's queries, other
tools' names, failed calls marked). It goes while Auto is on; when the other messaged the session
during the turn, so every message gets its answer; and after `finish`, so the session hears the
companion's last word. A turn that fails or is stopped turns Auto off for both. What a session hears
from the other joins its log as the other's message, its participant the other's name, headed by
how it came: the other ended its turn, sends a message while it works, or asks and waits for the
answer. A turn hears it between its steps, and goes on while there's more; an idle session takes a
turn on it. Turning Auto on sends the session's last turn to the companion, unless a turn runs in
either. A fork has no companion of its own.

Channels (`app/src/channels.rs`) are logs of posts that sessions take part in, made from the page's
Channels list on the left, each shown with its posts and a box that posts to it as the user. A
session's settings panel adds it to a channel (its choice of channels, and +) and sets whether it
listens there and the most posts a day it may make there, kept in its settings' `channels`
(`{"NAME": {"inputs": true, "per_day": 5}}`; `per_day` 0 or less, or left out, is no limit). Past
its limit (counted over the last 24 hours), `message_channel` is refused, "Rate limit exceeded",
saying when the next post can go, and under one each post's result says how many it has left; the
session's context message lists its channels and each one's limit. In a channel, `message_channel`
posts there; a post, the user's or a session's, goes at once to
every session in the channel with `inputs` on but the one that posted it, as a message (its
participant `#NAME`) headed by who posted it ("onion posted in #NAME:", or "The user posted…") and
ending with a reminder of how to reply there, then the channel's description ("About #NAME: …"), if
you gave it one in the box above its members (say, to post sparingly when an expensive model
listens), the way a companion's messages come: between the steps
of a turn running, or in a turn of its own. The call's result names the sessions that heard it.
What a session says otherwise stays in its session, so it stops posting when it chooses to; only the
user sets who's in a channel and who listens. A channel is `ROOT/.channels/NAME/`: `posts.jsonl`,
each post `{id, from, text, at}` (`from` null for the user's, `at` when, in seconds since 1970), and `channel.json`, its `description`;
the hub alone writes both. A fork, and a new companion, are in no channel. Sessions can't yet read a channel's history
beyond what they hear, but a session in a channel reads its posts.jsonl, read-only in its sandbox, as its context says. A Claude Code session posts with the same tool, which this server serves it as
an MCP server (`app/src/claude_mcp.rs`, below), its system prompt saying the channels it's in.

A workspace's files come at their own paths (`app/src/files.rs`): a link a model writes to
`/home/me/project/README.md:271` opens the file at that line (numbered, the line marked), an HTML
file opens as a page with what it loads beside it, and a folder lists what's in it. In a session's
Markdown, `preview.png` and `/preview.png` open the file in that session's current workspace, even
if the link was rendered before the user changed the workspace, and independently in each tile.
A leading slash also allows an existing absolute file link as a fallback. Only a file in
some session's workspace, links resolved, comes; any other path is not found, whether it exists or
not. Each comes sandboxed (`Content-Security-Policy: sandbox`, without `allow-same-origin`), so a
page's scripts run in an origin of their own and can't use this server's API, as a page a model
wrote mustn't approve its own calls.

The guard (`app/src/guard.rs`) checks each shell command before it runs, bash's and Claude Code's
Bash (a subagent's too), with a session's `guard` on (its settings panel; on unless the file says
otherwise). A risky one (`git reset --hard`, a force push to a branch, a recursive delete outside
known-safe paths, `find -delete`, `terraform apply`…) asks you even if the session always allows the
tool, its card saying why and without Always allow; a destructive one (`rm -rf ~` or of a system
path, `DROP TABLE`, `DELETE FROM` without `WHERE`, `mkfs`, `dd of=/dev/…`, a download piped into a
shell, a force push to main) is refused, the model told why. It reads commands as text, splitting
them at `&&`, `;` and pipes and reading again what `bash -c`, `python -c`, `$(…)` and backquotes run,
so it catches accidents, not a determined command: the sandbox is what bounds them. It's a port of
[claude-code-command-guard](https://github.com/Yodaisgaming/claude-code-command-guard) 1.0.2 (MIT,
© 2026 Yannick Seelig), its rules and decisions, which a test holds to the original's on its test
matrix and more (`app/src/guard/fixture.json`, from the original's `evaluate()`).

Schedules (`app/src/schedules.rs`) are messages a session sends itself later, with no tool for them:
a session with Schedule on (its settings panel) has `ROOT/.schedules/NAME/crontab`, bound read-write
into its sandbox, which it edits as any file and the panel shows and edits too, each line with when it
fires next. A line is cron's five fields (`*/30 9-17 * * 1-5 check the dashboard`), `@every 30m …`
(s, m, h or d) or `@at 2026-12-08T09:00 …` (once), in local time; `#` starts a comment. At each time
its message comes to the session from `cron`, the way a channel's post comes, ending with the line
that fired; a line fires at most once every 5 minutes (`--schedule-gap SECONDS`), and one due while
the server was down fires once as it comes back. What fired is `ROOT/NAME/fired.jsonl`, `{line, at}`,
which the sandbox can't write; a line is known by its text, so an edited line is a new one. Nothing
polls: the hub waits for the soonest line as it waits for what it's told, and a thread blocked on
inotify tells it when a crontab changes, whoever changed it, the user's editor too; a line that
can't be read is told to the session, once, as it's read.

Boards (`app/src/boards.rs`) are kanban boards kept as files, which sessions work on with the tools
they have. A board is `ROOT/.boards/NAME/`: `board.json` (its columns' order and its description),
and a folder per column, `done/` always among them and last, each holding a `.md` file per task:

```markdown
---
title: Document the merge minimum
owner: onion
---
What it's for…

## Comments
- **onion**: started on this
```

The page's Boards list on the left makes boards (with todo, doing and done) and shows one as columns
of cards, read again every 3 s, where you add and take out columns (an empty one, not done), reorder
them by dragging a column's header (done stays last), collapse one to its header (kept in your
browser), make tasks, move one by dragging its card to another column, and open one to change its
title, column, owner and description, comment, or delete it. A
session's settings panel puts it on a board (`boards` in its settings), which takes a workspace and
not being a companion: the board's folder is then bound into its sandbox, read-write, besides what
`settings.json`'s `sandbox` gives it, its `edit` tool reaches it, and its context message says where
the board is and how it's laid out, so it makes, moves (`mv`) and comments on tasks as files. A task's
owner, if it's a session on the board, hears as a message (participant `board:NAME`) when the task is
handed to it and when someone else comments on it, the message ending with a sentence on how boards
work and then the board's description. The hub looks at a board again after each step of a session
on it that ran tools, and after each change from the page, and puts what changed down to that
session, or to you, so a session that takes a task itself isn't told; a change made by hand outside
the page is put down to whoever looks next. A fork, and a new companion, are on no board.

A turn takes steps, a model request each, as many as it takes until a reply calls no tools (or the
user stops it). After a step that called tools, and after the turn, the next memory due forms. Below
`fold_above` the context doesn't fold; past it, it folds down to `fold_to`, and waits for the memories
that takes: they form, as many as it takes, until it gets there, or none can form, or memories couldn't
make the room (the tail and the messages no chunk holds yet are over `fold_to` alone). Then it goes as
it is if the window takes it, and a context the window can't take says what it holds, and why a
memory it waits for doesn't form (its call failed, the summarizer's reply ran out of tokens or had no
memory in it, or it failed `config.attempt_limit` times since the log last grew). A request that fails in a way that may pass (no answer, a stream cut off, an HTTP
408, 409, 425, 429 or 5xx, an error event of overload, rate limit, timeout or the API's own) before
any of its reply's text or reasoning has come is tried again, up to five times: 500 ms after, then
500 ms, then 2 s each, and the page says why it's trying again. On the Messages API, once some has come, any failure ends
the reply there instead: what came joins the log (a call it was writing left out) and the turn ends
saying why, so a long reply's reasoning is never thrown away; Continue goes on from it. A memory's
request, which must come whole, is tried again from the start. A failure that would come again (a
bad key, a request the API rejects) isn't retried, and only a reply that comes, whole or cut short,
counts toward the session's costs. A call may start with no input (llama.cpp's server starts them so). A reply that calls tools goes back in later requests with its reasoning as it came,
signatures and all, as DeepSeek's thinking mode requires (without it the model reasons from scratch
at each step), and so does a reply with nothing but reasoning that a request goes on from (as a
prefill: one that stopped as it reasoned, by looping, running out of tokens, a cut or a stop), which
without it would go, the request repeating the one it came from; other replies' reasoning, and the
reasoning that wrote a memory, stay in the log and are never sent. A reply whose reasoning starts
repeating itself word for word (its last 1000 bytes, checked every 500 as it streams, are somewhere
earlier in it: a model that loops so goes round a cycle of thousands of tokens until its tokens run
out) stops there and joins the log, and the turn goes on from it by itself, its reasoning carried
back (DeepSeek V4.1 Flash on OpenRouter takes such reasoning as done, and answers from it or calls
tools without reasoning more); three such replies in a row end the turn, saying so. Every request carries the system prompt and the tool definitions, so their tokens
come out of the window the context compiles to, and out of the usage that calibrates prices; while
calibration catches up with a request bigger than its estimate, the next context compiles that much
smaller. Memory requests carry the session's system prompt too, so they start as its requests do and
a provider's cache of that start serves both, and declare the same tools with tool choice "none", as
the library does, so a memory can cover tool calls.

Splicing: a session whose `splice` is on (a tick in its settings, or its preset's, off in a first
run's) asks its provider's server to build a request's cache from pieces of conversations it has
cached (`KV-SPLICE.md`; the Kimi-K3 llama.cpp server can), so a fold or a memory's request isn't
read again from the start; a server that can't fails each call, which changes nothing. Before a request that
doesn't go on from the session's last one (its context folded) and before each memory request that
recalls a memory, the app posts the request to `/kv/splice` (at the base, less a trailing `/v1`) with
a piece for each text in it that occurs there once: a memory's from the reply that wrote it, a
message's from the session's last request, or, once folded out of that, from the reply that wrote its
chunk's L1, whose request showed the chunk raw (the app keeps the last request while it runs, and
after a restart knows it again from the log: the last reply's compile, rendered as the log then was). A memory's request copies only the memories it
recalls, and what it summarizes, its chunk's messages or a merge's members, is prefilled: K3 writes a
memory only of what its recurrent layers read, and a copied piece brings only its source's state
(`KV-SPLICE.md`, "Checking quality"). Each text gets its own piece because an L1's request showed the
messages without the agent's reasoning, and a piece ends where the two differ. A request with images
isn't spliced. A splice that fails changes nothing: the request goes all the same. The costs log keeps
what each came to (`spliced` on a step's or memory round's record: the pieces given and placed and the
server's counts, or the error). The page's Continue button runs a turn without a message: after an
interruption (a failed request, a stop, a restart) the model goes on from the log as it is (and if
the server stopped in a step, its calls logged but not their results, each call first gets a failed
result saying so, as it does before any turn), and after a reply cut short it goes on from that
reply (the request ends with it, as a prefill). A turn on a log edited into something the library
can't read fails, and the session goes on once the log is mended. The page's Stop button (`POST
/api/s/NAME/stop`) ends the turn running where it is: a reply streaming in stops there and joins the
log so, without a call it was still writing; a call not yet run doesn't run, its result saying so;
one running ends (bash kills its command and what it started, and an MCP call is left to the
server's timeout); a memory forming is dropped, not counted as a failed attempt; and no step comes
after. A message (or Continue) sent while the session is busy waits, queued, above the message box,
where you can edit it (✎, in place) or take it back (×) until it goes to the model (`POST
/api/s/NAME/queued` with `{id, text}` or `{id, cancel: true}`; the session lists them as `queued`,
and the stream says `{"queue": […]}` as they change). The hub holds it until the turn running has run
a step's calls: the messages at the queue's front then join the log after the calls' results, each
as its own message, and the next step sees them. A turn that answers without calls ends first, and
what's queued then (a Continue, and what's queued after it, always) goes once the session's thread has
done everything it was sent, a turn each. What a companion, a channel or a board tells a session still joins
the turn running.

A page follows its session on one stream (`GET /api/s/NAME/stream`, JSON lines; `hub::Event` lists
them): the log's newest messages, read from disk, then the session, then whatever happens in it,
turn after turn: each message as it joins the log, and of each turn (numbered: sending a message, or
Continue, answers with its job's number, and the turn's events start with `{"turn": n}` and end with
`{"done": n}`) only what the log doesn't hold yet (a reply streaming in, the questions whether its
calls may run, their results, memories forming, and of a memory's request only where it is now:
`{"memory"}`, `work::Memory`), which is all the app keeps of a turn. The page
shows each call as a card on its reply, its tool and input as the reply writes it, which its result
then joins; an edit's card shows its change as a diff, colored in the file's language. A turn runs
on its session's thread whether any page follows it or not, and a message sent while it runs waits
for it. Any number of pages can follow a session, each hearing everything, and any of them can
answer a call's question; a page that comes in during a turn (after a reload, or on another device)
hears the turn so far, a memory forming where it is, its time counted on from the server's. A page out of view lets go of its stream (a browser keeps only a few
connections to a server open) and catches up once back in view, and a page whose server restarted
follows its session again on its own. If a session's files are
edited into something the library can't read, its stream says so, and reads them again at the next
event.

The gateway (`app/src/gateway.rs`): Claude Code (or the Agent SDK, which runs it, or anything else
that speaks the Messages API) run with `ANTHROPIC_BASE_URL=http://127.0.0.1:8080/gateway` and
`ANTHROPIC_CUSTOM_HEADERS='x-connectome: 1'` (the header every POST here carries) sends its requests
here, and each goes on to `--upstream` with its headers but this connection's (host, connection,
content-length, transfer-encoding and the like; accept-encoding, so the answer comes uncompressed; and
x-connectome), so its own credentials go with it, an API key or a Claude login's token. A request of
the conversation a Claude Code session's turn runs is compiled (below); any other goes as it came,
its body byte for byte: a subagent's (`x-claude-code-agent-id`), one of another class
(`x-claude-code-request-class`), a memory's run's, which doesn't name the session. The answer streams
back as it arrives, with its status and headers. Each exchange joins
`ROOT/.gateway/SESSION/exchanges.jsonl` (SESSION is the request's `x-claude-code-session-id`, or
`unnamed`): `{id, at, method, path, headers, body, folded, status, answer_headers, answer, failed}`,
`folded` if compiled, its `authorization`, `x-api-key` and inline image payloads left out. A
record otherwise holds the whole request, which for Claude Code is its whole conversation, so a long session's
recording grows fast; a request to the gateway takes 1 GiB at most.

Claude Code sessions (`app/src/claude.rs`) take their turns in Claude Code: a provider in
settings.json with a `command`, how to run Claude Code (`["claude"]`, or whatever runs it here, say
a loader and the binary on NixOS), makes every session on it one, its `models` what Claude Code's
`--model` takes (`opus`, `sonnet`, `haiku` or full names); `base` and `key` go unused, so there's
nothing more to install than Claude Code itself. The page's Settings shows such a provider's
command, which only settings.json sets, and wants no key for it. Each turn runs the command headless in the
session's workspace, speaking JSON lines on its stdin and stdout as the Agent SDK does
(`--print --input-format stream-json --output-format stream-json`, its control requests asking
before a tool runs), with the session's model and its system prompt appended to Claude Code's
(`--append-system-prompt`, boards' and channels' notes included), the MCP servers of `mcp.json` and
no others (`--strict-mcp-config`) besides this server's own for the session (`app/src/claude_mcp.rs`:
`POST /mcp/NAME`, the MCP's streamable HTTP, a JSON answer to each message, given only with the
session's token, `x-connectome-token`, which its config carries: a keyed hash of its name under a key
the server makes at each start, so a sandboxed session's commands can't call another's tools), whose tools
Claude Code calls as `mcp__connectome__NAME`: `message_channel`, and the jobs' `jobs` and `stop_job`
(below), which it runs without asking (`--allowedTools`), and `run_job`, which asks first; none of the user's Claude Code settings files (`--setting-sources ""`),
and Claude Code's own sandbox off. Its requests go through the gateway (ANTHROPIC_BASE_URL), headed
`x-connectome-session: NAME`, which folds them (below), so its own compaction is off
(`DISABLE_COMPACT=1`), nor its own refusal of a prompt it judges too long from the last usage it heard (`CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE`, a billion: past its model's window before a fold, it would refuse every request, so none reached the gateway). In the session's sandbox, bubblewrap wraps all of Claude Code, as it
does bash, with the same paths, besides Claude Code's own: its command's absolute paths, read-only,
and `~/.claude` (its login and sessions), read-write, but not `~/.claude.json`, its global settings,
which a headless run does without (it says so on stderr) and which Claude Code saves by putting a new
file in its place, so a bind of it can go stale; and with the network even when the sandbox has
none, since the gateway is reached on it, so the commands Claude Code runs have it too. Its reply
streams to the page and joins the log block by block as Claude Code finishes each, its calls'
results as they come; a call Claude Code asks about shows on its card in the page with Allow,
Always allow and Deny, as any session's (Claude Code runs read-only ones without asking), a call of
one of its subagents, which stays in Claude Code and out of the log, on a card of its own below the
log, headed "a subagent asks"; Claude Code's questions (AskUserQuestion) show on their card as
questions, each with its options to pick (several, when it takes several), an answer of your own and
notes, with Answer and Decline, and the call runs with your answers (its input's `answers` and
`annotations`, by question, as an Agent SDK host gives them), even if the session always allows the
tool, since only you can answer them; and its chips are the tools Claude Code said it has as its
last run started (`claude_tools` in its settings; before its first, Bash, Edit, Write, NotebookEdit,
WebFetch and WebSearch), but its questions and this server's own, then any other it always allows,
so a tool can be allowed before its first call. Claude Code keeps the conversation, in a session
of its own that the first turn starts (`claude_session` in the session's settings, once Claude
Code has started it) and later turns resume. A Claude Code session forks as any does, at once, once
its first turn has started Claude Code: the fork starts where Claude Code's conversation has the
message, found in its file (`~/.claude/projects/*/SESSION.jsonl`, or under `CLAUDE_CONFIG_DIR` if the
server's environment sets it, which Claude Code then uses too, and the sandbox binds instead). A
message its turns logged keeps its entry there (a uuid of Claude Code's, as the message's `source`;
for one Claude Code took in mid-turn, its `queued_command`'s); one logged before Claude Code started
(a turn's first) or before this is found by walking back along the conversation from a later message
whose entry is known, pairing each message with the next entry back that is it (its last block's call
or result id, reasoning's signature, or text), so a text said many times is found at its own place; a
message Claude Code never took in (a turn that failed before it began) can't be forked at, and says
so. The fork's settings keep where it starts (`claude_fork`: the parent's session and that entry)
until its first run's conversation has its first message, and that run is Claude Code `--resume
PARENT --resume-session-at ENTRY --fork-session`, which resumes the parent's conversation there as a
session of its own, the fork's from then on, the parent's untouched (a session imported from ChatGPT
isn't told its history again). A fork at a call, before its result, has Claude Code give the call a
result saying it's missing. A turn's cost, as Claude Code's result counts it,
joins the session's costs. Stop kills Claude Code and what it started, the reply joining the log as
far as it came. What the user says while a turn runs, and what a companion, a channel or a board
tells the session, goes to Claude Code at once (`--replay-user-messages`): the user's shows above the
message box as "with Claude Code" until Claude Code takes it in, after the step it's on (a call's
result), or, once its reply is done, as a turn of its own in the same run; it echoes each as it does,
and the log has it there. The turn ends once Claude Code has taken in all it was told, and once the tasks it runs in the
background (a subagent, a command; `background_tasks_changed`) have ended, each in a turn of its own
on what it came to, since closing Claude Code's input would end them; what a stopped
turn's Claude Code hadn't taken in is the next turn. A Claude Code session's memories form between the
steps of its turns, as a step's do (Claude Code's next request waiting for them in the gateway, which is
why it runs with `API_TIMEOUT_MS` an hour, past its 10 minutes), and after its turns, each written by a run of Claude Code of its own (`app/src/claude_memory.rs`), on the session's
model (or `config.compression_model`), so they're the same model's: no tools (`--tools ""`), Claude
Code's least system prompt (`--system-prompt ""`), no session kept (`--no-session-persistence`), and
the memory's max tokens (`CLAUDE_CODE_MAX_OUTPUT_TOKENS`), in the session's sandbox and through the
gateway like its turns, but not naming the session, so its requests go as they came (the session's
thread, which would fold them, waits on the run). Claude Code takes only user messages, so the library's request goes as one,
a transcript: a line on how it's laid out, then each turn headed by who says it, calls and their
results in brackets, reasoning left out. Its cost joins the session's, for memories. The page draws
Claude Code's calls by what they do: an Edit as a diff, colored in its file's language, as it draws
edit's, a Write as a new file's, all of it put in, and Bash, Read, Grep, Glob, WebSearch, WebFetch and
Agent by their command, path, pattern, query, address or task; and the session's sandbox switch
says it holds Claude Code. On a plan, Claude Code says the plan's limits as each run starts (a
`rate_limit_event`): the session's panel shows how much of the 5-hour and the 7-day windows is used,
each with a bar, and the time until it resets, counting down, as the session's last run said them
(kept in its costs record, `limits`, so they're there after a restart; a window past its reset says
so). Not yet: forks, a companion, and Continue without a message.

What a Claude Code session starts with its own Bash ends with its turn, even run in the background:
closing Claude Code's input ends Claude Code, and its sandbox's PID namespace takes everything started
in it. A command that should outlive the turn (a fit, a long computation, a server) is a job
(`app/src/jobs.rs`), which this server serves the session as MCP tools beside message_channel. run_job
(a name and a command) asks first, and the guard judges its command as it does Bash's, both when it
asks and when the job starts (the MCP server can be called other than through Claude Code's prompt).
It starts the command in bash in the session's workspace, in the session's sandbox as settings.json
and the session make it (so with the network only if `network`, where Claude Code's own run always
has it), in a PID namespace of its own, started by a thread that lives as long as the server
(bubblewrap's `--die-with-parent` ties a job to that thread): a job ends when its command does, taking
what the command left in the background, when stop_job stops it, or when the server stops. Outside a
sandbox a job is its own process group and outlives the server, and then nothing logs its end. Its
output goes to `ROOT/.jobs/NAME/JOB.log`, which the server makes and writes and the session's sandbox
binds read-only, so the server never opens a path the session can write; when it ends the session
hears so from `jobs`, with the log's end, the way a channel's post comes: between the steps of a turn
running, or in a turn of its own (a session deleted meanwhile hears nothing). `jobs` lists the
session's jobs, running and lately ended; stop_job kills one's process group (in a sandbox, its whole
PID namespace). The session's own commands can't see a job's processes (another PID namespace), so
stop_job is the way to end one.

A Claude Code session's context folds in the gateway (`app/src/claude_fold.rs`). Claude Code keeps
its whole conversation and sends all of it with each request, which waits while the session's thread
compiles the context from the log as a step does (`fold_above` and `fold_to`, as many memories forming
first as a fold takes, the request held meanwhile). Until memories stand for part of the context, the
request goes as it came. Once they do, it goes with the context up to its last memory in place of the
oldest of Claude Code's messages, then the rest of them as Claude Code sent them, from the first of
the log's messages after that part (found by its calls', results' and reasoning's ids, else its text),
back to one that starts a turn or a reply: so its system prompt, tools, reminders and the system
messages it adds mid-session, which the log doesn't have, go as it sent them. What Claude Code's folded
messages hold that the log doesn't, so no memory does, goes ahead of the memories: the reminders it
began its session with (CLAUDE.md, the user's context) and its system messages (where it runs, its MCP
servers' instructions, tools it added or took away, its effort), but those that tell of a message said
mid-turn, which the log has. A request folds past `fold_above`, at a turn's start or mid-turn, as a
step's does, so a long turn never gets past it; if the newest memory holds the newest messages too (a
result bigger than the raw tail closes a chunk with all before it), the memory before it goes ahead
instead, or none, Claude Code's messages holding the rest. The Messages API takes a mid-turn fold whose
current tool loop has lost its reasoning (tried on Sonnet 5.5, thinking adaptive, 2026-12-08); and what goes ahead of Claude Code's messages changes only as it
folds (compile never unfolds a context), since every change
costs the cache and the reasoning: a reasoning block a request carries back is bound by its signature
to what came before it (Claude's preserved thinking: an edit there is a 400), so after each change the
reasoning Claude Code's messages hold from before it goes (their text and calls stay), the same on
every request after. `ROOT/NAME/prefixes.jsonl` records each change, `{id, shape, reasoning}`: what
went ahead, and the digest of the newest reasoning block Claude Code's messages had then, from whose
message back the reasoning goes. Claude Code's system prompt, tools, reminders and system messages
count as what every request carries besides the context, as a step's system prompt and tools do.

Flags: `--root DIR` (sessions and settings; `sessions` by default), `--addr` (`127.0.0.1:8080`),
`--https ADDR` (the page over HTTPS too, at ADDR, say `10.0.0.139:8443`, as a phone needs for Record
and copying: a browser gives the microphone and the clipboard only to a secure page, and over a
network that means HTTPS; `https.rs`), `--ca PEM` (root certificates to trust instead of Mozilla's: a company proxy's, a test server's),
`--mcp FILE`, `--tool-timeout SECONDS`, `--no-bash`, `--upstream URL` (where the gateway sends
requests on; `https://api.anthropic.com` by default), and `--no-open` (else the page opens in the
browser). The server answers only its own page: requests must name it (`--addr`, or `--https`'s) as
their Host, and POSTs must carry its `x-connectome` header. `--https` serves the page on a
certificate for ADDR's host, `ROOT/https-HOST.crt` with its key `ROOT/https-HOST.key` (only you can
read it), which the first run on that host makes, self-signed, for the host, localhost and 127.0.0.1,
and later runs keep, so each address (say a LAN's and a Tailscale one) has its own: a browser warns
about it once (Firefox: Advanced, then Accept the Risk and Continue) and remembers that it may go on.
A certificate of your own in their place it trusts without asking. Plain HTTP to ADDR, as from an
address typed without `https://`, is sent on to `https://` at the same path. Plain HTTP goes on at
`--addr`, where Claude Code sessions reach the gateway. A request's body takes 32 MiB at most (the gateway's 1 GiB).

Tests:

```sh
cargo test                  # unit tests of the JavaScript and Python arithmetic the ports share
python3 tests/test_rust.py  # every compile, request and file record the same as reimplclean2's, handoffs both ways, the planner
python3 tests/test_app.py   # the app against mock APIs over HTTPS, its parts at once: chat, memories, forks, settings, presets (and settings.json from before them), transcription keys, HTTPS, certificates, bash, its sandbox, approvals, timeouts and tools through fake MCP servers, flat memory, the gateway, Claude Code sessions through a fake of it (fake_claude.py), their requests folded in the gateway to a model that checks preserved thinking
python3 tests/mutants.py tests/test_app.py app/src/work.rs=mutants.json   # mutation testing, each mutant in a copy of its own, many at once
```

The three take under 30 seconds together. A batch of mutants takes about as long as its slowest one
(85 of the app's, under a minute): they build without link-time optimization, from a build kept in
`target/mutants`.
