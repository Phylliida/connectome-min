# Known issues

Found by an independent audit (2026-10-19), kept for later. Each was reproduced or traced through
the code; none is fixed yet.

## A fork whose parent is deleted can't be read, and opening it makes the parent's directory again

`Session::open` (`connectome/src/store.rs`) creates its directory, and opens its parent's from
`fork.json` the same way, so a deleted parent comes back as an empty directory (and appears in the
sidebar, without settings); the fork's inherited messages are then gone, and reading them panics
(as above). Deleting a companion's directory while it's paired does the same to it when its
partner tells it something.

Fix: open a session without creating its directory (only creating a session or a fork does), and
report a missing parent as the session's problem.

## The bash sandbox shares more of the host than the README says

`tools/bash.rs` passes `--dev-bind /dev /dev`, which binds the host's whole `/dev` (GPU, sound,
FUSE and other devices the user's groups can open), and doesn't unshare IPC or UTS. The command
runs as the user, so root's devices stay closed, but the README says a command sees only its
workspace and the paths `sandbox` lists.

Fix: `--dev /dev` (bubblewrap's minimal `/dev`) and `--unshare-ipc --unshare-uts`, keeping the
sandbox tests green; or say in the README what's shared.

## A window or reply reserve of 0 saves, and only the next turn fails

`SessionSettings::tuned` (`settings.rs`) doesn't bound `window` or `reserve`, and the page sends a
cleared number field as 0 (`ui.html`'s `tune`). The form says "Saved.", and the next turn is
refused with "The context doesn't fit".

Fix: refuse at save a window that doesn't leave room for the reserve and the tools, and a reserve
of 0 or less.

## A sandboxed bash call's background processes end with the call

`tools/bash.rs` declares bash with "Background processes keep running", and writes its output to a
file so a background process can't hold the call open; but in a sandbox the command runs under
bubblewrap with `--unshare-pid`: bwrap's monitor exits when the command does, and `--die-with-parent`
then kills the namespace's init, and with it whatever the command left in the background (checked
2026-12-11: `sleep 37 &` in a bwrap'd `bash -c` is gone once the call returns). A native session in a sandbox can't keep
anything running past a call, which caps a long listen or computation at `--tool-timeout`. Claude
Code sessions have the same limit per turn (claude.rs: everything ends with the turn's Claude Code),
which jobs (jobs.rs) now lift for them.

Fix: say in bash's description that background processes end with the call in a sandbox, and give
native sessions jobs too (`jobs::tools` in work.rs's toolbox). A session's prompt declares its tools
from its first request (context.rs), so either changes only sessions started after it unless their
recorded prompt is changed by hand.

## A session's own commands can start its jobs without the prompt

A Claude Code session's MCP server (claude_mcp.rs) answers only with the session's token, which keeps
one session's commands from another's tools; but the token is in Claude Code's arguments
(`--mcp-config`), which the session's own commands can read from /proc in its sandbox, and with it
they can call run_job directly, without the prompt that Claude Code's call would raise. The job runs
in the same sandbox as those commands, with no more network, and the guard still refuses what it
refuses where the job starts (jobs.rs), though a command it would only ask about runs unasked; so
what this gains them is a command that outlives the turn without the user's yes. A token can also
leave its session: ~/.claude, which every sandboxed Claude Code session binds read-write, holds every
session's transcript, so a session that prints its own arguments puts its token where the others can
read it. (Claude Code itself was not seen to write `--mcp-config` anywhere in ~/.claude, checked
2026-12-11.) An unsandboxed session's commands read every process's arguments, and so every token.

A deleted session's jobs run on till the server stops, and a session made again under the same name
lists them and hears their ends.

Fix: the server asks for a call of a tool that asks (`asks`) itself, through the session's thread as
`Worker::allowed` does, with run_job in `--allowedTools` so Claude Code doesn't ask as well.

## A fork's page doesn't show the folds before the messages it shares

The page draws a line where the context folded before a reply (`costs::fold`, from the session's
`costs.jsonl`), but a fork's costs log holds only its own requests, so a reply the fork shares with
its parent shows the parent's fold line in the parent and none in the fork. Found 2026-12-13, when the
job tools' definitions made the `chat` test's session fold before its fork point.

Fix: for a fork's shared messages, read the fold from the parent's costs, as far as the fork shares.
