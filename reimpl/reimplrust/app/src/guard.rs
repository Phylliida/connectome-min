//! The guard: a check of each shell command a session runs, bash's or Claude Code's Bash (a subagent's
//! too), before it runs, for what would destroy work: a recursive delete of the home directory or a
//! system path, git that throws away work or rewrites shared history, SQL that drops or empties tables,
//! a write to a raw device, a download piped into a shell. A command it finds risky asks the user even
//! when the session always allows its tool, and one it finds destructive is refused, saying why, so the
//! model can take another way. It's a seatbelt, not a wall: it reads the command as text (splitting it
//! at `&&`, `;` and pipes, and reading again what `bash -c`, `python -c`, `$(…)`, backquotes and
//! heredocs run), so a determined command gets past it; the sandbox is what bounds a command.
//!
//! Ported from claude-code-command-guard 1.0.2 (https://github.com/Yodaisgaming/claude-code-command-guard,
//! MIT, Copyright (c) 2026 Yannick Seelig): its rules and decisions, checked against the original's on
//! its test matrix and more (guard/fixture.json). A session's `guard` setting turns it off.

use regex::Regex;
use std::sync::LazyLock;

/// What the guard makes of a command: it runs as the session's settings say, it asks the user first
/// whatever they say, or it's refused; with why (the rule and what it found).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Decision { Allow, Ask, Deny }

#[derive(Debug, Clone)]
pub struct Verdict { pub decision: Decision, pub rule: &'static str, pub note: &'static str }

impl Verdict {
    const ALLOW: Verdict = Verdict { decision: Decision::Allow, rule: "", note: "" };

    /// Why, as the model and the user read it.
    pub fn reason(&self) -> String {
        match self.decision {
            Decision::Deny => format!("Blocked by the guard [{}]: {}. If it's really meant and safe, the user can run it themselves, or narrow it to a known-safe path.", self.rule, self.note),
            _ => format!("The guard asks first [{}]: {}.", self.rule, self.note),
        }
    }
}

/// The paths the guard judges deletes by: the home directory, and, as the original's config has them,
/// roots never to delete under and roots always safe to.
#[derive(Default)]
pub struct Roots { pub home: String, pub protected: Vec<String>, pub safe: Vec<String> }

impl Roots {
    /// As a session's commands are judged: the user's home, no roots of their own.
    pub fn here() -> Roots { Roots { home: std::env::var("HOME").map(|h| norm_root(&h)).unwrap_or_default(), ..Roots::default() } }
}

const MAX_INPUT_BYTES: usize = 100 * 1024;
const MAX_SEGMENTS: usize = 3000;
const MAX_INNER_PER_KIND: usize = 200;

const DEFAULT_PROTECTED: [&str; 15] = ["/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/dev", "/proc", "/sys", "/var", "/opt", "/root", "c:/windows", "c:/programdata"];

/// A pattern, compiled once.
macro_rules! re {
    ($pattern:expr) => {{
        static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new($pattern).expect("a guard pattern"));
        &*RE
    }};
}

/// The guard's verdict on a call of `tool` with `input`, if it's a shell command (bash's, Claude
/// Code's Bash, or a job's: jobs.rs) and the session (`own`) has the guard on.
pub fn judge(own: &crate::settings::SessionSettings, tool: &str, input: &serde_json::Value) -> Option<Verdict> {
    let shell = matches!(tool, "bash" | "Bash" | crate::jobs::RUN) || tool == crate::claude_mcp::called(crate::jobs::RUN);
    if !own.guard || !shell { return None }
    Some(check(input["command"].as_str().unwrap_or(""), &Roots::here()))
}

/// Session `command`'s verdict, `roots` judging its deletes. One it can't read (too long, too many
/// parts) is judged by a few blunt rules, and refused if none matches.
pub fn check(command: &str, roots: &Roots) -> Verdict {
    if command.len() > MAX_INPUT_BYTES {
        return fallback(command);
    }
    analyze(command, roots).unwrap_or_else(|| fallback(command))
}

fn fallback(command: &str) -> Verdict {
    let cut = &command[..command.floor_char_boundary(MAX_INPUT_BYTES)];
    let found = FALLBACK.iter().find(|r| r.pattern.is_match(cut));
    found.map_or(Verdict { decision: Decision::Deny, rule: "guard-internal-error", note: "the guard can't read it (fail-closed)" },
        |r| Verdict { decision: Decision::Deny, rule: r.id, note: r.note })
}

fn analyze(command: &str, roots: &Roots) -> Option<Verdict> {
    let mut segments = vec![];
    collect(command, 1, &mut segments)?;
    let full = normalize(command);
    let mut best = Verdict::ALLOW;
    for s in &segments { best = escalate(best, segment(s, roots)) }
    if best.decision != Decision::Deny && re!(r"(?i)\bgit\s+reset\s+--hard\b").is_match(&full) && re!(r"(?i)\bgit\s+push\b").is_match(&full) {
        best = Verdict { decision: Decision::Deny, rule: "git_reset_hard_and_push", note: "reset --hard combined with a push rewrites shared history" };
    }
    Some(best)
}

fn escalate(best: Verdict, candidate: Verdict) -> Verdict { if candidate.decision > best.decision { candidate } else { best } }

/// A part of a command as the rules read it: unquoted, its spaces one, a leading /usr/local/bin/ off.
fn normalize(s: &str) -> String {
    let mut t = s.trim();
    while t.len() > 1 && [b'"', b'\'', b'`'].iter().any(|&q| t.as_bytes()[0] == q && t.as_bytes()[t.len() - 1] == q) {
        t = t[1..t.len() - 1].trim();
    }
    let t = re!(r"\s+").replace_all(t, " ");
    re!(r"(?i)^((?:(?:sudo|doas|env|nice|time|nohup|command|exec)\s+(?:-\S+\s+|[\w.]+=\S+\s+)*)?)/(?:usr/)?(?:local/)?s?bin/").replace(&t, "$1").into_owned()
}

/// What a command runs inside it: the scripts of interpreters' -c, cmd /c, heredocs, $(…) and backquotes.
fn inner(text: &str) -> Vec<String> {
    let mut found = vec![];
    let unquote = |v: &str| re!(r#"^\s*(?s:"(.*)"|'(.*)')\s*$"#).captures(v).and_then(|c| c.get(1).or(c.get(2))).map_or(v.to_string(), |m| m.as_str().to_string());
    let interpreters = re!(r#"(?i)\b(?:bash|sh|zsh|dash|python3?|node|nodejs|perl|ruby|php|powershell|pwsh)\b(?:\s+-\w+)*\s+(?:-c|-e|-command|--command)\s+("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\S+)"#);
    let cmd = re!(r#"(?i)\bcmd(?:\.exe)?\s+/[ck]\s+("[^"]*"|'[^']*'|[^\n]+)"#);
    for re in [interpreters, cmd] {
        found.extend(re.captures_iter(text).take(MAX_INNER_PER_KIND).map(|c| unquote(&c[1])));
    }
    // a heredoc: its body, up to the line its tag ends (the original's backreference, by hand)
    let (mut at, mut n) = (0, 0);
    while n < MAX_INNER_PER_KIND && let Some(head) = re!(r#"<<-?\s*['"]?(\w+)['"]?\s*\n"#).captures(&text[at..]) {
        n += 1;
        let (tag, body_from) = (head[1].to_string(), at + head.get(0).expect("whole").end());
        let end = Regex::new(&format!(r"\n\s*{}\b", regex::escape(&tag))).expect("a tag").find(&text[body_from..]);
        match end {
            Some(end) => {
                found.push(text[body_from..body_from + end.start()].to_string());
                at = body_from + end.end();
            }
            None => at = at + head.get(0).expect("whole").start() + 2,
        }
    }
    for re in [re!(r"\$\(((?s).*?)\)"), re!(r"`([^`]*)`")] {
        found.extend(re.captures_iter(text).take(MAX_INNER_PER_KIND).map(|c| c[1].to_string()));
    }
    found.retain(|v| !v.trim().is_empty());
    found
}

/// The parts of `text` the rules read: the whole, each part between `&&`, `||`, `;`, a newline or a
/// pipe, and, `depth` deep, the same of what it runs inside; None past MAX_SEGMENTS.
fn collect(text: &str, depth: u32, out: &mut Vec<String>) -> Option<()> {
    let whole = normalize(text);
    if !whole.is_empty() { out.push(whole.clone()) }
    for piece in re!(r"&&|\|\||;|\n|\|").split(text) {
        let n = normalize(piece);
        if !n.is_empty() && n != whole { out.push(n) }
        if out.len() > MAX_SEGMENTS { return None }
    }
    if depth > 0 {
        for code in inner(text) {
            collect(&code, depth - 1, out)?;
        }
    }
    Some(())
}

fn norm_root(p: &str) -> String {
    let v = clean_target(p);
    v.trim_end_matches('/').to_string()
}

/// A path as the guard compares it: unquoted, slashes forward, lowercase, /c/ as c:/.
fn clean_target(t: &str) -> String {
    let v = t.strip_prefix(['"', '\'']).unwrap_or(t);
    let v = v.strip_suffix(['"', '\'']).unwrap_or(v);
    let v = v.replace('\\', "/").to_lowercase();
    re!(r"^/([a-z])/").replace(&v, "$1:/").into_owned()
}

fn under(t: &str, root: &str) -> bool { !root.is_empty() && (t == root || t.starts_with(&format!("{root}/"))) }

fn is_danger(t: &str, roots: &Roots) -> bool {
    if ["~", "/", "..", "*", ".", "~/", "/*", "~/*", "./"].contains(&t) { return true }
    if re!(r"^[a-z]:/?$").is_match(t) || re!(r"(^|/)\.\.(/|$)").is_match(t) { return true }
    if re!(r"(^|/)\*(/|$)").is_match(t) || t.ends_with("/*") { return true }
    if re!(r"(^|/)\.(claude|codex|ssh|git|gnupg|aws)(/|$)").is_match(t) { return true }
    if !roots.home.is_empty() && (t == roots.home || t == format!("{}/", roots.home) || t.strip_prefix(&format!("{}/", roots.home)).is_some_and(|rest| !rest.trim_end_matches('/').contains('/') && !rest.is_empty())) {
        return true; // the home directory, or a directory right in it
    }
    DEFAULT_PROTECTED.iter().any(|r| under(t, r)) || roots.protected.iter().map(|r| norm_root(r)).any(|r| under(t, &r))
}

fn is_safe(t: &str, roots: &Roots) -> bool {
    if re!(r"[$`]").is_match(t) || re!(r"%[^%\s]*%").is_match(t) { return false }
    if roots.safe.iter().map(|r| norm_root(r)).any(|r| under(t, &r)) { return true }
    if t.contains("/appdata/local/temp/") || re!(r"(^|/)tmp(/|$)").is_match(t) || t.starts_with("/tmp/") { return true }
    if re!(r"(^|/)(node_modules|\.next-prod|\.next|dist|build|__pycache__|\.cache)(/|$)").is_match(t) { return true }
    !re!(r"^([a-z]:|/|~)").is_match(t) && !t.contains("..") && !t.contains('*')
}

/// Deletes of `targets`: of a protected path (Deny), all known-safe ones (Allow), or others (Ask).
fn classify(targets: &[String], roots: &Roots) -> Decision {
    if targets.is_empty() { return Decision::Ask }
    if targets.iter().any(|t| is_danger(t, roots)) { return Decision::Deny }
    if targets.iter().all(|t| is_safe(t, roots)) { Decision::Allow } else { Decision::Ask }
}

fn delete_targets(seg: &str) -> Vec<String> {
    let Some(c) = re!(r"(?i)\b(?:rm|rimraf|remove-item|ri|del|erase|rd|rmdir)\b(.*)$").captures(seg) else { return vec![] };
    let rest = c[1].split(['|', '&', ';', '>', '<']).next().unwrap_or("");
    rest.split_whitespace().filter(|t| !t.starts_with('-') && !re!(r"(?i)^/[a-z]$").is_match(t)).map(clean_target).collect()
}

fn is_fs_delete(seg: &str) -> bool {
    re!(r"(?i)\brm\b[^|&;]*\s-\w*r").is_match(seg) || re!(r"(?i)\brm\b[^|&;]*--recursive\b").is_match(seg)
        || re!(r"(?i)\brimraf\b").is_match(seg) && !delete_targets(seg).is_empty()
        || re!(r"(?i)\b(?:remove-item|ri)\b[^|]*\s-r(?:ecurse)?\b").is_match(seg) || re!(r"(?i)\b(?:del|erase)\b[^|]*\s/s\b").is_match(seg)
        || re!(r"(?i)\b(?:rd|rmdir)\b[^|]*\s/s\b").is_match(seg) || re!(r"(?i)\brm\s+(?:-\S+\s+)*(?:/|~|\*|\.\.)(?:\s|$)").is_match(seg)
}

/// A recursive delete in a script's code (shutil.rmtree and the like): its target's verdict if it's a
/// literal, else Ask; None if there's none.
fn script_delete(seg: &str, roots: &Roots) -> Option<Decision> {
    let patterns = [
        re!(r"(?i)\bshutil\.rmtree\s*\(\s*([^),]*)"), re!(r"(?i)\bos\.removeall\s*\(\s*([^),]*)"), re!(r"(?i)\bfs\.rm(?:sync|dirsync)?\s*\(\s*([^,)]*)"),
        re!(r#"(?i)require\(\s*['"](?:node:)?fs['"]\s*\)\.rm(?:sync|dirsync)?\s*\(\s*([^,)]*)"#), re!(r"(?i)\bfileutils\.rm_rf\s*\(?\s*([^)\s]*)"),
        re!(r"(?i)\brimraf(?:\.sync)?\s*\(\s*([^,)]*)"), re!(r#"(?i)require\(\s*['"]rimraf['"]\s*\)(?:\.\w+)?\s*\(\s*([^,)]*)"#),
    ];
    let c = patterns.iter().find_map(|p| p.captures(seg))?;
    let arg = c.get(1).map_or("", |m| m.as_str()).trim();
    Some(match re!(r#"^['"]([^'"]*)['"]"#).captures(arg) {
        Some(literal) => classify(&[clean_target(&literal[1])], roots),
        None => Decision::Ask,
    })
}

fn is_force_push(seg: &str) -> bool {
    re!(r"(?i)\bgit\s+push\b").is_match(seg) && (re!(r"(?i)--force(?:-with-lease)?\b").is_match(seg) || re!(r"(?i)\s-f\b").is_match(seg) || re!(r"\s\+[\w./-]+").is_match(seg))
}

fn push_hits_default(seg: &str) -> bool {
    let Some(c) = re!(r"(?i)\bgit\s+push\b(.*)$").captures(seg) else { return false };
    let rest = c[1].split(['|', '&', ';']).next().unwrap_or("");
    rest.split_whitespace().filter(|t| !t.starts_with('-')).any(|t| {
        let dst = t.rsplit(':').next().unwrap_or(t);
        let dst = dst.strip_prefix('+').unwrap_or(dst);
        let dst = re!(r"(?i)^refs/heads/").replace(dst, "");
        re!(r"(?i)^(?:main|master|head)$").is_match(&dst)
    })
}

fn is_branch_delete(seg: &str) -> bool {
    re!(r"(?i)\bgit\s+push\b").is_match(seg) && (re!(r"(?i)(?:--delete\b|\s-d\b)").is_match(seg) || re!(r"\s:[\w./-]+").is_match(seg))
}

fn git(seg: &str) -> Option<Verdict> {
    let v = |decision, rule, note| Some(Verdict { decision, rule, note });
    if is_force_push(seg) || is_branch_delete(seg) {
        let delete = is_branch_delete(seg) && !is_force_push(seg);
        return match (push_hits_default(seg), delete) {
            (true, true) => v(Decision::Deny, "git_delete_protected_branch", "delete of a default branch (main/master/HEAD)"),
            (true, false) => v(Decision::Deny, "git_force_push_protected", "force push to a default branch (main/master/HEAD)"),
            (false, true) => v(Decision::Ask, "git_delete_branch", "delete of a named remote branch"),
            (false, false) => v(Decision::Ask, "git_force_push_branch", "force push to a named branch"),
        };
    }
    let asks: [(&Regex, &str, &str); 6] = [
        (re!(r"(?i)\bgit\s+reset\s+--hard\b"), "git_reset_hard", "git reset --hard discards local work"),
        (re!(r"(?i)\bgit\s+clean\s+-\S*f"), "git_clean_force", "git clean -f deletes untracked files"),
        (re!(r"(?i)\bgit\s+(?:filter-branch|filter-repo)\b"), "git_filter", "git history rewrite"),
        (re!(r"(?i)\bgit\s+reflog\s+expire\b"), "git_reflog_expire", "reflog expire destroys recovery points"),
        (re!(r"(?i)\bgit\s+gc\b(?s:.)*--prune"), "git_gc_prune", "gc --prune drops unreachable objects"),
        (re!(r"(?i)\bgit\s+remote\s+(?:rm|remove)\b"), "git_remote_remove", "removes a git remote"),
    ];
    asks.iter().find(|(re, ..)| re.is_match(seg)).and_then(|&(_, rule, note)| v(Decision::Ask, rule, note))
}

const DB_CLIENTS: [&str; 10] = ["mysql", "mariadb", "psql", "sqlite", "sqlite3", "sqlcmd", "mongo", "mongosh", "clickhouse-client", "cockroach"];

fn sql_flag(client: &str) -> Option<&'static str> {
    Some(match client {
        "mysql" | "mariadb" | "cockroach" => "(?:--execute|-e)",
        "psql" => "(?:--command|-c)",
        "sqlcmd" => "(?:-Q|-q)",
        "clickhouse-client" => "(?:--query|-q)",
        "mongosh" | "mongo" => "(?:--eval)",
        _ => return None,
    })
}

/// A wrapper's options that take an argument (sudo -u root).
fn wrapper_takes(wrapper: &str, option: &str) -> bool {
    let takes = match wrapper { "sudo" => "uUgpCcrtThRD", "doas" => "uC", "env" => "uCS", "nice" => "n", "time" => "of", "exec" => "a", _ => "" };
    option.len() == 2 && takes.contains(&option[1..])
}

const WRAPPERS: [&str; 8] = ["sudo", "doas", "env", "nice", "time", "nohup", "command", "exec"];

/// The command a part runs, past assignments and wrappers (sudo, env, nohup…) and their options.
fn leading(seg: &str) -> String {
    let toks: Vec<&str> = seg.split_whitespace().collect();
    let base = |t: &str| t.rsplit(['/', '\\']).next().unwrap_or(t).to_lowercase();
    let assignment = |t: &str| re!(r"^[\w.]+=").is_match(t);
    let mut i = 0;
    while i < toks.len() {
        let b = base(toks[i]);
        if assignment(toks[i]) { i += 1; continue }
        if !WRAPPERS.contains(&b.as_str()) { return b }
        i += 1;
        while i < toks.len() {
            let o = toks[i];
            if assignment(o) { i += 1; continue }
            if !o.starts_with('-') || o == "-" { break }
            if o == "--" { i += 1; break }
            if o.starts_with("--") {
                i += if !o.contains('=') && re!(r"(?i)^--(?:user|group|prompt|role|type|host|chroot|adjustment|unset|chdir|close-from|format|output)$").is_match(o) { 2 } else { 1 };
                continue;
            }
            let cluster: Vec<char> = o[1..].chars().collect();
            let taking = cluster.iter().position(|c| wrapper_takes(&b, &format!("-{c}")));
            i += match taking { Some(k) if k == cluster.len() - 1 => 2, _ => 1 };
        }
    }
    String::new()
}

/// The SQL a part runs: a database client's query (its flag's, or sqlite's quoted), or itself, a bare DELETE.
fn sql(seg: &str) -> Vec<String> {
    let (bare, client) = (re!(r"(?i)^\s*delete\b").is_match(seg), leading(seg));
    let mut out = vec![];
    let unquote = |v: &str| { let v = v.strip_prefix(['"', '\'']).unwrap_or(v); v.strip_suffix(['"', '\'']).unwrap_or(v).to_string() };
    if DB_CLIENTS.contains(&client.as_str()) {
        if client.starts_with("sqlite") {
            out.extend(re!(r#"("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"#).captures_iter(seg).take(50).map(|c| unquote(&c[1])));
        } else if let Some(flag) = sql_flag(&client) {
            let re = Regex::new(&format!(r#"(?i){flag}\s*=?\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s"']\S*)"#)).expect("a flag");
            out.extend(re.captures_iter(seg).take(50).map(|c| unquote(&c[1])));
        }
    }
    if bare { out.push(seg.to_string()) }
    out
}

fn segment(seg: &str, roots: &Roots) -> Verdict {
    let mut best = Verdict::ALLOW;
    let v = |decision, rule, note| Verdict { decision, rule, note };
    if is_fs_delete(seg) {
        match classify(&delete_targets(seg), roots) {
            Decision::Deny => best = escalate(best, v(Decision::Deny, "fs_recursive_delete_protected", "recursive delete of a protected path")),
            Decision::Ask => best = escalate(best, v(Decision::Ask, "fs_recursive_delete_unknown", "recursive delete outside a known-safe zone")),
            Decision::Allow => {}
        }
    }
    match script_delete(seg, roots) {
        Some(Decision::Deny) => best = escalate(best, v(Decision::Deny, "api_recursive_delete_protected", "in-script recursive delete of a protected path")),
        Some(Decision::Ask) => best = escalate(best, v(Decision::Ask, "api_recursive_delete_unknown", "in-script recursive delete outside a known-safe zone")),
        _ => {}
    }
    if let Some(g) = git(seg) { best = escalate(best, g) }
    for p in sql(seg) {
        let mut q = re!(r"/\*[^*]*\*+(?:[^/*][^*]*\*+)*/").replace_all(&p, " ").into_owned();
        for strip in [re!(r"--[ \t][^\n]*"), re!(r"#[^\n]*"), re!(r"\$\$(?s:.)*?\$\$"), re!(r"'[^']*'"), re!(r#""[^"]*""#)] {
            q = strip.replace_all(&q, " ").into_owned();
        }
        if re!(r"(?i)\bdelete\s+from\b").is_match(&q) && !re!(r"(?i)\bwhere\b").is_match(&q) {
            best = escalate(best, v(Decision::Deny, "db_delete_no_where", "DELETE FROM without a WHERE clause"));
            break;
        }
    }
    for r in RULES.iter().filter(|r| r.pattern.is_match(seg)) {
        best = escalate(best, v(r.decision, r.id, r.note));
    }
    best
}

struct Rule { id: &'static str, decision: Decision, pattern: Regex, note: &'static str }

fn rules(list: &[(&'static str, Decision, &str, &'static str)]) -> Vec<Rule> {
    list.iter().map(|&(id, decision, pattern, note)| Rule { id, decision, pattern: Regex::new(pattern).expect("a guard rule"), note }).collect()
}

use Decision::{Ask, Deny};

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| rules(&[
    // databases
    ("db_drop", Deny, r"(?i)\bdrop\s+(?:database|table|schema|index)\b", "DROP destroys a database object"),
    ("db_truncate", Deny, r#"(?i)\btruncate\s+(?:table\s+)?[`"'\[]?[\w.]+"#, "TRUNCATE empties a table"),
    ("db_dropdb", Deny, r"(?i)\bdropdb\b", "dropdb removes a database"),
    ("db_flush", Deny, r"(?i)\b(?:flushall|flushdb)\b", "Redis FLUSHALL/FLUSHDB wipes keys"),
    // devices
    ("dev_dd", Deny, r"(?i)\bdd\b[^|&;\n]*\bof=/dev/", "dd writing to a raw device destroys it"),
    ("dev_mkfs", Deny, r"(?i)\bmkfs(?:\.\w+)?\b", "mkfs formats a filesystem"),
    ("dev_shred", Deny, r"(?i)\bshred\s+\S", "shred irreversibly wipes files"),
    ("dev_truncate_zero", Deny, r"(?i)\btruncate\s+(?:-s\s*0|--size[= ]0)\b", "truncate to zero empties a file"),
    ("dev_overwrite_device", Deny, r"(?i)>\s*/dev/(?:sd|nvme|hd|disk)", "redirect into a raw device"),
    // Windows storage
    ("win_format_volume", Deny, r"(?i)\bformat-volume\b", "Format-Volume formats a drive"),
    ("win_format_drive", Deny, r"(?i)\bformat\s+[a-z]:", "format X: formats a drive"),
    ("win_diskpart", Deny, r"(?i)\bdiskpart\b", "diskpart can wipe partitions"),
    ("win_vssadmin", Deny, r"(?i)\bvssadmin\s+delete\b", "vssadmin delete removes shadow copies (ransomware pattern)"),
    // obfuscation
    ("obf_pipe_to_shell", Deny, r"(?i)\b(?:curl|wget|fetch|iwr|invoke-webrequest)\b(?s:.)*\|\s*(?:sudo\s+)?(?:bash|sh|zsh|dash|python3?|node|perl)\b", "download piped straight into a shell"),
    ("obf_eval_base64", Deny, r"(?i)\beval\b(?s:.)*base64|\bbase64\b(?s:.)*(?:-d|--decode)(?s:.)*\|\s*(?:bash|sh|zsh)\b", "eval of base64-decoded payload"),
    ("obf_fork_bomb", Deny, r"\(\)\s*\{\s*[:\w.]+\s*\|\s*[:\w.]+\s*&\s*\}\s*;", "fork bomb"),
    // WordPress
    ("wp_db_drop", Deny, r"(?i)\bwp\s+db\s+(?:drop|reset|clean)\b", "wp db drop/reset wipes the database"),
    ("wp_site_empty", Deny, r"(?i)\bwp\s+site\s+empty\b", "wp site empty deletes all content"),
    // Windows operations
    ("win_reg_delete", Ask, r"(?i)\breg\s+delete\b", "reg delete removes registry keys"),
    ("win_sc_delete", Ask, r"(?i)\bsc\s+(?:delete|stop)\b", "sc delete/stop removes or halts a service"),
    ("win_schtasks_delete", Ask, r"(?i)\bschtasks\b[^|&;\n]*/delete\b", "schtasks /delete removes a scheduled task"),
    ("win_shutdown", Ask, r"(?i)\bshutdown(?:\s|$|/)|\b(?:restart-computer|stop-computer)\b", "shuts down or reboots the machine"), // the original's lookahead, matching the same
    // cloud
    ("cloud_vercel_remove", Ask, r"(?i)\bvercel\s+(?:remove|rm)\b", "vercel remove deletes a deployment"),
    ("cloud_railway_down", Ask, r"(?i)\brailway\s+(?:down|delete)\b", "railway down/delete tears down a service"),
    ("cloud_cloudflare_delete", Ask, r"(?i)\b(?:wrangler|cloudflare)\b[^|&;\n]*\bdelete\b", "Cloudflare/wrangler delete"),
    ("cloud_terraform", Ask, r"(?i)\bterraform\s+(?:destroy|apply)\b", "terraform destroy/apply mutates infra"),
    ("cloud_kubectl_delete", Ask, r"(?i)\bkubectl\s+delete\b", "kubectl delete removes cluster resources"),
    ("cloud_helm_delete", Ask, r"(?i)\bhelm\s+(?:delete|uninstall)\b", "helm delete/uninstall removes a release"),
    ("cloud_docker_prune", Ask, r"(?i)\bdocker\s+(?:system\s+|volume\s+|image\s+|container\s+)?prune\b", "docker prune reclaims and deletes"),
    ("cloud_aws_destructive", Ask, r"(?i)\baws\s+[^|&;\n]*(?:delete-|terminate-|remove-|deregister-|\brb\b|\brm\b)", "destructive aws CLI verb"),
    ("cloud_gcloud_delete", Ask, r"(?i)\bgcloud\s+[^|&;\n]*\bdelete\b", "gcloud delete"),
    ("cloud_az_delete", Ask, r"(?i)\baz\s+[^|&;\n]*\bdelete\b", "az delete"),
    // permissions
    ("pkg_chmod_777", Ask, r"(?i)\bchmod\s+(?:-[a-z]*r[a-z]*\s+)?[0-7]*777\b", "chmod 777 grants world-write"),
    ("pkg_chmod_setuid", Ask, r"(?i)\bchmod\s+(?:[0-7]?[4-7][0-7]{3}\b|(?s:.)*\+s\b)", "chmod setuid bit"),
    // bulk deletes
    ("fs_find_delete", Ask, r"(?i)\bfind\b[^|&;\n]*-delete\b", "find -delete removes every match under an unknown scope"),
    ("fs_find_exec_rm", Ask, r"(?i)\bfind\b[^|&;\n]*-exec\s+rm\b", "find -exec rm removes every match"),
    ("fs_xargs_rm", Ask, r"(?i)\bxargs\b[^|]*\brm\s+-[a-z]*[rf]", "xargs piping into rm -rf"),
]));

struct Blunt { id: &'static str, pattern: Regex, note: &'static str }

/// The rules for a command the guard can't read otherwise.
static FALLBACK: LazyLock<Vec<Blunt>> = LazyLock::new(|| [
    ("fb_rm_rf", r"(?i)\brm\s+-(?:[a-z]*r[a-z]*f|[a-z]*f[a-z]*r)\b", "rm -rf (fallback)"),
    ("fb_git_reset_hard", r"(?i)\bgit\s+reset\s+--hard\b", "git reset --hard (fallback)"),
    ("fb_force_push", r"(?i)\bgit\s+push\b(?s:.)*(?:--force|\s-f\b|\s\+\w)", "git force push (fallback)"),
    ("fb_drop_truncate", r"(?i)\b(?:drop\s+(?:database|table|schema)|truncate\s+table)\b", "DROP/TRUNCATE (fallback)"),
    ("fb_remove_item_recurse", r"(?i)\bremove-item\b(?s:.)*-recurse\b", "Remove-Item -Recurse (fallback)"),
    ("fb_vssadmin", r"(?i)\bvssadmin\s+delete\b", "vssadmin delete (fallback)"),
    ("fb_mkfs_dd", r"(?i)\bmkfs\b|\bdd\b(?s:.)*of=/dev/", "mkfs / dd to device (fallback)"),
    ("fb_flushall", r"(?i)\bflushall\b", "FLUSHALL (fallback)"),
    ("fb_fork_bomb", r"\(\)\s*\{\s*[:\w.]+\s*\|\s*[:\w.]+\s*&\s*\}\s*;", "fork bomb (fallback)"),
].map(|(id, pattern, note)| Blunt { id, pattern: Regex::new(pattern).expect("a fallback rule"), note }).into());

#[cfg(test)]
mod tests {
    #[test]
    fn a_job_is_judged_as_bash_is() {
        let own = crate::settings::SessionSettings { guard: true, ..Default::default() };
        let job = crate::claude_mcp::called(crate::jobs::RUN);
        let rm = serde_json::json!({"command": "rm -rf ~", "name": "x"});
        assert_eq!(judge(&own, &job, &rm).map(|v| v.decision), judge(&own, "Bash", &rm).map(|v| v.decision));
        assert_eq!(judge(&own, &job, &rm).map(|v| v.decision), Some(Decision::Deny));
        assert!(judge(&own, "mcp__connectome__jobs", &rm).is_none());
        assert_eq!(judge(&own, crate::jobs::RUN, &rm).map(|v| v.decision), Some(Decision::Deny)); // a native session's
        assert!(judge(&own, "jobs", &rm).is_none());
    }

    use super::*;
    use serde_json::Value;

    /// Every case of the original's test matrix and more, with the original's verdict on each
    /// (guard/fixture.json, from its evaluate() with its matrix's home and roots): the port agrees.
    #[test]
    fn agrees_with_the_original() {
        let fixture: Value = serde_json::from_str(include_str!("guard/fixture.json")).expect("the fixture");
        let strings = |k: &str| fixture[k].as_array().expect("roots").iter().map(|v| v.as_str().expect("a root").to_string()).collect();
        let roots = Roots { home: norm_root(fixture["home"].as_str().expect("home")), protected: strings("protected"), safe: strings("safe") };
        let mut wrong = vec![];
        for case in fixture["cases"].as_array().expect("cases") {
            let (command, want) = (case["command"].as_str().expect("a command"), case["decision"].as_str().expect("a decision"));
            let got = check(command, &roots);
            let got_name = match got.decision { Decision::Allow => "allow", Decision::Ask => "ask", Decision::Deny => "deny" };
            if got_name != want { wrong.push(format!("{command:?}: the original says {want} ({}), the port {got_name} ({})", case["rule"], got.rule)) }
        }
        assert!(wrong.is_empty(), "{} of {} disagree:\n{}", wrong.len(), fixture["cases"].as_array().unwrap().len(), wrong.join("\n"));
    }

    #[test]
    fn what_it_cant_read_it_refuses() {
        let roots = Roots::default();
        assert_eq!(check(&format!("echo {}", "a".repeat(200 * 1024)), &roots).decision, Decision::Deny);
        assert_eq!(check("git status", &roots).decision, Decision::Allow);
    }
}
