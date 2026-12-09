import os, math, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
src = open(HERE + '/cost.py').read().split('# ---- caches')[0]
exec(src)
TURN, HEAD_TURNS, CHUNK_TURNS, TAIL_TURNS, FOLD_ABOVE, FOLD_TO, LIVE_LABEL = 2500, 4, 6, 8, 90000, 65000, 45
OPUS = (4.0, 0.2, 20.0); PRO = (0.2088, 0.0174, 0.4176); FLASH = (0.051, 0.018, 0.567)
class M:
    __slots__ = ('id','tokens','span','level','kids','done','chunk')
    def __init__(s, id, tokens, span, level, kids, done, chunk): s.id, s.tokens, s.span, s.level, s.kids, s.done, s.chunk = id, tokens, span, level, kids, done, chunk
class Provider:
    def __init__(s, ttl, write): s.ttl, s.write, s.c, s.n, s.t = ttl, write, {}, 0, {k: [0, 0, 0] for k in ('live', 'memory')}
    def req(s, kind, hashes, cum, bps, t):
        s.n += 1; total = cum[-1]; c = s.t[kind]
        if not bps: c[2] += total; return
        last, hit = max(bps), -1
        for i in range(last, -1, -1):
            if s.c.get(hashes[i], -1) > t: hit = i; break
        read = cum[hit] if hit >= 0 else 0
        c[0] += read; c[1] += cum[last] - read; c[2] += total - cum[last]
        for i in bps: s.c[hashes[i]] = t + s.ttl
        if hit >= 0: s.c[hashes[hit]] = t + s.ttl
        if s.n % 3000 == 0: s.c = {k: v for k, v in s.c.items() if v > t}
    def dollars(s, kind, out):
        c = s.t[kind]; return (c[0] * OPUS[1] + c[1] * s.write + c[2] * OPUS[0] + out * OPUS[2]) / 1e6
class Auto:
    def __init__(s): s.c, s.t = set(), {k: [0, 0] for k in ('live', 'memory')}
    def req(s, kind, hashes, cum):
        hit = -1
        for i in range(len(hashes) - 1, -1, -1):
            if hashes[i] in s.c: hit = i; break
        read = cum[hit] if hit >= 0 else 0
        s.t[kind][0] += read; s.t[kind][1] += cum[-1] - read; s.c.update(hashes)
    def dollars(s, kind, out, p): return (s.t[kind][0] * p[1] + s.t[kind][1] * p[0] + out * p[2]) / 1e6
def chain(blocks):
    hashes, cum, h, c = [], [], 0, 0
    for key, tok in blocks:
        h = hash((h, key)); c += tok; hashes.append(h); cum.append(c)
    return hashes, cum
def run(tokens, pick, turn_s, memory_s, seed=1, mode='normal'):
    rng = random.Random(seed)
    size = {'normal': lambda: max(300, int(rng.gauss(2000, 400))), 'tiny': lambda: 40, 'long': lambda: 5000, 'huge': lambda: 10000, 'max': lambda: 20000}[mode]
    peak_after, peak_any, over65, over90 = 0, 0, 0, 0
    turns = tokens // TURN
    p5, p60, auto = Provider(300, 5.0), Provider(3600, 8.0), Auto()
    roots, ids, merges, out = [], 0, 0, 0
    worker_free, started, t = 0.0, 0, 0.0
    cut, covered_turns, previous = [], HEAD_TURNS, []
    folds = pauses = pause_s = unfit = 0
    fold_flag = False
    def memory_request(recall, task, at):
        nonlocal out
        blocks = [('sys', OVERHEAD), ('head', HEAD)] + [(('m', m.id), m.tokens + LABEL) for m in recall]
        end = len(blocks) - 1; deep = [i + 2 for i, m in enumerate(recall) if m.kids]
        bps = sorted({1, end} | ({max(deep)} if deep else set())) if recall else []
        hashes, cum = chain(blocks + task)
        for x in (p5, p60): x.req('memory', hashes, cum, bps, at)
        auto.req('memory', hashes, cum); out += OUT
    def chunk_turns(i): return HEAD_TURNS + CHUNK_TURNS * i, HEAD_TURNS + CHUNK_TURNS * (i + 1)
    def items_of(node, now):
        if node.done <= now: return [node]
        if not node.kids: return [node.chunk]
        return [x for k in node.kids for x in items_of(k, now)]
    def tok(item): return 15000 if isinstance(item, int) else item.tokens + LIVE_LABEL
    def compile_cut(now, turns_done):
        items = [x for r in roots for x in items_of(r, now)]
        end_turn = chunk_turns(started)[0]
        raw = (turns_done - end_turn) * TURN
        total = OVERHEAD + HEAD + raw + sum(tok(x) for x in items)
        if total > FOLD_TO: return items, end_turn, total
        changed = True
        while changed:
            changed = False
            for i in range(len(items) - 1, -1, -1):
                x = items[i]
                if isinstance(x, int): continue
                kids = list(x.kids) if x.kids else [x.chunk]
                new = total - tok(x) + sum(tok(k) for k in kids)
                if new <= FOLD_TO:
                    items[i:i + 1] = kids; total = new; changed = True; break
        return items, end_turn, total
    for turn in range(HEAD_TURNS, turns):
        t += turn_s
        turns_done = turn + 1
        while turns_done - HEAD_TURNS >= CHUNK_TURNS * (started + 1) + TAIL_TURNS:    # 1) a chunk has left the tail: the background worker takes it, then the merges it makes due
            at = max(worker_free, t); ids += 1; i = started
            memory_request(list(roots), [(('mark', 0), MARK), (('c', i), CHUNK), (('instr', ids), INSTR)], at)
            at += memory_s; roots.append(M(ids, size(), 1, 1, [], at, i)); started += 1
            while (got := pick(roots)) is not None:
                a, b = got; group = roots[a:b]; task = []
                for g in group:
                    if not g.kids: task.append((('c', g.chunk), CHUNK))
                    else: task += [(('m', k.id), k.tokens + LABEL) for k in g.kids]
                ids += 1; task.append((('instr', ids), INSTR))
                memory_request(roots[:a], task, at); at += memory_s; merges += 1
                roots[a:b] = [M(ids, size(), sum(g.span for g in group), 1 + max(g.level for g in group), group, at, group[0].chunk)]
            worker_free = at
        def blocks_now():
            b = [('sys', OVERHEAD), ('head', HEAD)]
            for x in cut:
                if isinstance(x, int):
                    a_, b_ = chunk_turns(x); b += [(('t', k), TURN) for k in range(a_, b_)]
                else: b.append((('L', x.id), x.tokens + LIVE_LABEL))
            return b + [(('t', k), TURN) for k in range(covered_turns, turns_done)]
        blocks = blocks_now()
        if sum(b[1] for b in blocks) > FOLD_ABOVE and started > 0:         # 2) only here does the context change: pause if the memories aren't small enough yet
            folds += 1
            items, end_turn, total = compile_cut(t, turns_done)
            if total > FOLD_TO:
                pauses += 1; start = t
                while total > FOLD_TO:
                    later = next_done(roots, t)
                    if later is None: unfit += 1; break
                    t = later; items, end_turn, total = compile_cut(t, turns_done)
                pause_s += t - start
            cut, covered_turns = items, end_turn
            blocks = blocks_now()
            after = sum(b[1] for b in blocks)
            peak_after = max(peak_after, after); over65 += after > FOLD_TO; over90 += after > FOLD_ABOVE
        peak_any = max(peak_any, sum(b[1] for b in blocks))
        hashes, cum = chain(blocks)
        keys = [b[0] for b in blocks]; stable = 0
        for a_, b_ in zip(keys, previous):
            if a_ != b_: break
            stable += 1
        previous = keys
        bps = sorted({len(keys) - 1} | ({stable - 1} if stable > 0 else set()))
        for x in (p5, p60): x.req('live', hashes, cum, bps, t)
        auto.req('live', hashes, cum)
    return p5, auto, out, merges, folds, pauses, pause_s, over65, over90, peak_after, peak_any, max(r.level for r in roots) - 1, sum(r.tokens for r in roots)
def next_done(roots, now):
    best, stack = None, list(roots)
    while stack:
        n = stack.pop()
        if n.done > now:
            best = n.done if best is None else min(best, n.done); stack.extend(n.kids)
    return best

BUDGET = 43000
def backstop(rule):
    def pick(roots):
        got = rule(roots)
        if got is not None or len(roots) < 2 or sum(r.tokens for r in roots) <= BUDGET: return got
        return max(0, len(roots) - 3), len(roots)
    return pick
base = [('rolling', rolling), ('6 settled', settled(6)), ('widening 10', widening(10)), ('age 3s', age(3, 10)), ('same level', same_level), ('1-3 layers', layers(lambda r: 2))]
plain = [(n, p) for n, p in base]
guarded = [(n + ' + limit', backstop(p)) for n, p in base]
print('rule | mode | folds | pauses(h) | >65k | >90k | peak after fold | peak ever | rewrites | topmost tok | Opus 5m $ | V4 Pro $', flush=True)
def line(name, pick, tokens, mode):
    t0 = time.time(); p5, auto, out, merges, folds, pauses, ps, o65, o90, pa, pe, rw, top = run(tokens, pick, 25, 45, mode=mode)
    op = p5.dollars('live', 0) + p5.dollars('memory', out); pro = auto.dollars('live', 0, PRO) + auto.dollars('memory', out, PRO)
    print(f'{name:22}|{mode:6}|{folds:6}|{ps/3600:6.1f}|{o65:6}|{o90:6}|{pa:8}|{pe:8}|{rw:7}|{top:7}|{op:8.0f}|{pro:7.1f} ({time.time()-t0:.0f}s)', flush=True)
print('--- 100M tokens', flush=True)
for mode in ('normal', 'tiny', 'long', 'huge', 'max'):
    for name, pick in plain + guarded: line(name, pick, 100_000_000, mode)
print('--- 1B tokens, normal memories', flush=True)
for name, pick in guarded[:4]: line(name, pick, 1_000_000_000, 'normal')
