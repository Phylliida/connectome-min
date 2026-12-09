import os, math, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
exec(open(HERE + '/cost.py').read().split('# ---- caches')[0])
TURN, HEAD_TURNS, CHUNK_TURNS, TAIL_TURNS, FOLD_ABOVE, FOLD_TO, LIVE_LABEL, BUDGET, TURN_GEN = 2500, 4, 6, 8, 90000, 65000, 45, 43000, 2500
class M:
    __slots__ = ('id','tokens','span','level','kids','done','chunk')
    def __init__(s, id, tokens, span, level, kids, done, chunk): s.id, s.tokens, s.span, s.level, s.kids, s.done, s.chunk = id, tokens, span, level, kids, done, chunk
class Timed:
    def __init__(s, ttl, write, inp, read, out): s.ttl, s.write, s.inp, s.read, s.out, s.c, s.n, s.t = ttl, write, inp, read, out, {}, 0, {k: [0, 0, 0] for k in ('live', 'memory')}
    def req(s, kind, hashes, cum, bps, t):
        s.n += 1; total = cum[-1]; c = s.t[kind]
        if not bps: c[2] += total; return total
        last, hit = max(bps), -1
        for i in range(last, -1, -1):
            if s.c.get(hashes[i], -1) > t: hit = i; break
        read = cum[hit] if hit >= 0 else 0
        c[0] += read; c[1] += cum[last] - read; c[2] += total - cum[last]
        for i in bps: s.c[hashes[i]] = t + s.ttl
        if hit >= 0: s.c[hashes[hit]] = t + s.ttl
        if s.n % 3000 == 0: s.c = {k: v for k, v in s.c.items() if v > t}
        return total - read
    def dollars(s, kind, out): c = s.t[kind]; return (c[0] * s.read + c[1] * s.write + c[2] * s.inp + out * s.out) / 1e6
class AutoT:
    def __init__(s, inp, read, out): s.inp, s.read, s.out, s.c, s.t = inp, read, out, set(), {k: [0, 0, 0] for k in ('live', 'memory')}
    def req(s, kind, hashes, cum, bps, t):
        hit = -1
        for i in range(len(hashes) - 1, -1, -1):
            if hashes[i] in s.c: hit = i; break
        read = cum[hit] if hit >= 0 else 0
        s.t[kind][0] += read; s.t[kind][2] += cum[-1] - read; s.c.update(hashes)
        return cum[-1] - read
    def dollars(s, kind, out): c = s.t[kind]; return (c[0] * s.read + c[2] * s.inp + out * s.out) / 1e6
def chain(blocks):
    hashes, cum, h, c = [], [], 0, 0
    for key, tok in blocks:
        h = hash((h, key)); c += tok; hashes.append(h); cum.append(c)
    return hashes, cum
def next_done(roots, now):
    best, stack = None, list(roots)
    while stack:
        n = stack.pop()
        if n.done > now:
            best = n.done if best is None else min(best, n.done); stack.extend(n.kids)
    return best
def run(tokens, pick, speed, cache, mode, seed=1):
    rng = random.Random(seed)
    size = {'normal': lambda: max(300, int(rng.gauss(2000, 400))), 'long': lambda: 5000}[mode]
    roots, ids, merges, out, memory_time, memory_calls = [], 0, 0, 0, 0.0, 0
    worker_free, started, t = 0.0, 0, 0.0
    cut, covered, previous = [], HEAD_TURNS, []
    folds = pauses = pause_s = over65 = over90 = peak = 0
    def memory_request(recall, task, at, length):
        nonlocal out, memory_time, memory_calls
        blocks = [('sys', OVERHEAD), ('head', HEAD)] + [(('m', m.id), m.tokens + LABEL) for m in recall]
        end = len(blocks) - 1; deep = [i + 2 for i, m in enumerate(recall) if m.kids]
        bps = sorted({1, end} | ({max(deep)} if deep else set())) if recall else []
        hashes, cum = chain(blocks + task)
        uncached = cache.req('memory', hashes, cum, bps, at)
        out += 2 * length; d = uncached / (10 * speed) + 2 * length / speed
        memory_time += d; memory_calls += 1
        return d
    def chunk_turns(i): return HEAD_TURNS + CHUNK_TURNS * i, HEAD_TURNS + CHUNK_TURNS * (i + 1)
    def items_of(node, now):
        if node.done <= now: return [node]
        if not node.kids: return [node.chunk]
        return [x for k in node.kids for x in items_of(k, now)]
    def tok(x): return 15000 if isinstance(x, int) else x.tokens + LIVE_LABEL
    def compile_cut(now, done_turns):
        items = [x for r in roots for x in items_of(r, now)]
        end_turn = chunk_turns(started)[0]
        total = OVERHEAD + HEAD + (done_turns - end_turn) * TURN + sum(tok(x) for x in items)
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
    for turn in range(HEAD_TURNS, tokens // TURN):
        done_turns = turn + 1
        while done_turns - HEAD_TURNS >= CHUNK_TURNS * (started + 1) + TAIL_TURNS:
            at = max(worker_free, t); ids += 1; i = started; length = size()
            at += memory_request(list(roots), [(('mark', 0), MARK), (('c', i), CHUNK), (('instr', ids), INSTR)], at, length)
            roots.append(M(ids, length, 1, 1, [], at, i)); started += 1
            while (got := pick(roots)) is not None:
                a, b = got; group = roots[a:b]; task = []
                for g in group:
                    if not g.kids: task.append((('c', g.chunk), CHUNK))
                    else: task += [(('m', k.id), k.tokens + LABEL) for k in g.kids]
                ids += 1; task.append((('instr', ids), INSTR)); length = size()
                at += memory_request(roots[:a], task, at, length); merges += 1
                roots[a:b] = [M(ids, length, sum(g.span for g in group), 1 + max(g.level for g in group), group, at, group[0].chunk)]
            worker_free = at
        def blocks_now():
            b = [('sys', OVERHEAD), ('head', HEAD)]
            for x in cut:
                if isinstance(x, int):
                    a_, b_ = chunk_turns(x); b += [(('t', k), TURN) for k in range(a_, b_)]
                else: b.append((('L', x.id), x.tokens + LIVE_LABEL))
            return b + [(('t', k), TURN) for k in range(covered, done_turns)]
        blocks = blocks_now()
        if sum(b[1] for b in blocks) > FOLD_ABOVE and started > 0:
            folds += 1
            items, end_turn, total = compile_cut(t, done_turns)
            if total > FOLD_TO:
                pauses += 1; start = t
                while total > FOLD_TO:
                    later = next_done(roots, t)
                    if later is None: break
                    t = later; items, end_turn, total = compile_cut(t, done_turns)
                pause_s += t - start
            cut, covered = items, end_turn
            blocks = blocks_now()
            after = sum(b[1] for b in blocks); over65 += after > FOLD_TO; over90 += after > FOLD_ABOVE
        peak = max(peak, sum(b[1] for b in blocks))
        hashes, cum = chain(blocks)
        keys = [b[0] for b in blocks]; stable = 0
        for a_, b_ in zip(keys, previous):
            if a_ != b_: break
            stable += 1
        previous = keys
        bps = sorted({len(keys) - 1} | ({stable - 1} if stable > 0 else set()))
        uncached = cache.req('live', hashes, cum, bps, t)
        t += uncached / (10 * speed) + TURN_GEN / speed
    return dict(live=cache.dollars('live', 0), memory=cache.dollars('memory', out), merges=merges, folds=folds, pauses=pauses, pause_h=pause_s / 3600, hours=t / 3600, over65=over65, over90=over90, peak=peak, rewrites=max(r.level for r in roots) - 1, call_s=memory_time / memory_calls)
def limit(rule):
    def pick(roots):
        got = rule(roots)
        if got is not None or len(roots) < 2 or sum(r.tokens for r in roots) <= BUDGET: return got
        return max(0, len(roots) - 3), len(roots)
    return pick
rules = [('6 settled + limit', limit(settled(6))), ('rolling', rolling), ('widening + limit', limit(widening(10))), ('1-3 layers + limit', limit(layers(lambda r: 2))), ('age 3s + limit', limit(age(3, 10))), ('same level + limit', limit(same_level)), ('smallest pair + limit', limit(smallest(10))), ('age pairs + limit', limit(age(2, 10)))]
models = [('Opus 5.5, 82 tok/s, 5m', 82, lambda: Timed(300, 5.0, 4.0, 0.2, 20.0)), ('Opus 5.5, 82 tok/s, 1h', 82, lambda: Timed(3600, 8.0, 4.0, 0.2, 20.0)), ('V4.1 Flash, 172 tok/s', 172, lambda: AutoT(0.051, 0.018, 0.567))]
for mode in ('normal', 'long'):
    for label, speed, make in models:
        print(f'--- {mode}, {label}', flush=True)
        for name, pick in rules:
            r = run(100_000_000, pick, speed, make(), mode)
            print(f"{name:22}| live {r['live']:8.2f} mem {r['memory']:8.2f} total {r['live']+r['memory']:8.2f} | merges {r['merges']:5} folds {r['folds']:5} | session {r['hours']:6.0f}h pauses {r['pauses']:5} ({r['pause_h']:6.1f}h) | >65k {r['over65']:5} >90k {r['over90']:3} peak {r['peak']:6} rw {r['rewrites']:5} call {r['call_s']:5.0f}s", flush=True)
