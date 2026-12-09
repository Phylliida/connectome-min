import os, math, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
OVERHEAD, HEAD, CHUNK, MARK, INSTR, LABEL, OUT = 2000, 10000, 15000, 50, 150, 10, 3000
class N:
    __slots__ = ('id','tokens','span','level','kids')
    def __init__(s, id, tokens, span, level, kids): s.id, s.tokens, s.span, s.level, s.kids = id, tokens, span, level, kids
# ---- merge rules: pick(roots) -> (a, b) or None
def enough(group, least, tokens): return len(group) >= least and sum(g.tokens for g in group) >= tokens
def rolling(roots):
    held = 0
    for end, r in enumerate(roots):
        held += r.tokens
        if end + 1 >= 3 and held >= CHUNK: return 0, end + 1
def same_level(roots):
    i = 0
    while i < len(roots):
        j, held = i, 0
        while j < len(roots) and roots[j].level == roots[i].level:
            held += roots[j].tokens
            if j + 1 - i >= 3 and held >= CHUNK: return i, j + 1
            j += 1
        i = j
def settled(L):
    def pick(roots):
        total = sum(r.span for r in roots); ratio = total ** (1 / L) - 1; newer = total
        for start, r in enumerate(roots):
            newer -= r.span
            if r.span <= ratio * newer:
                return (start, len(roots)) if enough(roots[start:], 3, CHUNK) else None
    return pick
def layers(spread_of, least=3):
    def pick(roots):
        spread = spread_of(roots)
        for start in range(len(roots)):
            low = high = roots[start].level
            for end in range(start, len(roots)):
                low, high = min(low, roots[end].level), max(high, roots[end].level)
                if high - low > spread: break
                if end + 1 - start >= least: return start, end + 1
    return pick
def widening(cap): return layers(lambda roots: max(2, math.ceil(2 * max(r.level for r in roots) / cap) - 1))
def age(k, cap, cache=0):
    def pick(roots):
        if len(roots) <= cap: return None
        best, best_s, newer, after = None, float('inf'), 0, 0
        for i in range(len(roots) - k, -1, -1):
            s = sum(r.span for r in roots[i:i + k]) / (newer + 1) * (1 + cache * after / 10000)
            if s <= best_s: best, best_s = i, s
            newer += roots[i + k - 1].span; after += roots[i + k - 1].tokens
        return best, best + k
    return pick
def smallest(cap):
    def pick(roots):
        if len(roots) <= cap: return None
        i = min(range(len(roots) - 1), key=lambda i: roots[i].span + roots[i + 1].span)
        return i, i + 2
    return pick
# ---- caches
class Anthropic:
    def __init__(s, ttl, gap, write): s.ttl, s.gap, s.write, s.c, s.read_t, s.write_t, s.input_t, s.n = ttl, gap, write, {}, 0, 0, 0, 0
    def req(s, hashes, cum, bps, total, chunk, j):
        t = chunk * s.gap + j
        s.n += 1
        if not bps: s.input_t += total; return
        last, hit = max(bps), -1
        for i in range(last, -1, -1):
            if s.c.get(hashes[i], -1) > t: hit = i; break
        read = cum[hit] if hit >= 0 else 0
        s.read_t += read; s.write_t += cum[last] - read; s.input_t += total - cum[last]
        for i in bps: s.c[hashes[i]] = t + s.ttl
        if hit >= 0: s.c[hashes[hit]] = t + s.ttl
        if s.n % 2000 == 0: s.c = {k: v for k, v in s.c.items() if v > t}
    def dollars(s, price, out): return (s.read_t * price[1] + s.write_t * s.write + s.input_t * price[0] + out * price[3]) / 1e6
class Auto:
    def __init__(s): s.c, s.read_t, s.input_t = set(), 0, 0
    def req(s, hashes, cum, total):
        hit = -1
        for i in range(len(hashes) - 1, -1, -1):
            if hashes[i] in s.c: hit = i; break
        read = cum[hit] if hit >= 0 else 0
        s.read_t += read; s.input_t += total - read
        s.c.update(hashes)
    def dollars(s, price, out): return (s.read_t * price[1] + s.input_t * price[0] + out * price[3]) / 1e6
OPUS = (4.0, 0.2, 5.0, 20.0); PRO = (0.2088, 0.0174, None, 0.4176); FLASH = (0.051, 0.018, None, 0.567)
def run(n, pick, seed=1):
    r = random.Random(seed); size = lambda: max(300, int(r.gauss(2000, 400)))
    scen = [('5m,3min', Anthropic(5, 3, 5.0)), ('5m,10min', Anthropic(5, 10, 5.0)), ('1h,10min', Anthropic(60, 10, 8.0)), ('1h,90min', Anthropic(60, 90, 8.0))]
    auto = Auto(); roots, ids, reqs, out, merges = [], 0, 0, 0, 0
    def send(recall, task, chunk, j):
        nonlocal reqs, out
        blocks = [('sys', OVERHEAD), ('head', HEAD)] + [(('m', m.id), m.tokens + LABEL) for m in recall]
        pairs_end = len(blocks) - 1
        deep = [i + 2 for i, m in enumerate(recall) if m.kids]
        bps = sorted({1, pairs_end} | ({max(deep)} if deep else set())) if recall else []
        blocks += task
        hashes, cum, h, c = [], [], 0, 0
        for key, tok in blocks:
            h = hash((h, key)); c += tok; hashes.append(h); cum.append(c)
        for _, a in scen: a.req(hashes, cum, bps, c, chunk, j)
        auto.req(hashes, cum, c)
        reqs += 1; out += OUT
    for i in range(n):
        ids += 1; leaf = N(ids, size(), 1, 1, [])
        send(list(roots), [(('mark', 0), MARK), (('c', leaf.id), CHUNK), (('instr', leaf.id), INSTR)], i, 0)
        roots.append(leaf); j = 1
        while (got := pick(roots)) is not None:
            a, b = got; group = roots[a:b]; task = []
            for g in group:
                if not g.kids: task.append((('c', g.id), CHUNK))
                else: task += [(('m', k.id), k.tokens + LABEL) for k in g.kids]
            ids += 1; task.append((('instr', ids), INSTR))
            send(roots[:a], task, i, j); j += 1; merges += 1
            roots[a:b] = [N(ids, size(), sum(g.span for g in group), 1 + max(g.level for g in group), group)]
    return dict(scen), auto, reqs, out, merges
rules = [('rolling (oldest first)', rolling), ('same level only', same_level), ('6 settled layers', settled(6)), ('1-2 layers, min 3', layers(lambda r: 1)), ('1-3 layers, min 3', layers(lambda r: 2)), ('widening gap, target 10', widening(10)), ('age-weighted 3s, cap 10', age(3, 10)), ('age-weighted pairs, cap 10', age(2, 10)), ('smallest pair, cap 10', smallest(10)), ('age 3s + cache penalty 1', age(3, 10, 1)), ('age 3s + cache penalty 4', age(3, 10, 4))]
print('rule | merges | Opus 5m/3min | 5m/10min | 1h/10min | 1h/90min | V4 Pro | V4.1 Flash | Opus read% (1h/10)', flush=True)
for n, label in ((667, '10M'), (6667, '100M'), (66667, '1B')):
    print('---', label, flush=True)
    for name, pick in rules:
        t = time.time(); sc, auto, reqs, out, merges = run(n, pick)
        row = [sc[k].dollars(OPUS, out) for k in ('5m,3min', '5m,10min', '1h,10min', '1h,90min')] + [auto.dollars(PRO, out), auto.dollars(FLASH, out)]
        a = sc['1h,10min']; pct = 100 * a.read_t / max(1, a.read_t + a.write_t + a.input_t)
        print(f'{name:28}|{merges:7}|' + ' | '.join(f'{x:10.2f}' for x in row) + f' | {pct:4.0f}%  ({time.time()-t:.0f}s)', flush=True)
