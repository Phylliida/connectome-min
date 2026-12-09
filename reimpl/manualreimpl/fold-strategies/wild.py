import os, math, random, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
HEAD, K, CAP = 10000, 3, 10
class N:
    __slots__ = ('tokens','span','depth','depth_sum','kids')
    def __init__(s, tokens, span, depth, depth_sum, kids): s.tokens, s.span, s.depth, s.depth_sum, s.kids = tokens, span, depth, depth_sum, kids
def score(roots, i, newer, d, wear):
    group = roots[i:i + K]
    s = sum(g.span for g in group) / (newer + 1) ** d
    if wear: s *= (1 + max(g.depth for g in group)) ** wear
    return s
def choose(roots, d, wear):
    best, best_s, newer = None, float('inf'), 0
    for i in range(len(roots) - K, -1, -1):
        s = score(roots, i, newer, d, wear)
        if s <= best_s: best, best_s = i, s
        newer += roots[i + K - 1].span
    return best
def run(n, d=1.0, wear=0, rebuild=False, seed=1):
    r = random.Random(seed); size = lambda: max(300, int(r.gauss(2000, 400)))
    roots, merges, tokens, biggest, next_rebuild = [], 0, 0.0, 0, 256
    peak_tok = 0; rebuilt = 0
    for i in range(n):
        roots.append(N(size(), 1, 0, 0, 0))
        while len(roots) > CAP:
            a = choose(roots, d, wear); g = roots[a:a + K]
            cost = sum(15000 if x.span == 1 else x.kids * 2000 for x in g)
            recall = sum(x.tokens for x in roots[:a]); tokens += cost + recall + HEAD; merges += 1; biggest = max(biggest, cost + recall + HEAD)
            span = sum(x.span for x in g)
            roots[a:a + K] = [N(size(), span, 1 + max(x.depth for x in g), sum(x.depth_sum + x.span for x in g), len(g))]
        if rebuild and i + 1 == next_rebuild:
            next_rebuild *= 2
            for j, x in enumerate(roots):
                ideal = math.ceil(math.log(max(x.span, 2), K))
                if x.depth > ideal + 2:
                    extra = math.ceil((x.span - 1) / (K - 1)); bottom = x.span / K
                    tokens += bottom * (K * 15000 + HEAD) + (extra - bottom) * (K * K * 2000 + HEAD); merges += extra; rebuilt += 1
                    roots[j] = N(x.tokens, x.span, ideal, x.span * ideal, K)
        peak_tok = max(peak_tok, sum(x.tokens for x in roots))
    return dict(rewrites_max=max(x.depth for x in roots), mean=round(sum(x.depth_sum for x in roots) / n, 1), tokens_M=round(tokens / 1e6), merges=merges, peak_k=peak_tok // 1000, biggest_k=biggest // 1000, covers=[x.span for x in roots], rebuilt=rebuilt)
variants = [('age d=1 (baseline)', dict()), ('age d=0.5', dict(d=.5)), ('age d=1.5', dict(d=1.5)), ('age d=2', dict(d=2)), ('wear 1', dict(wear=1)), ('wear 2', dict(wear=2)), ('rebuild at doublings', dict(rebuild=True))]
for n, label in ((6667, '100M'), (66667, '1B'), (666670, '10B')):
    print(f'--- {label}  floor log3(chunks) = {math.log(n, 3):.1f}', flush=True)
    for name, kw in variants:
        t = time.time(); print(f'{name:22}', run(n, **kw), f'{time.time()-t:.0f}s', flush=True)
