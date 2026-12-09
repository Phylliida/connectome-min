import os, math, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
exec(open(HERE + '/cost.py').read().split('# ---- caches')[0])
class T:
    __slots__ = ('id','tokens','span','level','kids','depth','depth_sum')
    def __init__(s, id, tokens, span, level, kids, depth, depth_sum): s.id, s.tokens, s.span, s.level, s.kids, s.depth, s.depth_sum = id, tokens, span, level, kids, depth, depth_sum
def entropy(spans):
    total = sum(spans)
    return -sum(x / total * math.log2(x / total) for x in spans)
class Score:
    BANDS = ((2, 64), (65, 4096), (4097, 10**12))
    def __init__(s): s.work = [0.0] * 3; s.cost = [0.0] * 3; s.merges = 0; s.lopsided = 0
    def add(s, spans):
        total = sum(spans); work = total * entropy(spans); cost = total * math.log2(len(spans))
        band = next(i for i, (a, b) in enumerate(s.BANDS) if a <= total <= b)
        s.work[band] += work; s.cost[band] += cost; s.merges += 1; s.lopsided += max(spans) > total / 2
    def mergy(s, band=None):
        w, c = (sum(s.work), sum(s.cost)) if band is None else (s.work[band], s.cost[band])
        return w / c if c else None
def limit(rule):
    def pick(roots):
        got = rule(roots)
        if got is not None or len(roots) < 2 or sum(r.tokens for r in roots) <= 43000: return got
        return max(0, len(roots) - 3), len(roots)
    return pick
def run(n, pick, mode='normal', seed=1):
    r = random.Random(seed); size = {'normal': lambda: max(300, int(r.gauss(2000, 400))), 'long': lambda: 5000}[mode]
    roots, sc = [], Score()
    for i in range(n):
        roots.append(T(i, size(), 1, 1, [], 0, 0))
        while (got := pick(roots)) is not None:
            a, b = got; g = roots[a:b]; spans = [x.span for x in g]; sc.add(spans); total = sum(spans)
            roots[a:b] = [T(i, size(), total, 1 + max(x.level for x in g), [1] * len(g), 1 + max(x.depth for x in g), sum(x.depth_sum + x.span for x in g))]
    identity = sum(x.span * math.log2(x.span) for x in roots if x.span > 1)
    assert abs(identity - sum(sc.work)) < 1e-6 * max(1, identity), (identity, sum(sc.work))
    return sc, max(x.depth for x in roots), sum(x.depth_sum for x in roots) / n, [x.span for x in roots]
# known answers
def check():
    s = Score()
    for _ in range(8): s.add([1, 1])
    for _ in range(4): s.add([2, 2])
    for _ in range(2): s.add([4, 4])
    s.add([8, 8]); print('perfect binary tree of 16: mergy =', round(s.mergy(), 4))
    s = Score(); k = 1
    for _ in range(1023): s.add([k, 1]); k += 1
    print('pure comb of 1024, pairs: mergy =', round(s.mergy(), 4), ' expected about', round(2 * math.log2(1024) / 1024, 4))
check()
same = same_level
rules = [('6 settled + limit', limit(settled(6))), ('rolling', rolling), ('widening + limit', limit(widening(10))), ('1-3 layers + limit', limit(layers(lambda r: 2))), ('age 3s + limit', limit(age(3, 10))), ('age pairs + limit', limit(age(2, 10))), ('smallest pair + limit', limit(smallest(10))), ('same level + limit', limit(same_level)), ('[invalid] same level', same_level)]
print('rule | mergy overall | small merges (<=64 chunks) | mid (65-4096) | large (>4096) | merges with one child over half | mean / worst rewrites | topmost share')
for n, label, mode in ((6667, '100M tokens', 'normal'), (66667, '1B tokens', 'normal'), (666670, '10B tokens', 'normal'), (6667, '100M tokens, 5k memories', 'long')):
    print('---', label, flush=True)
    for name, pick in rules:
        sc, worst, mean, cov = run(n, pick, mode)
        band = lambda i: '   -  ' if sc.mergy(i) is None else f'{sc.mergy(i):6.3f}'
        print(f'{name:24}| {sc.mergy():5.3f} | {band(0)} | {band(1)} | {band(2)} | {100*sc.lopsided/max(1,sc.merges):3.0f}% | {mean:7.1f} / {worst:6} | {100*max(cov)/n:3.0f}%', flush=True)
