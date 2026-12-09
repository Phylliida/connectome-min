import os, math, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
exec(open(HERE + '/mergy.py').read().split('# known answers')[0])
LIMIT = 43000
def bare(roots):
    for a in range(len(roots) - 3, -1, -1):
        if roots[a].span == roots[a + 1].span == roots[a + 2].span: return a, a + 3
def forced(roots):
    k = min(3, len(roots)); best, best_s = None, -1
    for a in range(len(roots) - k + 1):
        s = entropy([r.span for r in roots[a:a + k]]) / math.log2(k)
        if s >= best_s: best, best_s = (a, a + k), s
    return best
SIZES = {'normal 2k': lambda r: max(300, int(r.gauss(2000, 400))), 'tiny 40': lambda r: 40, '5k': lambda r: 5000, 'max 20k': lambda r: 20000, 'wild mix': lambda r: r.choice((40, 500, 2000, 2000, 5000, 20000))}
def go(n, mode, limited):
    t0 = time.time(); r = random.Random(1); size = SIZES[mode]; roots, sc = [], Score(); peak = count = nforced = 0
    for i in range(n):
        roots.append(T(i, size(r), 1, 1, [], 0, 0))
        while True:
            got = bare(roots); was = False
            if got is None and limited and len(roots) >= 2 and sum(x.tokens for x in roots) > LIMIT: got = forced(roots); was = True
            if got is None: break
            a, b = got; g = roots[a:b]; spans = [x.span for x in g]; total = sum(spans); sc.add(spans); nforced += was
            roots[a:b] = [T(i, size(r), total, 1 + max(x.level for x in g), [1] * len(g), 1 + max(x.depth for x in g), sum(x.depth_sum + x.span for x in g))]
        peak = max(peak, sum(x.tokens for x in roots)); count = max(count, len(roots))
    print(f"{n*15/1e6:6.1f}B-ish {mode:10} {'limit' if limited else 'bare':5} peak topmost {peak:7} count {count:3} context at most {47000+peak:7} forced {nforced:6}/{sc.merges:6} mergy {sc.mergy():.3f} mean {sum(x.depth_sum for x in roots)/n:8.1f} worst {max(x.depth for x in roots):6} ({time.time()-t0:.1f}s)", flush=True)
for mode in SIZES: go(66667, mode, True)
go(300000, 'normal 2k', True)
go(300000, 'normal 2k', False)
