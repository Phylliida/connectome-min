import os, math, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
exec(open(HERE + '/timed.py').read().split("rules = [('6 settled")[0])
timed_run = run; timed_limit = limit
exec(open(HERE + '/mergy.py').read().split('# known answers')[0])
tree_run = run
LIMIT, CAP = 43000, 10
def balance(spans):
    return entropy(spans) / math.log2(len(spans))
def over(roots, cap): return sum(r.tokens for r in roots) > LIMIT or (cap and len(roots) > cap)
def groups(roots, sizes):
    for k in sizes:
        for a in range(len(roots) - k + 1): yield a, a + k
def most_even(sizes, cap):
    def make():
        def pick(roots):
            if len(roots) < 2 or not over(roots, cap): return None
            usable = [k for k in sizes if k <= len(roots)] or [len(roots)]
            best, best_score = None, -1
            for a, b in groups(roots, usable):
                s = balance([r.span for r in roots[a:b]])
                if s >= best_score: best, best_score = (a, b), s  # ties go to the newest
            return best
        return pick
    return make
def eager_even(k, cap):
    def make():
        def pick(roots):
            if len(roots) >= k:
                for a in range(len(roots) - k, -1, -1):
                    if len({r.span for r in roots[a:a + k]}) == 1: return a, a + k
            if len(roots) < 2 or not over(roots, cap): return None
            usable = [j for j in (k,) if j <= len(roots)] or [len(roots)]
            best, best_score = None, -1
            for a, b in groups(roots, usable):
                s = balance([r.span for r in roots[a:b]])
                if s >= best_score: best, best_score = (a, b), s
            return best
        return pick
    return make
def metric_greedy(sizes, cap):
    def make():
        work, cost = [0.0], [0.0]
        def pick(roots):
            if len(roots) < 2 or not over(roots, cap): return None
            usable = [k for k in sizes if k <= len(roots)] or [len(roots)]
            best, best_score, best_w, best_c = None, -1, 0, 0
            for a, b in groups(roots, usable):
                spans = [r.span for r in roots[a:b]]; total = sum(spans)
                w, c = total * entropy(spans), total * math.log2(len(spans))
                s = (work[0] + w) / (cost[0] + c)
                if s >= best_score: best, best_score, best_w, best_c = (a, b), s, w, c
            work[0] += best_w; cost[0] += best_c
            return best
        return pick
    return make
fixed = lambda rule: (lambda: rule)
rules = [('most even 3s, cap 10', most_even((3,), CAP)), ('most even 3s, limit only', most_even((3,), 0)), ('most even 2-8, cap 10', most_even(range(2, 9), CAP)), ('metric greedy 3s, cap 10', metric_greedy((3,), CAP)), ('metric greedy 2-8, cap 10', metric_greedy(range(2, 9), CAP)), ('eager even 3s, cap 10', eager_even(3, CAP)), ('eager even 3s, limit only', eager_even(3, 0)), ('6 settled + limit', fixed(timed_limit(settled(6)))), ('1-3 layers + limit', fixed(timed_limit(layers(lambda r: 2)))), ('age 3s + limit', fixed(timed_limit(age(3, 10))))]
print('rule | mode | mergy | mean/worst rewrites | top share | Opus $ (session h, paused h) | Flash $ | >90k | peak', flush=True)
for mode in ('normal', 'long'):
    print('---', mode, flush=True)
    for name, make in rules:
        sc, worst, mean, cov = tree_run(6667, make(), mode)
        o = timed_run(100_000_000, make(), 82, Timed(300, 5.0, 4.0, 0.2, 20.0), mode)
        f = timed_run(100_000_000, make(), 172, AutoT(0.051, 0.018, 0.567), mode)
        print(f"{name:26}| {sc.mergy():5.3f} | {mean:7.1f}/{worst:6} | {100*max(cov)/6667:3.0f}% | ${o['live']+o['memory']:7.0f} ({o['hours']:4.0f}h, {o['pause_h']:5.1f}h) | ${f['live']+f['memory']:6.1f} | {o['over90']:3}+{f['over90']:3} | {max(o['peak'], f['peak'])}", flush=True)
print('--- normal, 1B tokens, tree only', flush=True)
for name, make in rules:
    sc, worst, mean, cov = tree_run(66667, make(), 'normal')
    print(f'{name:26}| {sc.mergy():5.3f} | {mean:7.1f}/{worst:6} | {100*max(cov)/66667:3.0f}%', flush=True)
