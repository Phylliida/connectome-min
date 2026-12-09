import os, math, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
exec(open(HERE + '/timed.py').read().split("rules = [('6 settled")[0]); timed_run = run
exec(open(HERE + '/mergy.py').read().split('# known answers')[0]); tree_run = run
def binomial(k, unit):
    def make():
        digit = [i - 1 for i in range(k + 1)]   # digit[i] is a_i; N = sum C(a_i, i); starts at N = 0
        state = [0, digit]
        def pick(roots):
            total = sum(r.span for r in roots)
            if total == state[0]: return None
            state[0] = total
            if total % unit: return None
            j = 1
            while j < k and digit[j] + 1 >= digit[j + 1]: j += 1
            digit[j] += 1
            for i in range(1, j): digit[i] = i - 1
            keep = sum(1 for i in range(j + 1, k + 1) if digit[i] >= i)
            return (keep, len(roots)) if len(roots) - keep >= 2 else None
        pick.digit = digit
        return pick
    return make
def expected(digit, k, unit, n):
    sizes = [math.comb(digit[i], i) * unit for i in range(k, 0, -1) if digit[i] >= i]
    return sizes + [1] * (n % unit)
t0 = time.time()
print('rule | chunks | mergy | mean/worst rewrites | merges | peak topmost count | top share')
for k, unit, ns in ((10, 1, (6667,)), (10, 3, (6667, 66667)), (15, 3, (6667, 66667)), (6, 3, (6667,))):
    for n in ns:
        make = binomial(k, unit); p = make(); peak = [0]
        def counted(roots):
            peak[0] = max(peak[0], len(roots)); return p(roots)
        sc, worst, mean, cov = tree_run(n, counted, 'normal')
        ok = cov == expected(p.digit, k, unit, n)
        print(f'k={k:2} unit={unit} | {n:6} | {sc.mergy():.3f} | {mean:6.1f}/{worst:4} | {sc.merges:6} | {peak[0]:3} | {100*max(cov)/n:3.0f}% | sizes match arithmetic: {ok}', flush=True)
print(f'tree part {time.time()-t0:.1f}s', flush=True)
for k, unit in ((10, 3), (15, 3)):
    t1 = time.time(); o = timed_run(100_000_000, binomial(k, unit)(), 82, Timed(300, 5.0, 4.0, 0.2, 20.0), 'normal')
    print(f"timed k={k} unit={unit}: Opus ${o['live']+o['memory']:.0f}, session {o['hours']:.0f}h, paused {o['pause_h']:.1f}h, >90k {o['over90']}, peak {o['peak']} ({time.time()-t1:.1f}s)", flush=True)
