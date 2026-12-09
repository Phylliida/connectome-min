import os, math, random, sys, time, functools
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# The budget tree against the rules with the token limit, when memories grow with their level.
#   python3 budget.py [growing|plateau] [memory budget, thousands of tokens]   (default: plateau 45)
# growing: each level's memories 1k bigger than the one below, without end (L1 2k, L2 3k, ...), so any
#          budget runs out at some session length (capacity)
# plateau: L1 2k, 1.5k more per level, flat at 15k from about L10, so the budget tree holds at any length
# The fold trigger follows the budget: 2k tools + 10k head + the budget + 20k tail + 15k chunk still open.
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'plateau'
B = int(sys.argv[2]) * 1000 if len(sys.argv) > 2 else 45000
SIZE = {'growing': '1000 + 1000 * level', 'plateau': 'min(15000, 2000 + 1500 * (level - 1))'}[MODEL]
FOLD_ABOVE = 47000 + B
def s(level): return eval(SIZE)
t = open(HERE + '/timed.py').read().split("rules = [('6 settled")[0]
t = t.replace("= 2500, 4, 6, 8, 90000, 65000, 45, 43000, 2500", f"= 2500, 4, 6, 8, {FOLD_ABOVE}, 65000, 45, {B}, 2500")
t = t.replace("size = {'normal': lambda: max(300, int(rng.gauss(2000, 400))), 'long': lambda: 5000}[mode]", f"size = lambda level: {SIZE}")
t = t.replace("i = started; length = size()", "i = started; length = size(1)").replace("task.append((('instr', ids), INSTR)); length = size()", "task.append((('instr', ids), INSTR)); length = size(1 + max(g.level for g in group))")
exec(t); timed_run = run; timed_limit = limit
m = open(HERE + '/mergy.py').read().split('# known answers')[0]
m = m.replace("size = {'normal': lambda: max(300, int(r.gauss(2000, 400))), 'long': lambda: 5000}[mode]", f"size = lambda level: {SIZE}")
m = m.replace("T(i, size(), 1, 1, [], 0, 0)", "T(i, size(1), 1, 1, [], 0, 0)").replace("[T(i, size(), total, 1 + max(x.level for x in g)", "[T(i, size(1 + max(x.level for x in g)), total, 1 + max(x.level for x in g)")
exec(m); tree_run = run
# the plan: fill the budget one level down, merge all of it into one memory at this level, carry on with what's left
def schedule(budget, level, floor, width):
    if budget < s(1): return
    if level == 1:
        for _ in range(min(budget // s(1), width)): yield ('add', 0)
        return
    yield from schedule(budget, level - 1, floor, width)
    yield ('merge', floor)
    yield from schedule(budget - s(level), level, floor + 1, width)
def forever(width):   # the top: merge everything into the next level up, and go on with the budget that leaves
    yield from schedule(B, 1, 0, width)
    level = 1
    while s(level + 1) < B:
        level += 1
        yield ('merge', 0)
        yield from schedule(B - s(level), level, 1, width)
def budget_tree(width):   # width: the most L1s a merge may take
    def make():
        plan = forever(width); waiting = [True]; next(plan)
        def pick(roots):
            if waiting[0]: waiting[0] = False
            for action, floor in plan:
                if action == 'add': waiting[0] = True; return None
                if len(roots) - floor >= 2: return floor, len(roots)
            return None
        return pick
    return make
@functools.lru_cache(None)
def capacity(b, level, width):   # chunks the plan takes before a budget of b runs out, its top memory at `level`
    if b < s(1): return 0
    if level == 1: return min(b // s(1), width)
    return capacity(b, level - 1, width) + capacity(b - s(level), level, width)
def top_level(b): return max(l for l in range(1, 1000) if s(l) <= b)
sys.setrecursionlimit(10000)
print(f'{MODEL} memories, budget {B // 1000}k, fold above {FOLD_ABOVE // 1000}k, fold to 65k', flush=True)
if MODEL == 'growing':
    for width in (10**9, 8): print('capacity, width', 'any' if width > 99 else width, ':', f'{capacity(B, top_level(B), width):.3g} chunks', f'= {capacity(B, top_level(B), width) * 15000:.3g} tokens', flush=True)
    for budget in (43000, 63000, 83000, 103000, 133000):
        c = capacity(budget, top_level(budget), 10**9)
        print(f'fold at {(budget + 47000) // 1000}k: memory budget {budget // 1000}k, capacity {c:.3g} chunks = {c * 15000:.3g} tokens', flush=True)
else:
    print('capacity: unbounded, since a memory never passes 15k and the budget always fits the next level', flush=True)
def binomial_make(k, unit):   # binomial.py's schedule
    def make():
        digit = [i - 1 for i in range(k + 1)]; state = [0]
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
        return pick
    return make
def even3(roots):
    for a in range(len(roots) - 3, -1, -1):
        if roots[a].span == roots[a + 1].span == roots[a + 2].span: return a, a + 3
fixed = lambda rule: (lambda: rule)
def with_limit(make):
    def wrapped():
        p = make(); return timed_limit(p)
    return wrapped
rules = [('budget tree', budget_tree(10**9)), ('budget tree, max 8 L1s', budget_tree(8)), ('even 3s + limit', fixed(timed_limit(even3))), ('6 settled + limit', fixed(timed_limit(settled(6)))), ('binomial k=10 + limit', with_limit(binomial_make(10, 3)))]
print('rule | chunks | peak topmost | count at end | top level | mergy | mean/worst rewrites | merges | widest')
t0 = time.time()
for n in ((6667,) if MODEL == 'growing' else (6667, 66667)):   # growing memories make the limit rules crawl past 100M
    for name, make in rules:
        p = make(); st = [0, 0, 0]
        def counted(roots):
            got = p(roots)
            if got is None: st[0] = max(st[0], sum(r.tokens for r in roots)); st[1] = len(roots)
            else: st[2] = max(st[2], got[1] - got[0])
            return got
        sc, worst, mean, cov = tree_run(n, counted, 'normal')
        print(f'{name:24}| {n:6} | {st[0]:6} | {st[1]:3} | L{worst + 1:<3} | {sc.mergy():.3f} | {mean:6.1f}/{worst:4} | {sc.merges:6} | {st[2]:3} | top covers {100*max(cov)/n:3.0f}%', flush=True)
print(f'tree {time.time()-t0:.1f}s', flush=True)
for name, make in rules[:4]:
    for label, speed, cache in (('Opus', 82, Timed(300, 5.0, 4.0, 0.2, 20.0)), ('Flash', 172, AutoT(0.051, 0.018, 0.567))):
        o = timed_run(100_000_000, make(), speed, cache, 'normal')
        print(f"{name:24} {label:5} ${o['live']+o['memory']:8.1f} session {o['hours']:4.0f}h paused {o['pause_h']:5.1f}h ({o['pauses']}) folds {o['folds']} >65k {o['over65']} over trigger {o['over90']} peak {o['peak']}", flush=True)
