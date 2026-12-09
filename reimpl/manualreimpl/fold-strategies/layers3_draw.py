import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# the 1-3 layer rule merging pairs, drawn up to memory 99; when each extra topmost memory first appears;
# then a hard cap on the count (force-merging the newest over it) against no cap
src = open(HERE + '/fib.py').read().split("rules = ((")[0]
exec(src)
def pick_gap(max_spread):
    def pick(roots, min_memories, threshold):
        for start in range(len(roots)):
            low = high = roots[start].level; held = 0
            for end in range(start, len(roots)):
                low, high = min(low, roots[end].level), max(high, roots[end].level)
                if high - low > max_spread: break
                held += roots[end].tokens
                if end + 1 - start >= min_memories and held >= threshold: return start, end + 1
        return None
    return pick
def pick_capped(max_spread, cap):
    normal = pick_gap(max_spread)
    def pick(roots, min_memories, threshold):
        got = normal(roots, min_memories, threshold)
        if got is None and len(roots) > cap: return len(roots) - min_memories, len(roots) # over the cap: the newest ones merge whatever their layers
        return got
    return pick
pick3 = pick_gap(2)
roots, ids, leaves = [], 0, 0
done = False
while not done:
    ids += 1; roots.append(Node(ids, 2000, leaves, 1, [])); leaves += 1
    done = ids >= 99
    while not done and (got := pick3(roots, 2, 0)) is not None:
        a, b = got; group = roots[a:b]; ids += 1
        roots[a:b] = [Node(ids, 2000, group[0].start, sum(g.span for g in group), group)]
        done = ids >= 99
every = []
def walk(x):
    every.append(x)
    for c in x.children: walk(c)
for x in roots: walk(x)
W = 3
for lvl in range(max(x.level for x in every), 0, -1):
    line = [' '] * (leaves * W)
    for x in every:
        if x.level == lvl: line[x.start * W:(x.start + x.span) * W] = str(x.id).ljust(x.span * W, '-')
    print(''.join(line).rstrip())
print('topmost (id, level):', [(x.id, x.level) for x in roots], 'leaves', leaves, flush=True)
for mins, label in ((2, 'pairs'), (3, 'threes')):
    roots, ids, seen = [], 0, {}
    for i in range(70000):
        ids += 1; roots.append(Node(ids, 2000, i, 1, []))
        while (got := pick3(roots, mins, 0)) is not None:
            a, b = got; group = roots[a:b]; ids += 1
            roots[a:b] = [Node(ids, 2000, group[0].start, sum(g.span for g in group), group)]
        if len(roots) not in seen: seen[len(roots)] = i + 1
    print(label, 'gap3 topmost -> first at chunks:', sorted(seen.items()), 'levels', [x.level for x in roots], flush=True)
for n, label in ((6667, '100M'), (66667, '1B'), (666670, '10B')):
    print('---', label)
    for name, f in (('1-2 layers, cap 12', pick_capped(1, 12)), ('1-2 layers, cap 8', pick_capped(1, 8)), ('1-3 layers, no cap', pick_gap(2))):
        if n > 100000 and 'cap 8' in name: continue
        print(f'{name:20}', run(n, f, 3, 0)[1], flush=True)
