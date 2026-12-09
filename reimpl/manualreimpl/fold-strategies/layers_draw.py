import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# the 1-2 layer rule merging pairs, drawn up to memory 99; then when each extra topmost memory first appears
src = open(HERE + '/fib.py').read().split("rules = ((")[0]
exec(src)
# build until memory 99 exists
roots, ids, leaves = [], 0, 0
done = False
while not done:
    ids += 1; roots.append(Node(ids, 2000, leaves, 1, [])); leaves += 1
    done = ids >= 99
    while not done and (got := pick_layers(roots, 2, 0)) is not None:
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
print('topmost (id, level):', [(x.id, x.level) for x in roots], 'leaves', leaves)
# when does each extra topmost memory first appear?
for mins, label in ((2, 'pairs'), (3, 'threes')):
    roots, ids, seen = [], 0, {}
    for i in range(100000):
        ids += 1; roots.append(Node(ids, 2000, i, 1, []))
        while (got := pick_layers(roots, mins, 0)) is not None:
            a, b = got; group = roots[a:b]; ids += 1
            roots[a:b] = [Node(ids, 2000, group[0].start, sum(g.span for g in group), group)]
        if len(roots) not in seen: seen[len(roots)] = i + 1
    print(label, 'topmost count -> first at this many chunks:', sorted(seen.items()))
    print(label, 'levels at the end:', [x.level for x in roots])
