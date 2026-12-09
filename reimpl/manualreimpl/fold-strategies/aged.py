import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
sys.path.insert(0, HERE)
import pairs
from pairs import Node, HEAD
import random
def choose(roots, k):
    best, best_score, newer = None, float('inf'), 0
    # walk from the newest end so `newer` is the chunks after each group
    for i in range(len(roots) - k, -1, -1):
        total = sum(r.span for r in roots[i:i + k])
        score = total / (newer + 1)
        if score <= best_score: best, best_score = i, score   # ties go to the older
        newer += roots[i + k - 1].span
    return best
def run(n, target, k, seed=1, size=None, stop_at_id=None):
    r = random.Random(seed); roots, ids, leaves = [], 0, 0; size = size or (lambda: max(300, int(r.gauss(2000, 400))))
    st = dict(merges=0, not_newest=0, peak=0, peak_tokens=0, biggest_k=0, with_prefix_M=0.0, input_M=0.0)
    for i in range(n):
        ids += 1; roots.append(Node(ids, size(), i, 1, [])); leaves += 1
        if stop_at_id and ids >= stop_at_id: break
        done = False
        while len(roots) > target:
            a = choose(roots, k); group = roots[a:a + k]
            st['not_newest'] += a + k != len(roots)
            cost = sum(15000 if not g.children else sum(c.tokens for c in g.children) for g in group)
            recall = sum(x.tokens for x in roots[:a])
            st['merges'] += 1; st['input_M'] += cost / 1e6; st['with_prefix_M'] += (cost + recall + HEAD) / 1e6; st['biggest_k'] = max(st['biggest_k'], (cost + recall + HEAD) // 1000)
            ids += 1; roots[a:a + k] = [Node(ids, size(), group[0].start, sum(g.span for g in group), group)]
            if stop_at_id and ids >= stop_at_id: done = True; break
        st['peak'] = max(st['peak'], len(roots)); st['peak_tokens'] = max(st['peak_tokens'], sum(x.tokens for x in roots))
        if done: break
    depths = []; stack = [(x, 0) for x in roots]
    while stack:
        node, above = stack.pop()
        if not node.children: depths.append(above)
        for c in node.children: stack.append((c, above + 1))
    st['rewrites_max'] = max(depths); st['rewrites_mean'] = round(sum(depths) / len(depths), 1)
    st['covers_chunks'] = [x.span for x in roots]
    st['with_prefix_M'], st['input_M'] = round(st['with_prefix_M'], 1), round(st['input_M'], 1)
    return roots, st, leaves
for n, label in ((6667, '100M'), (66667, '1B'), (666670, '10B')):
    print('---', label)
    for k in (2, 3):
        print(f'k={k}', run(n, 10, k)[1], flush=True)
roots, st, leaves = run(10**9, 10, 2, size=lambda: 2000, stop_at_id=99)
every, stack = [], list(roots)
while stack:
    x = stack.pop(); every.append(x); stack.extend(x.children)
W = 3
print('--- drawing, age-weighted pairs, target 10')
for lvl in range(max(x.depth for x in every), 0, -1):
    line = [' '] * (leaves * W)
    for x in every:
        if x.depth == lvl: line[x.start * W:(x.start + x.span) * W] = str(x.id).ljust(x.span * W, '-')
    print(''.join(line).rstrip())
print('topmost covers', [x.span for x in roots], 'leaves', leaves)
