import os, random
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
HEAD = 10000
class Node:
    __slots__ = ('id','tokens','start','span','children','depth')
    def __init__(s, id, tokens, start, span, children):
        s.id, s.tokens, s.start, s.span, s.children = id, tokens, start, span, children
        s.depth = 1 + max((c.depth for c in children), default=0)
def smallest_pair(roots, tie):
    best, best_sum = None, float('inf')
    order = range(len(roots) - 1) if tie == 'oldest' else range(len(roots) - 2, -1, -1)
    for i in order:
        total = roots[i].span + roots[i + 1].span
        if total < best_sum: best, best_sum = i, total
    return best
def run(n, target, tie, seed=1, size=None, stop_at_id=None):
    r = random.Random(seed); roots, ids = [], 0; size = size or (lambda: max(300, int(r.gauss(2000, 400))))
    st = dict(merges=0, not_newest=0, peak=0, peak_tokens=0, biggest_k=0, with_prefix_M=0.0, input_M=0.0)
    leaves = 0
    for i in range(n):
        ids += 1; roots.append(Node(ids, size(), i, 1, [])); leaves += 1
        if stop_at_id and ids >= stop_at_id: break
        done = False
        while len(roots) > target:
            a = smallest_pair(roots, tie); group = roots[a:a + 2]
            st['not_newest'] += a + 2 != len(roots)
            cost = sum(15000 if not g.children else sum(c.tokens for c in g.children) for g in group)
            recall = sum(x.tokens for x in roots[:a])
            st['merges'] += 1; st['input_M'] += cost / 1e6; st['with_prefix_M'] += (cost + recall + HEAD) / 1e6; st['biggest_k'] = max(st['biggest_k'], (cost + recall + HEAD) // 1000)
            ids += 1; roots[a:a + 2] = [Node(ids, size(), group[0].start, group[0].span + group[1].span, group)]
            if stop_at_id and ids >= stop_at_id: done = True; break
        st['peak'] = max(st['peak'], len(roots)); st['peak_tokens'] = max(st['peak_tokens'], sum(x.tokens for x in roots))
        if done: break
    # how many times each chunk got rewritten, iteratively
    depths = []; stack = [(x, 0) for x in roots]
    while stack:
        node, above = stack.pop()
        if not node.children: depths.append(above)
        for c in node.children: stack.append((c, above + 1))
    st['rewrites_max'] = max(depths); st['rewrites_mean'] = round(sum(depths) / len(depths), 1)
    st['covers_chunks'] = [x.span for x in roots]
    st['with_prefix_M'], st['input_M'] = round(st['with_prefix_M'], 1), round(st['input_M'], 1)
    return roots, st, leaves
if __name__ == '__main__':
    for n, label in ((6667, '100M'), (66667, '1B'), (666670, '10B')):
        print('---', label)
        for tie in ('oldest', 'newest'):
            print(f'{tie:7}', run(n, 10, tie)[1], flush=True)
    for tie in ('oldest', 'newest'):
        roots, st, leaves = run(10**9, 10, tie, size=lambda: 2000, stop_at_id=99)
        every = []
        stack = list(roots)
        while stack:
            x = stack.pop(); every.append(x); stack.extend(x.children)
        W = 3
        print('--- drawing, ties go to the', tie)
        for lvl in range(max(x.depth for x in every), 0, -1):
            line = [' '] * (leaves * W)
            for x in every:
                if x.depth == lvl: line[x.start * W:(x.start + x.span) * W] = str(x.id).ljust(x.span * W, '-')
            print(''.join(line).rstrip())
        print('topmost covers', [x.span for x in roots], 'leaves', leaves)
