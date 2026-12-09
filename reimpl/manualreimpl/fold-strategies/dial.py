import os, random
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
CHUNK_TOKENS, MIN_MEMORIES = 15000, 3
class Node:
    def __init__(s, id, tokens, start, span, children):
        s.id, s.tokens, s.start, s.span, s.children = id, tokens, start, span, children
        s.depth = 1 + max((c.depth for c in children), default=0)

def pick(roots, total, ratio_of, threshold):
    ratio = ratio_of(total)
    newer = sum(r.span for r in roots)
    for start, r in enumerate(roots):
        newer -= r.span
        if r.span <= ratio * newer:
            group = roots[start:]
            if len(group) >= MIN_MEMORIES and sum(g.tokens for g in group) >= threshold: return start
            return None
    return None

def run(n, ratio_of, seed=1, size=None, threshold=CHUNK_TOKENS):
    r = random.Random(seed); roots, ids, merges, merge_input = [], 0, 0, 0
    size = size or (lambda: max(300, int(r.gauss(2000, 400))))
    peak_tokens = peak_count = stuck_peak = biggest_merge = 0
    for i in range(n):
        ids += 1; roots.append(Node(ids, size(), i, 1, []))
        while (start := pick(roots, i + 1, ratio_of, threshold)) is not None:
            group = roots[start:]; ids += 1; merges += 1
            cost = sum(15000 if not g.children else sum(c.tokens for c in g.children) for g in group)
            merge_input += cost; biggest_merge = max(biggest_merge, cost)
            roots[start:] = [Node(ids, size(), group[0].start, sum(g.span for g in group), group)]
        peak_tokens = max(peak_tokens, sum(x.tokens for x in roots)); peak_count = max(peak_count, len(roots))
        stuck_peak = max(stuck_peak, sum(1 for x in roots if x.children))
    return roots, dict(merges=merges, topmost=len(roots), peak_topmost=peak_count, peak_merged_ones=stuck_peak, peak_tokens=peak_tokens, oldest_rewrites=max(x.depth for x in roots) - 1, biggest_merge_k=round(biggest_merge / 1000), merge_input_M=round(merge_input / 1e6, 1))

def fixed(R): return lambda total: R
def layers(L): return lambda total: total ** (1 / L) - 1
inf = fixed(float('inf'))
for n, label in ((6667, '100M tokens'), (66667, '1B tokens')):
    print('---', label)
    for name, f in (('oldest (R=inf)', inf), ('R=1', fixed(1)), ('L=5', layers(5)), ('L=6', layers(6)), ('L=8', layers(8)), ('L=10', layers(10))):
        print(f'{name:15}', [run(n, f, seed=s)[1] for s in (1,)][0])

def draw(n, ratio_of):
    roots, stats = run(n, ratio_of, size=lambda: 2000, threshold=6000)
    every = []
    def walk(x):
        every.append(x)
        for c in x.children: walk(c)
    for x in roots: walk(x)
    W = 3
    for depth in range(max(x.depth for x in every), 0, -1):
        line = [' '] * (n * W)
        for x in every:
            if x.depth == depth:
                text = str(x.id).ljust(x.span * W, '-')
                line[x.start * W:(x.start + x.span) * W] = text
        print(''.join(line).rstrip())
    print('a' * (n * W))
    print('topmost:', [x.id for x in roots], stats)
print('--- drawing, 26 chunks, at most 3 settled layers'); draw(26, layers(3))
