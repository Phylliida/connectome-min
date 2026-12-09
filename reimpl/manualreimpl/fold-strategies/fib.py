import os, random
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
HEAD, CHUNK_TOKENS = 10000, 15000
class Node:
    def __init__(s, id, tokens, start, span, children):
        s.id, s.tokens, s.start, s.span, s.children = id, tokens, start, span, children
        s.level = 1 + max((c.level for c in children), default=0)
def pick_layers(roots, min_memories, threshold):   # only memories 1 or 2 layers below the new one: a group's levels differ by at most 1
    for start in range(len(roots)):
        low = high = roots[start].level; held = 0
        for end in range(start, len(roots)):
            low, high = min(low, roots[end].level), max(high, roots[end].level)
            if high - low > 1: break
            held += roots[end].tokens
            if end + 1 - start >= min_memories and held >= threshold: return start, end + 1
    return None
def pick_settled(L):
    def pick(roots, min_memories, threshold):
        total = sum(r.span for r in roots); ratio = total ** (1 / L) - 1; newer = total
        for start, r in enumerate(roots):
            newer -= r.span
            if r.span <= ratio * newer:
                group = roots[start:]
                return (start, len(roots)) if len(group) >= min_memories and sum(g.tokens for g in group) >= threshold else None
        return None
    return pick
def run(n, pick, min_memories, threshold, seed=1, size=None):
    r = random.Random(seed); roots, ids = [], 0
    size = size or (lambda: max(300, int(r.gauss(2000, 400))))
    st = dict(merges=0, stuck=0, peak_tokens=0, biggest_k=0, input_M=0.0, with_prefix_M=0.0, suffix=True, peak_topmost=0)
    for i in range(n):
        ids += 1; roots.append(Node(ids, size(), i, 1, []))
        while (got := pick(roots, min_memories, threshold)) is not None:
            a, b = got; group = roots[a:b]; st['suffix'] &= b == len(roots)
            cost = sum(15000 if not g.children else sum(c.tokens for c in g.children) for g in group)
            recall = sum(x.tokens for x in roots[:a])
            st['merges'] += 1; st['input_M'] += cost / 1e6; st['with_prefix_M'] += (cost + recall + HEAD) / 1e6; st['biggest_k'] = max(st['biggest_k'], (cost + recall + HEAD) // 1000)
            ids += 1; roots[a:b] = [Node(ids, size(), group[0].start, sum(g.span for g in group), group)]
        st['peak_tokens'] = max(st['peak_tokens'], sum(x.tokens for x in roots))
        st['peak_topmost'] = max(st['peak_topmost'], len(roots))
        st['stuck'] = max(st['stuck'], sum(1 for x in roots if x.children))
    st['rewrites'] = max(x.level for x in roots) - 1
    st['input_M'], st['with_prefix_M'] = round(st['input_M'], 1), round(st['with_prefix_M'], 1)
    return roots, st
rules = (('layers, pairs (your drawing)', pick_layers, 2, 0), ('layers, min 3 and 15k', pick_layers, 3, CHUNK_TOKENS), ('layers, pairs and 4k', pick_layers, 2, 4000), ('6 settled', pick_settled(6), 3, CHUNK_TOKENS))
for n, label in ((6667, '100M'), (66667, '1B')):
    print('---', label)
    for name, pick, m, t in rules:
        print(f'{name:30}', run(n, pick, m, t)[1])
def draw(n):
    roots, st = run(n, pick_layers, 2, 0, size=lambda: 2000)
    every = []
    def walk(x):
        every.append(x)
        for c in x.children: walk(c)
    for x in roots: walk(x)
    W = 3
    for lvl in range(max(x.level for x in every), 0, -1):
        line = [' '] * (n * W)
        for x in every:
            if x.level == lvl: line[x.start * W:(x.start + x.span) * W] = str(x.id).ljust(x.span * W, '-')
        print(''.join(line).rstrip())
    print('topmost', [(x.id, x.level) for x in roots])
print('--- drawing'); draw(14)
