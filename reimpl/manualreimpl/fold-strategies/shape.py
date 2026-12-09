import os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
CHUNK_TOKENS, MIN_MEMORIES, L1S = 15000, 3, 6667   # ~100M tokens of session at 15k chunks
class Node:
    __slots__ = 'id tokens span level children depth'.split()
next_id = 0
def node(tokens, span, level, children):
    global next_id
    n = Node(); n.id, n.tokens, n.span, n.level, n.children = next_id, tokens, span, level, children
    n.depth = 1 + max((c.depth for c in children), default=0); next_id += 1
    return n
def group_from(roots, start, cfg):
    held = 0
    for end in range(start, len(roots)):
        held += roots[end].tokens
        if end + 1 - start >= MIN_MEMORIES and held >= CHUNK_TOKENS: return end + 1
    return None
def pick_oldest(roots):
    if end := group_from(roots, 0, None): return 0, end
def pick_same_level(roots):
    i = 0
    while i < len(roots):
        j = i
        while j < len(roots) and roots[j].level == roots[i].level: j += 1
        held = 0
        for end in range(i, j):
            held += roots[end].tokens
            if end + 1 - i >= MIN_MEMORIES and held >= CHUNK_TOKENS: return i, end + 1
        i = j
def pick_ratio(roots):   # skip an old memory while it already covers more than everything newer put together
    newer = sum(r.span for r in roots); start = 0
    for start, r in enumerate(roots):
        newer -= r.span
        if r.span <= newer: break
    else: return None
    if end := group_from(roots, start, None): return start, end
def run(pick, seed=1):
    r = random.Random(seed); roots, merges, merge_input, suffix = [], 0, 0, True; peak = 0; first = None
    size = lambda: max(300, int(r.gauss(2000, 400)))
    for step in range(L1S):
        leaf = node(size(), 15000, 1, []); first = first or leaf
        roots.append(leaf)
        while (got := pick(roots)):
            a, b = got; group = roots[a:b]; suffix &= b == len(roots)
            merged = node(size(), sum(g.span for g in group), max(g.level for g in group) + 1, group)
            merges += 1; merge_input += sum(15000 if not g.children else sum(c.tokens for c in g.children) for g in group)
            roots[a:b] = [merged]
        peak = max(peak, sum(x.tokens for x in roots))
    return dict(merges=merges, roots=len(roots), root_tokens=sum(x.tokens for x in roots), peak_root_tokens=peak, oldest_chunk_rewritten=max(x.depth for x in roots) - 1, top_covers=[round(x.span / 15000) for x in roots][:9], merge_input_Mtok=round(merge_input / 1e6, 1), always_ends_at_newest=suffix)
sys.setrecursionlimit(100000)
for name, pick in dict(oldest_first=pick_oldest, same_level=pick_same_level, ratio=pick_ratio).items():
    print(name, run(pick))
