import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# the layer rule with an allowed gap that widens as the tree gets taller, so the topmost count stays near a target
src = open(HERE + '/fib.py').read().split("rules = ((")[0]
exec(src)
def pick_widening(max_topmost, least_spread=2):
    def pick(roots, min_memories, threshold):
        tallest = max(r.level for r in roots)
        spread = max(least_spread, math.ceil(2 * tallest / max_topmost) - 1)
        for start in range(len(roots)):
            low = high = roots[start].level
            for end in range(start, len(roots)):
                low, high = min(low, roots[end].level), max(high, roots[end].level)
                if high - low > spread: break
                if end + 1 - start >= min_memories: return start, end + 1
        return None
    return pick
for n, label in ((6667, '100M'), (66667, '1B'), (666670, '10B')):
    print('---', label)
    for m in (10, 14):
        print(f'widening, target {m}', run(n, pick_widening(m), 3, 0)[1], flush=True)
