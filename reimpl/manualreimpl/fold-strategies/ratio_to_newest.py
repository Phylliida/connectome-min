import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# shape.py's skip rule, its merge running through to the newest memory (so the id walk holds)
src = open(HERE + '/shape.py').read().split("for name, pick in dict(")[0]
exec(src)
def pick_ratio_to_newest(roots):
    newer = sum(r.span for r in roots); start = 0
    for start, r in enumerate(roots):
        newer -= r.span
        if r.span <= newer: break
    else: return None
    if group_from(roots, start, None): return start, len(roots)
for ratio_seed in (1, 2, 3):
    print('ratio_to_newest', ratio_seed, run(pick_ratio_to_newest, seed=ratio_seed))
print('oldest_first', 2, run(pick_oldest, seed=2))
