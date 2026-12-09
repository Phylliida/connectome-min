import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# guarantee.py's stress test for the two rules it left out: age-weighted pairs and smallest pair, both with the token limit
src = open(HERE + '/guarantee.py').read().split("print('rule | mode")[0]
exec(src)
def line(name, pick, tokens, mode):
    p5, auto, out, merges, folds, pauses, ps, o65, o90, pa, pe, rw, top = run(tokens, pick, 25, 45, mode=mode)
    op = p5.dollars('live', 0) + p5.dollars('memory', out); pro = auto.dollars('live', 0, PRO) + auto.dollars('memory', out, PRO)
    print(f'{name:24}|{mode:6}| pauses {ps/3600:6.1f}h | >90k {o90:4} | peak {pe:7} | rewrites {rw:6} | Opus {op:7.0f} | Pro {pro:6.1f}', flush=True)
for mode in ('normal', 'tiny', 'long', 'huge', 'max'):
    for name, pick in (('age pairs + limit', backstop(age(2, 10))), ('smallest pair + limit', backstop(smallest(10)))):
        line(name, pick, 100_000_000, mode)
