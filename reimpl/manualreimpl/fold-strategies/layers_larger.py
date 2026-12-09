import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
# fib.py's 1-2 layer rule merging at least 3 or 4 at a time, and no token requirement
src = open(HERE + '/fib.py').read().split("rules = ((")[0]
exec(src)
for n, label in ((6667, '100M'), (66667, '1B')):
    print('---', label)
    for name, pick, m, t in (('layers, min 3', pick_layers, 3, 0), ('layers, min 4', pick_layers, 4, 0)):
        print(f'{name:16}', run(n, pick, m, t)[1])
