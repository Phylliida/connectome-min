import os, sys; sys.dont_write_bytecode=True
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
exec(open(HERE + '/sim.py').read().split("def run(")[0])
import tempfile,os
with tempfile.TemporaryDirectory() as d:
    m=JsonlFile(os.path.join(d,'m.jsonl'))
    rows=[(0,'A',1,10,[]),(1,'B',11,20,[]),(2,'C',21,30,[]),(3,'M1',1,30,[0,1,2]),(4,'D',31,40,[]),(5,'E',41,50,[]),(6,'F',51,60,[]),(7,'M2',31,60,[4,5,6])]
    for i,n,f,l,c in rows: m.append(dict(id=i,name=n,first_message=f,last_message=l,children=c))
    print('halt:',[x['name'] for x in halt_at_first_covered(m)]); print('scan:',[x['name'] for x in full_scan(m)]); print('jump:',[x['name'] for x in topmost_memories(m,1)])
with tempfile.TemporaryDirectory() as d:
    m=JsonlFile(os.path.join(d,'m.jsonl'))
    for i,n,c in [(0,'A',[]),(1,'B',[]),(2,'C',[]),(3,'M1',[0,1,2]),(4,'D',[]),(5,'E',[]),(6,'F',[]),(7,'M2',[4,5,6]),(8,'G',[])]: m.append(dict(id=i,name=n,children=c))
    print('by id:',[x['name'] for x in topmost_by_id(m)])
