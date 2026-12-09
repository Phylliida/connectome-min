import sys, os, random, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, '..'))   # jsonlparse.py, in manualreimpl
from jsonlparse import JsonlFile

def topmost_memories(memories, first_message_after_head):
    topmost = []
    memory = memories.last()
    while memory is not None:
        topmost.append(memory)
        if memory['first_message'] == first_message_after_head:
            break
        ends_right_before = memory['first_message'] - 1
        for candidate in memories.iter_at(key='last_message', value=ends_right_before):
            if candidate['last_message'] != ends_right_before:
                break
            memory = candidate # nested memories end at the same message, and the outermost was written last
    topmost.reverse()
    return topmost

def topmost_by_id(memories):
    topmost = []
    memory = memories.last()
    while memory is not None:
        topmost.append(memory)
        oldest_descendant = memory
        while oldest_descendant['children']:
            oldest_descendant = memories.get('id', oldest_descendant['children'][0])
        if oldest_descendant['id'] == 0:
            break
        memory = memories.get('id', oldest_descendant['id'] - 1) # subtrees sit next to each other in the file, so this ends the previous one
    topmost.reverse()
    return topmost

def halt_at_first_covered(memories):
    children_seen, topmost = set(), []
    for memory in memories.backwards():
        if memory['id'] in children_seen:
            break
        topmost.append(memory)
        children_seen.update(memory['children'])
    topmost.reverse()
    return topmost

def full_scan(memories):
    children_seen, topmost = set(), []
    for memory in memories.backwards():
        if memory['id'] not in children_seen:
            topmost.append(memory)
        children_seen.update(memory['children'])
    topmost.reverse()
    return topmost

def run(seed, policy, steps=120):
    r = random.Random(seed)
    k = r.randint(2, 6)
    with tempfile.TemporaryDirectory() as d:
        memories = JsonlFile(os.path.join(d, 'memories.jsonl'))
        roots, next_id, next_message, stats = [], 0, 100, dict(id_wrong=0, id_err=0, checks=0, halt_wrong=0, jump_wrong=0, jump_err=0, scan_wrong=0, roots=0, n=0)
        def write(first, last, children, level):
            nonlocal next_id
            record = dict(id=next_id, first_message=first, last_message=last, children=children, level=level)
            next_id += 1
            memories.append(record)
            return record
        def merge(group):
            record = write(group[0]['first_message'], group[-1]['last_message'], [g['id'] for g in group], max(g['level'] for g in group) + 1)
            return record
        def check():
            truth = [x['id'] for x in roots]
            stats['checks'] += 1; stats['roots'] = max(stats['roots'], len(truth)); stats['n'] = next_id
            stats['halt_wrong'] += [x['id'] for x in halt_at_first_covered(memories)] != truth
            stats['scan_wrong'] += [x['id'] for x in full_scan(memories)] != truth
            try: stats['id_wrong'] += [x['id'] for x in topmost_by_id(memories)] != truth
            except KeyError: stats['id_err'] += 1
            try: stats['jump_wrong'] += [x['id'] for x in topmost_memories(memories, 100)] != truth
            except KeyError: stats['jump_err'] += 1
        for step in range(steps):
            size = r.randint(1, 30)
            roots.append(write(next_message, next_message + size - 1, [], 1)); next_message += size
            check()
            while True:  # merge first
                same = 0
                while same < len(roots) and roots[-1 - same]['level'] == roots[-1]['level']: same += 1
                if same >= k:
                    group = roots[-k:]; roots[-k:] = [merge(group)]; check(); continue
                if policy == 'lifted' and len(roots) >= 3 and r.random() < .15:   # a suffix across levels
                    n = r.randint(2, min(len(roots), 4)); group = roots[-n:]; roots[-n:] = [merge(group)]; check(); continue
                if policy == 'middle' and len(roots) >= 4 and r.random() < .15:   # a run that stops short of the newest
                    n = r.randint(2, len(roots) - 1); at = r.randrange(0, len(roots) - n); group = roots[at:at + n]; roots[at:at + n] = [merge(group)]; check(); continue
                break
        return stats

for policy in ('merge-first', 'lifted', 'middle'):
    total = {}
    for seed in range(25):
        for key, value in run(seed, policy).items():
            total[key] = max(total.get(key, 0), value) if key in ('roots', 'n') else total.get(key, 0) + value
    print(policy, total)
