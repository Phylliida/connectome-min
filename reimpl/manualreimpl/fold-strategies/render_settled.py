import os, sys, zlib, struct
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
IMAGES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'memory-tree-images')   # where the images go
sys.dont_write_bytecode = True
exec(open(HERE + '/cost.py').read().split('# ---- caches')[0])
class T:
    __slots__ = ('id','tokens','start','span','level','kids')
    def __init__(s, id, tokens, start, span, level, kids): s.id, s.tokens, s.start, s.span, s.level, s.kids = id, tokens, start, span, level, kids
def limited(rule):
    def pick(roots):
        got = rule(roots)
        if got is not None or len(roots) < 2 or sum(r.tokens for r in roots) <= 43000: return got
        return max(0, len(roots) - 3), len(roots)
    return pick
def build(stop):
    pick = limited(settled(6)); roots, ids, leaves = [], 0, 0
    while True:
        ids += 1; roots.append(T(ids, 2000, leaves, 1, 1, [])); leaves += 1
        if ids >= stop: return roots, leaves
        while (got := pick(roots)) is not None:
            a, b = got; g = roots[a:b]; ids += 1
            roots[a:b] = [T(ids, 2000, g[0].start, sum(x.span for x in g), 1 + max(x.level for x in g), g)]
            if ids >= stop: return roots, leaves
def everything(roots):
    out, stack = [], list(roots)
    while stack:
        x = stack.pop(); out.append(x); stack.extend(x.kids)
    return out
def write_png(path, width, height, black):
    raw = bytearray()
    for row in black:
        packed = bytearray((width + 7) // 8)
        for x in range(width):
            if not row[x]: packed[x >> 3] |= 0x80 >> (x & 7)
        raw += b'\0' + packed
    def chunk(kind, data): return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 1, 0, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(bytes(raw), 9)) + chunk(b'IEND', b''))
roots, leaves = build(99); every = everything(roots); W = 3
for lvl in range(max(x.level for x in every), 0, -1):
    line = [' '] * (leaves * W)
    for x in every:
        if x.level == lvl: line[x.start * W:(x.start + x.span) * W] = str(x.id).ljust(x.span * W, '-')
    print(''.join(line).rstrip())
print('topmost covers', [x.span for x in roots], 'leaves', leaves)
roots, leaves = build(3000); every = everything(roots); tallest = max(x.level for x in every)
for row, suffix in ((4, ''), (32, '-tall')):
    width, height = leaves * 2, tallest * row
    black = [bytearray(width) for _ in range(height)]
    for x in every:
        top = (tallest - x.level) * row
        for y in range(top, top + row - 1):
            black[y][x.start * 2:(x.start + x.span) * 2 - 1] = b'\x01' * (x.span * 2 - 1)
    path = f'{IMAGES}/6-settled-limit-to-3000{suffix}.png'; write_png(path, width, height, black); print(path.rsplit('/', 1)[1], width, 'x', height)
print('leaves', leaves, 'tallest', tallest, 'merged', sum(1 for x in every if x.kids), 'topmost covers', [x.span for x in roots])
