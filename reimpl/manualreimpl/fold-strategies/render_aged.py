import os, sys, zlib, struct
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
IMAGES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'memory-tree-images')   # where the images go
sys.dont_write_bytecode = True
exec(open(HERE + '/aged.py').read().split("for n, label in ((6667")[0])
PX_PER_LEAF = 2
def write_png(path, width, height, black):
    raw = bytearray()
    for row in black:
        packed = bytearray((width + 7) // 8)
        for x in range(width):
            if not row[x]: packed[x >> 3] |= 0x80 >> (x & 7)
        raw += b'\0' + packed
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 1, 0, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(bytes(raw), 9)) + chunk(b'IEND', b''))
for k, name in ((2, 'pairs'), (3, 'threes')):
    roots, stats, leaves = run(10**9, 10, k, size=lambda: 2000, stop_at_id=3000)
    every, stack = [], list(roots)
    while stack:
        x = stack.pop(); every.append(x); stack.extend(x.children)
    tallest = max(x.depth for x in every)
    for row_height, suffix in ((4, ''), (32, '-tall')):
        width, height = leaves * PX_PER_LEAF, tallest * row_height
        black = [bytearray(width) for _ in range(height)]
        for x in every:
            top = (tallest - x.depth) * row_height
            line = bytearray(width)
            line[x.start * PX_PER_LEAF:(x.start + x.span) * PX_PER_LEAF - 1] = b'\x01' * ((x.span * PX_PER_LEAF) - 1)
            for y in range(top, top + row_height - 1):
                for px in range(x.start * PX_PER_LEAF, (x.start + x.span) * PX_PER_LEAF - 1): black[y][px] = 1
        path = f'{IMAGES}/age-weighted-{name}-to-3000{suffix}.png'
        write_png(path, width, height, black)
        print(name, 'leaves', leaves, 'tallest', tallest, 'image', width, 'x', height, 'memories', len(every), 'rewrites', stats['rewrites_max'], stats['rewrites_mean'], 'covers', stats['covers_chunks'], path.rsplit('/', 1)[1])
