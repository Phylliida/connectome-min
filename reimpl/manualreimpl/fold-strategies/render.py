import os, sys, zlib, struct
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
IMAGES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'memory-tree-images')   # where the images go
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
from pairs import run
PX_PER_LEAF, ROW = 2, 4
def write_png(path, width, height, black):   # black: list of rows, each a bytearray of width 0/1
    raw = bytearray()
    for row in black:
        packed = bytearray((width + 7) // 8)
        for x in range(width):
            if not row[x]: packed[x >> 3] |= 0x80 >> (x & 7)   # 1 = white in 1-bit grayscale
        raw += b'\0' + packed
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 1, 0, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(bytes(raw), 9)) + chunk(b'IEND', b''))
for tie in ('oldest', 'newest'):
    roots, stats, leaves = run(10**9, 10, tie, size=lambda: 2000, stop_at_id=3000)
    every, stack = [], list(roots)
    while stack:
        x = stack.pop(); every.append(x); stack.extend(x.children)
    tallest = max(x.depth for x in every)
    width, height = leaves * PX_PER_LEAF, tallest * ROW
    black = [bytearray(width) for _ in range(height)]
    for x in every:
        top = (tallest - x.depth) * ROW
        for y in range(top, top + ROW - 1):                       # the row's last pixel stays white, between heights
            for px in range(x.start * PX_PER_LEAF, (x.start + x.span) * PX_PER_LEAF - 1):   # so does each memory's last column
                black[y][px] = 1
    path = f'{IMAGES}/smallest-pair-ties-{tie}-to-3000.png'
    write_png(path, width, height, black)
    print(tie, 'leaves', leaves, 'tallest', tallest, 'image', width, 'x', height, 'memories', len(every), 'rewrites', stats['rewrites_max'], stats['rewrites_mean'], 'covers', stats['covers_chunks'], path)
