import os, sys, zlib, struct, time
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder these scripts are in
IMAGES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'memory-tree-images')   # where the images go
sys.dont_write_bytecode = True
src = open(HERE + '/render_settled.py').read().split("roots, leaves = build(99)")[0]
exec(src)
TABLE = bytes([255, 0]) + bytes(254)
def write_gray(path, width, black):
    def chunk(kind, data): return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    c = zlib.compressobj(9); body = bytearray()
    for row in black:
        body += c.compress(b'\0' + bytes(row).translate(TABLE))
    body += c.flush()
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, len(black), 8, 0, 0, 0, 0)) + chunk(b'IDAT', bytes(body)) + chunk(b'IEND', b''))
t0 = time.time(); roots, leaves = build(40000); every = everything(roots); tallest = max(x.level for x in every)
print('leaves', leaves, 'tallest', tallest, 'merged', sum(1 for x in every if x.kids), 'topmost covers', [x.span for x in roots], f'{time.time()-t0:.0f}s', flush=True)
width, row = leaves * 2, 8
black = [bytearray(width) for _ in range(tallest * row)]
for x in every:
    top = (tallest - x.level) * row
    a, b = x.start * 2, (x.start + x.span) * 2 - 1
    for y in range(top, top + row - 1): black[y][a:b] = b'\x01' * (b - a)
write_gray(f'{IMAGES}/6-settled-limit-to-40000.png', width, black); print('full', width, 'x', len(black), flush=True)
width, row = 8000, 32
black = [bytearray(width) for _ in range(tallest * row)]
for x in every:
    top = (tallest - x.level) * row
    a = x.start * width // leaves; b = max(a + 1, (x.start + x.span) * width // leaves - (1 if x.span * width >= 3 * leaves else 0))
    for y in range(top, top + row - 1): black[y][a:b] = b'\x01' * (b - a)
write_gray(f'{IMAGES}/6-settled-limit-to-40000-fit.png', width, black); print('fit', width, 'x', len(black), flush=True)
