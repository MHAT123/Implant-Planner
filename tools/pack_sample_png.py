"""Pack web/sample/sample.ipcase into web/sample/sample.png (RGB, 4-byte LE length then bytes),
for hosts that only serve image files. The browser app unpacks it (see sampleUrl in web/js/app.js)."""
import math, struct, sys, zlib
from pathlib import Path

def pack(src, dst, width=4096):
    data = Path(src).read_bytes()
    raw = struct.pack('<I', len(data)) + data
    h = math.ceil(len(raw) / 3 / width)
    raw += b'\0' * (h * width * 3 - len(raw))
    rows = b''.join(b'\0' + raw[y * width * 3:(y + 1) * width * 3] for y in range(h))
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, h, 8, 2, 0, 0, 0)) \
        + chunk(b'IDAT', zlib.compress(rows, 1)) + chunk(b'IEND', b'')
    Path(dst).write_bytes(png)

if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent / 'web' / 'sample'
    pack(sys.argv[1] if len(sys.argv) > 1 else root / 'sample.ipcase', sys.argv[2] if len(sys.argv) > 2 else root / 'sample.png')
