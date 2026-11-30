r"""Fast partial CSD download: reads only the needed English wavs out of the remote CSD.zip with HTTP Range requests
over 16 parallel connections (Zenodo throttles each connection to ~70 KB/s). Picks 'a'-key songs until 11 min,
plus held-out songs en049a/b and en050a/b. Writes datasets/raw/CSD_english/*.wav and .done."""
import io, re, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
URL = "https://zenodo.org/records/4916302/files/CSD.zip?download=1"
DST = ROOT / "datasets" / "raw" / "CSD_english"; DST.mkdir(parents=True, exist_ok=True)
if (DST / ".done").exists(): print("already done"); sys.exit(0)
CH = 1 << 20
def get(a, b, tries=8):
    for t in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206: raise RuntimeError(f"no range support (HTTP {r.status})")
                return r.read()
        except RuntimeError: raise
        except Exception as e:
            print("  retry", a, e); time.sleep(3 + 3 * t)
    raise RuntimeError("range fetch failed")
with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=0-0"}), timeout=60) as r:
    SIZE = int(r.headers["Content-Range"].split("/")[-1])
print("remote zip size", SIZE)
cache = {}
def fetch(idxs):
    idxs = [i for i in sorted(set(idxs)) if i not in cache]
    if not idxs: return
    t = time.time()
    with ThreadPoolExecutor(16) as ex:
        for i, data in zip(idxs, ex.map(lambda i: get(i * CH, min(SIZE, (i + 1) * CH) - 1), idxs)): cache[i] = data
    mb = sum(len(cache[i]) for i in idxs) / 2**20; print(f"  fetched {mb:.1f} MB in {time.time()-t:.0f} s", flush=True)
class F(io.RawIOBase):
    pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else SIZE + o; return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = SIZE - self.pos
        n = min(n, SIZE - self.pos)
        if n <= 0: return b""
        a, b = self.pos // CH, (self.pos + n - 1) // CH; fetch(range(a, b + 1))
        buf = b"".join(cache[i] for i in range(a, b + 1)); off = self.pos - a * CH
        self.pos += n; return buf[off: off + n]
    def readinto(self, bb):
        d = self.read(len(bb)); bb[:len(d)] = d; return len(d)
fetch([SIZE // CH - 1, SIZE // CH])
z = zipfile.ZipFile(F())
eng = {Path(i.filename).name: i for i in z.infolist() if re.search(r"english/wav/[^/]+\.wav$", i.filename, re.I)}
print(len(eng), "english wavs in zip")
want, tot = [], 0.0
for n in sorted(eng):
    if n.startswith(("en049", "en050")): want.append(n); continue
    if n[5:6] == "a" and tot < 1320: want.append(n); tot += eng[n].file_size / (44100 * 2)
print("downloading", len(want), "files:", ", ".join(want))
fetch([c for n in want for c in range(eng[n].header_offset // CH, (eng[n].header_offset + eng[n].compress_size + 4096) // CH + 1)])
for n in want: (DST / n).write_bytes(z.read(eng[n].filename))
(DST / ".done").write_text("partial: " + ",".join(want)); print("done ->", DST)
