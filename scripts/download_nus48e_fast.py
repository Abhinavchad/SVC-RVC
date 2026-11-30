r"""Fast partial download of NUS-48E (Zenodo 19595152, CC BY 4.0) with HTTP Range requests (16 connections).
Step 1: list the zip, fetch one 'read' (speech) file per singer, measure median pitch, pick the lowest-pitched (male) singer.
Step 2: download that singer's whole 'read' (speech) and 'sing' folders.
-> datasets/raw/NUS48E/<SINGER>/read/*.wav, sing/*.wav, choice.json, .done.  Run: run_py.bat scripts\download_nus48e_fast.py"""
import io, json, re, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
URL = "https://zenodo.org/records/19595152/files/nus-smc-corpus_48.zip?download=1"
DST = ROOT / "datasets" / "raw" / "NUS48E"; DST.mkdir(parents=True, exist_ok=True)
if (DST / ".done").exists(): print("already done"); sys.exit(0)
CH = 1 << 20
def get(a, b, tries=8):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"}), timeout=120) as r:
                if r.status != 206: raise RuntimeError(f"no range support (HTTP {r.status})")
                return r.read()
        except RuntimeError: raise
        except Exception as e: print("  retry", a, e); time.sleep(3 + 3 * t)
    raise RuntimeError("range fetch failed")
with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=0-0"}), timeout=60) as r:
    SIZE = int(r.headers["Content-Range"].split("/")[-1])
print("remote zip", round(SIZE / 2**20), "MB")
cache = {}
def fetch(idxs):
    idxs = [i for i in sorted(set(idxs)) if i not in cache]
    if not idxs: return
    t = time.time()
    with ThreadPoolExecutor(16) as ex:
        for i, d in zip(idxs, ex.map(lambda i: get(i * CH, min(SIZE, (i + 1) * CH) - 1), idxs)): cache[i] = d
    print(f"  fetched {sum(len(cache[i]) for i in idxs)/2**20:.1f} MB in {time.time()-t:.0f} s", flush=True)
class F(io.RawIOBase):
    pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0): self.pos = o if w == 0 else self.pos + o if w == 1 else SIZE + o; return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = SIZE - self.pos
        n = min(n, SIZE - self.pos)
        if n <= 0: return b""
        a, b = self.pos // CH, (self.pos + n - 1) // CH; fetch(range(a, b + 1))
        buf = b"".join(cache[i] for i in range(a, b + 1)); off = self.pos - a * CH; self.pos += n; return buf[off: off + n]
    def readinto(self, bb): d = self.read(len(bb)); bb[:len(d)] = d; return len(d)
fetch([SIZE // CH - 2, SIZE // CH - 1, SIZE // CH])
z = zipfile.ZipFile(F())
wavs = [i for i in z.infolist() if i.filename.lower().endswith(".wav") and "__macosx" not in i.filename.lower()]
singers = {}
for i in wavs:
    m = re.search(r"([^/]+)/(read|sing)/[^/]+\.wav$", i.filename, re.I)
    if m: singers.setdefault(m.group(1), {"read": [], "sing": []})[m.group(2).lower()].append(i)
print("singers:", {k: (len(v["read"]), len(v["sing"])) for k, v in singers.items()})
if not singers: print("\n".join(i.filename for i in wavs[:30])); sys.exit("unexpected zip layout - see listing above")
def need(infos): return [c for i in infos for c in range(i.header_offset // CH, (i.header_offset + i.compress_size + 4096) // CH + 1)]
probe = {k: min(v["read"], key=lambda i: i.file_size) for k, v in singers.items() if v["read"]}
fetch(need(probe.values()))
import librosa
pitch = {}
for k, i in probe.items():
    y, sr = librosa.load(io.BytesIO(z.read(i.filename)), sr=16000, mono=True, duration=40)
    f0, v, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000)
    pitch[k] = float(np.nanmedian(f0[v])) if v.any() else 999.0
    print(f"  {k}: median speech pitch {pitch[k]:.0f} Hz")
best = min(pitch, key=pitch.get)
read_sec = sum(i.file_size for i in singers[best]["read"]) / (44100 * 2)
print(f"chosen: {best} ({pitch[best]:.0f} Hz), about {read_sec/60:.1f} min of speech if 44.1 kHz mono 16-bit")
sel = singers[best]["read"] + singers[best]["sing"]; fetch(need(sel))
for i in sel:
    kind = "read" if "/read/" in i.filename.lower() else "sing"; d = DST / best / kind; d.mkdir(parents=True, exist_ok=True)
    (d / Path(i.filename).name).write_bytes(z.read(i.filename))
json.dump({"chosen": best, "pitch_hz": pitch, "files": [i.filename for i in sel]}, open(DST / best / "choice.json", "w"), indent=1)
(DST / ".done").write_text(best); print("done ->", DST / best)
