r"""Download the Children's Song Dataset (CSD, KAIST, Zenodo 4916302, CC BY-NC-SA 4.0) and extract the English wavs.
Single professional female pop singer, dry studio vocals, 50 English songs x 2 keys (a/b).
-> datasets/raw/CSD_english/en001a.wav ... ; writes datasets/raw/CSD_english/.done when finished."""
import hashlib, re, sys, time, urllib.request, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
URL = "https://zenodo.org/records/4916302/files/CSD.zip?download=1"; MD5 = "74d121dd8706fded26a15526a379f7a2"
Z = ROOT / "downloads" / "CSD.zip"; DST = ROOT / "datasets" / "raw" / "CSD_english"; DST.mkdir(parents=True, exist_ok=True)
if (DST / ".done").exists(): print("CSD already prepared"); sys.exit(0)
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
if not (Z.exists() and md5(Z) == MD5):
    for attempt in range(5):
        try:
            print("downloading CSD.zip (1.9 GB) ...", flush=True); t = time.time()
            with urllib.request.urlopen(URL, timeout=120) as r, open(Z, "wb") as f:
                tot, n, last = int(r.headers.get("Content-Length", 0)), 0, 0
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b); n += len(b)
                    if n - last > 100 << 20: last = n; print(f"  {n/2**20:.0f}/{tot/2**20:.0f} MB  {n/2**20/(time.time()-t):.1f} MB/s", flush=True)
            if md5(Z) == MD5: break
            print("md5 mismatch, retrying")
        except Exception as e:
            print("download error:", e, "- retrying"); time.sleep(10)
    else:
        sys.exit("CSD download failed")
with zipfile.ZipFile(Z) as z:
    names = [n for n in z.namelist() if re.search(r"english/wav/[^/]+\.wav$", n, re.I)]
    for n in names:
        (DST / Path(n).name).write_bytes(z.read(n))
print(f"extracted {len(names)} English wavs to {DST}")
(DST / ".done").write_text("ok")
