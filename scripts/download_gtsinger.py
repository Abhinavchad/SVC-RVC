r"""Fetch part of the GTSinger dataset (CC BY-NC-SA 4.0 -> NON-COMMERCIAL use only).
Examples (run via run_py.bat):
  run_py.bat scripts\download_gtsinger.py --list                      # show English files
  run_py.bat scripts\download_gtsinger.py --include "English/EN-Alto-1/*_Group/*.wav"   # one singer, singing only
Files go to datasets\raw\GTSinger\.
"""
import argparse
from pathlib import Path
from huggingface_hub import list_repo_files, snapshot_download

REPO = "AaronZ345/GTSinger"
OUT = Path(__file__).resolve().parent.parent / "datasets" / "raw" / "GTSinger"

ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true", help="list files under English/ and exit")
ap.add_argument("--include", action="append", help="glob pattern(s) to download, e.g. 'English/EN-Alto-1/*'")
ap.add_argument("--exclude", action="append", default=None, help="glob(s) to skip (default: '*Paired_Speech_Group*', i.e. speech clips)")
ap.add_argument("--max-list", type=int, default=200)
a = ap.parse_args()

if a.list or not a.include:
    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith("English/")]
    print(f"{len(files)} files under English/. First {a.max_list}:")
    for f in files[:a.max_list]:
        print("  ", f)
    # singer-level summary: first two path components
    singers = sorted({"/".join(f.split("/")[:2]) for f in files})
    print("\nSinger-level folders:", *singers, sep="\n  ")
else:
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, repo_type="dataset", allow_patterns=a.include,
                      ignore_patterns=a.exclude or ["*Paired_Speech_Group*"], local_dir=OUT)
    print("Downloaded to", OUT)
