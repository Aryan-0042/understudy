"""Download the SKAB dataset (Skoltech Anomaly Benchmark) into data/skab/.

SKAB is GPL-3.0. It is used here for evaluation only and is never committed or bundled: this script fetches it
from the authors' GitHub repository on demand. Source: https://github.com/waico/SKAB
"""

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/waico/SKAB/archive/refs/heads/master.zip"
OUT = Path(__file__).resolve().parent.parent / "data" / "skab"
MAX_BYTES = 200 * 1024 * 1024


def main() -> None:
    if (OUT / "data").exists() and "--force" not in sys.argv:
        print(f"Already present: {OUT}")
        return
    print(f"Downloading {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "understudy-dataset-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        blob = r.read(MAX_BYTES + 1)
    if len(blob) > MAX_BYTES:
        raise SystemExit("Archive larger than expected; aborting.")
    zf = zipfile.ZipFile(io.BytesIO(blob))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    n = 0
    for info in zf.infolist():
        parts = Path(info.filename).parts
        if len(parts) < 2 or info.is_dir() or ".." in parts:
            continue
        rel = Path(*parts[1:])  # strip "SKAB-master/"
        keep = (rel.parts[0] == "data" and rel.suffix == ".csv") or rel.name in ("LICENSE", "README.md")
        if not keep:
            continue
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zf.read(info))
        n += 1
    (OUT / "SOURCE.txt").write_text(
        "SKAB - Skoltech Anomaly Benchmark, https://github.com/waico/SKAB (GPL-3.0).\n"
        "Downloaded by scripts/get_skab.py for evaluation only. Not redistributed with Understudy.\n",
        encoding="utf-8")
    print(f"Extracted {n} files to {OUT}")


if __name__ == "__main__":
    main()
