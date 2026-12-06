"""Build a Hugging Face Space (Docker) folder from this repository, for a hosted demo.

The folder holds the repository's files (as git would list them, minus the prebuilt web/dist: the Docker build makes
its own) with the Space's settings block added to the top of README.md. Upload it with the Hugging Face CLI:

    python scripts/make_space.py ../understudy-space
    hf upload <user>/<space> ../understudy-space . --repo-type space
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = """---
title: Understudy
emoji: 📡
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
short_description: Fills in failed sensors, and labels every value it guessed
---

"""


def files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.splitlines()
    return [f for f in out if f and not f.startswith("web/dist/") and (ROOT / f).is_file()]


def main(dest: str) -> None:
    out = Path(dest).resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit("Choose a folder outside the repository")
    if out.exists() and any(out.iterdir()):
        old = out / "README.md"
        if not (old.is_file() and old.read_text(encoding="utf-8").startswith(SETTINGS)):
            sys.exit(f"{out} is not empty and was not made by this script; choose another folder")
        shutil.rmtree(out)
    names = files()
    for f in names:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, out / f)
    readme = out / "README.md"
    readme.write_text(SETTINGS + readme.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    print(f"{len(names)} files -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
