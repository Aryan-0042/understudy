"""Run stories headless and check every narrated claim.

    uv run python -W ignore scripts/run_story.py [story-id ...]
"""

import sys

from understudy.profiles import load_profile
from understudy.story import all_stories, run_headless
from understudy.train import Bundle

stories = all_stories()
ids = sys.argv[1:] or list(stories)
cache = {}
ok = True
for sid in ids:
    st = stories[sid]
    if st.device not in cache:
        cache[st.device] = (load_profile(f"profiles/{st.device}.yaml"), Bundle.load(f"artifacts/{st.device}"))
    prof, b = cache[st.device]
    print(f"\n=== {st.id}: {st.title} ({st.duration:.0f} s)")
    r = run_headless(st, prof, b, log=print)
    f = r["final"]
    print("final condition set:", f["state"]["set"], f["state"]["provenance"],
          "| estimates:", {e["quantity"]: e["provenance"][:3] for e in f["estimates"]})
    for m in r["failures"]:
        print("  CLAIM FAILED:", m)
    ok &= not r["failures"]
print("\nALL CLAIMS HOLD" if ok else "\nSOME CLAIMS FAILED")
sys.exit(0 if ok else 1)
