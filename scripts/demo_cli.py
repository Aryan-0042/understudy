"""Watch the engine handle scripted failures on the pump twin (text output)."""

import sys

from understudy.profiles import load_profile
from understudy.session import TwinSession
from understudy.train import Bundle

prof = load_profile("profiles/pump-motor-twin.yaml")
bundle = Bundle.load("artifacts/pump-motor-twin")
s = TwinSession(prof, bundle, seed=int(sys.argv[1]) if len(sys.argv) > 1 else 42)

plan = {  # tick time -> action
    20.0: ("inject", "tacho", "dropout"),
    35.0: ("clear", "tacho"),
    45.0: ("inject", "acc_de", "loose_mount"),
    65.0: ("clear", "acc_de"),
    75.0: ("inject", "rtd", "drift"),
    95.0: ("clear", "rtd"),
    100.0: ("inject", "thermal", "occlusion"),
    112.0: ("clear", "thermal"),
}
show = {"shaft.rpm", "vib.vel_rms", "bearing.temp", "hotspot.temp"}
t0 = s.t
for i in range(int(125 * 4)):
    rel = round(s.t - t0, 2)
    if rel in plan:
        a = plan[rel]
        print(f"\n>>> t={rel:6.2f}s  {a[0].upper()} {a[1]} {a[2] if len(a) > 2 else ''}")
        s.inject(a[1], a[2]) if a[0] == "inject" else s.clear(a[1])
    tick = s.step()
    for e in tick["events"]:
        if e["type"] in ("state_change", "readmitted", "readmission_rejected"):
            extra = f" ({e.get('reason')}) {e.get('text', '')}" if e["type"] == "state_change" else f" {e.get('report', e.get('text'))}"
            print(f"    t={rel:6.2f}s  {e['type']:22s} {e['sensor']:9s} {e.get('frm', '')}->{e.get('to', '')}{extra}")
    if i % 20 == 0:
        line = []
        for e in tick["estimates"]:
            if e["quantity"] in show:
                tag = {"OBSERVED": "obs", "DEGRADED": "deg", "STALE": "stl", "AI_INFERRED": "AI "}[e["provenance"]]
                lo, hi = e["interval"]
                line.append(f"{e['quantity']}={e['value']:.2f}[{lo:.2f},{hi:.2f}]{tag}")
        print(f"t={rel:6.2f}  truth={tick['truth']['state']:18s} rpm={tick['truth']['rpm']:7.1f}  state set={tick['state']['set']}  "
              f"{tick['latency_ms']:5.1f}ms | " + "  ".join(line))
print("\nOutage reports:")
for r in s.engine.reports:
    print("  ", r)
print("p95 latency ms:", tick["latency_p95_ms"], " provenance violations:", tick["provenance_violations"])
ok, bad = s.engine.audit.verify(s.engine.audit.entries, s.engine.audit.genesis)
print("audit chain verified:", ok, "entries:", len(s.engine.audit.entries))
