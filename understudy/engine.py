"""The engine: one `tick(t)` runs the whole pipeline and returns a JSON-ready dict.

    packets -> buffers -> features -> shadow predictions -> health -> estimates
            -> state -> recalibration -> provenance/audit -> tick

The engine is deterministic given its inputs, so a recorded packet stream replays
bit-for-bit (the flight recorder relies on this).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .buffers import SensorBuffer
from .contracts import Estimate, HealthReport, Packet, Provenance, SensorState, join_all
from .features import extract
from .health import PROBATION_S, SensorMonitor
from .infer.conformal import ACI
from .profiles import Profile
from .provenance import AuditLog, EstimateFactory, mint_reading
from .train import Bundle

NAN = float("nan")


SILENT_REASONS = {"INCONSISTENT", "AMBIGUOUS"}   # faults that look plausible until the cross-check proves them
SPRT_LIMIT = 8.0            # log-likelihood ratio needed to blame one sensor of an ambiguous pair (odds ~3000:1)
PAIR_PERSIST_TICKS = 3      # a pair must disagree this many ticks in a row before it is reported as ambiguous


@dataclass
class Outage:
    sensor: str
    t_lost: float
    reason: str | None
    checks: int = 0
    inside: int = 0
    residuals: list[float] = field(default_factory=list)


class Engine:
    def __init__(self, profile: Profile, bundle: Bundle, run_id: str = "local", alpha: float = 0.1) -> None:
        self.profile = profile
        self.bundle = bundle
        self.run_id = run_id
        self.alpha = alpha
        self.buffers = {s.id: SensorBuffer(s) for s in profile.sensors}
        probation = max(PROBATION_S, 8.0 / profile.tick_hz)   # at least 8 probation checks, whatever the tick rate
        self.monitors = {s.id: SensorMonitor(s, bundle.health[s.id], probation_s=probation) for s in profile.sensors}
        self.factory = EstimateFactory(coverage_target=1 - alpha)
        self.audit = AuditLog(run_id)
        self.aci = ACI(target_alpha=alpha)
        self.last_obs: dict[str, tuple[float, float]] = {}
        # Last reading taken while its sensor's cross-check CUSUM was at zero, i.e. before any disagreement built up.
        # When a SILENT fault is confirmed, "last good value" rolls back to this: the readings in between were
        # already wrong, the engine just had not proven it yet.
        self.trusted_obs: dict[str, tuple[float, float]] = {}
        self._trusted_hist: dict[str, deque[tuple[float, float]]] = {}
        self.outages: dict[str, Outage] = {}
        self.reports: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.state_model = bundle.state
        self.state_model.belief = None
        self.prev_states = {s.id: SensorState.HEALTHY for s in profile.sensors}
        self.feature_errors: set[str] = set()   # sensors whose feature extraction has raised (logged once each)
        self.source_online, self.source_since = True, 0.0
        self.crosscheck_paused = False
        self._last_probs: dict[str, float] = {}
        self._pair_llr: dict[tuple[str, str], float] = {}     # evidence that the first of an ambiguous pair is wrong
        self._pair_seen: dict[tuple[str, str], float] = {}
        self._pair_count: dict[tuple[str, str], int] = {}
        self._pair_resolved: set[tuple[str, str]] = set()
        self._pairs_this_tick: set[tuple[str, str]] = set()
        self._resid_base: dict[str, float] = {}     # slow per-recording offset of each cross-check residual
        self._raw_resid: dict[str, float] = {}
        self.t = 0.0
        self.latency_ms: list[float] = []
        self.violations = 0
        self._pending: list[dict[str, Any]] = []
        self._ambiguous: dict[str, str] = {}
        self._isolation: dict[str, str] = {}

    # ---- input -----------------------------------------------------------------------------------
    def push(self, p: Packet) -> None:
        if p.sensor in self.buffers:
            self.buffers[p.sensor].push(p)

    def log_event(self, event_type: str, **kw: Any) -> dict[str, Any]:
        ev = {"t": round(self.t, 2), "type": event_type, **kw}
        h = self.audit.append(dict(ev))          # hash a copy, so adding the hash below can't alter it
        ev["hash"] = h
        self.events.append(ev)
        self._pending.append(ev)
        if len(self.events) > 200:
            self.events = self.events[-200:]
        return ev

    # ---- one tick ----------------------------------------------------------------------------------
    def tick(self, t: float) -> dict[str, Any]:
        t_wall = time.perf_counter()
        self.t = t
        prof, b = self.profile, self.bundle
        feats: dict[str, float] = {}
        quals: dict[str, dict[str, float]] = {}
        ages: dict[str, float] = {}
        for s in prof.sensors:
            buf = self.buffers[s.id]
            ages[s.id] = buf.age(t)
            if ages[s.id] > s.timeout_s:
                quals[s.id] = {}
                continue
            try:
                v, q = extract(s.modality, buf.window(t), s.config)
            except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError) as e:
                # A numeric edge case in one extractor costs that sensor this tick (treated like a gap), not the
                # whole session. Logged once per sensor; programming errors (TypeError etc.) still raise.
                if s.id not in self.feature_errors:
                    self.feature_errors.add(s.id)
                    self.log_event("feature_error", sensor=s.id, error=f"{type(e).__name__}: {e}"[:200])
                quals[s.id] = {}
                continue
            for k, val in v.items():
                feats[f"{s.id}.{k}"] = val if math.isfinite(val) else NAN
            quals[s.id] = q
        self.last_feats = feats          # read-only view for evaluation (benchmark compares with raw sensor values)

        # Is the machine turning? Any vibration sensor seeing a running-speed peak, or any current sensor drawing current
        # (by kind of sensor, not by a fixed sensor name, so any profile gets it).
        rotating = any(math.isfinite(feats.get(f"{s.id}.f1x", NAN)) for s in prof.sensors if s.modality == "vibration") \
            or any(feats.get(f"{s.id}.rms", 0.0) > 1.0 for s in prof.sensors if s.modality == "current")
        ctx = {"rotating": rotating}

        # sensors whose data look usable before cross-checking (previous state + this tick's hard rules)
        pre_usable = set()
        for s in prof.sensors:
            qual, _, _ = self.monitors[s.id].quality(ages[s.id], quals[s.id], ctx)
            if qual >= 0.5 and self.prev_states[s.id].usable:
                pre_usable.add(s.id)

        # ---- shadow predictions -> cross-sensor agreement z for every sensor that sends data ----
        with_data = {sid for sid, q in quals.items() if q}
        self._raw_resid = {}
        self._ood: dict[str, list[str]] = {}
        z = self._agreement(feats, pre_usable, with_data, record=True)
        self._isolation: dict[str, str] = {}
        ambiguous: dict[str, str] = {}
        z_orig = dict(z)
        suspects = [sid for sid, zz in z.items()
                    if sid in pre_usable and zz > max(3.0, self.bundle.health[sid].cusum_k)]
        # Pairs already established as ambiguous stay under the evidence test while both still disagree, so their
        # CUSUMs cannot creep up on ticks where one of them dips just under the suspect threshold.
        for (a_, b_), n_ in list(self._pair_count.items()):
            if n_ >= PAIR_PERSIST_TICKS and {a_, b_} <= pre_usable and z_orig.get(a_, 0) > 2.0 and z_orig.get(b_, 0) > 2.0:
                alt_ = self._agreement(feats, pre_usable - {b_}, {a_}).get(a_, z[a_])
                self._weigh_pair(feats, pre_usable, a_, b_, z, z_orig, alt_, ambiguous)
        for sid in sorted(suspects, key=lambda s_: -z_orig[s_]):
            if sid in ambiguous or sid in self._isolation or sid in self._isolation.values():
                continue
            # Fault isolation (leave-one-sensor-out): a sensor can look inconsistent only because
            # another, broken sensor feeds its prediction. If dropping sensor j from the predictors
            # makes `sid` consistent again, j is the likely culprit, unless j also looks fine
            # without `sid`, in which case the evidence cannot tell them apart (ambiguous pair).
            for j in sorted(pre_usable - {sid}):
                alt = self._agreement(feats, pre_usable - {j}, {sid}).get(sid, z[sid])
                if alt >= 2.0:
                    continue
                zj = self._agreement(feats, pre_usable - {sid}, {j}).get(j, 0.0)
                if zj >= 2.0:            # j is inconsistent even without sid: j is the culprit
                    z[sid] = alt
                    z[j] = max(z.get(j, 0.0), zj)
                    self._isolation[sid] = j
                elif z_orig.get(j, 0.0) > 2.0:   # each explains the other away: weigh the remaining witnesses
                    self._weigh_pair(feats, pre_usable, sid, j, z, z_orig, alt, ambiguous)
                break
        for key in list(self._pair_llr):          # forget pairs that stopped disagreeing
            if t - self._pair_seen.get(key, t) > 10.0:
                for d_ in (self._pair_llr, self._pair_seen, self._pair_count):
                    d_.pop(key, None)
                self._pair_resolved.discard(key)
        for key in list(self._pair_count):
            if key not in self._pairs_this_tick:
                self._pair_count[key] = 0
        self._pairs_this_tick = set()
        self._ambiguous = ambiguous

        # ---- source status: every sensor silent at once is a logger/link outage, reported once ----
        online = any(q and q.get("present", 1.0) > 0 for q in quals.values())
        if online != self.source_online:
            self.source_online, self.source_since = online, t
            if online:
                self.log_event("source_online", text="Data is arriving again.")
            else:
                self.log_event("source_offline", text="Every sensor went silent at once: the data source or link "
                                                      "stopped, not the sensors one by one.")

        # ---- optional pause of cross-checks during a confident machine anomaly ----
        normal_states = prof.engine.get("crosscheck_normal_states")
        paused = False
        if normal_states and self._last_probs:
            p_normal = sum(self._last_probs.get(s_, 0.0) for s_ in normal_states)
            paused = p_normal < 0.1
        if paused != self.crosscheck_paused:
            self.crosscheck_paused = paused
            self.log_event("crosscheck_paused" if paused else "crosscheck_resumed",
                           text="Machine condition is abnormal, so sensor-to-sensor disagreement is expected; "
                                "cross-checks paused (no-data and stuck checks still run)." if paused
                           else "Machine condition back to normal; cross-checks resumed.")

        # ---- health ----
        health: dict[str, HealthReport] = {}
        for s in prof.sensors:
            ctx_s = dict(ctx)
            if paused:
                ctx_s["crosscheck_paused"] = True
            if s.id in self._ambiguous:
                other = self._ambiguous[s.id]
                qa = next((q for q in prof.quantities if q.owner == s.id), None)
                qb = next((q for q in prof.quantities if q.owner == other), None)
                gap = abs(feats.get(f"{s.id}.{qa.feature}", NAN) - feats.get(f"{other}.{qb.feature}", NAN)) if qa and qb else NAN
                ctx_s["ambiguous_with"] = other
                ctx_s["ambiguous_gap"] = gap
            health[s.id] = self.monitors[s.id].update(t, ages[s.id], quals[s.id], z.get(s.id, 0.0), ctx_s)
        usable = {sid for sid, h in health.items() if h.state.usable}
        self._state_transitions(health)
        self._update_baselines(health)

        # ---- estimates ----
        estimates: list[Estimate] = []
        traces: dict[str, Any] = {}
        for q in prof.quantities:
            qm = b.quantities[q.id]
            h = health[q.owner]
            val = feats.get(f"{q.owner}.{q.feature}", NAN)
            if h.state.usable and math.isfinite(val):
                tok = mint_reading(q.owner, h.state, t, h.reliability)
                est = self.factory.observed(tok, t=t, quantity=q.id, owner=q.owner, value=val, unit=q.unit)
                self.last_obs[q.id] = (val, t)
                if h.state == SensorState.HEALTHY and h.cusum == 0.0:
                    self.trusted_obs[q.id] = (val, t)
                    dq = self._trusted_hist.setdefault(q.id, deque())
                    dq.append((val, t))
                    while dq and dq[0][1] < t - 60.0:
                        dq.popleft()
                shadow = qm.estimate(feats, usable, None, self.aci, b.config, self.alpha)
                if h.state == SensorState.HEALTHY:
                    covered = shadow["lo"] <= val <= shadow["hi"]
                    self.aci.update(f"{q.id}|{shadow['aci_key']}", covered)
                traces[q.id] = {"path": "observed", "sensor": q.owner, "shadow": _brief(shadow),
                                "agreement_z": round(z.get(q.owner, 0.0), 2)}
            else:
                lo_hist = self.last_obs.get(q.id)
                age = t - lo_hist[1] if lo_hist else 999.0
                if lo_hist and age < 1.0:
                    est = self.factory.stale(t=t, quantity=q.id, owner=q.owner, value=lo_hist[0], unit=q.unit, age_s=age,
                                             reliability=0.5)
                    traces[q.id] = {"path": "stale", "age_s": round(age, 2)}
                else:
                    hist = (lo_hist[0], age) if lo_hist else None
                    r = qm.estimate(feats, usable, hist, self.aci, b.config, self.alpha)
                    rel = float(np.mean([health[s_].reliability for s_ in r["sensors"] if s_ in health] or [0.3]))
                    est = self.factory.inferred(t=t, quantity=q.id, owner=q.owner, value=r["value"], lo=r["lo"], hi=r["hi"],
                                                unit=q.unit, inferred_from=tuple(r["sensors"]), age_s=min(age, 999.0),
                                                method=f"{r['method']}:{r['rule']}", stratum=r["stratum"], reliability=rel)
                    traces[q.id] = {"path": "inferred", "chosen": _brief(r),
                                    "candidates": [_brief(c) for c in r["trace"]["candidates"]], "alpha": round(r["alpha"], 4)}
                    # probation: compare what we infer with what the returning sensor now says
                    if h.state == SensorState.RECOVERING and q.owner in self.outages and math.isfinite(val):
                        o = self.outages[q.owner]
                        o.checks += 1
                        o.inside += int(r["lo"] <= val <= r["hi"])
                        o.residuals.append(float(val - r["value"]))
            if est.provenance == Provenance.OBSERVED and not health[q.owner].state.usable:
                self.violations += 1
            estimates.append(est)

        # ---- state (situation) ----
        rho = float(np.mean([health[s_].reliability for s_ in usable])) if usable else 0.0
        st = self.state_model.step(feats, usable, rho)
        self._last_probs = dict(st["probs"])
        st_prov = join_all([Provenance.OBSERVED if s.id in usable else Provenance.AI_INFERRED for s in prof.sensors])
        st["provenance"] = st_prov.name
        st["inferred_inputs"] = sorted(set(prof.sensor_ids) - usable)

        lat = (time.perf_counter() - t_wall) * 1000
        self.latency_ms.append(lat)
        if len(self.latency_ms) > 400:
            self.latency_ms = self.latency_ms[-400:]
        return {
            "schema": "understudy.tick/1", "t": round(t, 3), "run_id": self.run_id, "profile": prof.name,
            "health": [health[s.id].to_dict() for s in prof.sensors],
            "estimates": [e.to_dict() for e in estimates],
            "state": st, "traces": traces,
            "source": {"online": self.source_online, "since": round(self.source_since, 3),
                       "crosscheck_paused": self.crosscheck_paused,
                       # learned cross-checks skipped this tick: their inputs are outside what calibration saw
                       "outside_calibration": {q: v for q, v in sorted(self._ood.items())}},
            "events": self._take_pending(),
            "latency_ms": round(lat, 2), "latency_p95_ms": round(float(np.percentile(self.latency_ms, 95)), 2),
            "provenance_violations": self.violations, "audit_head": self.audit.head[:16],
        }

    # ---- helpers -----------------------------------------------------------------------------------
    def _take_pending(self) -> list[dict[str, Any]]:
        out, self._pending = self._pending, []
        return out

    def _agreement(self, feats: dict[str, float], predictors: set[str], targets: set[str],
                   record: bool = False, only: set[str] | None = None,
                   per_q: dict[str, float] | None = None) -> dict[str, float]:
        """z per target sensor: how far its own quantities are from what the *predictor* sensors say.

        Targets include failed sensors that are sending data again, so a sensor that is still
        broken cannot slip through probation. With a residual baseline (profile option
        residual_baseline_tau_s), a slow per-recording offset between a sensor and its prediction is
        subtracted first; it is learned only while the sensor is trusted (see _update_baselines).
        """
        out: dict[str, float] = {}
        usable = predictors
        for s in self.profile.sensors:
            if s.id not in targets:
                continue
            params = self.bundle.health[s.id]
            zmax = 0.0
            for qid in params.checks:
                if only is not None and qid not in only:
                    continue
                q = self.profile.quantity(qid)
                y = feats.get(f"{q.owner}.{q.feature}", NAN)
                if not math.isfinite(y):
                    continue
                qm = self.bundle.quantities[qid]
                est = qm.estimate(feats, usable, None, None, self.bundle.config, self.alpha)
                if est["method"] == "prior":
                    continue  # nothing else informs this quantity: no cross-check possible
                if est["method"] == "model" and self._outside_calibration(qm, feats, usable, qid, record):
                    continue  # a learned model cannot testify about conditions it never saw
                r = (y - est["value"]) / qm.scale(est)
                if record:
                    self._raw_resid[qid] = r
                r -= self._resid_base.get(qid, 0.0)
                zq = min(params.z_cap, abs(r))
                if per_q is not None:
                    per_q[qid] = zq
                zmax = max(zmax, zq)
            out[s.id] = zmax
        return out

    def _outside_calibration(self, qm: Any, feats: dict[str, float], usable: set[str], qid: str, record: bool) -> bool:
        """Profile option ood_guard: a learned cross-check is skipped when any of its INPUT features (other sensors')
        lies outside the range seen in training. Only inputs are checked: the owner's own reading leaving its range
        is exactly what a fault looks like, so it is never excused. Physics rules are not affected."""
        env = getattr(self.bundle, "envelope", None)
        if not env or not self.profile.engine.get("ood_guard"):
            return False
        others = usable - {qm.owner}
        out = [c for c in qm.input_cols if qm.sensor_of_col.get(c) in others and c in env
               and math.isfinite(v := feats.get(c, NAN)) and not (env[c][0] <= v <= env[c][1])]
        if out and record:
            self._ood[qid] = out
        return bool(out)

    def _weigh_pair(self, feats: dict[str, float], pre_usable: set[str], sid: str, j: str, z: dict[str, float],
                    z_orig: dict[str, float], alt: float, ambiguous: dict[str, str]) -> None:
        """Two sensors explain each other away. Ask the REMAINING sensors which of the two they disagree with more,
        and add that up over time (a sequential probability ratio test, Wald 1945). Blame one only once the evidence
        is strong; until then report the pair as ambiguous. Silent third witnesses add nothing, so the pair stays
        ambiguous rather than being guessed."""
        key = (min(sid, j), max(sid, j))
        self._pairs_this_tick.add(key)
        self._pair_seen[key] = self.t
        self._pair_count[key] = self._pair_count.get(key, 0) + 1
        # Judge each sensor only on the quantities actually in dispute (e.g. turn rate for a gyro, view motion for a
        # camera); its unrelated checks would otherwise tilt the comparison.
        # A quantity is in dispute between A and B if A's value conflicts with the full prediction AND dropping B from
        # the predictors resolves that conflict. Quantities that merely inherit the fault (a model that uses B as an
        # input) are left out.
        pq_all: dict[str, float] = {}
        self._agreement(feats, pre_usable, {sid, j}, per_q=pq_all)
        disputed: set[str] = set()
        for x, y in ((sid, j), (j, sid)):
            pq_wo: dict[str, float] = {}
            self._agreement(feats, pre_usable - {y}, {x}, per_q=pq_wo)
            disputed |= {q for q in self.bundle.health[x].checks if pq_all.get(q, 0.0) > 2.0 and pq_wo.get(q, 9.0) < 2.0}
        others = pre_usable - {sid, j}
        if others and disputed:
            za = self._agreement(feats, others, {key[0]}, only=disputed).get(key[0], 0.0)
            zb = self._agreement(feats, others, {key[1]}, only=disputed).get(key[1], 0.0)
        else:
            za = zb = 0.0
        llr = self._pair_llr.get(key, 0.0) + max(-4.0, min(4.0, 0.5 * (za * za - zb * zb)))   # > 0: key[0] fits worse
        self._pair_llr[key] = llr
        culprit = key[0] if llr > SPRT_LIMIT else key[1] if llr < -SPRT_LIMIT else None
        if culprit is not None:
            innocent = key[1] if culprit == key[0] else key[0]
            z[innocent] = alt if innocent == sid else 0.0
            z[culprit] = max(z.get(culprit, 0.0), z_orig.get(culprit, 0.0))
            self._isolation[innocent] = culprit
            if key not in self._pair_resolved:
                self._pair_resolved.add(key)
                self.log_event("pair_resolved", sensor=culprit, other=innocent, evidence=round(abs(llr), 1),
                               text=f"The other sensors side with {innocent}; {culprit} is the one that is wrong.")
        elif self._pair_count[key] >= PAIR_PERSIST_TICKS:   # a lasting disagreement, not a passing blip
            z[sid] = z[j] = 0.0
            ambiguous[sid], ambiguous[j] = j, sid

    def _update_baselines(self, health: dict[str, HealthReport]) -> None:
        tau = self.profile.engine.get("residual_baseline_tau_s")
        if not tau or self.crosscheck_paused:
            return
        a = min(1.0, (1.0 / self.profile.tick_hz) / float(tau))
        for sid, h in health.items():
            if h.state != SensorState.HEALTHY or h.cusum > 0.0:
                continue                      # learn the baseline only from fully trusted readings
            for qid in self.bundle.health[sid].checks:
                if qid in self._raw_resid:
                    b = self._resid_base.get(qid, 0.0)
                    self._resid_base[qid] = max(-3.0, min(3.0, b + a * (self._raw_resid[qid] - b)))

    def _state_transitions(self, health: dict[str, HealthReport]) -> None:
        for sid, h in health.items():
            prev = self.prev_states[sid]
            if h.state == prev:
                continue
            self.log_event("state_change", sensor=sid, frm=prev.value, to=h.state.value, reason=h.reason, text=h.text)
            if h.state == SensorState.FAILED and h.reason in SILENT_REASONS:
                win = self.profile.sensor(sid).window_s
                for q in self.profile.quantities:
                    dq = self._trusted_hist.get(q.id)
                    if q.owner != sid or not dq or q.id not in self.last_obs:
                        continue
                    # The CUSUM only starts rising once the fault has filled enough of the feature window, so step back
                    # one more window from the last zero-CUSUM reading.
                    cutoff = dq[-1][1] - win
                    keep = next((x for x in reversed(dq) if x[1] <= cutoff), dq[0])
                    if keep[1] < self.last_obs[q.id][1]:
                        self.log_event("history_rolled_back", sensor=sid, quantity=q.id, to_t=round(keep[1], 2),
                                       text="Readings since the disagreement began are not used as 'last good value'.")
                        self.last_obs[q.id] = keep
            if prev.usable and not h.state.usable:
                self.outages[sid] = Outage(sid, self.t, h.reason)
            if prev == SensorState.RECOVERING and h.state == SensorState.HEALTHY and sid in self.outages:
                o = self.outages.pop(sid)
                rep = {"sensor": sid, "t_lost": round(o.t_lost, 2), "t_readmitted": round(self.t, 2),
                       "duration_s": round(self.t - o.t_lost, 2), "reason": o.reason, "checks": o.checks,
                       "inside": o.inside, "inside_rate": round(o.inside / o.checks, 3) if o.checks else None,
                       "mean_abs_residual": round(float(np.mean(np.abs(o.residuals))), 4) if o.residuals else None}
                self.reports.append(rep)
                self.log_event("readmitted", sensor=sid, report=rep)
            if prev == SensorState.RECOVERING and h.state == SensorState.FAILED:
                self.log_event("readmission_rejected", sensor=sid, text="Returned but failed probation checks.")
            self.prev_states[sid] = h.state


def _brief(r: dict[str, Any]) -> dict[str, Any]:
    def f(x: float) -> float | None:
        return None if x is None or not math.isfinite(x) else round(float(x), 4)
    return {"method": r.get("method"), "rule": r.get("rule"), "value": f(r.get("value")), "lo": f(r.get("lo")),
            "hi": f(r.get("hi")), "stratum": r.get("stratum"), "n_cal": r.get("n_cal"), "sensors": r.get("sensors")}
