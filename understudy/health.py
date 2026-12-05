"""Sensor health: is each sensor's data usable, and how much should we trust it?

Three layers, each explainable on its own:

1. Hard quality rules from the sensor's own data: no data, stuck values, saturation,
   occlusion. These catch loud failures.
2. Cross-sensor agreement: the sensor's quantities are predicted from the *other*
   sensors every tick ("shadow mode"). A standardised residual z feeds a CUSUM:
       S_t = max(0, S_{t-1} + z_t - k),  alarm when S_t > h.
   This catches silent failures (loose mount, drift, frozen output) that look
   plausible in isolation.
3. A hysteresis state machine (HEALTHY / DEGRADED / FAILED / RECOVERING) with dwell
   timers, so states do not flicker, and a 2 s probation before a returning sensor
   is trusted again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .contracts import HealthReport, SensorState
from .profiles import SensorSpec

ENTER_FAIL_S = 0.5
ENTER_DEGRADED_S = 0.5
EXIT_S = 0.5
PROBATION_S = 2.0


@dataclass
class HealthParams:
    cusum_k: float = 1.5
    cusum_h: float = 10.0
    z_recover: float = 3.0
    checks: list[str] = field(default_factory=list)   # quantities reliable enough to cross-check this sensor
    z_cap: float = 8.0


@dataclass
class SensorMonitor:
    spec: SensorSpec
    params: HealthParams = field(default_factory=HealthParams)
    state: SensorState = SensorState.HEALTHY
    since: float = 0.0
    reason: str | None = None
    text: str = "Receiving data; checks normal."
    cusum: float = 0.0
    _bad_since: float | None = None
    _deg_since: float | None = None
    _good_since: float | None = None
    _probation_ok: int = 0
    _probation_n: int = 0
    probation_s: float = PROBATION_S   # engine raises this for slow profiles so probation spans >= 8 ticks
    _last_val: float | None = None
    _same_since: float | None = None

    def quality(self, age: float, q: dict[str, float], ctx: dict[str, float]) -> tuple[float, str | None, str]:
        """Return (quality in [0,1], failure reason or None, human-readable text)."""
        s = self.spec
        if age > s.timeout_s:
            return 0.0, "NO_DATA", f"No data for {age:.1f} s."
        if not q or q.get("present", 1.0) == 0.0:
            if s.modality == "pulse" and not ctx.get("rotating", False):
                return 1.0, None, "No pulses, and the other sensors agree the shaft is stopped."
            if s.modality == "pulse":
                return 0.0, "NO_PULSES", "No pulses while vibration and current show the shaft turning."
            return 0.0, "NO_DATA", "Window is empty."
        if s.modality == "pulse" and ctx.get("rotating", False) and q.get("pulses", 0) < 3:
            return 0.0, "NO_PULSES", "Too few pulses while the shaft is turning."
        stuck_after = s.config.get("stuck_after_s")
        if stuck_after is not None:
            same = ctx.get("same_for_s", 0.0)
            if same >= float(stuck_after):
                return 0.0, "STUCK", f"Output frozen: identical value for {same:.0f} s (normal runs are shorter)."
        elif q.get("stuck", 0.0) >= 0.9:
            return 0.0, "STUCK", "Output is frozen: identical consecutive readings."
        if q.get("saturation", 0.0) >= 0.01 or q.get("clip", 0.0) >= 0.01:
            frac = max(q.get("saturation", 0.0), q.get("clip", 0.0))
            return 0.15, "SATURATED", f"{frac * 100:.1f}% of samples at the range limit (clipping)."
        if s.modality == "thermal_image" and q.get("contrast", 10.0) < 0.3:
            return 0.0, "BLOCKED", f"Image is flat (contrast {q.get('contrast', 0):.2f} °C): lens blocked."
        if q.get("blocked", 0.0) >= 1.0:
            return 0.0, "BLOCKED", f"Image is flat (contrast {q.get('contrast', 0):.1f}): lens covered."
        if ctx.get("ambiguous_with"):
            return 0.45, "AMBIGUOUS", (f"Disagrees with {ctx['ambiguous_with']}; not enough independent "
                                       f"evidence yet to tell which one is wrong. Trust reduced for both.")
        return 1.0, None, "Receiving data; checks normal."

    def update(self, t: float, age: float, q: dict[str, float], z: float, ctx: dict[str, float]) -> HealthReport:
        if "last" in q:   # how long has a scalar sensor reported exactly the same value?
            if self._last_val is None or q["last"] != self._last_val:
                self._last_val, self._same_since = q["last"], t
            ctx = {**ctx, "same_for_s": t - (self._same_since if self._same_since is not None else t)}
        qual, reason, text = self.quality(age, q, ctx)
        p = self.params
        zz = 0.0 if (z is None or math.isnan(z)) else z
        # CUSUM on the cross-sensor residual, only while the sensor is in service. A failed
        # sensor is judged on its *current* agreement (z), not on a sum built during the outage.
        if qual > 0.5 and self.state.usable and not ctx.get("crosscheck_paused"):
            # One tick may add at most half the alarm limit: a single extreme residual (a window straddling a sudden
            # change) cannot raise an alarm on its own; a real fault persists. (Benchmark run 1: such blips were most
            # of the false alarms.)
            self.cusum = max(0.0, self.cusum + min(zz - p.cusum_k, 0.5 * p.cusum_h))
        cusum_alarm = self.cusum > p.cusum_h
        if cusum_alarm and reason is None:
            reason, qual = "INCONSISTENT", 0.1
            text = f"Disagrees with the other sensors (residual z = {zz:.1f}, CUSUM {self.cusum:.1f} > {p.cusum_h:.0f})."
        prev = self.state
        st = self.state

        bad = qual < 0.2
        degraded = (not bad) and qual < 0.6
        self._bad_since = (self._bad_since if self._bad_since is not None else t) if bad else None
        self._deg_since = (self._deg_since if self._deg_since is not None else t) if degraded else None
        good_now = qual >= 0.6 and zz < p.z_recover
        self._good_since = (self._good_since if self._good_since is not None else t) if good_now else None

        if st in (SensorState.HEALTHY, SensorState.DEGRADED):
            if bad and (t - self._bad_since >= ENTER_FAIL_S or reason in ("NO_DATA", "INCONSISTENT")):
                st = SensorState.FAILED
            elif st == SensorState.HEALTHY and degraded and t - self._deg_since >= ENTER_DEGRADED_S:
                st = SensorState.DEGRADED
            elif st == SensorState.DEGRADED and good_now and t - self._good_since >= EXIT_S:
                st = SensorState.HEALTHY
        elif st == SensorState.FAILED:
            if good_now and t - self._good_since >= EXIT_S:
                st = SensorState.RECOVERING
                self._probation_ok = self._probation_n = 0
                self.cusum = 0.0
        elif st == SensorState.RECOVERING:
            self._probation_n += 1
            self._probation_ok += int(good_now)
            if bad:
                st = SensorState.FAILED
            elif t - self.since >= self.probation_s:
                st = SensorState.HEALTHY if self._probation_ok >= 0.8 * self._probation_n else SensorState.FAILED

        if st != prev:
            self.since = t
            if st == SensorState.FAILED:
                self.cusum = 0.0
        self.state = st
        if st == SensorState.FAILED:
            self.reason = reason or self.reason or "FAILED"
            self.text = text if reason else self.text
        elif st == SensorState.RECOVERING:
            self.reason = None
            self.text = (f"Signal back; on probation ({min(self.probation_s, t - self.since):.1f} / {self.probation_s:.0f} s). "
                         "Values stay AI-inferred.")
        elif st == SensorState.DEGRADED:
            # Hysteresis can hold DEGRADED after the cause stops showing; keep the cause, say we are waiting.
            if reason is None and self.reason is not None:
                self.text = f"{self.text.split(' Clearing')[0]} Clearing once it agrees for {EXIT_S:.1f} s."
            else:
                self.text = text
            self.reason = reason or self.reason or "DEGRADED"
        else:
            self.reason = None
            self.text = text
        rel = {SensorState.HEALTHY: 0.95, SensorState.DEGRADED: 0.5, SensorState.FAILED: 0.0,
               SensorState.RECOVERING: 0.5}[st] * (1.0 if qual >= 0.6 else qual)
        if st == SensorState.HEALTHY:
            rel *= math.exp(-0.5 * max(0.0, zz - 2.0) ** 2 / 4.0)
        return HealthReport(sensor=self.spec.id, state=st, reason=self.reason, reliability=float(rel), quality=float(qual),
                            agreement_z=float(zz), cusum=float(self.cusum), since=self.since, text=self.text,
                            details={k: v for k, v in q.items() if isinstance(v, (int, float)) and not math.isnan(v)})

    @property
    def probation_progress(self) -> tuple[int, int]:
        return self._probation_ok, self._probation_n
