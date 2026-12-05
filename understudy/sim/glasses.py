"""AR-glasses twin: a wearer in a café, talking with a partner who sits in front of them.

Sensors (datasheet figures; assumptions marked [A]):
- cam: head-mounted grayscale camera, 240x180 @ 15 fps, 90° horizontal FOV, pinhole model. It renders a perspective
  view of a procedurally generated 360° café panorama [A: procedural, not a photo], plus the partner. Exposure blur
  grows with head turn rate; sensor noise sigma 2 DN.
- imu: TDK ICM-42688-P class, 200 Hz. Gyro noise density 0.0028 °/s/√Hz, zero-rate offset up to ±0.5 °/s (per unit);
  accelerometer noise density 70 µg/√Hz. Driven by the true head motion (yaw, pitch, walking bob).
- mics: 5 MEMS mics on the frame (ICS-43434-like: full scale 20 Pa), 16 kHz. The partner's voice arrives with the
  correct per-mic delay for their direction relative to the head (far field, c = 343 m/s, 1/r level), on top of diffuse
  café noise (~52 dB SPL). The voice is speech-LIKE [A]: a glottal pulse train through vowel formants with a 4 Hz
  syllable rhythm and turn-taking pauses. It contains no words; captions are therefore never shown, only
  "speaking / not speaking" and direction.

Behaviour states (the condition the engine classifies): CONVERSATION (partner talks in turns, wearer attends with
small head sway and occasional glances), QUIET (partner silent, wearer looks around), WALKING (gait bob ~1.8 Hz,
partner left behind, no speech).
Face modes: "avatar" (an original anime-style face drawn here, lips synced to the voice), "none" (head silhouette,
no visible lips). A live webcam face can replace the avatar later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from ..contracts import Packet

STATES = ("CONVERSATION", "QUIET", "WALKING")
C_SOUND = 343.0
P_FS = 20.0                       # Pa at digital full scale (ICS-43434-like)
CAM_W, CAM_H, CAM_FPS, HFOV = 240, 180, 15.0, 90.0
FOCAL = (CAM_W / 2) / math.tan(math.radians(HFOV / 2))
PANO_W, PANO_H, PANO_ELEV = 1440, 360, 45.0          # 0.25°/px, elevation -45..+45°
# Mic positions on the frame, head coordinates in metres: x to the right, y forward. [A] typical glasses layout.
MIC_POS = np.array([[-0.070, 0.010], [0.070, 0.010], [0.0, 0.085], [-0.045, 0.080], [0.045, 0.080]])
PARTNER_DIST = 0.9                                   # m [A]
VOWELS = [(730, 1090), (270, 2290), (530, 1840), (570, 840), (300, 870), (660, 1720)]   # F1, F2 (Peterson & Barney)


@dataclass
class GSegment:
    duration_s: float
    state: str = "CONVERSATION"
    intensity: float = 1.0          # how much the wearer moves their head (scales sway / wander)


@dataclass
class GTruth:
    t: float
    state: str
    yaw: float
    yaw_rate: float
    speaking: bool
    partner_in_view: bool


def demo_script() -> list[GSegment]:
    return [GSegment(90, "CONVERSATION", 1.0), GSegment(40, "QUIET", 1.0), GSegment(60, "CONVERSATION", 1.2),
            GSegment(40, "WALKING", 1.0)]


def training_script(rng: np.random.Generator) -> list[GSegment]:
    segs = []
    for st in STATES:
        for _ in range(3):
            segs.append(GSegment(float(rng.uniform(35, 70)), st, float(rng.uniform(0.6, 1.5))))
    rng.shuffle(segs)
    return segs


def _panorama(seed: int = 2024) -> np.ndarray:
    """A café, procedurally: wall panels, windows, shelves with objects, ceiling lamps, floor. Textured so optical
    flow has something to lock on to. Fixed seed: the room is the same in every session."""
    rng = np.random.default_rng(seed)
    az = np.linspace(0, 360, PANO_W, endpoint=False)
    el = np.linspace(PANO_ELEV, -PANO_ELEV, PANO_H)
    A, E = np.meshgrid(az, el)
    img = 120 + 18 * np.sin(np.radians(A) * 24) * (E > -15)                     # wall panelling
    img += 10 * np.sin(np.radians(A) * 3 + 1.0)                                  # slow lighting variation
    img = np.where(E < -15, 70 + 8 * np.sin(np.radians(A) * 90) * np.sin(np.radians(E) * 40), img)   # floor boards
    img = np.where(E > 32, 185.0, img)                                           # ceiling
    for a0 in (95, 215, 300):                                                    # windows
        m = (np.abs((A - a0 + 180) % 360 - 180) < 14) & (E > -2) & (E < 26)
        img = np.where(m, 225 + 10 * np.sin(np.radians(E) * 30), img)
    for _ in range(70):                                                          # shelf objects / posters
        a0, e0 = rng.uniform(0, 360), rng.uniform(-12, 28)
        w, h = rng.uniform(1.5, 7), rng.uniform(1.5, 8)
        m = (np.abs((A - a0 + 180) % 360 - 180) < w) & (np.abs(E - e0) < h)
        img = np.where(m, rng.uniform(30, 230), img)
    for a0 in range(0, 360, 45):                                                 # ceiling lamps
        m = ((A - a0) % 360 < 3) & (E > 30) & (E < 36)
        img = np.where(m, 250.0, img)
    return np.clip(img, 0, 255).astype(np.float32)


def avatar_sprite(mouth_open: float, scale: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """An original anime-style face (gray levels + alpha), 26x32 px. Big eyes with highlights, swept bangs, small
    nose, mouth whose opening follows the voice envelope."""
    h, w = 32, 26
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w / 2 - 0.5
    face = ((xx - cx) / 10.5) ** 2 + ((yy - 17) / 13.5) ** 2 <= 1.0
    hair = (((xx - cx) / 13) ** 2 + ((yy - 13) / 13) ** 2 <= 1.0) & ~(face & (yy > 9 + 2.5 * np.abs(np.sin((xx - cx) * 0.9))))
    img = np.full((h, w), 0.0, np.float32)
    img[face] = 205
    img[hair] = 45
    for ex in (cx - 4.6, cx + 4.6):                                    # eyes: white, iris, highlight
        eye = ((xx - ex) / 2.6) ** 2 + ((yy - 16.5) / 3.2) ** 2 <= 1
        img[eye] = 240
        iris = ((xx - ex) / 1.9) ** 2 + ((yy - 17.0) / 2.6) ** 2 <= 1
        img[iris] = 35
        img[(np.abs(xx - (ex + 0.7)) < 0.8) & (np.abs(yy - 15.8) < 0.8)] = 255
        img[(np.abs(yy - 12.6) < 0.6) & (np.abs(xx - ex) < 2.6)] = 60   # brows
    img[(np.abs(xx - cx) < 0.6) & (np.abs(yy - 21) < 0.7)] = 170      # nose
    mo = 0.6 + 2.4 * float(np.clip(mouth_open, 0, 1))
    mouth = ((xx - cx) / 2.6) ** 2 + ((yy - 25) / mo) ** 2 <= 1
    img[mouth] = 70
    alpha = (face | hair).astype(np.float32)
    if scale > 1:
        img, alpha = np.kron(img, np.ones((scale, scale))), np.kron(alpha, np.ones((scale, scale)))
    return img, alpha


def silhouette_sprite() -> tuple[np.ndarray, np.ndarray]:
    h, w = 32, 26
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = ((xx - 12.5) / 11) ** 2 + ((yy - 16) / 14) ** 2 <= 1
    return np.where(m, 50.0, 0.0).astype(np.float32), m.astype(np.float32)


@dataclass
class GlassesTwin:
    script: list[GSegment]
    seed: int = 0
    loop: bool = True
    face_mode: str = "avatar"
    unit_serial: int = 1
    fs_imu: float = 200.0
    fs_mic: float = 16000.0
    _user: list[tuple[float, float, float]] = field(default_factory=list)   # (t_start, t_end, yaw_rate) user turns

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.t = 0.0
        self.pano = _panorama()
        u = (np.arange(CAM_W) - (CAM_W - 1) / 2) / FOCAL
        v = (np.arange(CAM_H) - (CAM_H - 1) / 2) / FOCAL
        U, V = np.meshgrid(u, v)
        self._az_off = np.degrees(np.arctan(U))                                   # pinhole -> angles
        self._el_off = -np.degrees(np.arctan(V / np.sqrt(1 + U ** 2)))
        urng = np.random.default_rng(20_000 + self.unit_serial)
        self.gyro_bias = urng.normal(0, 0.2, 3)                                   # °/s, within ±0.5 spec
        self.accel_bias = urng.normal(0, 0.01, 3)                                 # g
        self._total = sum(s.duration_s for s in self.script)
        self._next_frame = 0.0
        self._next_imu = 0.0
        self._audio_phase = 0.0
        self._src_tail = np.zeros(32)
        self._noise_b, self._noise_a = signal.butter(1, 800, fs=self.fs_mic)      # warm (pinkish) café noise
        self._noise_zi = np.zeros((5, 1))
        self._f_zi: list[np.ndarray] = [np.zeros(2), np.zeros(2)]
        self._vowel = 0
        self._turns = self._make_turns()
        self._starts = np.array([a for a, _ in self._turns])
        self._ends = np.array([b for _, b in self._turns])
        self._wander = self._make_wander()

    # ---- scenario ----------------------------------------------------------------------------------------
    def segment_at(self, t: float) -> GSegment:
        tt = t % self._total if self.loop else min(t, self._total - 1e-9)
        acc = 0.0
        for s in self.script:
            acc += s.duration_s
            if tt < acc:
                return s
        return self.script[-1]

    def _make_turns(self) -> list[tuple[float, float]]:
        """Partner's speaking turns over one script period: (start, end) times."""
        rng = np.random.default_rng(self.seed + 7)
        out, t = [], 0.0
        while t < self._total:
            talk = rng.uniform(1.8, 6.0)
            out.append((t, t + talk))
            t += talk + rng.uniform(0.6, 2.2)
        return out

    def _make_wander(self) -> np.ndarray:
        """Smooth random look-around (yaw, degrees) sampled every 0.5 s over one period."""
        rng = np.random.default_rng(self.seed + 11)
        n = int(self._total / 0.5) + 4
        x = np.cumsum(rng.normal(0, 6.0, n))
        x = signal.filtfilt(*signal.butter(2, 0.08), x)
        return x - x.mean()

    def _speaking_arr(self, t: np.ndarray) -> np.ndarray:
        tt = t % self._total if self.loop else t
        i = np.searchsorted(self._starts, tt, side="right") - 1
        return (i >= 0) & (tt < self._ends[np.maximum(i, 0)])

    def speaking(self, t: float) -> bool:
        if self.segment_at(t).state != "CONVERSATION":
            return False
        return bool(self._speaking_arr(np.array([t]))[0])

    def control(self, yaw_rate: float, seconds: float) -> None:
        """User-driven head turn (from the UI): adds yaw_rate °/s for `seconds`."""
        self._user.append((self.t, self.t + seconds, float(yaw_rate)))

    def _segment_info(self, t: float) -> tuple[GSegment, GSegment | None, float]:
        """Current segment, the previous one, and seconds since the current one began."""
        tt = t % self._total if self.loop else min(t, self._total - 1e-9)
        acc, prev = 0.0, None
        for s in self.script:
            if tt < acc + s.duration_s:
                return s, prev, tt - acc
            acc += s.duration_s
            prev = s
        return self.script[-1], prev, 0.0

    def head(self, t: float) -> tuple[float, float, float]:
        """True yaw (deg), pitch (deg), vertical bob (m) at time t. Behaviour changes blend over 2.5 s: a real head
        turns, it does not jump."""
        seg, prev, since = self._segment_info(t)
        yaw, pitch, bob = self._pose(seg, t)
        if prev is not None and prev.state != seg.state and since < 2.5:
            py, pp, pb = self._pose(prev, t)
            w = since / 2.5
            w = w * w * (3 - 2 * w)                                       # smoothstep
            dy = ((yaw - py) + 180) % 360 - 180                           # shortest way round
            yaw, pitch, bob = py + w * dy, pp + w * (pitch - pp), pb + w * (bob - pb)
        for a, b, r in self._user:
            if t >= a:
                yaw += r * (min(t, b) - a)
        return yaw, pitch, bob

    def _pose(self, seg: GSegment, t: float) -> tuple[float, float, float]:
        k = seg.intensity
        tt = t % self._total if self.loop else t
        if seg.state == "CONVERSATION":
            yaw = 4 * k * math.sin(2 * math.pi * 0.23 * t) + 2 * k * math.sin(2 * math.pi * 0.61 * t + 1)
            g = (tt % 23.0)                                   # a glance away every 23 s
            if 14 < g < 17:          # look away and back: zero speed at both ends, like a real head
                yaw += 55 * k * 0.5 * (1 - math.cos(2 * math.pi * (g - 14) / 3))
            pitch, bob = 2 * math.sin(2 * math.pi * 0.17 * t), 0.0
        elif seg.state == "QUIET":
            i = tt / 0.5
            yaw = float(np.interp(i, np.arange(len(self._wander)), self._wander)) * 3.0 * k
            pitch, bob = 4 * math.sin(2 * math.pi * 0.09 * t), 0.0
        else:   # WALKING: facing the walking direction (away from the partner), gait bob
            yaw = 160 + 8 * k * math.sin(2 * math.pi * 0.15 * t)
            pitch = 1.5 * math.sin(2 * math.pi * 1.8 * t)
            bob = 0.025 * math.sin(2 * math.pi * 1.8 * t)
        return yaw, pitch, bob

    def truth(self) -> GTruth:
        yaw, _, _ = self.head(self.t)
        y2, _, _ = self.head(self.t + 0.05)
        rel = ((-yaw) + 180) % 360 - 180
        return GTruth(self.t, self.segment_at(self.t).state, yaw % 360, (y2 - yaw) / 0.05, self.speaking(self.t),
                      abs(rel) < HFOV / 2 and self.segment_at(self.t).state != "WALKING")

    # ---- generation --------------------------------------------------------------------------------------
    def step(self, dt: float) -> list[Packet]:
        t0 = self.t
        out = [self._camera(t0, dt), self._imu(t0, dt), self._mics(t0, dt)]
        self.t = t0 + dt
        return out

    def _envelope(self, t: np.ndarray) -> np.ndarray:
        """Syllable envelope (0..1) of the partner's voice at times t (one chunk: state taken at its middle)."""
        if self.segment_at(float(t[len(t) // 2])).state != "CONVERSATION":
            return np.zeros(len(t))
        syl = 0.5 - 0.5 * np.cos(2 * math.pi * 4.2 * t)
        return self._speaking_arr(t) * (0.25 + 0.75 * syl)

    def _render(self, yaw: float, pitch: float, mouth: float, partner_visible: bool) -> np.ndarray:
        az = (yaw + self._az_off) % 360
        el = pitch + self._el_off
        col = (az / 360 * PANO_W).astype(np.int32) % PANO_W
        row = np.clip(((PANO_ELEV - el) / (2 * PANO_ELEV) * PANO_H).astype(np.int32), 0, PANO_H - 1)
        img = self.pano[row, col].copy()
        if partner_visible:
            rel = ((0.0 - yaw) + 180) % 360 - 180          # partner at world yaw 0
            if abs(rel) < HFOV / 2 + 10:
                u = (CAM_W - 1) / 2 + FOCAL * math.tan(math.radians(rel))
                v = (CAM_H - 1) / 2 - FOCAL * math.tan(math.radians(4.0 - pitch))
                body = (np.abs(np.arange(CAM_W)[None, :] - u) < 26) & (np.arange(CAM_H)[:, None] > v + 14)
                img[body] = 55
                spr, alpha = (avatar_sprite(mouth) if self.face_mode == "avatar" else silhouette_sprite())
                y0, x0 = int(round(v - spr.shape[0] / 2)), int(round(u - spr.shape[1] / 2))
                ys, xs = slice(max(0, y0), min(CAM_H, y0 + spr.shape[0])), slice(max(0, x0), min(CAM_W, x0 + spr.shape[1]))
                sy, sx = slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0)
                if ys.stop > ys.start and xs.stop > xs.start:
                    a = alpha[sy, sx]
                    img[ys, xs] = img[ys, xs] * (1 - a) + spr[sy, sx] * a
        return img

    def _camera(self, t0: float, dt: float) -> Packet:
        times = []
        while self._next_frame < t0 + dt:
            if self._next_frame >= t0:
                times.append(self._next_frame)
            self._next_frame += 1 / CAM_FPS
        frames = []
        for tf in times:
            seg = self.segment_at(tf)
            yaw, pitch, _ = self.head(tf)
            y2, _, _ = self.head(tf + 1 / 60)
            mouth = float(self._envelope(np.array([tf]))[0]) if self.face_mode == "avatar" else 0.0
            visible = seg.state != "WALKING"
            img = self._render(yaw, pitch, mouth, visible)
            blur_px = abs(y2 - yaw) / 360 * PANO_W * (CAM_W / (HFOV / 360 * PANO_W))   # exposure 1/60 s
            if blur_px > 1.0:
                img = self._render((yaw + y2) / 2, pitch, mouth, visible) * 0.5 + img * 0.5
            img = img + self.rng.normal(0, 2.0, img.shape)
            frames.append(np.clip(img, 0, 255).astype(np.uint8))
        data = np.stack(frames) if frames else np.zeros((0, CAM_H, CAM_W), np.uint8)
        return Packet("cam", t0, 0.0, data, np.asarray(times))

    def _imu(self, t0: float, dt: float) -> Packet:
        n = int(round(dt * self.fs_imu))
        t = t0 + np.arange(n) / self.fs_imu
        h = 1e-3
        yaw = np.array([self.head(x)[0] for x in t])
        yaw_h = np.array([self.head(x + h)[0] for x in t])
        pit = np.array([self.head(x)[1] for x in t])
        pit_h = np.array([self.head(x + h)[1] for x in t])
        bob = np.array([self.head(x)[2] for x in t])
        bob_h = np.array([self.head(x + h)[2] for x in t])
        bob_hh = np.array([self.head(x + 2 * h)[2] for x in t])
        gz = (yaw_h - yaw) / h
        gx = (pit_h - pit) / h
        az = 1.0 + ((bob_hh - 2 * bob_h + bob) / h ** 2) / 9.81
        sg = 0.0028 * math.sqrt(self.fs_imu / 2)              # °/s
        sa = 70e-6 * math.sqrt(self.fs_imu / 2)               # g
        d = np.column_stack([
            gz + self.gyro_bias[2] + self.rng.normal(0, sg, n),
            gx + self.gyro_bias[0] + self.rng.normal(0, sg, n),
            self.gyro_bias[1] + self.rng.normal(0, sg, n),
            az + self.accel_bias[2] + self.rng.normal(0, sa, n),
            np.sin(np.radians(pit)) + self.accel_bias[1] + self.rng.normal(0, sa, n),
            self.accel_bias[0] + self.rng.normal(0, sa, n),
        ]).astype(np.float32)
        return Packet("imu", t0, self.fs_imu, d)

    def _mics(self, t0: float, dt: float) -> Packet:
        fs = self.fs_mic
        n = int(round(dt * fs))
        t = t0 + np.arange(n) / fs
        env = self._envelope(t)
        # glottal source: pulse train at f0 with slow intonation, through two formant resonators
        f0 = 150 + 25 * np.sin(2 * math.pi * 0.7 * t)
        ph = self._audio_phase + np.cumsum(f0 / fs)
        self._audio_phase = float(ph[-1] % 1.0)
        src = (np.diff(np.floor(np.concatenate([[ph[0] - f0[0] / fs], ph]))) > 0).astype(float)
        vow = int(t0 * 4.2) % len(VOWELS)
        y = src
        for i, f in enumerate(VOWELS[vow]):
            r = 0.97
            b, a = [1 - r], [1, -2 * r * math.cos(2 * math.pi * f / fs), r * r]
            y, self._f_zi[i] = signal.lfilter(b, a, y, zi=self._f_zi[i])
        y = y / (np.std(y) + 1e-9) * env
        p_speech = 20e-6 * 10 ** (62 / 20) * (1.0 / PARTNER_DIST)      # ~62 dB SPL at 1 m conversational [A]
        if self.segment_at(t0).state == "WALKING":
            p_speech = 0.0
        s = np.concatenate([self._src_tail, y * p_speech])
        self._src_tail = s[-32:]
        yaw = self.head(t0 + dt / 2)[0]
        rel = math.radians(((0.0 - yaw) + 180) % 360 - 180)            # source azimuth in head frame (0 = ahead)
        u = np.array([math.sin(rel), math.cos(rel)])                    # x right, y forward
        out = np.empty((n, 5), np.float32)
        noise = self.rng.normal(0, 1, (5, n))
        noise, self._noise_zi = signal.lfilter(self._noise_b, self._noise_a, noise, axis=1, zi=self._noise_zi)
        noise = noise / (np.std(noise) + 1e-9) * 20e-6 * 10 ** (52 / 20)   # diffuse café noise ~52 dB SPL [A]
        base = np.arange(n) + 32
        for i, p in enumerate(MIC_POS):
            delay = -(p @ u) / C_SOUND * fs                             # samples (earlier for mics nearer the source)
            idx = base - 16 - delay
            i0 = np.floor(idx).astype(int)
            fr = idx - i0
            sig = s[i0] * (1 - fr) + s[np.minimum(i0 + 1, len(s) - 1)] * fr
            out[:, i] = (sig + noise[i]) / P_FS
        return Packet("mics", t0, fs, out)
