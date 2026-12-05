# 5. One engine, devices as profiles, modalities as plugins

**Decision.** A device is a YAML profile: sensors (modality, window, timeout, config), quantities (owner sensor and
feature), physics rules, condition states, allowed faults, engine options. Feature extraction is a plugin per modality
(vibration, pulse, audio, current, scalar, thermal image, camera, IMU, microphone array). Training, calibration and the
runtime engine are generic.

**Why.** The brief asks for a reusable engine, not a demo for one machine. Four very different devices (an industrial
pump, AR glasses, a real testbed's CSV logs, a live phone) run on the same code; adding a fifth is a profile, plus a
plugin only if its modality is new.
