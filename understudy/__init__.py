"""Understudy: a universal missing-sensor engine.

When a sensor fails, Understudy detects it, infers the missing quantities from the
sensors that still work (with a calibrated 90% interval), labels every value as
Observed or AI-inferred, and re-checks the sensor before trusting it again.
"""

__version__ = "0.1.0"
