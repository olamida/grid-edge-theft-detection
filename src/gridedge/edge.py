"""Edge cost accounting: uplink bytes per meter per day for three reporting policies. Every constant is an ASSUMPTION
(stated in the README); change OVERHEAD_B to see how much of the 'saving' is only framing."""
from __future__ import annotations
import numpy as np
from .gen import SPD

OVERHEAD_B = 12          # assumed per-message framing: meter id, counter, header, auth tag (not a measured radio stack)
READING_B = 2            # uint16 Wh per 30-min reading
N_FEATURES = 8


def uplink_bytes_per_day(policy, act_bits=8, flag_rate_per_window=0.0, window_days=28, overhead=OVERHEAD_B):
    """policy: 'raw_each_reading' (one message per 30-min reading), 'raw_daily_batch' (one message/day of 48 readings),
    'daily_features' (one message/day of N_FEATURES values packed at act_bits), 'flags_only' (a 1-byte flag message only when the
    detector raises an alarm; flag_rate_per_window = expected alarms per meter per evaluation window)."""
    if policy == "raw_each_reading":
        return SPD * (overhead + READING_B)
    if policy == "raw_daily_batch":
        return overhead + SPD * READING_B
    if policy == "daily_features":
        return overhead + int(np.ceil(N_FEATURES * act_bits / 8))
    if policy == "flags_only":
        return (overhead + 1) * flag_rate_per_window / window_days
    raise ValueError(policy)


def feature_state_bytes():
    """Counted per-meter state the on-meter feature extractor would need (float32 each): baseline stats (weekday/weekend mean energy,
    night share, evening share, half-hour CV, daily CV, zero share = 7) + evaluation accumulators (energy sum, night, evening, sum,
    sum of squares, daily sums, zero count, current zero run, longest zero run, low-day count = 10) + today's 48 uint16 readings.
    Peer medians (5 values/day) arrive by downlink from the concentrator. Not measured on hardware."""
    return 4 * (7 + 10) + SPD * READING_B
