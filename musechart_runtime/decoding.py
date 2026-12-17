"""The same semantic decoder is used for validation and full-song inference."""
from __future__ import annotations

import math
from bisect import bisect_left, insort

import numpy as np
import torch

from .schema import (DURATION_TYPES, LANE_PATTERNS, SEMANTIC_TYPES, IBMS_IDS,
                     IBMS_TO_SEMANTIC, BOSS_CONTROL_IDS, GROUND_ONLY_IDS)


def suppress_onsets(events: list[dict], minimum_gap: float) -> list[dict]:
    """NMS over time groups, preserving a predicted double as a single group."""
    controls = [e for e in events if e.get("semantic_type") == 0]
    groups: dict[float, list[dict]] = {}
    for event in events:
        if event.get("semantic_type") == 0:
            continue
        groups.setdefault(float(event["time"]), []).append(event)
    selected, times = [], []
    for time, group in sorted(groups.items(), key=lambda x: (-max(e["confidence"] for e in x[1]), x[0])):
        i = bisect_left(times, time)
        if (i and time - times[i - 1] < minimum_gap - 1e-8) or (i < len(times) and times[i] - time < minimum_gap - 1e-8):
            continue
        insort(times, time)
        by_lane = {}
        for event in sorted(group, key=lambda x: -x["confidence"]):
            by_lane.setdefault(event["lane"], dict(event))
        for event in by_lane.values():
            event["is_double"] = len(by_lane) == 2
            selected.append(event)
    # Independent control streams never suppress gameplay, or another control ID.
    for code in BOSS_CONTROL_IDS:
        control_times = []
        for event in sorted((e for e in controls if e["ibms_id"] == code), key=lambda e: (-e["confidence"], e["time"])):
            t = float(event["time"])
            i = bisect_left(control_times, t)
            if (i and t - control_times[i - 1] < minimum_gap - 1e-8) or (i < len(control_times) and control_times[i] - t < minimum_gap - 1e-8):
                continue
            if t in control_times:
                continue
            insort(control_times, t)
            selected.append(dict(event))
    return sorted(selected, key=lambda x: (x["time"], x["lane"]))


from .structured_decoding import decode_batch

def targets_to_events(targets: dict, frame_seconds: float) -> list[list[dict]]:
    counts = targets["expected_events"].detach().cpu().numpy()
    durations = targets["expected_duration"].detach().cpu().numpy()
    result = []
    for b in range(len(counts)):
        events = []
        fine = targets["expected_ibms"][b].detach().cpu().numpy()
        residual = counts[b].copy()
        for lane, ci, frame in np.argwhere(fine > 0):
            code = IBMS_IDS[int(ci)]
            sem = SEMANTIC_TYPES.index(IBMS_TO_SEMANTIC[code])
            for _ in range(int(fine[lane, ci, frame])):
                events.append({"time": round(int(frame) * frame_seconds, 6), "lane": int(lane),
                               "semantic_type": SEMANTIC_TYPES[sem], "ibms_id": code,
                               "duration": float(durations[b, lane, sem, frame])})
                residual[lane, sem, frame] -= 1
        for lane, sem, frame in np.argwhere(residual > 0):
            for _ in range(int(residual[lane, sem, frame])):
                events.append({"time": round(int(frame) * frame_seconds, 6), "lane": int(lane),
                    "semantic_type": SEMANTIC_TYPES[int(sem)],
                    "duration": float(durations[b, lane, sem, frame])})
        boss = targets["expected_boss"][b].detach().cpu().numpy()
        for ci, frame in np.argwhere(boss > 0):
            for _ in range(int(boss[ci, frame])):
                events.append({"time": round(int(frame) * frame_seconds, 6), "lane": -1,
                               "semantic_type": 0, "ibms_id": BOSS_CONTROL_IDS[int(ci)], "duration": 0.0})
        result.append(events)
    return result
