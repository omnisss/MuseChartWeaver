"""v6.1 constrained decoder, shared by evaluation and inference.

Viterbi legality and duration bounds are representation guarantees, not proof of
learned playability. Raw head diagnostics are reported separately by evaluation.
"""
from __future__ import annotations

import math
from collections import defaultdict
import numpy as np
import torch

from .schema import (EVENT_BUNDLES, IBMS_IDS, IBMS_TO_SEMANTIC, GROUND_ONLY_IDS,
                     DURATION_TYPES, BOSS_ALLOWED, BOSS_PLAY_IDS, STATE_CONTROLS,
                     FORMATION_TYPES, GAMEPLAY_ROLES, realization_attributes)
from .gameplay_rules import sustain_blocks


def stabilize_boss_presence(path, *, frame_seconds, minimum_off_seconds,
                            minimum_active_seconds, earliest_entrance_seconds=0.0):
    """Remove short leave/re-enter and short visit islands from a legal path."""
    path = np.asarray(path, dtype=np.int64).copy()
    if not len(path):
        return path
    if earliest_entrance_seconds > 0:
        path[:min(len(path), int(math.ceil(earliest_entrance_seconds/frame_seconds)))] = 0
    for _ in range(3):
        active = path != 0
        changes = np.r_[0, np.flatnonzero(active[1:] != active[:-1]) + 1, len(path)]
        changed = False
        for start, end in zip(changes[:-1], changes[1:]):
            seconds = (end-start)*frame_seconds
            if not active[start] and start > 0 and end < len(path) and seconds < minimum_off_seconds:
                path[start:end] = path[start-1]
                changed = True
            elif active[start] and start > 0 and end < len(path) and seconds < minimum_active_seconds:
                path[start:end] = 0
                changed = True
        if not changed:
            break
    return path


def bundle_context_allowed(bundle, occupancy, frame, threshold):
    """Gate pickup doubles which only exist inside an already active hold."""
    if bundle not in ((1, 7), (7, 1), (7, 7)):
        return True
    note_lanes = [lane for lane, semantic_type in enumerate(bundle)
                  if semantic_type == 7]
    return all(occupancy[lane, 0, frame] >= threshold for lane in note_lanes)


def enforce_decoded_sustain_priority(events):
    """Keep decoded sustains intact and reject later conflicting gameplay.

    This pass uses the intervals that were actually decoded, rather than
    occupancy logits. If one side of a double is blocked, the legal side is
    retained as a normal single event.
    """
    timeline = defaultdict(list)
    for event in events:
        timeline[round(float(event["time"]), 6)].append(event)
    active = []
    output = []
    removed = degraded = 0
    for time, group in sorted(timeline.items()):
        active = [event for event in active
                  if time < float(event["time"])
                  + float(event.get("duration", 0.0)) - 1.0e-6]
        survivors = []
        for event in group:
            blocked = any(
                float(owner["time"]) + 1.0e-6 < time
                and sustain_blocks(
                    int(owner["semantic_type"]), int(owner["lane"]),
                    int(event["semantic_type"]), int(event["lane"]))
                for owner in active)
            if blocked:
                removed += 1
            else:
                survivors.append(event)
        if len(group) == 2 and len(survivors) == 1:
            event = survivors[0]
            event["is_double"] = False
            event["formation"] = "single"
            event["_locked_shared"] = False
            event["legality_degraded_from_double"] = True
            degraded += 1
        output.extend(survivors)
        active.extend(
            event for event in survivors
            if int(event.get("semantic_type", -1)) in DURATION_TYPES
            and float(event.get("duration", 0.0)) > 1.0e-6)
    return sorted(output, key=lambda event: (event["time"], event["lane"])), {
        "removed_conflicting_events": removed,
        "degraded_double_onsets": degraded,
    }


def compatible_codes(semantic_type, lane, state, *, allow_gemini=False,
                     allow_boss_end=True):
    result = []
    for code in IBMS_IDS:
        if IBMS_TO_SEMANTIC[code] != semantic_type:
            continue
        if lane == 1 and code in GROUND_ONLY_IDS:
            continue
        if code == "0E" and not allow_gemini:
            continue
        if code in BOSS_ALLOWED and state not in BOSS_ALLOWED[code]:
            continue
        if code == "17" and not allow_boss_end:
            continue
        result.append(code)
    return result


def realization_scores(probabilities, b, lane, frame, codes):
    """Score legal IDs by their applicable hierarchical attributes."""
    class_counts = {name: probabilities[name].shape[2]
                    for name in ("role", "size", "motion", "variant",
                                 "boss_subtype")}
    scores = []
    for code in codes:
        attributes = realization_attributes(code)
        role_score = None
        detail_scores = []
        for name, target in zip(
                ("role", "size", "motion", "variant", "boss_subtype"),
                attributes):
            if target >= 0:
                # Subtract each head's uniform prior so candidates with more
                # applicable attributes are not preferred or penalized merely
                # because their class counts differ.
                value = (float(probabilities[name][b, lane, target, frame])
                         + math.log(class_counts[name]))
                if name == "role":
                    role_score = value
                else:
                    detail_scores.append(value)
        # Role is a parent decision and must not be diluted merely because a
        # child branch has more attributes. Child evidence is averaged.
        score = 2.0 * (role_score or 0.0)
        if detail_scores:
            score += sum(detail_scores) / len(detail_scores)
        scores.append(score)
    return np.asarray(scores, dtype=np.float64)


def choose_realization(probabilities, b, lane, frame, codes):
    if not codes:
        raise ValueError("没有符合 semantic/lane/Boss state 的层级 IBMS 映射")
    scores = realization_scores(probabilities, b, lane, frame, codes)
    maximum = scores.max()
    index = int(np.flatnonzero(scores >= maximum - 1.0e-6)[0])
    shifted = np.exp(scores - scores.max())
    confidence = float(shifted[index] / shifted.sum())
    return codes[index], confidence


def boss_path(logits, transition_logits, boundary_logits, *, stride=10, initial_off=True):
    """Whole-sequence max-sum decode. No absolute-time entrance heuristic."""
    logits = torch.as_tensor(logits).float().log_softmax(0).numpy()
    trans = torch.as_tensor(transition_logits).float().log_softmax(1).numpy()
    boundary = torch.as_tensor(boundary_logits).float().sigmoid().numpy().reshape(-1)
    frames = logits.shape[-1]
    if not frames:
        return np.empty(0, np.int64)
    stride = max(1, int(stride))
    blocks = list(range(0, frames, stride))
    emission = np.stack([logits[:, i:i+stride].mean(1) for i in blocks])
    dp = emission[0].copy()
    if initial_off:
        dp[1:] = -1e9
    back = np.zeros((len(blocks), 4), np.int64)
    for i in range(1, len(blocks)):
        p = np.clip(boundary[blocks[i]:blocks[i]+stride].max(), 1e-5, 1-1e-5)
        edge = trans + np.where(np.eye(4, dtype=bool), math.log1p(-p), math.log(p))
        candidates = dp[:, None] + edge
        back[i] = candidates.argmax(0)
        dp = candidates.max(0) + emission[i]
    path = np.empty(len(blocks), np.int64)
    path[-1] = dp.argmax()
    for i in range(len(blocks)-1, 0, -1):
        path[i-1] = back[i, path[i]]
    return np.repeat(path, stride)[:frames]


@torch.no_grad()
def decode_batch(outputs, *, threshold, frame_seconds, vocabulary, minimum_gap=0.03,
                 max_duration=20.0, valid_frames=None, audio_durations=None,
                 initial_off=False, boss_state_stride=10,
                 occupancy_threshold=0.5, boss_minimum_off_seconds=0.0,
                 boss_minimum_active_seconds=0.0,
                 boss_earliest_entrance_seconds=0.0, **legacy):
    from .decoding import suppress_onsets
    if legacy:
        raise ValueError("v6.1 Boss 由规划状态序列解码，不再支持独立 boss_threshold")
    if not 0 < threshold < 1 or minimum_gap < 0 or max_duration <= 0 or frame_seconds <= 0:
        raise ValueError("无效的解码阈值、时间步长或时长范围")
    if (not 0 <= occupancy_threshold <= 1 or boss_minimum_off_seconds < 0
            or boss_minimum_active_seconds < 0
            or boss_earliest_entrance_seconds < 0):
        raise ValueError("无效的上下文占用或 Boss 时序约束")
    o = {k: v.detach().float().cpu() for k, v in outputs.items()}
    onset = o["onset_logits"].sigmoid().numpy()[:, 0]
    bundles = o["bundle_logits"].numpy()
    probabilities = {
        name: o[f"{name}_logits"].log_softmax(
            1 if name == "formation" else 2).numpy()
        for name in ("formation", "role", "size", "motion", "variant",
                     "boss_subtype")
    }
    ratios = o["duration_ratio_logits"].sigmoid().clamp_min(1e-6).numpy()
    # Same numerical safety cap as the training overrun loss, NOT the playable
    # max_duration: diagnostics must not hide the model's excessive durations.
    raw = o["duration_log"].clamp(0, 6).expm1().numpy()
    occupancy = o["occupancy_logits"].sigmoid().numpy()
    valid = valid_frames.detach().cpu().numpy()[:, 0] if valid_frames is not None else np.ones_like(onset)
    results = []
    for b, scores in enumerate(onset):
        count = int(np.count_nonzero(valid[b]))
        end = float(audio_durations[b]) if audio_durations is not None else max(0, (count-1)*frame_seconds)
        path = boss_path(o["boss_state_logits"][b, :, :count], o["boss_transition_logits"],
            o["boss_boundary_logits"][b, :, :count], stride=boss_state_stride, initial_off=initial_off)
        path = stabilize_boss_presence(path, frame_seconds=frame_seconds,
            minimum_off_seconds=boss_minimum_off_seconds,
            minimum_active_seconds=boss_minimum_active_seconds,
            earliest_entrance_seconds=(boss_earliest_entrance_seconds if initial_off else 0.0))
        padded = np.pad(scores, 2, constant_values=-np.inf)
        maxima = np.maximum.reduce([padded[i:i+len(scores)] for i in range(5)])
        frames = np.flatnonzero((scores >= threshold) & (scores == maxima) & (valid[b] > 0)
                                & (np.arange(len(scores))*frame_seconds < end))
        events, frame_choices = [], {}
        for frame in frames:
            state = int(path[frame])
            next_change = np.flatnonzero(path[frame+1:] != state)
            change_frame = frame+1+int(next_change[0]) if len(next_change) else None
            off_time = change_frame*frame_seconds if state == 1 and change_frame is not None and path[change_frame] == 0 else None
            possible = [i for i, bundle in enumerate(EVENT_BUNDLES)
                        if all(not typ or compatible_codes(
                            typ, lane, state,
                            allow_gemini=(bundle == (1, 1)),
                            allow_boss_end=(off_time is not None and
                                off_time-frame*frame_seconds <= max_duration))
                            for lane, typ in enumerate(bundle))
                        and bundle_context_allowed(bundle, occupancy[b], frame,
                                                   occupancy_threshold)]
            choice = possible[int(bundles[b, possible, frame].argmax())]
            bundle = EVENT_BUNDLES[choice]
            formation = FORMATION_TYPES[int(probabilities["formation"][b, :, frame].argmax())]
            locked_shared = False
            if bundle == (1, 1) and formation == "gemini":
                ids = (("0E", 1.0), ("0E", 1.0))
                locked_shared = True
            elif bundle == (1, 1) and formation != "boss":
                # Ordinary doubles are one event-level design copied to both
                # lanes. Half-Gemini and arbitrary mixed-ID pairs are impossible.
                shared = [code for code in compatible_codes(
                    1, 0, state, allow_gemini=False) if code not in BOSS_PLAY_IDS]
                shared_scores = (realization_scores(probabilities, b, 0, frame, shared)
                                 + realization_scores(probabilities, b, 1, frame, shared))
                maximum = shared_scores.max()
                index = int(np.flatnonzero(
                    shared_scores >= maximum - 1.0e-6)[0])
                shifted = np.exp(shared_scores - shared_scores.max())
                confidence = float(shifted[index] / shifted.sum())
                ids = ((shared[index], confidence), (shared[index], confidence))
                locked_shared = True
            else:
                ids = tuple(choose_realization(
                    probabilities, b, lane, frame,
                    compatible_codes(typ, lane, state, allow_gemini=False,
                        allow_boss_end=(off_time is not None and
                            off_time-frame*frame_seconds <= max_duration)))
                    if typ else (None, 0.0)
                    for lane, typ in enumerate(bundle))
            frame_choices[int(frame)] = {"formation": formation,
                                         "locked_shared": locked_shared}
            for lane, (typ, selected) in enumerate(zip(bundle, ids)):
                if not typ:
                    continue
                code, id_confidence = selected
                events.append({"time": round(frame*frame_seconds, 6), "lane": lane,
                    "semantic_type": typ, "ibms_id": code, "ibms_source": "hierarchical_model",
                    "confidence": float(scores[frame]), "ibms_confidence": id_confidence,
                    "duration": 0.0, "raw_duration": float(raw[b, lane, frame]) if typ in DURATION_TYPES else 0.0,
                    "duration_ratio": float(ratios[b, lane, frame]), "is_hold": typ in DURATION_TYPES,
                    "is_double": all(bundle), "boss_state": state, "formation": formation,
                    "_off_time": off_time, "_frame": int(frame),
                    "_locked_shared": locked_shared})
        events = suppress_onsets(events, minimum_gap)
        # Decode duration intent first. Later conflicting notes are removed or
        # degraded; they never shorten an accepted sustain.
        for event in events:
            bound = min(max_duration, max(0.0, end-event["time"]))
            if event["semantic_type"] in DURATION_TYPES:
                event["duration_bound"] = bound
                event["duration"] = min(
                    bound, max(0.0, float(event["raw_duration"])))
            event["_bound"] = (event["duration"]
                               if event["semantic_type"] in DURATION_TYPES
                               else bound)
            event["tick"] = event["time"]
        events, _legality_report = enforce_decoded_sustain_priority(events)
        # Final hierarchical ID search knows the next predicted same-lane onset. A 17
        # endpoint must coincide with a learned idle->off transition, not an
        # arbitrary shortened hold. Keep pre-constraint errors in diagnostics.
        groups = defaultdict(list)
        for e in events:
            groups[e["_frame"]].append(e)
        implicit_exits = set()
        for frame, group in groups.items():
            for event in group:
                off_time = event["_off_time"]
                fits = off_time is not None and off_time <= event["time"]+event["_bound"]+1e-6
                if event["_locked_shared"]:
                    raw_code = event["ibms_id"]
                else:
                    raw_codes = compatible_codes(
                        event["semantic_type"], event["lane"], event["boss_state"],
                        allow_gemini=False, allow_boss_end=True)
                    raw_code, _ = choose_realization(
                        probabilities, b, event["lane"], frame, raw_codes)
                    valid_codes = compatible_codes(
                        event["semantic_type"], event["lane"], event["boss_state"],
                        allow_gemini=False, allow_boss_end=fits)
                    event["ibms_id"], event["ibms_confidence"] = choose_realization(
                        probabilities, b, event["lane"], frame, valid_codes)
                event["raw_boss_end_conflict"] = bool(raw_code == "17" and not fits)
                if event["ibms_id"] == "17":
                    event["duration"] = event["_off_time"]-event["time"]
                    event["boss_end_conflict"] = False
                    implicit_exits.add(round(event["_off_time"], 6))
                for key in ("_off_time", "_frame", "_bound", "_locked_shared"):
                    del event[key]
        for frame in np.flatnonzero(np.diff(path) != 0) + 1:
            code = STATE_CONTROLS[(int(path[frame-1]), int(path[frame]))]
            time = round(frame*frame_seconds, 6)
            if time >= end or code == "1B" and time in implicit_exits:
                continue
            events.append({"time": time, "tick": time, "lane": -1, "semantic_type": 0,
                "ibms_id": code, "duration": 0.0, "confidence": float(o["boss_state_logits"][b, :, frame].softmax(0)[path[frame]]),
                "ibms_source": "model_state_transition"})
        results.append(sorted(events, key=lambda e: (e["time"], e["lane"])))
    return results
