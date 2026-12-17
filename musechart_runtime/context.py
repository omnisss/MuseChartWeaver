"""Beat-aware whole-song audio, phrase and VQ-pattern targets for v6.1."""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

from .schema import (
    AUDIO_CONTEXT_CHANNELS, BOSS_PLAY_IDS, GLOBAL_CONTEXT_BINS, IBMS_IDS,
    LAYOUT_PLAN_CHANNELS, PATTERN_FEATURE_DIM, PATTERN_ROLE_CHANNELS,
    PATTERN_SUBDIVISIONS, PHRASE_PLAN_CHANNELS,
)

CONTEXT_BINS = GLOBAL_CONTEXT_BINS
CONTEXT_CHANNELS = AUDIO_CONTEXT_CHANNELS


def structure_grid(audio_duration: float, bpm: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a padded bar-like grid shared by audio and chart targets."""
    duration = max(1.0e-3, float(audio_duration))
    bar_seconds = 240.0 / float(bpm) if math.isfinite(bpm) and bpm > 0 else 2.0
    step = max(bar_seconds, duration / CONTEXT_BINS)
    count = min(CONTEXT_BINS, max(1, int(math.ceil(duration / step))))
    times = np.zeros(CONTEXT_BINS, np.float32)
    times[:count] = (np.arange(count, dtype=np.float32) + .5) * step
    times[:count] = np.minimum(times[:count], duration)
    mask = np.zeros(CONTEXT_BINS, np.float32)
    mask[:count] = 1.0
    return times, mask, float(step)


def _frame_features(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Compact timbre/rhythm features at 50 ms resolution."""
    size = max(128, int(round(sample_rate * .05)))
    frames = max(1, int(math.ceil(len(audio) / size)))
    chunks = np.pad(audio, (0, frames * size - len(audio))).reshape(frames, size)
    window = np.hanning(size).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(chunks * window, axis=1)).astype(np.float32)
    frequencies = np.fft.rfftfreq(size, 1 / sample_rate)
    edges = np.geomspace(30.0, max(31.0, sample_rate / 2), 13)
    features = np.zeros((AUDIO_CONTEXT_CHANNELS, frames), np.float32)
    rms = np.sqrt(np.mean(chunks ** 2, axis=1) + 1e-9)
    features[0] = np.log1p(100 * rms)
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:]), 1):
        band = (frequencies >= low) & (frequencies < high)
        if np.any(band):
            features[index] = np.log1p(spectrum[:, band].mean(1))
    features[13, 1:] = np.maximum(0, np.diff(features[1:13], axis=1)).mean(0)
    total = spectrum.sum(1) + 1e-6
    features[14] = (spectrum * frequencies[None]).sum(1) / total / max(1.0, sample_rate / 2)
    features[15] = np.mean(np.abs(np.diff(np.signbit(chunks), axis=1)), axis=1)
    features[16] = np.max(np.abs(chunks), axis=1) / (rms + 1e-4)
    centers = (np.arange(frames, dtype=np.float64) + .5) * size / sample_rate
    return features, centers


def song_context(audio, sample_rate: int, bpm: float = 0.0) -> dict[str, np.ndarray | float]:
    """Create cached bar-level audio tokens and automatic phrase boundaries."""
    audio = np.asarray(audio, dtype=np.float32)
    duration = len(audio) / max(1, sample_rate)
    times, mask, step = structure_grid(duration, bpm)
    fine, centers = _frame_features(audio, sample_rate)
    result = np.zeros((AUDIO_CONTEXT_CHANNELS, CONTEXT_BINS), np.float32)
    count = int(mask.sum())
    for token in range(count):
        left, right = token * step, min(duration + 1e-7, (token + 1) * step)
        selected = (centers >= left) & (centers < right)
        if not np.any(selected):
            selected[np.argmin(np.abs(centers - times[token]))] = True
        result[:, token] = fine[:, selected].mean(1)
    valid = result[:, :count]
    result[:, :count] = ((valid - valid.mean(1, keepdims=True))
                         / np.maximum(valid.std(1, keepdims=True), .05))
    result = np.clip(result, -5, 5).astype(np.float32)
    novelty = np.zeros(CONTEXT_BINS, np.float32)
    novelty[0] = 1.0
    if count > 1:
        normalized = valid.T / np.maximum(np.linalg.norm(valid.T, axis=1, keepdims=True), 1e-6)
        change = 1 - np.sum(normalized[1:] * normalized[:-1], axis=1)
        energy = np.abs(np.diff(valid[0]))
        raw = np.maximum(0, change) + .25 * energy
        scale = max(1e-6, float(np.quantile(raw, .9)))
        novelty[1:count] = np.clip(raw / scale, 0, 1)
    return {
        "audio_context": result,
        "structure_times": times,
        "structure_mask": mask,
        "structure_step": np.float32(step),
        "phrase_boundary": novelty,
    }


def chart_plan_context(times, lanes, semantic_types, ibms_indices,
                       bundle_indices, state_times, state_values, state_valid,
                       audio_duration, *, structure_times=None,
                       structure_mask=None, structure_step=None):
    """Build Phrase Plan, VQ pattern and Boss targets on the audio grid."""
    duration = max(1.0e-6, float(audio_duration))
    if structure_times is None or structure_mask is None or structure_step is None:
        structure_times, structure_mask, structure_step = structure_grid(duration, 0.0)
    structure_times = np.asarray(structure_times, dtype=np.float32)
    structure_mask = np.asarray(structure_mask, dtype=np.float32)
    step = float(structure_step)
    count = int(structure_mask.sum())
    times = np.asarray(times, dtype=np.float64)
    lanes = np.asarray(lanes, dtype=np.int16)
    semantic_types = np.asarray(semantic_types, dtype=np.int16)
    ibms_indices = np.asarray(ibms_indices, dtype=np.int16)
    bundle_indices = np.asarray(bundle_indices, dtype=np.int16)
    sources = np.zeros((len(PHRASE_PLAN_CHANNELS), CONTEXT_BINS), np.float32)
    pattern = np.zeros((len(PATTERN_ROLE_CHANNELS), PATTERN_SUBDIVISIONS,
                        CONTEXT_BINS), np.float32)
    groups: dict[float, list[int]] = defaultdict(list)
    for index, time in enumerate(times):
        if bundle_indices[index] >= 0:
            groups[round(float(time), 6)].append(index)
    boss_ids = {IBMS_IDS.index(code) for code in BOSS_PLAY_IDS}
    token_onsets: dict[int, list[tuple[float, list[int]]]] = defaultdict(list)
    for time, indices in groups.items():
        token = min(max(0, int(time / step)), max(0, count - 1))
        token_onsets[token].append((time, indices))
        subdivision = min(PATTERN_SUBDIVISIONS - 1, max(
            0, int((time - token * step) / step * PATTERN_SUBDIVISIONS)))
        lane_set = {int(lanes[index]) for index in indices}
        pattern[0, subdivision, token] = float(0 in lane_set)
        pattern[1, subdivision, token] = float(1 in lane_set)
        pattern[2, subdivision, token] = float(lane_set == {0, 1})
        types = {int(semantic_types[index]) for index in indices}
        pattern[3, subdivision, token] = float(bool(types & {1, 4, 5, 8}))
        pattern[4, subdivision, token] = float(2 in types)
        pattern[5, subdivision, token] = float(bool(types & {3, 8}))
        pattern[6, subdivision, token] = float(bool(types & {6, 7}))
    for token, onsets in token_onsets.items():
        onsets.sort()
        event_total = sum(len(indices) for _, indices in onsets)
        lane_counts = [sum(int(lanes[i]) == lane for _, indices in onsets for i in indices)
                       for lane in (0, 1)]
        sources[0, token] = lane_counts[0] / max(1, event_total)
        sources[1, token] = lane_counts[1] / max(1, event_total)
        sources[2, token] = sum(len({int(lanes[i]) for i in indices}) == 2
                                for _, indices in onsets) / len(onsets)
        flat = [i for _, indices in onsets for i in indices]
        for semantic_type in range(1, 9):
            sources[2 + semantic_type, token] = sum(
                int(semantic_types[i]) == semantic_type for i in flat) / max(1, event_total)
        sources[len(LAYOUT_PLAN_CHANNELS) - 1, token] = sum(
            int(ibms_indices[i]) in boss_ids for i in flat) / max(1, event_total)
        occupied = np.any(pattern[:, :, token] > 0, axis=0)
        action = np.any(pattern[[3, 4, 5], :, token] > 0, axis=0)
        sources[len(LAYOUT_PLAN_CHANNELS), token] = occupied.mean()
        sources[len(LAYOUT_PLAN_CHANNELS) + 1, token] = action.mean()
        singles = [next(iter({int(lanes[i]) for i in indices}))
                   for _, indices in onsets if len({int(lanes[i]) for i in indices}) == 1]
        sources[len(LAYOUT_PLAN_CHANNELS) + 2, token] = (
            sum(a != b for a, b in zip(singles, singles[1:])) / max(1, len(singles) - 1))
        active_roles = pattern[:, :, token].sum(0)
        sources[len(LAYOUT_PLAN_CHANNELS) + 3, token] = min(
            1.0, (np.count_nonzero(active_roles) + .25 * np.count_nonzero(pattern[:, :, token]))
            / (PATTERN_SUBDIVISIONS * 1.75))
    width = max(1, int(round(4.0 / step)))
    kernel = np.ones(width, np.float32)
    offset = (width - 1) // 2
    active = np.asarray([float(i in token_onsets) for i in range(CONTEXT_BINS)], np.float32)
    denominator = np.maximum(1.0, np.convolve(active, kernel, mode="full")[
        offset:offset + CONTEXT_BINS])
    plan = np.stack([np.convolve(row, kernel, mode="full")[
        offset:offset + CONTEXT_BINS] / denominator for row in sources]).astype(np.float32)
    plan *= structure_mask[None]
    pattern = pattern.reshape(PATTERN_FEATURE_DIM, CONTEXT_BINS)
    pattern *= structure_mask[None]
    absolute = structure_times.astype(np.float64)
    state_position = np.searchsorted(np.asarray(state_times, dtype=np.float64), absolute,
                                     side="right") - 1
    state_position = np.maximum(0, state_position)
    states = np.asarray(state_values, dtype=np.int64)[state_position]
    state_mask = np.asarray(state_valid, dtype=np.float32)[state_position] * structure_mask
    # Global Boss supervision is intentionally coarse: remove one-token state
    # islands while the frame-level boundary head retains exact transitions.
    coarse_states = states.copy()
    for token in range(count):
        left, right = max(0, token - 1), min(count, token + 2)
        usable = state_mask[left:right] > 0
        if usable.any():
            votes = np.bincount(states[left:right][usable], minlength=4)
            maximum = votes.max()
            winners = np.flatnonzero(votes == maximum)
            coarse_states[token] = (states[token] if states[token] in winners
                                    else int(winners[0]))
    return (plan, pattern.astype(np.float32), coarse_states.astype(np.int64),
            state_mask.astype(np.float32))
