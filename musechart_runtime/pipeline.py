"""v6.1 hierarchical planning, KEEP/DROP arrangement and constrained decode."""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
from tqdm import tqdm

from .context import song_context
from .decoding import decode_batch


STATIC_OUTPUTS = {
    "boss_transition_logits",
    "global_plan_logits", "global_boss_state_logits",
    "phrase_boundary_logits", "motif_embeddings", "pattern_logits",
    "predicted_pattern_embeddings", "predicted_pattern_logits",
}


@torch.inference_mode()
def predict_outputs(*, model, audio, difficulty, bpm, config, overlap_seconds,
                    device, progress=False, beat_offset=0.0, beat_known=False,
                    progress_callback=None, layout_orientation=0):
    data = config["data"]
    sample_rate = int(data["sample_rate"])
    hop = int(data["hop_length"])
    segment = int(round(float(data["segment_seconds"]) * sample_rate))
    overlap = int(round(overlap_seconds * sample_rate))
    if not len(audio) or not 0 <= overlap < segment or segment % hop:
        raise ValueError("音频不能为空；重叠范围无效或分块长度非整数帧")
    if not math.isfinite(bpm) or bpm < 0 or not math.isfinite(beat_offset):
        raise ValueError("BPM/beat offset 无效")
    stride = max(hop, ((segment - overlap) // hop) * hop)
    last = max(0, math.ceil((len(audio) - segment) / hop) * hop)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    edges = ([0] + [(left + segment + right) / 2
                    for left, right in zip(starts, starts[1:])]
             + [len(audio) + 1])
    amp = str(config["train"].get("amp", "bf16"))
    if device.type == "cuda" and amp == "bf16" and not torch.cuda.is_bf16_supported():
        amp = "fp16"
    result = {}
    covered = torch.zeros(len(audio) // hop + 1, dtype=torch.bool)
    structure = song_context(audio, sample_rate, bpm=bpm)
    global_audio = torch.from_numpy(
        structure["audio_context"])[None].to(device)
    structure_times = torch.from_numpy(
        structure["structure_times"])[None].to(device)
    structure_mask = torch.from_numpy(
        structure["structure_mask"])[None].to(device)
    structure_step = torch.tensor(
        [float(structure["structure_step"])],
        dtype=torch.float32, device=device)
    model.eval()
    iterator = tqdm(starts, desc=f"difficulty {difficulty}",
                    disable=not progress, leave=False)
    for chunk_index, start in enumerate(iterator):
        chunk = audio[start:start + segment]
        waveform = torch.from_numpy(np.ascontiguousarray(
            np.pad(chunk, (0, segment - len(chunk))))).unsqueeze(0).to(device)

        def tensor(value):
            return torch.tensor([value], dtype=torch.float32, device=device)

        autocast = (torch.autocast(
            "cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)
            if device.type == "cuda" and amp != "off"
            else contextlib.nullcontext())
        with autocast:
            outputs = model(
                waveform, torch.tensor([difficulty], device=device), tensor(bpm),
                segment_start=tensor(start / sample_rate),
                audio_duration=tensor(len(audio) / sample_rate),
                beat_offset=tensor(beat_offset),
                beat_known=tensor(float(beat_known and bpm > 0)),
                audio_context=global_audio,
                structure_times=structure_times,
                structure_mask=structure_mask,
                structure_step=structure_step,
                layout_orientation=torch.tensor(
                    [layout_orientation], device=device))
        indices = torch.arange(outputs["onset_logits"].shape[-1]) + start // hop
        owned = ((indices * hop >= edges[chunk_index])
                 & (indices * hop < edges[chunk_index + 1])
                 & (indices < len(covered)))
        local = torch.where(owned)[0]
        global_indices = indices[owned]
        covered[global_indices] = True
        for key, value in outputs.items():
            value = value.detach().float().cpu()
            if key in STATIC_OUTPUTS:
                result[key] = value
                continue
            if key not in result:
                result[key] = torch.zeros(
                    (*value.shape[:-1], len(covered)), dtype=torch.float32)
            result[key][..., global_indices] = value[..., local]
        if progress_callback is not None:
            progress_callback(chunk_index + 1, len(starts))
    if not covered.all():
        raise RuntimeError("分块拼接存在未覆盖帧")
    return result


def _candidate_frames(outputs, threshold, frame_seconds, audio_duration):
    scores = outputs["onset_logits"][0, 0].float().sigmoid().numpy()
    padded = np.pad(scores, 2, constant_values=-np.inf)
    maxima = np.maximum.reduce([
        padded[index:index + len(scores)] for index in range(5)])
    return np.flatnonzero(
        (scores >= threshold) & (scores == maxima)
        & (np.arange(len(scores)) * frame_seconds < audio_duration))


def event_window_bounds(event_count, maximum):
    """Return overlapping event windows and their non-overlapping owners."""
    if event_count < 0 or maximum < 2:
        raise ValueError("事件数不能为负，窗口至少包含 2 个事件")
    if event_count <= maximum:
        return [0], [0, event_count]
    overlap = max(2, maximum // 4)
    if overlap >= maximum:
        overlap = maximum - 1
    stride = maximum - overlap
    starts = list(range(0, event_count - maximum + 1, stride))
    final = event_count - maximum
    if starts[-1] != final:
        starts.append(final)
    edges = [0] + [
        (min(event_count, left + maximum) + right) // 2
        for left, right in zip(starts, starts[1:])
    ] + [event_count]
    return starts, edges


@torch.inference_mode()
def arrange_whole_song(model, outputs, *, config, threshold, audio_duration,
                       bpm, beat_offset, beat_known, layout_orientation,
                       device, progress_callback=None):
    """Run the event Transformer over predicted onset tokens before decode."""
    frame_seconds = (config["data"]["hop_length"]
                     / config["data"]["sample_rate"])
    proposal_threshold = float(config["train"].get(
        "candidate_proposal_threshold", 0.05))
    selected = _candidate_frames(
        outputs, proposal_threshold, frame_seconds, audio_duration)
    if (not len(selected) or "event_features" not in outputs
            or not hasattr(model, "arrange_event_features")):
        return outputs
    maximum = max(8, int(getattr(
        model, "event_transformer_max_tokens", 1024)))
    starts, edges = event_window_bounds(len(selected), maximum)
    feature_values = outputs["event_features"].to(device)
    sequence_bundle = torch.zeros(
        (1, outputs["bundle_logits"].shape[1], len(selected)))
    realization_keys = (
        "formation_logits", "role_logits", "size_logits", "motion_logits",
        "variant_logits", "boss_subtype_logits",
    )
    sequence_realization = {
        key: torch.zeros((*outputs[key].shape[:-1], len(selected)))
        for key in realization_keys
    }
    sequence_keep = torch.zeros((1, 1, len(selected)))

    def scalar(value):
        return torch.tensor([value], dtype=torch.float32, device=device)

    for chunk_index, start in enumerate(starts):
        end = min(len(selected), start + maximum)
        local_frames = torch.from_numpy(
            selected[start:end].astype(np.int64))[None].to(device)
        mask = torch.ones_like(local_frames, dtype=torch.bool)
        arranged = model.arrange_event_features(
            feature_values, local_frames, mask,
            bpm=scalar(bpm), segment_start=scalar(0.0),
            audio_duration=scalar(audio_duration),
            beat_offset=scalar(beat_offset),
            beat_known=scalar(float(beat_known and bpm > 0)))
        owned_start, owned_end = edges[chunk_index], edges[chunk_index + 1]
        source_start, source_end = owned_start - start, owned_end - start
        sequence_bundle[..., owned_start:owned_end] = arranged[
            "sequence_bundle_logits"][..., source_start:source_end].float().cpu()
        for key in realization_keys:
            sequence_realization[key][..., owned_start:owned_end] = arranged[
                f"sequence_{key}"][..., source_start:source_end].float().cpu()
        sequence_keep[..., owned_start:owned_end] = arranged[
            "sequence_keep_logits"][..., source_start:source_end].float().cpu()
        if progress_callback is not None:
            progress_callback(chunk_index + 1, len(starts))
    refined = dict(outputs)
    refined["bundle_logits"] = outputs["bundle_logits"].clone()
    for key in realization_keys:
        refined[key] = outputs[key].clone()
    keep_logits = outputs["onset_logits"].new_full(
        outputs["onset_logits"].shape, -20.0)
    frame_indices = torch.from_numpy(selected.astype(np.int64))
    refined["bundle_logits"][0, :, frame_indices] = sequence_bundle[0]
    for key in realization_keys:
        refined[key][0].index_copy_(
            -1, frame_indices, sequence_realization[key][0])
    keep_logits[0, :, frame_indices] = sequence_keep[0]
    proposal = outputs["onset_logits"]
    combined = (proposal.float().sigmoid()
                * keep_logits.float().sigmoid()).clamp(1e-7, 1 - 1e-7)
    refined["proposal_onset_logits"] = proposal
    refined["keep_logits"] = keep_logits
    refined["onset_logits"] = torch.logit(combined).to(proposal.dtype)
    refined["arranged_event_count"] = torch.tensor(len(selected))
    refined["layout_orientation"] = torch.tensor(int(layout_orientation))
    return refined


def decode_song(outputs, *, model, config, vocabulary, threshold,
                audio_duration, bpm=0.0, beat_offset=0.0,
                beat_known=False, layout_orientation=0, device=None,
                max_duration=None, arrangement_progress_callback=None):
    train = config["train"]
    device = device or next(model.parameters()).device
    arranged = arrange_whole_song(
        model, outputs, config=config, threshold=threshold,
        audio_duration=audio_duration, bpm=bpm, beat_offset=beat_offset,
        beat_known=beat_known, layout_orientation=layout_orientation,
        device=device, progress_callback=arrangement_progress_callback)
    return decode_batch(
        arranged, threshold=threshold,
        frame_seconds=config["data"]["hop_length"] / config["data"]["sample_rate"],
        vocabulary=vocabulary,
        minimum_gap=float(train["minimum_gap_seconds"]),
        max_duration=float(max_duration if max_duration is not None
                           else train["max_duration_seconds"]),
        audio_durations=[audio_duration], initial_off=True,
        boss_state_stride=int(train.get("boss_state_stride", 10)),
        occupancy_threshold=float(train.get("occupancy_threshold", .5)),
        boss_minimum_off_seconds=float(train.get("boss_minimum_off_seconds", 0.0)),
        boss_minimum_active_seconds=float(train.get("boss_minimum_active_seconds", 0.0)),
        boss_earliest_entrance_seconds=float(train.get("boss_earliest_entrance_seconds", 0.0)))[0]


def predict_difficulty(*, model, audio, difficulty, bpm, vocabulary, config,
                       threshold, overlap_seconds, max_duration, device,
                       progress=True, beat_offset=0.0, beat_known=False,
                       progress_callback=None, layout_orientation=0,
                       arrangement_progress_callback=None):
    outputs = predict_outputs(
        model=model, audio=audio, difficulty=difficulty, bpm=bpm, config=config,
        overlap_seconds=overlap_seconds, device=device, progress=progress,
        beat_offset=beat_offset, beat_known=beat_known,
        progress_callback=progress_callback,
        layout_orientation=layout_orientation)
    return decode_song(
        outputs, model=model, config=config, vocabulary=vocabulary,
        threshold=threshold,
        audio_duration=len(audio) / config["data"]["sample_rate"],
        bpm=bpm, beat_offset=beat_offset, beat_known=beat_known,
        layout_orientation=layout_orientation, device=device,
        max_duration=max_duration,
        arrangement_progress_callback=arrangement_progress_callback)
