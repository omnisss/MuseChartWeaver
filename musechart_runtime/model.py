"""Phrase planner, EMA-VQ pattern arranger and event decoder for v6.1."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .audio import LogMelSpectrogram
from .schema import (EVENT_BUNDLES,
                     AUDIO_CONTEXT_CHANNELS, LAYOUT_PLAN_CHANNELS,
                     PATTERN_FEATURE_DIM, PATTERN_ROLE_CHANNELS,
                     PATTERN_SUBDIVISIONS, PHRASE_PLAN_CHANNELS,
                     SEMANTIC_TYPES, STATE_CONTROLS, FORMATION_TYPES,
                     GAMEPLAY_ROLES, ENEMY_SIZES, ENEMY_MOTIONS,
                     ENEMY_VARIANTS, BOSS_SUBTYPES)


def sinusoidal_positions(length: int, channels: int, *, device,
                         dtype) -> torch.Tensor:
    """Return deterministic positional features without a fixed song limit."""
    if length <= 0:
        return torch.zeros((0, channels), device=device, dtype=dtype)
    half = max(1, channels // 2)
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    scale = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half - 1)))
    angles = position * scale[None]
    values = torch.cat((angles.sin(), angles.cos()), dim=1)[:, :channels]
    if values.shape[1] < channels:
        values = nn.functional.pad(values, (0, channels - values.shape[1]))
    return values.to(dtype=dtype)


def transformer_encoder(d_model: int, heads: int, layers: int,
                        multiplier: int, dropout: float) -> nn.Module:
    if d_model % heads:
        raise ValueError("d_model 必须能被 Transformer heads 整除")
    if layers <= 0 or heads <= 0 or multiplier <= 0:
        raise ValueError("Transformer 层数、heads 和 FF multiplier 必须为正")
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=heads,
        dim_feedforward=d_model * multiplier,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, num_layers=layers, enable_nested_tensor=False)


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size=5, padding=2 * dilation,
            dilation=dilation, groups=channels)
        self.expand = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.contract = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.full((1, channels, 1), 0.1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.norm(values)
        residual = self.depthwise(residual)
        residual = nn.functional.glu(self.expand(residual), dim=1)
        residual = self.contract(self.dropout(residual))
        return values + self.scale * residual


class MuseChartModel(nn.Module):
    def __init__(self, *, sample_rate: int, hop_length: int,
                 config: dict[str, Any]) -> None:
        super().__init__()
        d_model = int(config["d_model"])
        dropout = float(config["dropout"])
        self.frame_seconds = hop_length / sample_rate
        self.event_transformer_max_tokens = int(
            config.get("event_transformer_max_tokens", 1024))
        self.training_candidate_negative_ratio = float(
            config.get("training_candidate_negative_ratio", 1.0))
        self.training_candidate_min_negatives = int(
            config.get("training_candidate_min_negatives", 24))
        self.training_candidate_max_tokens = int(
            config.get("training_candidate_max_tokens", 512))
        self.candidate_match_frames = int(config.get("candidate_match_frames", 5))
        self.features = LogMelSpectrogram(
            sample_rate=sample_rate,
            n_fft=int(config["n_fft"]),
            hop_length=hop_length,
            n_mels=int(config["n_mels"]),
            f_min=float(config["f_min"]),
            f_max=float(config["f_max"]),
        )
        self.input_projection = nn.Sequential(
            nn.Conv1d(int(config["n_mels"]), d_model, 5, padding=2),
            nn.GELU(), nn.Dropout(dropout))
        self.difficulty_embedding = nn.Embedding(
            int(config.get("max_difficulty", 8)) + 2, d_model)
        self.layout_orientation_embedding = nn.Embedding(2, d_model)
        self.bpm_projection = nn.Sequential(
            nn.Linear(2, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.position_projection = nn.Conv1d(10, d_model, 1)

        heads = int(config.get("global_transformer_heads", 8))
        layers = int(config.get("global_transformer_layers", 3))
        multiplier = int(config.get("transformer_ff_multiplier", 3))
        self.song_input_projection = nn.Linear(AUDIO_CONTEXT_CHANNELS, d_model)
        self.song_transformer = transformer_encoder(
            d_model, heads, layers, multiplier, dropout)
        self.song_norm = nn.LayerNorm(d_model)
        self.global_plan_head = nn.Linear(d_model, len(PHRASE_PLAN_CHANNELS))
        self.global_boss_state_head = nn.Linear(d_model, 4)
        pattern_codes = int(config.get("pattern_codebook_size", 64))
        pattern_dim = int(config.get("pattern_latent_dim", 64))
        motif_dim = int(config.get("motif_dim", 64))
        if pattern_codes < 8 or pattern_dim < 8 or motif_dim < 8:
            raise ValueError("VQ Pattern 码本和隐空间过小")
        self.pattern_codebook_size = pattern_codes
        self.pattern_latent_dim = pattern_dim
        self.pattern_encoder = nn.Sequential(
            nn.Conv1d(PATTERN_FEATURE_DIM, d_model, 1), nn.GELU(),
            nn.Conv1d(d_model, pattern_dim, 1))
        self.pattern_codebook = nn.Embedding(pattern_codes, pattern_dim)
        self.pattern_codebook.weight.requires_grad_(False)
        self.pattern_decoder = nn.Sequential(
            nn.Conv1d(pattern_dim, d_model, 1), nn.GELU(),
            nn.Conv1d(d_model, PATTERN_FEATURE_DIM, 1))
        self.pattern_predictor = nn.Linear(d_model, pattern_codes)
        self.phrase_boundary_head = nn.Linear(d_model, 1)
        self.motif_head = nn.Linear(d_model, motif_dim)
        self.motif_context_projection = nn.Linear(motif_dim, d_model)
        self.phrase_context_projection = nn.Linear(1, d_model)
        nn.init.uniform_(self.pattern_codebook.weight,
                         -1 / pattern_codes, 1 / pattern_codes)
        role_weights = list(config.get("pattern_role_weights",
            (.60, .65, 1.25, .50, 1.50, 1.25, 1.45)))
        if (len(role_weights) != len(PATTERN_ROLE_CHANNELS)
                or any(not math.isfinite(float(value)) or float(value) <= 0
                       for value in role_weights)):
            raise ValueError("pattern_role_weights 必须为 7 个正数")
        self.register_buffer("pattern_feature_scale", torch.tensor(
            role_weights, dtype=torch.float32).repeat_interleave(
                PATTERN_SUBDIVISIONS)[:, None])
        self.vq_ema_decay = float(config.get("vq_ema_decay", .99))
        self.vq_ema_epsilon = float(config.get("vq_ema_epsilon", 1.0e-5))
        self.vq_soft_temperature = float(config.get("vq_soft_temperature", .25))
        self.vq_kmeans_init_batches = int(config.get(
            "vq_kmeans_init_batches", 100))
        self.vq_kmeans_iterations = int(config.get("vq_kmeans_iterations", 12))
        self.vq_dead_code_patience = int(config.get(
            "vq_dead_code_patience", 200))
        init_sample_capacity = int(config.get("vq_kmeans_samples", 8192))
        if (not 0 < self.vq_ema_decay < 1 or self.vq_ema_epsilon <= 0
                or self.vq_soft_temperature <= 0
                or self.vq_kmeans_init_batches <= 0
                or self.vq_kmeans_iterations <= 0
                or self.vq_dead_code_patience <= 0
                or init_sample_capacity <= 0):
            raise ValueError("EMA-VQ 配置无效")
        self.register_buffer("vq_ema_cluster_size", torch.zeros(pattern_codes))
        self.register_buffer("vq_ema_embed_sum", torch.zeros(
            pattern_codes, pattern_dim))
        self.register_buffer("vq_dead_steps", torch.zeros(
            pattern_codes, dtype=torch.long))
        self.register_buffer("vq_initialized", torch.tensor(False))
        self.register_buffer("vq_init_batches_seen", torch.zeros(
            (), dtype=torch.long))
        self.register_buffer("vq_init_sample_count", torch.zeros(
            (), dtype=torch.long))
        self.register_buffer("vq_init_samples", torch.zeros(
            init_sample_capacity, pattern_dim))
        self.register_buffer("vq_reinitializations", torch.zeros(
            (), dtype=torch.long))
        bundle_roles = []
        for low, high in EVENT_BUNDLES:
            types = {value for value in (low, high) if value}
            bundle_roles.append((
                float(bool(low)), float(bool(high)), float(bool(low and high)),
                float(bool(types & {1, 4, 5, 8})), float(2 in types),
                float(bool(types & {3, 8})), float(bool(types & {6, 7})),
            ))
        self.register_buffer("bundle_pattern_roles", torch.tensor(
            bundle_roles, dtype=torch.float32))
        self.global_context_projection = nn.Conv1d(d_model, d_model, 1)
        self.global_plan_projection = nn.Sequential(
            nn.Conv1d(len(PHRASE_PLAN_CHANNELS), d_model, 1), nn.Tanh())
        self.global_pattern_projection = nn.Sequential(
            nn.Conv1d(pattern_dim, d_model, 1), nn.Tanh())
        self.global_boss_projection = nn.Sequential(
            nn.Conv1d(4, d_model, 1), nn.Tanh())

        dilations = [2 ** (index % 5)
                     for index in range(int(config["conv_layers"]))]
        self.temporal_blocks = nn.ModuleList(
            TemporalResidualBlock(d_model, dilation, dropout)
            for dilation in dilations)
        gru_hidden = int(config["gru_hidden"])
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=int(config["gru_layers"]),
            dropout=dropout if int(config["gru_layers"]) > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.gru_projection = nn.Linear(gru_hidden * 2, d_model)
        self.output_norm = nn.GroupNorm(1, d_model)

        event_heads = int(config.get("event_transformer_heads", heads))
        event_layers = int(config.get("event_transformer_layers", 3))
        self.event_time_projection = nn.Sequential(
            nn.Linear(6, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.event_transformer = transformer_encoder(
            d_model, event_heads, event_layers, multiplier, dropout)
        self.event_norm = nn.LayerNorm(d_model)
        self.event_keep_head = nn.Linear(d_model, 1)
        self.lane_transition_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(),
            nn.Linear(d_model, 9))

        self.layout_plan_head = nn.Conv1d(
            d_model, len(LAYOUT_PLAN_CHANNELS), 1)
        self.layout_context_projection = nn.Sequential(
            nn.Conv1d(len(LAYOUT_PLAN_CHANNELS), d_model, 1), nn.Tanh())
        self.bundle_head = nn.Conv1d(d_model, len(EVENT_BUNDLES), 1)
        self.bundle_context_projection = nn.Sequential(
            nn.Conv1d(len(EVENT_BUNDLES), d_model, 1), nn.Tanh())
        self.attribute_gradient_scale = float(config.get(
            "attribute_gradient_scale", .10))
        if not 0 <= self.attribute_gradient_scale <= 1:
            raise ValueError("attribute_gradient_scale 必须位于 [0,1]")
        self.formation_head = nn.Conv1d(d_model, len(FORMATION_TYPES), 1)
        self.role_head = nn.Conv1d(d_model, 2 * len(GAMEPLAY_ROLES), 1)
        self.size_head = nn.Conv1d(d_model, 2 * len(ENEMY_SIZES), 1)
        self.motion_head = nn.Conv1d(d_model, 2 * len(ENEMY_MOTIONS), 1)
        self.variant_head = nn.Conv1d(d_model, 2 * len(ENEMY_VARIANTS), 1)
        self.boss_subtype_head = nn.Conv1d(d_model, 2 * len(BOSS_SUBTYPES), 1)
        self.duration_ratio_head = nn.Conv1d(d_model, 2, 1)
        self.occupancy_head = nn.Conv1d(d_model, 4, 1)
        self.density_head = nn.Conv1d(d_model, 1, 1)
        self.boss_local_residual_head = nn.Conv1d(d_model, 4, 1)
        # The global plan is the master prediction.  The local branch starts
        # as a no-op and learns only boundary-scale corrections.
        nn.init.zeros_(self.boss_local_residual_head.weight)
        nn.init.zeros_(self.boss_local_residual_head.bias)
        self.boss_local_residual_scale = float(config.get(
            "boss_local_residual_scale", .35))
        self.boss_local_boundary_seconds = float(config.get(
            "boss_local_boundary_seconds", .50))
        if self.boss_local_boundary_seconds <= 0:
            raise ValueError("boss_local_boundary_seconds 必须大于 0")
        self.boss_local_boundary_radius = max(
            1, int(round(self.boss_local_boundary_seconds
                         / self.frame_seconds)))
        self.boss_boundary_head = nn.Conv1d(d_model, 1, 1)
        allowed = torch.eye(4, dtype=torch.bool)
        for left, right in STATE_CONTROLS:
            allowed[left, right] = True
        self.register_buffer("allowed_transitions", allowed)
        fixed_transitions = torch.full((4, 4), -1.0e4)
        fixed_transitions[allowed] = -0.5
        fixed_transitions.fill_diagonal_(0.0)
        self.register_buffer("boss_transition_logits", fixed_transitions)
        self.onset_head = nn.Conv1d(d_model, 1, 1)
        self.lane_head = nn.Conv1d(d_model, 3, 1)
        self.semantic_head = nn.Conv1d(
            d_model, 2 * len(SEMANTIC_TYPES), 1)
        self.hold_head = nn.Conv1d(d_model, 2, 1)
        self.duration_head = nn.Conv1d(d_model, 2, 1)

        nn.init.constant_(self.onset_head.bias, -4.0)
        nn.init.zeros_(self.duration_head.bias)
        nn.init.constant_(self.boss_boundary_head.bias, -4.0)

    def realization_outputs(self, values: torch.Tensor,
                            prefix: str = "") -> dict[str, torch.Tensor]:
        """Hierarchical attributes with scaled gradients into the shared trunk."""
        alpha = self.attribute_gradient_scale
        isolated = values.detach() + alpha * (values - values.detach())
        batch, _, frames = isolated.shape
        return {
            f"{prefix}formation_logits": self.formation_head(isolated),
            f"{prefix}role_logits": self.role_head(isolated).view(
                batch, 2, len(GAMEPLAY_ROLES), frames),
            f"{prefix}size_logits": self.size_head(isolated).view(
                batch, 2, len(ENEMY_SIZES), frames),
            f"{prefix}motion_logits": self.motion_head(isolated).view(
                batch, 2, len(ENEMY_MOTIONS), frames),
            f"{prefix}variant_logits": self.variant_head(isolated).view(
                batch, 2, len(ENEMY_VARIANTS), frames),
            f"{prefix}boss_subtype_logits": self.boss_subtype_head(isolated).view(
                batch, 2, len(BOSS_SUBTYPES), frames),
        }

    @staticmethod
    def _bpm_features(bpm: torch.Tensor) -> torch.Tensor:
        known = (bpm > 0).to(bpm.dtype)
        safe = bpm.clamp(30.0, 640.0)
        ratio = torch.log2(safe / 160.0).clamp(-2.0, 2.0) * known
        return torch.stack((ratio, known), dim=-1)

    @staticmethod
    def _sample_global(values: torch.Tensor,
                       position: torch.Tensor) -> torch.Tensor:
        grid = torch.stack((2 * position - 1, torch.zeros_like(position)),
                           dim=-1)[:, None]
        return nn.functional.grid_sample(
            values.float().unsqueeze(2), grid.float(), mode="bilinear",
            align_corners=True, padding_mode="border").squeeze(2).to(
                values.dtype)

    @staticmethod
    def _vq_distance(vectors: torch.Tensor,
                     codebook: torch.Tensor) -> torch.Tensor:
        """Squared Euclidean distance for [..., D] vectors and [K, D] codes."""
        return (vectors.float().pow(2).sum(-1, keepdim=True)
                - 2 * torch.matmul(vectors.float(), codebook.float().t())
                + codebook.float().pow(2).sum(-1))

    @torch.no_grad()
    def _collect_vq_initialization_samples(self,
                                           vectors: torch.Tensor) -> None:
        if bool(self.vq_initialized) or not len(vectors):
            return
        self.vq_init_batches_seen.add_(1)
        count = int(self.vq_init_sample_count.item())
        capacity = self.vq_init_samples.shape[0]
        # Reserve comparable space for every warm-up batch instead of filling
        # the bank with the first one or two large GPU batches.
        per_batch = max(1, math.ceil(
            capacity / self.vq_kmeans_init_batches))
        take = min(capacity - count, len(vectors), per_batch)
        if take > 0:
            if len(vectors) > take:
                positions = torch.linspace(
                    0, len(vectors) - 1, take, device=vectors.device).long()
                selected = vectors[positions]
            else:
                selected = vectors
            self.vq_init_samples[count:count + take].copy_(selected[:take])
            self.vq_init_sample_count.add_(take)
        if int(self.vq_init_batches_seen.item()) >= self.vq_kmeans_init_batches:
            self._initialize_vq_codebook()

    @torch.no_grad()
    def _initialize_vq_codebook(self) -> None:
        count = int(self.vq_init_sample_count.item())
        if count <= 0:
            return
        points = self.vq_init_samples[:count].float()
        codes = self.pattern_codebook_size
        if len(points) < codes:
            repeats = math.ceil(codes / len(points))
            points = points.repeat(repeats, 1)
        # Deterministic farthest-point seeding is stable across resumes/seeds
        # and avoids random duplicate centres on sparse roles.
        centers = [points[0]]
        nearest = self._vq_distance(points, centers[0][None])[:, 0]
        for _ in range(1, codes):
            index = int(nearest.argmax().item())
            centers.append(points[index])
            candidate = self._vq_distance(
                points, centers[-1][None])[:, 0]
            nearest = torch.minimum(nearest, candidate)
        centers = torch.stack(centers)
        for _ in range(self.vq_kmeans_iterations):
            distance = self._vq_distance(points, centers)
            assignment = distance.argmin(1)
            counts = torch.bincount(assignment, minlength=codes).float()
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, points)
            used = counts > 0
            centers[used] = sums[used] / counts[used, None]
            if bool((~used).any()):
                error = distance.min(1).values
                replacements = points[error.argsort(descending=True)]
                missing = int((~used).sum())
                centers[~used] = replacements[
                    torch.arange(missing, device=points.device)
                    % len(replacements)]
        self.pattern_codebook.weight.copy_(centers.to(
            self.pattern_codebook.weight.dtype))
        self.vq_ema_cluster_size.fill_(1.0)
        self.vq_ema_embed_sum.copy_(centers)
        self.vq_dead_steps.zero_()
        self.vq_initialized.fill_(True)

    @torch.no_grad()
    def _update_vq_ema(self, vectors: torch.Tensor,
                       assignments: torch.Tensor) -> None:
        if not len(vectors):
            return
        codes = self.pattern_codebook_size
        counts = torch.bincount(assignments, minlength=codes).float()
        sums = torch.zeros_like(self.vq_ema_embed_sum)
        sums.index_add_(0, assignments, vectors.float())
        decay = self.vq_ema_decay
        self.vq_ema_cluster_size.mul_(decay).add_(counts, alpha=1 - decay)
        self.vq_ema_embed_sum.mul_(decay).add_(sums, alpha=1 - decay)
        replacement = (self.vq_ema_embed_sum
                       / self.vq_ema_cluster_size[:, None].clamp_min(
                           self.vq_ema_epsilon))
        self.pattern_codebook.weight.copy_(replacement.to(
            self.pattern_codebook.weight.dtype))
        self.vq_dead_steps.add_((counts == 0).long())
        self.vq_dead_steps[counts > 0] = 0
        dead = self.vq_dead_steps >= self.vq_dead_code_patience
        if not bool(dead.any()):
            return
        distance = self._vq_distance(
            vectors, self.pattern_codebook.weight)
        hard = vectors[distance.min(1).values.argsort(descending=True)]
        dead_count = int(dead.sum().item())
        selected = hard[
            torch.arange(dead_count, device=hard.device) % len(hard)].float()
        self.pattern_codebook.weight[dead] = selected.to(
            self.pattern_codebook.weight.dtype)
        self.vq_ema_cluster_size[dead] = 1.0
        self.vq_ema_embed_sum[dead] = selected
        self.vq_dead_steps[dead] = 0
        self.vq_reinitializations.add_(dead_count)

    def _encode_vq_pattern(self, chart_pattern: torch.Tensor,
                           structure_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        scaled = chart_pattern * self.pattern_feature_scale.to(
            chart_pattern.dtype)
        encoded = self.pattern_encoder(scaled)
        flat = encoded.transpose(1, 2).reshape(-1, encoded.shape[1])
        valid = structure_mask.bool().reshape(-1)
        vectors = flat[valid].detach().float()
        if self.training and not bool(self.vq_initialized):
            self._collect_vq_initialization_samples(vectors)
        ready = bool(self.vq_initialized)
        if ready:
            vector_grid = encoded.transpose(1, 2)
            # Distance backward needs the codebook values to differentiate the
            # encoder. EMA updates the persistent table later in this forward,
            # so use a snapshot to avoid an autograd version conflict.
            codebook_snapshot = self.pattern_codebook.weight.detach().clone()
            distance = self._vq_distance(
                vector_grid, codebook_snapshot)
            indices = distance.argmin(-1)
            soft = torch.softmax(
                -distance / self.vq_soft_temperature, dim=-1).transpose(1, 2)
            quantized = self.pattern_codebook(indices).transpose(1, 2)
            straight_through = encoded + (quantized - encoded).detach()
            if self.training:
                self._update_vq_ema(vectors, indices.reshape(-1)[valid])
        else:
            indices = torch.zeros(
                encoded.shape[0], encoded.shape[-1], dtype=torch.long,
                device=encoded.device)
            soft = encoded.new_full((
                encoded.shape[0], self.pattern_codebook_size,
                encoded.shape[-1]), 1 / self.pattern_codebook_size)
            quantized = encoded.detach()
            straight_through = encoded
        return {
            "vq_encoded": encoded,
            "vq_quantized": quantized,
            "vq_indices": indices,
            "vq_soft_assignments": soft,
            "vq_reconstruction_logits": self.pattern_decoder(
                straight_through),
            "vq_ready": self.vq_initialized.clone(),
            "vq_dead_code_count": (self.vq_dead_steps >= max(
                1, self.vq_dead_code_patience // 2)).sum(),
            "vq_reinitializations": self.vq_reinitializations.clone(),
        }

    def encode_song(self, audio_context: torch.Tensor, condition: torch.Tensor,
                    structure_mask: torch.Tensor | None = None,
                    chart_pattern: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        tokens = self.song_input_projection(audio_context.transpose(1, 2))
        tokens = tokens + condition[:, None]
        tokens = tokens + sinusoidal_positions(
            tokens.shape[1], tokens.shape[2], device=tokens.device,
            dtype=tokens.dtype)[None]
        padding = None
        if structure_mask is not None:
            padding = ~structure_mask.bool()
            empty = padding.all(1)
            if bool(empty.any()):
                padding = padding.clone()
                padding[empty, 0] = False
        tokens = self.song_norm(self.song_transformer(
            tokens, src_key_padding_mask=padding))
        if structure_mask is not None:
            tokens = tokens * structure_mask[:, :, None].to(tokens.dtype)
        global_plan = self.global_plan_head(tokens).transpose(1, 2)
        global_boss = self.global_boss_state_head(tokens).transpose(1, 2)
        phrase_logits = self.phrase_boundary_head(tokens)
        motif = nn.functional.normalize(self.motif_head(tokens), dim=-1)
        pattern_tokens = (tokens + self.motif_context_projection(motif)
                          + self.phrase_context_projection(
                              phrase_logits.float().sigmoid().to(tokens.dtype)))
        pattern_logits = self.pattern_predictor(pattern_tokens).transpose(1, 2)
        result = {
            "global_values": tokens.transpose(1, 2),
            "global_plan_logits": global_plan,
            "global_boss_state_logits": global_boss,
            "phrase_boundary_logits": phrase_logits.transpose(1, 2),
            "motif_embeddings": motif.transpose(1, 2),
            "pattern_logits": pattern_logits,
        }
        if chart_pattern is not None:
            result.update(self._encode_vq_pattern(
                chart_pattern, structure_mask))
        if bool(self.vq_initialized):
            predicted_pattern = torch.einsum(
                "bkt,kd->bdt", pattern_logits.float().softmax(1),
                self.pattern_codebook.weight.float()).to(tokens.dtype)
        else:
            predicted_pattern = tokens.new_zeros((
                tokens.shape[0], self.pattern_latent_dim, tokens.shape[1]))
        result["predicted_pattern_embeddings"] = predicted_pattern
        result["predicted_pattern_logits"] = self.pattern_decoder(
            predicted_pattern)
        return result

    @staticmethod
    def _sample_structure(values: torch.Tensor, token_times: torch.Tensor,
                          token_mask: torch.Tensor,
                          absolute: torch.Tensor) -> torch.Tensor:
        """Linearly sample padded, non-uniform whole-song structure tokens."""
        rows = []
        for batch_index in range(values.shape[0]):
            count = max(1, int(token_mask[batch_index].sum().item()))
            times = token_times[batch_index, :count].float()
            query = absolute[batch_index].float()
            right = torch.searchsorted(times, query).clamp(0, count - 1)
            left = (right - 1).clamp(0, count - 1)
            left_time, right_time = times[left], times[right]
            weight = ((query - left_time) / (right_time - left_time).clamp_min(1e-6)
                      ).clamp(0, 1).to(values.dtype)
            left_value = values[batch_index, :, left]
            right_value = values[batch_index, :, right]
            rows.append(left_value * (1 - weight)[None] + right_value * weight[None])
        return torch.stack(rows)

    def aggregate_event_pattern(
        self,
        outputs: dict[str, torch.Tensor],
        *,
        segment_start: torch.Tensor,
        structure_step: torch.Tensor,
        structure_mask: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate differentiable event probabilities into the VQ grid."""
        onset = outputs["onset_logits"].float().sigmoid()[:, 0]
        bundle = outputs["bundle_logits"].float().softmax(1)
        role_probability = torch.einsum(
            "bkt,kr->brt", bundle,
            self.bundle_pattern_roles.float()) * onset[:, None]
        batch, _, frames = role_probability.shape
        tokens = structure_mask.shape[-1]
        absolute = (segment_start[:, None].float()
                    + torch.arange(frames, device=onset.device)[None]
                    * self.frame_seconds)
        step = structure_step[:, None].float().clamp_min(1.0e-4)
        token = torch.floor(absolute / step).long().clamp(0, tokens - 1)
        phase = ((absolute - token.float() * step) / step).clamp(
            0, 1 - 1.0e-7)
        subdivision = torch.floor(
            phase * PATTERN_SUBDIVISIONS).long().clamp(
                0, PATTERN_SUBDIVISIONS - 1)
        slot = token * PATTERN_SUBDIVISIONS + subdivision
        slots = tokens * PATTERN_SUBDIVISIONS
        valid = valid_frames[:, 0].float()
        sums = role_probability.new_zeros((
            batch, len(PATTERN_ROLE_CHANNELS), slots))
        sums.scatter_add_(2, slot[:, None].expand(
            -1, len(PATTERN_ROLE_CHANNELS), -1),
            role_probability * valid[:, None])
        presence = sums.clamp(0, 1).view(
            batch, len(PATTERN_ROLE_CHANNELS), tokens,
            PATTERN_SUBDIVISIONS).permute(0, 1, 3, 2).reshape(
                batch, PATTERN_FEATURE_DIM, tokens)
        coverage = onset.new_zeros((batch, slots))
        coverage.scatter_add_(1, slot, valid)
        coverage = (coverage > 0).view(
            batch, tokens, PATTERN_SUBDIVISIONS).permute(0, 2, 1)
        coverage = coverage[:, None].expand(
            -1, len(PATTERN_ROLE_CHANNELS), -1, -1).reshape(
                batch, PATTERN_FEATURE_DIM, tokens)
        coverage = coverage * structure_mask[:, None].to(coverage.dtype)
        return presence, coverage

    def arrange_event_features(
        self,
        event_features: torch.Tensor,
        event_frames: torch.Tensor,
        event_mask: torch.Tensor,
        *,
        bpm: torch.Tensor,
        segment_start: torch.Tensor,
        audio_duration: torch.Tensor,
        beat_offset: torch.Tensor,
        beat_known: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Arrange onset tokens jointly; used by training and whole-song decode."""
        batch, channels, frames = event_features.shape
        count = event_frames.shape[1]
        safe_frames = event_frames.clamp(0, max(0, frames - 1))
        tokens = event_features.transpose(1, 2).gather(
            1, safe_frames[:, :, None].expand(-1, -1, channels))
        absolute = (segment_start[:, None]
                    + safe_frames.to(bpm.dtype) * self.frame_seconds)
        position = (absolute / audio_duration[:, None].clamp_min(1.0e-3)
                    ).clamp(0, 1)
        gaps = torch.zeros_like(absolute)
        if count > 1:
            gaps[:, 1:] = (absolute[:, 1:] - absolute[:, :-1]).clamp_min(0)
        known = beat_known[:, None] * (bpm[:, None] > 0)
        phase = (absolute - beat_offset[:, None]) * bpm[:, None] / 60
        timing = torch.stack((
            position, 1 - position, torch.log1p(gaps),
            torch.sin(phase * 2 * torch.pi) * known,
            torch.cos(phase * 2 * torch.pi) * known,
            known.expand_as(position),
        ), dim=-1)
        tokens = tokens + self.event_time_projection(timing.to(tokens.dtype))
        tokens = tokens + sinusoidal_positions(
            count, channels, device=tokens.device, dtype=tokens.dtype)[None]
        safe_padding = ~event_mask.bool()
        empty = safe_padding.all(1)
        if bool(empty.any()):
            safe_padding = safe_padding.clone()
            safe_padding[empty, 0] = False
            tokens = tokens.clone()
            tokens[empty, 0] = 0
        arranged = self.event_norm(self.event_transformer(
            tokens, src_key_padding_mask=safe_padding))
        arranged = arranged * event_mask[:, :, None].to(arranged.dtype)
        values = arranged.transpose(1, 2)
        bundle_logits = self.bundle_head(values)
        id_values = values + self.bundle_context_projection(
            bundle_logits.float().softmax(1).to(values.dtype))
        if count > 1:
            transitions = self.lane_transition_head(torch.cat(
                (arranged[:, :-1], arranged[:, 1:]), dim=-1)).transpose(1, 2)
        else:
            transitions = arranged.new_zeros((batch, 9, 0))
        return {
            "sequence_bundle_logits": bundle_logits,
            "sequence_keep_logits": self.event_keep_head(arranged).transpose(1, 2),
            **self.realization_outputs(id_values, "sequence_"),
            "sequence_lane_transition_logits": transitions,
            "sequence_event_frames": event_frames,
            "sequence_event_mask": event_mask,
        }

    @staticmethod
    def _scatter_sequence(base: torch.Tensor, sequence: torch.Tensor,
                          frames: torch.Tensor,
                          mask: torch.Tensor) -> torch.Tensor:
        result = base.clone()
        for batch_index in range(base.shape[0]):
            valid = mask[batch_index].bool()
            if bool(valid.any()):
                result[batch_index, ..., frames[batch_index, valid]] = (
                    sequence[batch_index, ..., valid])
        return result

    def forward(
        self,
        waveform: torch.Tensor,
        difficulty: torch.Tensor,
        bpm: torch.Tensor,
        *,
        segment_start: torch.Tensor | None = None,
        audio_duration: torch.Tensor | None = None,
        beat_offset: torch.Tensor | None = None,
        beat_known: torch.Tensor | None = None,
        audio_context: torch.Tensor | None = None,
        structure_times: torch.Tensor | None = None,
        structure_mask: torch.Tensor | None = None,
        structure_step: torch.Tensor | None = None,
        chart_pattern: torch.Tensor | None = None,
        layout_orientation: torch.Tensor | None = None,
        event_frames: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        values = self.input_projection(self.features(waveform))
        batch, _, frames = values.shape
        start = (torch.zeros_like(bpm) if segment_start is None
                 else segment_start)
        length = (torch.full_like(bpm, (frames - 1) * self.frame_seconds)
                  if audio_duration is None else audio_duration)
        offset = torch.zeros_like(bpm) if beat_offset is None else beat_offset
        known = (torch.zeros_like(bpm) if beat_known is None
                 else beat_known * (bpm > 0))
        orientation = (torch.zeros_like(difficulty)
                       if layout_orientation is None else layout_orientation)
        absolute = (start[:, None]
                    + torch.arange(frames, device=values.device)[None]
                    * self.frame_seconds)
        position = (absolute / length[:, None].clamp_min(1.0e-3)).clamp(0, 1)
        beat = (absolute - offset[:, None]) * bpm[:, None] / 60
        phases = [function(beat * (2 * torch.pi / period)) * known[:, None]
                  for period in (1, 4, 16)
                  for function in (torch.sin, torch.cos)]
        position_features = torch.stack([
            position, 1 - position,
            torch.log1p(length)[:, None].expand(-1, frames) / 6,
            known[:, None].expand(-1, frames), *phases,
        ], dim=1)
        values = values + self.position_projection(
            position_features.to(values.dtype))
        maximum_index = self.difficulty_embedding.num_embeddings - 1
        difficulty = difficulty.clamp(0, maximum_index)
        condition = (self.difficulty_embedding(difficulty)
                     + self.bpm_projection(self._bpm_features(bpm))
                     + self.layout_orientation_embedding(
                         orientation.clamp(0, 1)))
        if audio_context is None:
            audio_context = waveform.new_zeros((
                batch, AUDIO_CONTEXT_CHANNELS, 256))
        if structure_mask is None:
            structure_mask = waveform.new_ones((batch, audio_context.shape[-1]))
        if structure_times is None:
            structure_times = (torch.linspace(
                0, 1, audio_context.shape[-1], device=waveform.device,
                dtype=waveform.dtype)[None] * length[:, None])
        song = self.encode_song(audio_context, condition,
                                structure_mask=structure_mask,
                                chart_pattern=chart_pattern)
        sampled_global = self._sample_structure(
            song["global_values"], structure_times, structure_mask, absolute)
        sampled_plan = self._sample_structure(
            song["global_plan_logits"], structure_times, structure_mask, absolute)
        sampled_boss = self._sample_structure(
            song["global_boss_state_logits"], structure_times, structure_mask, absolute)
        sampled_pattern = self._sample_structure(
            song["predicted_pattern_embeddings"], structure_times,
            structure_mask, absolute)
        # Boss state remains a gameplay condition, but ordinary gameplay heads
        # must not send gradients back into the Boss classifier.
        boss_condition = sampled_boss.float().softmax(1).detach()
        values = (values + self.global_context_projection(sampled_global)
                  + self.global_plan_projection(
                      sampled_plan.float().sigmoid().to(values.dtype))
                  + self.global_pattern_projection(sampled_pattern)
                  + self.global_boss_projection(
                      boss_condition.to(values.dtype))
                  + condition[:, :, None])
        for block in self.temporal_blocks:
            values = block(values)
        recurrent, _ = self.gru(values.transpose(1, 2))
        values = values + self.gru_projection(recurrent).transpose(1, 2)
        values = self.output_norm(values)
        layout_plan_logits = self.layout_plan_head(values)
        event_values = values + self.layout_context_projection(
            layout_plan_logits.float().sigmoid().to(values.dtype))
        bundle_logits = self.bundle_head(event_values)
        id_values = event_values + self.bundle_context_projection(
            bundle_logits.float().softmax(1).to(event_values.dtype))
        realization = self.realization_outputs(id_values)
        boss_boundary_logits = self.boss_boundary_head(values)
        kernel = self.boss_local_boundary_radius * 2 + 1
        boss_local_gate = nn.functional.max_pool1d(
            boss_boundary_logits.float().sigmoid(), kernel_size=kernel,
            stride=1, padding=self.boss_local_boundary_radius).detach()
        local_boss = self.boss_local_residual_head(values).tanh()
        boss_state_logits = (sampled_boss.float()
                             + self.boss_local_residual_scale
                             * boss_local_gate * local_boss.float())
        outputs = {
            "bundle_logits": bundle_logits,
            **realization,
            "duration_ratio_logits": self.duration_ratio_head(event_values),
            "occupancy_logits": self.occupancy_head(event_values).view(
                batch, 2, 2, frames),
            "density_log": self.density_head(values),
            "layout_plan_logits": layout_plan_logits,
            "global_plan_logits": song["global_plan_logits"],
            "global_boss_state_logits": song["global_boss_state_logits"],
            "sampled_global_boss_state_logits": sampled_boss,
            "event_features": event_values,
            "boss_state_logits": boss_state_logits.to(values.dtype),
            "boss_local_residual_logits": local_boss,
            "boss_local_gate": boss_local_gate.to(values.dtype),
            "boss_boundary_logits": boss_boundary_logits,
            "boss_transition_logits": self.boss_transition_logits,
            "onset_logits": self.onset_head(event_values),
            "lane_logits": self.lane_head(event_values),
            "semantic_logits": self.semantic_head(event_values).view(
                batch, 2, len(SEMANTIC_TYPES), frames),
            "hold_logits": self.hold_head(event_values),
            "duration_log": self.duration_head(event_values),
            **{key: value for key, value in song.items()
               if key not in ("global_values", "global_plan_logits",
                              "global_boss_state_logits")},
        }
        if event_frames is not None and event_mask is not None:
            sequence = self.arrange_event_features(
                event_values, event_frames, event_mask, bpm=bpm,
                segment_start=start, audio_duration=length, beat_offset=offset,
                beat_known=known)
            outputs["bundle_logits"] = self._scatter_sequence(
                bundle_logits, sequence["sequence_bundle_logits"],
                event_frames, event_mask)
            for key in ("formation_logits", "role_logits", "size_logits",
                        "motion_logits", "variant_logits",
                        "boss_subtype_logits"):
                outputs[key] = self._scatter_sequence(
                    outputs[key], sequence[f"sequence_{key}"],
                    event_frames, event_mask)
            outputs.update(sequence)
        return outputs


def target_event_frames(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    centers = ((batch["onset"][:, 0] >= 1 - 1.0e-6)
               & (batch["valid_frames"][:, 0] > 0))
    rows = [torch.nonzero(row, as_tuple=False).flatten() for row in centers]
    maximum = max(1, max((len(row) for row in rows), default=0))
    frames = torch.zeros(
        (len(rows), maximum), dtype=torch.long, device=centers.device)
    mask = torch.zeros_like(frames, dtype=torch.bool)
    for index, row in enumerate(rows):
        if len(row):
            frames[index, :len(row)] = row
            mask[index, :len(row)] = True
    return frames, mask


def training_event_frames(model: MuseChartModel, outputs: dict,
                          batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Mix forced official onsets with hard proposal negatives.

    V4 trained the arranger only on perfect official tokens, then supplied
    noisy model tokens at inference.  V5 explicitly trains KEEP/DROP on the
    same kind of local maxima it receives at runtime.
    """
    centers = ((batch["onset"][:, 0] >= 1 - 1.0e-6)
               & (batch["valid_frames"][:, 0] > 0))
    scores = outputs["onset_logits"].detach().float().sigmoid()[:, 0]
    maxima = scores >= nn.functional.max_pool1d(
        scores[:, None], 5, stride=1, padding=2)[:, 0]
    radius = max(0, int(getattr(model, "candidate_match_frames", 5)))
    near_positive = nn.functional.max_pool1d(
        centers.float()[:, None], 2 * radius + 1, stride=1,
        padding=radius)[:, 0] > 0
    valid = batch["valid_frames"][:, 0] > 0
    rows = []
    for index in range(len(centers)):
        positive = torch.nonzero(centers[index], as_tuple=False).flatten()
        negative_pool = torch.nonzero(
            maxima[index] & valid[index] & ~near_positive[index],
            as_tuple=False).flatten()
        wanted = max(int(getattr(model, "training_candidate_min_negatives", 24)),
                     int(math.ceil(len(positive)
                                   * float(getattr(model, "training_candidate_negative_ratio", 1.0)))))
        maximum_tokens = int(getattr(model, "training_candidate_max_tokens", 512))
        wanted = min(wanted, max(0, maximum_tokens
                                 - len(positive)), len(negative_pool))
        if wanted:
            chosen = negative_pool[torch.topk(
                scores[index, negative_pool], wanted).indices]
            row = torch.cat((positive, chosen)).unique(sorted=True)
        else:
            row = positive
        rows.append(row[:maximum_tokens])
    maximum = max(1, max((len(row) for row in rows), default=0))
    frames = torch.zeros((len(rows), maximum), dtype=torch.long,
                         device=centers.device)
    mask = torch.zeros_like(frames, dtype=torch.bool)
    for index, row in enumerate(rows):
        if len(row):
            frames[index, :len(row)] = row
            mask[index, :len(row)] = True
    return frames, mask


def forward_batch(model, batch):
    orientation = batch.get("layout_orientation")
    if orientation is None:
        orientation = torch.zeros_like(batch["difficulty"])
    keys = ("segment_start", "audio_duration", "beat_offset", "beat_known",
            "audio_context", "structure_times", "structure_mask",
            "structure_step", "chart_pattern")
    outputs = model(
        batch["waveform"], batch["difficulty"], batch["bpm"],
        **{key: batch[key] for key in keys if key in batch},
        layout_orientation=orientation)
    if not hasattr(model, "arrange_event_features"):
        return outputs
    outputs["local_bundle_logits"] = outputs["bundle_logits"]
    frames, mask = training_event_frames(model, outputs, batch)
    sequence = model.arrange_event_features(
        outputs["event_features"], frames, mask, bpm=batch["bpm"],
        segment_start=batch["segment_start"],
        audio_duration=batch["audio_duration"],
        beat_offset=batch["beat_offset"], beat_known=batch["beat_known"])
    for base_key, sequence_key in (
        ("bundle_logits", "sequence_bundle_logits"),
        ("formation_logits", "sequence_formation_logits"),
        ("role_logits", "sequence_role_logits"),
        ("size_logits", "sequence_size_logits"),
        ("motion_logits", "sequence_motion_logits"),
        ("variant_logits", "sequence_variant_logits"),
        ("boss_subtype_logits", "sequence_boss_subtype_logits"),
    ):
        outputs[base_key] = model._scatter_sequence(
            outputs[base_key], sequence[sequence_key], frames, mask)
    keep_base = outputs["onset_logits"].new_full(
        outputs["onset_logits"].shape, -20.0)
    keep_logits = model._scatter_sequence(
        keep_base, sequence["sequence_keep_logits"], frames, mask)
    proposal = outputs["onset_logits"]
    combined = (proposal.float().sigmoid()
                * keep_logits.float().sigmoid()).clamp(1e-7, 1 - 1e-7)
    outputs["proposal_onset_logits"] = proposal
    outputs["keep_logits"] = keep_logits
    outputs["onset_logits"] = torch.logit(combined).to(proposal.dtype)
    sequence["sequence_keep_target"] = batch["onset"][:, 0].gather(
        1, frames).ge(1 - 1e-6).float()
    outputs.update(sequence)
    if ("predicted_pattern_logits" in outputs
            and "structure_step" in batch
            and hasattr(model, "aggregate_event_pattern")):
        event_pattern, event_pattern_mask = model.aggregate_event_pattern(
            outputs, segment_start=batch["segment_start"],
            structure_step=batch["structure_step"],
            structure_mask=batch["structure_mask"],
            valid_frames=batch["valid_frames"])
        outputs["decoded_event_pattern"] = event_pattern
        outputs["decoded_event_pattern_mask"] = event_pattern_mask
    return outputs
