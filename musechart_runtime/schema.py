"""Versioned gameplay contract shared by preprocessing, training and inference."""
from __future__ import annotations

import hashlib
import json
from .gameplay_rules import CANONICAL_DROP_REASONS

SCHEMA_VERSION = 61
TRAINER_VERSION = "6.1"
INFERENCE_VERSION = "1.0"
MODEL_KIND = "hierarchical_event_realizer_v6_1"
SEMANTIC_TYPES = tuple(range(1, 9))
# Type 8 is a sustained/multi-hit event, not necessarily an ordinary hold.
DURATION_TYPES = (3, 8)
LANE_PATTERNS = ((0,), (1,), (0, 1))
# Slow layout channels are explicit and versioned because they are both
# preprocessing targets and inputs to the event heads in v6.1.
LAYOUT_PLAN_CHANNELS = (
    "lane_0", "lane_1", "double",
    "semantic_1", "semantic_2", "semantic_3", "semantic_4",
    "semantic_5", "semantic_6", "semantic_7", "semantic_8",
    "boss_action",
)
GLOBAL_CONTEXT_BINS = 256
AUDIO_CONTEXT_CHANNELS = 17
PATTERN_SUBDIVISIONS = 16
PATTERN_ROLE_CHANNELS = (
    "lane_0", "lane_1", "double", "attack", "obstacle", "sustain", "pickup",
)
PATTERN_FEATURE_DIM = len(PATTERN_ROLE_CHANNELS) * PATTERN_SUBDIVISIONS
PHRASE_PLAN_CHANNELS = LAYOUT_PLAN_CHANNELS + (
    "onset_density", "action_density", "lane_switch_rate", "pattern_complexity",
)
SEMANTIC_IBMS = {
    1: ("01", "02", "03", "04", "05", "06", "07", "08", "09",
        "0A", "0B", "0C", "0D", "0E", "13", "14", "15"),
    2: ("0H", "18"), 3: ("0F",), 4: ("21",), 5: ("11", "12"),
    6: ("22",), 7: ("23",), 8: ("0G", "16", "17"),
}
IBMS_IDS = tuple(sorted(code for codes in SEMANTIC_IBMS.values() for code in codes))
IBMS_TO_SEMANTIC = {code: typ for typ, codes in SEMANTIC_IBMS.items() for code in codes}
BOSS_CONTROL_IDS = ("1A", "1B", "1C", "1D", "1E", "1F", "1G", "1H")
BOSS_PLAY_IDS = frozenset(("11", "12", "13", "14", "15", "16", "17", "18"))
GROUND_ONLY_IDS = frozenset(("11", "12", "16", "17"))

# Zero denotes an empty lane, not a ninth semantic class.  v3.2 exposed the
# complete 8 x 8 product even when a class had no train examples.  Keep the
# legacy indices explicit so the pruning decision remains auditable.
LEGACY_EVENT_BUNDLES = tuple([(t, 0) for t in SEMANTIC_TYPES]
                             + [(0, t) for t in SEMANTIC_TYPES]
                             + [(a, b) for a in SEMANTIC_TYPES for b in SEMANTIC_TYPES])
ZERO_TRAIN_LEGACY_BUNDLE_INDICES = frozenset({
    12, 20, 23, 28, 31, 36, 39, 44, 45, 47, 48, 49, 51, 52, 53,
    55, 59, 60, 63, 68, 69, 71, 72, 73, 74, 75, 76, 77, 79,
})
# Double gears and double hearts are isolated official edge cases, not a useful
# ordinary-chart target.  Context-free double notes are masked per occurrence
# (rather than deleting (7, 7)) because supported double-hold examples exist.
EXTREME_LEGACY_BUNDLE_INDICES = frozenset({
    LEGACY_EVENT_BUNDLES.index((2, 2)),
    LEGACY_EVENT_BUNDLES.index((6, 6)),
})
PRUNED_LEGACY_BUNDLE_INDICES = (ZERO_TRAIN_LEGACY_BUNDLE_INDICES
                                | EXTREME_LEGACY_BUNDLE_INDICES)
EVENT_BUNDLES = tuple(bundle for index, bundle in enumerate(LEGACY_EVENT_BUNDLES)
                      if index not in PRUNED_LEGACY_BUNDLE_INDICES)
BOSS_STATES = ("off", "idle", "phase1", "phase2")
CONTROL_STATES = {"1A": (0, 1), "1B": (1, 0), "1C": (1, 2), "1D": (2, 1),
                  "1E": (1, 3), "1F": (3, 1), "1G": (2, 3), "1H": (3, 2)}
STATE_CONTROLS = {v: k for k, v in CONTROL_STATES.items()}
# BmsStates.StateTransferAnims also permits direct ready/out transitions.
# Several transitions share one ID; 8 control IDs do not mean only 8 edges.
STATE_CONTROLS.update({(0, 2): "1C", (0, 3): "1E", (2, 0): "1B", (3, 0): "1B"})
CONTROL_SOURCES = {code: tuple(a for (a, _), c in STATE_CONTROLS.items() if c == code)
                   for code in BOSS_CONTROL_IDS}
BOSS_ALLOWED = {"11": (1,), "12": (1,), "13": (2,), "14": (3,), "15": (3,),
                "16": (1,), "17": (1,), "18": (2, 3)}
# Object size from CustomAlbums BmsId; raider/hammer, Gemini and Boss are NOT
# arbitrarily labelled as heavy accents. Their impact supervision is unknown.
IMPACT_IDS = {**{c: 0 for c in ("01", "02", "03")},
              **{c: 1 for c in ("04", "05", "06", "07", "08", "09")},
              **{c: 2 for c in ("0A", "0B")}}

# V6 predicts gameplay attributes instead of a flat 28-way IBMS class or a
# 28x28 exact pair. The constrained decoder maps these attributes to an ID.
FORMATION_TYPES = ("single", "shared_enemy", "gemini", "mixed_safe", "boss")
GAMEPLAY_ROLES = ("ordinary", "raider", "hammer", "gemini", "boss")
ENEMY_SIZES = ("small", "medium", "large")
ENEMY_MOTIONS = ("normal", "up", "down")
ENEMY_VARIANTS = ("a", "b")
BOSS_SUBTYPES = ("primary", "secondary", "tertiary")

_R = {name: index for index, name in enumerate(GAMEPLAY_ROLES)}
_S = {name: index for index, name in enumerate(ENEMY_SIZES)}
_M = {name: index for index, name in enumerate(ENEMY_MOTIONS)}
_V = {name: index for index, name in enumerate(ENEMY_VARIANTS)}
_B = {name: index for index, name in enumerate(BOSS_SUBTYPES)}

# role, size, motion, variant, boss_subtype. -100 marks an inapplicable branch.
IBMS_ATTRIBUTES = {
    "01": (_R["ordinary"], _S["small"],  _M["normal"], -100, -100),
    "02": (_R["ordinary"], _S["small"],  _M["up"],     -100, -100),
    "03": (_R["ordinary"], _S["small"],  _M["down"],   -100, -100),
    "04": (_R["ordinary"], _S["medium"], _M["normal"], _V["a"], -100),
    "05": (_R["ordinary"], _S["medium"], _M["up"],     _V["a"], -100),
    "06": (_R["ordinary"], _S["medium"], _M["down"],   _V["a"], -100),
    "07": (_R["ordinary"], _S["medium"], _M["normal"], _V["b"], -100),
    "08": (_R["ordinary"], _S["medium"], _M["up"],     _V["b"], -100),
    "09": (_R["ordinary"], _S["medium"], _M["down"],   _V["b"], -100),
    "0A": (_R["ordinary"], _S["large"], _M["normal"], _V["a"], -100),
    "0B": (_R["ordinary"], _S["large"], _M["normal"], _V["b"], -100),
    "0C": (_R["raider"], -100, -100, -100, -100),
    "0D": (_R["hammer"], -100, -100, -100, -100),
    "0E": (_R["gemini"], -100, -100, -100, -100),
    "13": (_R["boss"], -100, -100, -100, _B["primary"]),
    "14": (_R["boss"], -100, -100, -100, _B["secondary"]),
    "15": (_R["boss"], -100, -100, -100, _B["tertiary"]),
    "0H": (_R["ordinary"], -100, -100, -100, -100),
    "18": (_R["boss"], -100, -100, -100, -100),
    "11": (-100, -100, -100, -100, _B["primary"]),
    "12": (-100, -100, -100, -100, _B["secondary"]),
    "0G": (_R["ordinary"], -100, -100, -100, -100),
    "16": (_R["boss"], -100, -100, -100, _B["primary"]),
    "17": (_R["boss"], -100, -100, -100, _B["secondary"]),
}


def realization_attributes(code: str) -> tuple[int, int, int, int, int]:
    return IBMS_ATTRIBUTES.get(str(code).upper(), (-100,) * 5)


def ibms_target(note: dict) -> int:
    """Only true, compatible whitelist labels supervise the fine ID head."""
    code = str(note.get("ibms_id") or "").upper()
    if IBMS_TO_SEMANTIC.get(code) != int(note["semantic_type"]):
        return -100
    return IBMS_IDS.index(code)


def require_v61(value: dict, name: str = "数据") -> None:
    if (value.get("schema_version") != SCHEMA_VERSION
            or value.get("model_kind") != MODEL_KIND
            or str(value.get("trainer_version")) != TRAINER_VERSION):
        raise ValueError(
            f"{name} 不是 v6.1 (schema_version=61)；请使用训练器 v6.1 "
            "导出的 checkpoint。")
    vocabulary = value.get("vocabulary", value)
    if vocabulary.get("semantic_types") != list(SEMANTIC_TYPES):
        raise ValueError(f"{name} 的 semantic_types 与 v6.1 模型不一致")
    if vocabulary.get("ibms_ids") != list(IBMS_IDS) or vocabulary.get("boss_control_ids") != list(BOSS_CONTROL_IDS):
        raise ValueError(f"{name} 的 IBMS/Boss 白名单或顺序与 v6.1 不一致")
    lane_counts = vocabulary.get("lane_pattern_train_counts")
    if not isinstance(lane_counts, list) or len(lane_counts) != 3 or any(int(x) <= 0 for x in lane_counts):
        raise ValueError(f"{name} 缺少单轨/双轨训练统计，请用新版 prepare_dataset.py 重新预处理")
    if vocabulary.get("event_bundles") != [list(x) for x in EVENT_BUNDLES]:
        raise ValueError(f"{name} 的 v6.1 精简联合事件词表不匹配")
    if vocabulary.get("pruned_legacy_bundle_indices") != sorted(PRUNED_LEGACY_BUNDLE_INDICES):
        raise ValueError(f"{name} 缺少 v6.1 bundle 裁剪记录")
    if vocabulary.get("canonical_drop_reasons") != list(CANONICAL_DROP_REASONS):
        raise ValueError(f"{name} 缺少 v6.1 canonical 清洗审计契约")
    if vocabulary.get("layout_plan_channels") != list(LAYOUT_PLAN_CHANNELS):
        raise ValueError(f"{name} 缺少 v6.1 布局计划通道，请重新预处理")
    if vocabulary.get("global_context_bins") != GLOBAL_CONTEXT_BINS:
        raise ValueError(f"{name} 缺少 v6.1 整曲规划网格")
    if vocabulary.get("audio_context_channels") != AUDIO_CONTEXT_CHANNELS:
        raise ValueError(f"{name} 缺少 v6.1 整曲音频表示")
    if vocabulary.get("phrase_plan_channels") != list(PHRASE_PLAN_CHANNELS):
        raise ValueError(f"{name} 缺少 v6.1 Phrase Plan 通道")
    if vocabulary.get("pattern_role_channels") != list(PATTERN_ROLE_CHANNELS):
        raise ValueError(f"{name} 的 Pattern 角色定义不匹配")
    if vocabulary.get("pattern_subdivisions") != PATTERN_SUBDIVISIONS:
        raise ValueError(f"{name} 的 Pattern 节拍分辨率不匹配")
    if vocabulary.get("boss_states") != list(BOSS_STATES):
        raise ValueError(f"{name} 的 Boss 状态词表不匹配")
    if len(vocabulary.get("bundle_train_counts", [])) != len(EVENT_BUNDLES):
        raise ValueError(f"{name} 缺少 bundle 训练频次")
    expected_attributes = {
        "formation_types": list(FORMATION_TYPES),
        "gameplay_roles": list(GAMEPLAY_ROLES),
        "enemy_sizes": list(ENEMY_SIZES),
        "enemy_motions": list(ENEMY_MOTIONS),
        "enemy_variants": list(ENEMY_VARIANTS),
        "boss_subtypes": list(BOSS_SUBTYPES),
    }
    for key, expected in expected_attributes.items():
        if vocabulary.get(key) != expected:
            raise ValueError(f"{name} 缺少 v6.1 层级属性词表: {key}")
        count_key = {
            "formation_types": "formation_train_counts",
            "gameplay_roles": "role_train_counts",
            "enemy_sizes": "size_train_counts",
            "enemy_motions": "motion_train_counts",
            "enemy_variants": "variant_train_counts",
            "boss_subtypes": "boss_subtype_train_counts",
        }[key]
        counts = vocabulary.get(count_key)
        if not isinstance(counts, list) or len(counts) != len(expected):
            raise ValueError(f"{name} 缺少 v6.1 属性训练频次: {count_key}")


# Inference keeps its public 1.0 product version while consuming the v6.1
# trainer contract.  The name is retained for existing CLI/UI call sites.
def require_v10(value: dict, name: str = "数据") -> None:
    try:
        require_v61(value, name)
    except ValueError as error:
        raise ValueError(
            f"{name} 不是 MuseChartWeaver inference v1.0 可用的训练器 v6.1 "
            f"模型 (schema_version=61, model_kind={MODEL_KIND})"
        ) from error


# Compatibility aliases only preserve call sites, not checkpoint compatibility.
require_v1 = require_v10
require_v60 = require_v61
require_v51 = require_v61
require_v5 = require_v61
require_v4 = require_v61
require_v3 = require_v61
require_v34 = require_v61
require_v40 = require_v61


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
