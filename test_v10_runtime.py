from __future__ import annotations

import unittest
from pathlib import Path

import torch

from musechart_runtime.decoding import decode_batch
from musechart_runtime.model import MuseChartModel
from musechart_runtime.context import song_context
from musechart_runtime.pipeline import arrange_whole_song, event_window_bounds
from musechart_runtime.schema import (EVENT_BUNDLES,
                                      AUDIO_CONTEXT_CHANNELS, GLOBAL_CONTEXT_BINS,
                                      BOSS_SUBTYPES, ENEMY_MOTIONS,
                                      ENEMY_SIZES, ENEMY_VARIANTS,
                                      FORMATION_TYPES, GAMEPLAY_ROLES,
                                      LAYOUT_PLAN_CHANNELS, MODEL_KIND,
                                      PATTERN_ROLE_CHANNELS,
                                      PATTERN_SUBDIVISIONS,
                                      PHRASE_PLAN_CHANNELS,
                                      SCHEMA_VERSION, require_v10)
from musechart_runtime.structured_decoding import enforce_decoded_sustain_priority


class V10RuntimeTests(unittest.TestCase):
    def test_provided_v61_checkpoint_matches_v10_runtime_exactly(self):
        path = (Path(__file__).resolve().parent / "checkpoints"
                / "MuseChartWeaver v1.0.pt")
        self.assertTrue(path.is_file(), path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        require_v10(checkpoint, "checkpoint")
        self.assertEqual(checkpoint["schema_version"], SCHEMA_VERSION)
        self.assertEqual(checkpoint["model_kind"], MODEL_KIND)

        config = checkpoint["config"]
        model = MuseChartModel(
            sample_rate=int(config["data"]["sample_rate"]),
            hop_length=int(config["data"]["hop_length"]),
            config=config["model"],
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        self.assertEqual(model.layout_plan_head.out_channels,
                         len(LAYOUT_PLAN_CHANNELS))
        self.assertEqual(model.bundle_head.out_channels, len(EVENT_BUNDLES))
        self.assertEqual(model.occupancy_head.out_channels, 4)
        self.assertEqual(model.global_plan_head.out_features,
                         len(PHRASE_PLAN_CHANNELS))
        self.assertEqual(model.song_input_projection.in_features,
                         AUDIO_CONTEXT_CHANNELS)
        self.assertEqual(model.pattern_codebook.num_embeddings,
                         config["model"]["pattern_codebook_size"])
        self.assertEqual(model.pattern_decoder[-1].out_channels,
                         len(PATTERN_ROLE_CHANNELS) * PATTERN_SUBDIVISIONS)
        self.assertEqual(model.event_keep_head.out_features, 1)
        self.assertEqual(model.formation_head.out_channels,
                         len(FORMATION_TYPES))
        self.assertEqual(model.role_head.out_channels,
                         2 * len(GAMEPLAY_ROLES))
        for removed in ("ibms_head", "pair_context_head", "pair_embeddings"):
            self.assertFalse(hasattr(model, removed), removed)
        self.assertEqual(checkpoint["vocabulary"]["global_context_bins"],
                         GLOBAL_CONTEXT_BINS)
        self.assertGreater(len(model.song_transformer.layers), 0)
        self.assertGreater(len(model.event_transformer.layers), 0)
        self.assertAlmostEqual(
            model.boss_local_boundary_seconds,
            float(config["model"]["boss_local_boundary_seconds"]))

    def test_v10_rejects_legacy_v34_contract(self):
        with self.assertRaisesRegex(ValueError, "v6.1"):
            require_v10({
                "schema_version": 34,
                "model_kind": "ibms_contextual_v3_4",
            }, "旧 checkpoint")

    def test_v61_song_context_matches_checkpoint_contract(self):
        context = song_context(
            torch.zeros(24000).numpy(), sample_rate=24000, bpm=120.0)
        self.assertEqual(context["audio_context"].shape,
                         (AUDIO_CONTEXT_CHANNELS, GLOBAL_CONTEXT_BINS))
        self.assertEqual(context["structure_times"].shape,
                         (GLOBAL_CONTEXT_BINS,))
        self.assertGreater(int(context["structure_mask"].sum()), 0)
        self.assertAlmostEqual(float(context["structure_step"]), 2.0)

    def test_whole_song_arranger_applies_keep_probability(self):
        class KeepDropModel:
            event_transformer_max_tokens = 32

            def arrange_event_features(self, features, frames, mask, **unused):
                count = frames.shape[1]
                result = {
                    "sequence_bundle_logits": torch.zeros(1, 1, count),
                    "sequence_keep_logits": torch.full((1, 1, count), -10.0),
                }
                for name, classes in (
                    ("formation_logits", len(FORMATION_TYPES)),
                    ("role_logits", len(GAMEPLAY_ROLES)),
                    ("size_logits", len(ENEMY_SIZES)),
                    ("motion_logits", len(ENEMY_MOTIONS)),
                    ("variant_logits", len(ENEMY_VARIANTS)),
                    ("boss_subtype_logits", len(BOSS_SUBTYPES)),
                ):
                    shape = ((1, classes, count) if name == "formation_logits"
                             else (1, 2, classes, count))
                    result[f"sequence_{name}"] = torch.zeros(shape)
                return result

        outputs = {
            "onset_logits": torch.full((1, 1, 10), -10.0),
            "event_features": torch.zeros(1, 2, 10),
            "bundle_logits": torch.zeros(1, 1, 10),
        }
        for name, classes in (
            ("formation_logits", len(FORMATION_TYPES)),
            ("role_logits", len(GAMEPLAY_ROLES)),
            ("size_logits", len(ENEMY_SIZES)),
            ("motion_logits", len(ENEMY_MOTIONS)),
            ("variant_logits", len(ENEMY_VARIANTS)),
            ("boss_subtype_logits", len(BOSS_SUBTYPES)),
        ):
            shape = ((1, classes, 10) if name == "formation_logits"
                     else (1, 2, classes, 10))
            outputs[name] = torch.zeros(shape)
        outputs["onset_logits"][0, 0, 4] = 4.0
        refined = arrange_whole_song(
            KeepDropModel(), outputs,
            config={
                "data": {"hop_length": 1, "sample_rate": 100},
                "train": {"candidate_proposal_threshold": 0.05},
            },
            threshold=0.35, audio_duration=0.1, bpm=0.0,
            beat_offset=0.0, beat_known=False, layout_orientation=0,
            device=torch.device("cpu"),
        )
        proposal = outputs["onset_logits"][0, 0, 4].sigmoid()
        keep = torch.tensor(-10.0).sigmoid()
        self.assertAlmostEqual(
            float(refined["onset_logits"][0, 0, 4].sigmoid()),
            float(proposal * keep), places=7)
        self.assertIn("keep_logits", refined)

    def test_long_event_windows_have_exact_ownership(self):
        count, maximum = 5000, 1536
        starts, edges = event_window_bounds(count, maximum)
        ownership = torch.zeros(count, dtype=torch.int32)
        for index, start in enumerate(starts):
            left, right = edges[index:index + 2]
            self.assertGreaterEqual(left, start)
            self.assertLessEqual(right, min(count, start + maximum))
            ownership[left:right] += 1
        self.assertTrue(torch.equal(ownership, torch.ones_like(ownership)))

    def test_decodes_joint_bundle_and_hierarchical_shared_enemy(self):
        frames = 12
        outputs = {
            "onset_logits": torch.full((1, 1, frames), -10.0),
            "bundle_logits": torch.full(
                (1, len(EVENT_BUNDLES), frames), -10.0),
            "formation_logits": torch.full(
                (1, len(FORMATION_TYPES), frames), -10.0),
            "role_logits": torch.full(
                (1, 2, len(GAMEPLAY_ROLES), frames), -10.0),
            "size_logits": torch.full(
                (1, 2, len(ENEMY_SIZES), frames), -10.0),
            "motion_logits": torch.full(
                (1, 2, len(ENEMY_MOTIONS), frames), -10.0),
            "variant_logits": torch.full(
                (1, 2, len(ENEMY_VARIANTS), frames), -10.0),
            "boss_subtype_logits": torch.full(
                (1, 2, len(BOSS_SUBTYPES), frames), -10.0),
            "duration_ratio_logits": torch.zeros((1, 2, frames)),
            "duration_log": torch.zeros((1, 2, frames)),
            "occupancy_logits": torch.full((1, 2, 2, frames), -10.0),
            "boss_state_logits": torch.full((1, 4, frames), -10.0),
            "boss_boundary_logits": torch.full((1, 1, frames), -10.0),
            "boss_transition_logits": torch.eye(4) * 10.0,
        }
        outputs["boss_state_logits"][:, 0] = 10.0
        outputs["onset_logits"][0, 0, 3] = 10.0
        outputs["bundle_logits"][0, EVENT_BUNDLES.index((1, 1)), 3] = 10.0
        outputs["formation_logits"][
            0, FORMATION_TYPES.index("shared_enemy"), 3] = 10.0
        outputs["role_logits"][:, :, GAMEPLAY_ROLES.index("ordinary"), 3] = 10.0
        outputs["size_logits"][:, :, ENEMY_SIZES.index("small"), 3] = 10.0
        outputs["motion_logits"][:, :, ENEMY_MOTIONS.index("normal"), 3] = 10.0
        outputs["variant_logits"][:, :, ENEMY_VARIANTS.index("a"), 3] = 10.0
        outputs["boss_subtype_logits"][:, :, 0, 3] = 10.0
        events = decode_batch(
            outputs, threshold=0.65, frame_seconds=0.01,
            vocabulary={}, audio_durations=[0.12], initial_off=True)[0]
        gameplay = [item for item in events if item["semantic_type"] != 0]
        self.assertEqual([item["ibms_id"] for item in gameplay], ["01", "01"])
        self.assertTrue(all(item["ibms_source"] == "hierarchical_model"
                            for item in gameplay))
        self.assertTrue(all(item["is_double"] for item in gameplay))
        self.assertTrue(all(item["boss_state"] == 0 for item in gameplay))

    def test_legacy_boss_threshold_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "状态序列"):
            decode_batch({}, threshold=0.65, boss_threshold=0.85,
                         frame_seconds=0.01, vocabulary={})

    def test_decoded_hold_keeps_pickup_and_degrades_conflicting_double(self):
        base = {"ibms_id": "01", "duration": 0.0, "is_double": False,
                "formation": "single", "_locked_shared": False}
        events = [
            {**base, "time": .2, "lane": 0, "semantic_type": 3,
             "ibms_id": "0F", "duration": .8},
            {**base, "time": .4, "lane": 0, "semantic_type": 7,
             "ibms_id": "23"},
            {**base, "time": .5, "lane": 0, "semantic_type": 1,
             "is_double": True, "formation": "shared_enemy",
             "_locked_shared": True},
            {**base, "time": .5, "lane": 1, "semantic_type": 1,
             "is_double": True, "formation": "shared_enemy",
             "_locked_shared": True},
        ]
        legal, report = enforce_decoded_sustain_priority(events)
        self.assertEqual([(e["time"], e["lane"], e["semantic_type"])
                          for e in legal], [(.2, 0, 3), (.4, 0, 7),
                                           (.5, 1, 1)])
        self.assertTrue(legal[-1]["legality_degraded_from_double"])
        self.assertFalse(legal[-1]["is_double"])
        self.assertEqual(report["removed_conflicting_events"], 1)
        self.assertEqual(report["degraded_double_onsets"], 1)

    def test_decoded_masher_blocks_both_lanes_including_pickups(self):
        base = {"ibms_id": "01", "duration": 0.0, "is_double": False,
                "formation": "single", "_locked_shared": False}
        events = [
            {**base, "time": .2, "lane": 0, "semantic_type": 8,
             "ibms_id": "0G", "duration": .8},
            {**base, "time": .4, "lane": 1, "semantic_type": 7,
             "ibms_id": "23"},
            {**base, "time": .6, "lane": 1, "semantic_type": 1},
        ]
        legal, report = enforce_decoded_sustain_priority(events)
        self.assertEqual(len(legal), 1)
        self.assertEqual(legal[0]["semantic_type"], 8)
        self.assertEqual(report["removed_conflicting_events"], 2)


if __name__ == "__main__":
    unittest.main()
