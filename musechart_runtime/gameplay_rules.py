"""Single source of truth for v6.1 gameplay legality."""
from __future__ import annotations


PICKUP_TYPES = frozenset((6, 7))
SUSTAIN_TYPES = frozenset((3, 8))

# Stored with every prepared chart so raw source events remain auditable while
# only the canonical subset becomes a training target.
CANONICAL_DROP_REASONS = (
    "kept",
    "ambiguous_same_lane",
    "pruned_bundle",
    "context_free_pickup_bundle",
    "sustain_conflict",
)
CANONICAL_DROP_REASON_INDEX = {
    name: index for index, name in enumerate(CANONICAL_DROP_REASONS)
}


def sustain_blocks(
    owner_type: int,
    owner_lane: int,
    other_type: int,
    other_lane: int,
) -> bool:
    """Return whether an active sustain rejects a later gameplay event.

    Type 3 holds only occupy their own lane and still permit pickups. Type 8
    mashers occupy both lanes and reject every gameplay semantic, including
    pickups. Boss controls use semantic 0 and are never gameplay conflicts.
    """
    owner_type = int(owner_type)
    other_type = int(other_type)
    if other_type <= 0:
        return False
    if owner_type == 3:
        return int(owner_lane) == int(other_lane) and other_type not in PICKUP_TYPES
    if owner_type == 8:
        return True
    return False


def bundle_block_table(event_bundles) -> list[list[list[float]]]:
    """Return bundle x candidate-lane x hold/mash blocking indicators."""
    table = []
    for pair in event_bundles:
        lanes = []
        for lane, semantic_type in enumerate(pair):
            lanes.append([
                float(sustain_blocks(3, lane, semantic_type, lane)),
                float(sustain_blocks(8, 0, semantic_type, lane)),
            ])
        table.append(lanes)
    return table
