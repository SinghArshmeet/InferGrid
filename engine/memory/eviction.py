"""Eligibility-aware LRU eviction selection policy (disabled by default)."""

from __future__ import annotations

from engine.memory.contracts import EvictionCandidate


def select_eviction_candidates(
    candidates: list[EvictionCandidate],
    *,
    required_bytes: int,
    max_attempts: int = 2,
) -> tuple[list[EvictionCandidate], int]:
    """Select the minimum LRU subset of strictly eligible idle models to reclaim memory.

    Returns ``(selected_candidates, skipped_ineligible_count)``.
    Never selects active, required-READY, pinned, transitioning, queued, leased,
    in-flight, non-ready, uncertain-ownership, or non-evictable instances.
    """
    if max_attempts <= 0 or required_bytes <= 0:
        return [], 0

    eligible: list[EvictionCandidate] = []
    skipped = 0
    for cand in candidates:
        if cand.is_eligible:
            eligible.append(cand)
        else:
            skipped += 1

    # Strict LRU order (oldest last_used_ns first, deterministic key tie-break).
    eligible.sort(key=lambda c: (c.last_used_ns, c.runtime_key))

    selected: list[EvictionCandidate] = []
    reclaimed = 0
    for cand in eligible:
        if len(selected) >= max_attempts:
            break
        selected.append(cand)
        reclaimed += max(0, cand.estimated_reclaim_bytes)
        if reclaimed >= required_bytes:
            break
    return selected, skipped
