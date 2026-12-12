"""Public prose disclaimers shared across the recommend phase.

Both strings mark output as *pending the deck-comparison strength model*: one is
the degraded-ordering note on a result, the other the per-candidate verdict
disclaimer. They live here, as public names, so ``rank`` consumes them without
reaching into ``generate``/``judgment`` module privates — the two phases cannot
drift out of sync, and stripping/re-appending during re-ranking stays idempotent.
"""

from __future__ import annotations

__all__ = ('DEGRADED_ORDER_NOTE', 'PENDING_STRENGTH')

#: Result-level note: generation's ordering is a transparent structural fallback,
#: dropped by ``rank`` once the strength model flips the ordering to ``strength_model``.
DEGRADED_ORDER_NOTE = (
    'ordering is degraded_structural (support/connectivity delta), a transparent '
    'fallback pending the deck-comparison strength model; it is not a strength ranking'
)

#: Per-candidate verdict disclaimer appended by ``judgment`` and stripped by ``rank``
#: before re-appending a strength clause (keeps a second ``rank_result`` pass identical).
PENDING_STRENGTH = 'Degraded structural verdict — strength ranking is pending the deck-comparison model.'
