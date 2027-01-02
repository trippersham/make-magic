"""Keep a completed payment independent of reusable input buffers.

The graph owns the ability, action and selection identities. The caller owns
the dictionaries of supplied facts. Copy only the latter on commitment.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, replace

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence


def _member(member: Member) -> Member:
    return replace(member, facts=deepcopy(dict(member.facts)), resolution=deepcopy(member.resolution))


def snapshot(item: Observation) -> Observation:
    """Preserve the graph references while detaching the payment and its input evidence."""
    proof = item.participants
    if proof is not None:
        proof = replace(
            proof,
            assignments={slot: tuple(map(_member, group)) for slot, group in proof.assignments.items()},
            pools={
                name: replace(pool, members=tuple(map(_member, pool.members))) for name, pool in proof.pools.items()
            },
        )
    return replace(
        item,
        facts=deepcopy(item.facts),
        objects=deepcopy(item.objects),
        resolution=deepcopy(item.resolution),
        trigger=snapshot(item.trigger) if item.trigger else None,
        participants=proof,
    )


def same_evidence(left: object, right: object) -> bool:
    """CEL distinguishes a true flag, the integer 1 and the decimal 1.0.

    Follow only the evidence records. Action and graph references never
    require traversal into the graph that produced the receipt.
    """
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(same_evidence(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(same_evidence(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, (Observation, CastPaymentTotal, ParticipantEvidence, CandidatePool, Member)):
        return all(same_evidence(getattr(left, f.name), getattr(right, f.name)) for f in fields(left) if f.compare)
    return left == right
