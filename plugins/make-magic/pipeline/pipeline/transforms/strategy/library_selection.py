"""Check proposed library prefixes without choosing cards or assuming a deck order."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, covers, disjoint
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy import ability_participants as p
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member


def _rank(member: Member) -> int | None:
    """Only an explicit integral rank can establish a place in this library."""
    value = member.facts.get('library_rank')
    return value if type(value) is int and value > 0 else None


def _ranks(members: tuple[Member, ...], *, ordered: bool, missing: int = 0) -> bool | None:
    """Missing ranks stay unknown; supplied invalid or contradictory ranks fail."""
    tests: list[bool | None] = []
    known = []
    for index, member in enumerate(members, 1):
        rank = _rank(member)
        if member.facts.get('library_rank') is None:
            tests.append(None)
        elif rank is None:
            tests.append(False)
        else:
            known.append(rank)
            if ordered:
                tests.append(True if rank == index else None if index < rank <= index + missing else False)
    tests.append(len(known) == len(set(known)))
    if ordered:
        tests.append(known == sorted(known))
    return conjunction(tests)


def _identities(members: tuple[Member, ...]) -> bool | None:
    """An unknown occurrence cannot establish identity, including uniqueness."""
    known = [m.identity for m in members if m.identity]
    return conjunction((len(known) == len(set(known)), None if len(known) != len(members) else True))


def _consistent(selected: tuple[Member, ...], observed: tuple[Member, ...]) -> bool | None:
    """Both descriptions of one rank or occurrence must agree on known facts."""
    tests: list[bool | None] = []
    by_id = {m.identity: m for m in observed if m.identity}
    by_rank = {(m.owner, _rank(m)): m for m in observed if m.owner and _rank(m) is not None}
    for member in selected:
        other = by_id.get(member.identity) if member.identity else None
        if other is not None:
            for key in ('kind', 'owner', 'zone', 'token', 'position'):
                left, right = getattr(member, key), getattr(other, key)
                if left is not None and right is not None:
                    tests.append(left == right)
            left, right = _rank(member), _rank(other)
            if left is not None and right is not None:
                tests.append(left == right)
        ranked = by_rank.get((member.owner, _rank(member))) if member.owner else None
        if ranked is not None:
            tests.append(compare_values('eq', member.identity, ranked.identity))
    return conjunction(tests)


def _prefix(
    top: int | p.LibraryThrough,
    selected: tuple[Member, ...],
    pool: CandidatePool | None,
    *,
    eligible: Callable[[Member], bool | None],
    card: Callable[[Member], dict],
    missing: int = 0,
) -> bool | None:
    """Prove the boundary from an explicit prefix, a first match, or a known end."""
    observed = pool.members if pool else ()
    tests = [
        _identities(selected),
        _identities(observed),
        _ranks(selected, ordered=True, missing=missing),
        _ranks(observed, ordered=False),
        _consistent(selected, observed),
    ]
    tests.extend(eligible(m) for m in (*selected, *observed))
    # A complete library has exactly ranks 1..N. Missing facts cannot prove its end.
    complete = bool(pool and pool.complete)
    ranks = [_rank(m) for m in observed]
    if complete:
        if None in ranks:
            tests.append(None)
            complete = False
        else:
            tests.append(set(ranks) == set(range(1, len(observed) + 1)))
        tests.append(covers((m.identity for m in observed), (m.identity for m in selected)))
    if isinstance(top, int):
        tests.append(len(selected) <= top)
        tests.extend(rank <= top for m in selected if (rank := _rank(m)) is not None)
        if len(selected) == top:
            boundary: bool | None = True
        elif complete:
            boundary = len(selected) == len(observed)
        elif any(rank is not None and rank > len(selected) for rank in ranks):
            boundary = False
        else:
            boundary = None
    else:
        predicate = compile_fragment(object_fragment(top.through))
        matches = [predicate(card(m)) for m in selected]
        # Any earlier hit makes every later selected card an excess card.
        tests.extend(None if hit is None else not hit for hit in matches[:-1])
        if (matches and matches[-1] is True) or (complete and len(selected) == len(observed)):
            boundary = True
        elif (not matches or matches[-1] is False) and any(rank is not None and rank > len(selected) for rank in ranks):
            boundary = False
        else:
            boundary = None
        # A shared occurrence cannot be both a stopping card and a nonmatch.
        by_id = {m.identity: m for m in observed if m.identity}
        for member, hit in zip(selected, matches, strict=True):
            other = by_id.get(member.identity) if member.identity else None
            if other is not None and hit is not None:
                observed_hit = predicate(card(other))
                if observed_hit is not None:
                    tests.append(hit is observed_hit)
    tests.append(None if boundary is False and missing else boundary)
    return conjunction(tests)


def evaluate_library(
    count: p.LibraryCount,
    selected: tuple[Member, ...],
    pool: CandidatePool | None,
    *,
    actor: str | None,
    assignments: Mapping[str, tuple[Member, ...]],
    slots: Mapping[str, p.NamedSlot],
    results: Mapping[str, bool | None],
    eligible: Callable[[Member], bool | None],
    card: Callable[[Member], dict],
) -> tuple[bool | None, dict[str, bool | None]]:
    """Check owner partitions independently and retain each known prefix witness.

    The caller passes results only for earlier declarations. A prior controller
    is evidence about the selected battlefield object, not its owner or its move.
    CandidatePool.groups supplies the roster; completeness describes library rows.
    """
    tests: list[bool | None] = [_identities(selected)]
    observed = pool.members if pool else ()
    tests.extend((_identities(observed), _consistent(selected, observed)))
    # A row without an owner cannot be checked inside any partition.
    for member in (*selected, *observed):
        if not member.owner or member.owner == 'either':
            tests.extend((None, _ranks((member,), ordered=False), eligible(member)))
    if isinstance(count.top, int):
        tests.extend(rank <= count.top for m in selected if (rank := _rank(m)) is not None)
    owner = count.owner
    if owner == 'each-player':
        roster = pool.groups if pool else ()
        tests.append(True if roster else None)
        tests.append(len(set(roster)) == len(roster))
        tests.append(all(isinstance(who, str) and bool(who.strip()) and who != 'either' for who in roster))
        owners = tuple(dict.fromkeys(roster))
        if actor and roster:
            tests.append(actor in roster)
    else:
        if owner == 'you':
            who = actor
        else:
            choices = assignments.get(owner.origin)
            tests.append(results.get(owner.origin))
            if owner.origin not in slots or owner.origin not in results:
                tests.append(None)
            if choices is None:
                who = None
            elif len(choices) != 1:
                tests.append(False)
                who = None
            else:
                member = choices[0]
                tests.extend((member.kind == 'object', None if member.zone is None else member.zone == 'battlefield'))
                # The battlefield supplier cannot also be a card in the library prefix.
                tests.append(disjoint((member.identity,), (m.identity for m in selected)))
                who = member.controller
        tests.append(True if who and who != 'either' else None)
        owners = (who,) if who and who != 'either' else ()
    if owner != 'each-player' and isinstance(count.top, int):
        tests.append(len(selected) <= count.top)
    groups: dict[str, bool | None] = {}
    # Check known rows even when the owner supplier or roster is missing.
    known = tuple(
        dict.fromkeys((*owners, *(m.owner for m in (*selected, *observed) if m.owner and m.owner != 'either')))
    )
    unknown_selected = sum(not m.owner or m.owner == 'either' for m in selected)
    unknown_pool = any(not m.owner or m.owner == 'either' for m in observed)
    for who in known:
        members = tuple(m for m in selected if m.owner == who)
        if owner != 'each-player' and who not in owners and not members:
            # A pool can contain other libraries without proposing any of their cards.
            continue
        local = None
        if pool:
            from pipeline.transforms.strategy.participant_assignments import CandidatePool

            local = CandidatePool(
                tuple(m for m in observed if m.owner == who), complete=pool.complete and not unknown_pool
            )
        status = _prefix(count.top, members, local, eligible=eligible, card=card, missing=unknown_selected)
        if who not in owners:
            status = conjunction((status, None if not owners else False))
        groups[who] = status
    tests.extend(groups.values())
    return conjunction(tests), groups
