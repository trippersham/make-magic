"""Resolve a proposed recipient and independently chosen attacking entries (CR 508.4, 611.2c, 702.91a)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.ability_events import StatDelta, TokenResult
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity, attack_evidence, combat_triggers
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.typed_guards import PredicateContext

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.cel_program import Program
    from pipeline.transforms.strategy.combat_events import CombatMatches
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import Member


@dataclass(frozen=True)
class Defender:
    """A supplied defending player, the planeswalkers they control and the battles they protect."""

    player: str
    planeswalkers: tuple[str, ...] = ()
    battles: tuple[str, ...] = ()


@dataclass(frozen=True)
class TokenAttack:
    """One proposed creation. Only a complete legal assignment witnesses the group."""

    maker: Ability
    attack: Observation
    triggered: bool | None
    valid: bool | None
    entries: tuple[Observation, ...]
    choices: tuple[Member, ...]
    defenders: tuple[Defender, ...] | None

    @property
    def controller(self) -> str | None:
        """Keep the actual seat on the declaration. Entry listeners use relative controller roles."""
        return _identity(self.attack.facts.get('object_controller'))


@dataclass(frozen=True)
class Boost:
    """Keep the trigger even when a proposed recipient cannot receive its change."""

    triggered: bool | None
    applies: bool | None
    change: Observation | None = None
    delta: StatDelta | None = None
    until: str | None = None


@dataclass(kw_only=True)
class _BoostChange(Observation):
    """Keep the original combat when a pending change is rebound to its producer."""

    edge: Ability
    combat: str | None
    recipient: str | None
    declaration: tuple[tuple[str, str | None], ...]

    def check(self, port: Endpoint, *, holder: str | None, producer: bool = False) -> bool | None:
        valid = super().check(port, holder=holder, producer=producer)
        if not producer:
            return valid
        trigger = self.trigger
        attack = trigger.facts if trigger else {}
        return conjunction(
            (
                valid,
                None if trigger is None else _declaration(trigger, combat_triggers(self.edge, [trigger])),
                *(compare_values('eq', attack.get(role), value) for role, value in self.declaration),
                compare_values('eq', _identity(attack.get('occurrence')), self.combat),
                compare_values('eq', _identity(self.facts.get('occurrence')), self.combat),
                compare_values('eq', _identity(self.facts.get('object')), self.recipient),
            )
        )


def bound_change(edge: Ability, pending: Observation) -> bool | None:
    """Only the checked boost retains the declaration and its recipient."""
    if isinstance(pending, _BoostChange):
        return pending.edge is edge
    trigger = pending.trigger
    if trigger is None:
        return None
    combat = _identity(pending.facts.get('occurrence'))
    return conjunction((None, compare_values('eq', _identity(trigger.facts.get('occurrence')), combat)))


def _entry_states(program: Program, known: dict[str, bool]) -> list[tuple[bool, bool]]:
    """Exclude a Boolean pair only when CEL rejects it, even with other operands missing."""
    states = []
    for attacking, declared in product((False, True), repeat=2):
        facts = dict(known, attacking=attacking, declared=declared)
        if program.evaluate(PredicateContext(facts, {})) is not False:
            states.append((attacking, declared))
    return states


def entry_facts(maker: Ability) -> dict[str, bool]:
    """Project only mandatory creation facts. The full producer guard must still pass."""
    facts = {} if maker.tapped is None else {'tapped': maker.tapped}
    port = maker.output
    if port and port.event == 'token-created' and port.subject == 'created':
        known = dict(facts, token=True)
        for guard in port.guards:
            if guard.slot != 'object' or guard.snapshot != 'objects' or guard.selection or guard.any_of:
                continue
            required = guard.requirements
            if required.get('attacking') is True:
                facts['attacking'] = True
            if required.get('declared') is False:
                facts['declared'] = False
            program = guard.program
            if not program or program.names.isdisjoint({'event.attacking', 'event.declared'}):
                continue
            if 'attacking' in facts and 'declared' in facts:
                break
            # A conflicting extra condition can rule out every pair. Keep any
            # independent entry requirements so the full producer check rejects it.
            states = _entry_states(program, known) or _entry_states(program, {})
            if states and all(attacking for attacking, _ in states):
                facts['attacking'] = True
            if states and not any(declared for _, declared in states):
                facts['declared'] = False
    return facts


def _declared(graph: CompiledGraph, edge: Ability, attack: Observation) -> bool | None:
    """An attacking state alone cannot supply a declaration for either trigger."""
    if not edge.trigger or edge.trigger.event != 'creature-attacks' or edge.trigger.subject != 'self':
        raise ValueError('Expected a self attack trigger')
    return _declaration(attack, graph.combat_triggers(edge, [attack]))


def _declaration(attack: Observation, matches: CombatMatches) -> bool | None:
    """Use the same declaration evidence at resolution and during pending checks."""
    kind = attack.facts.get('attack_target_kind')
    return conjunction(
        (
            None if matches.unresolved else bool(matches.triggers),
            None if kind is None else kind in ('player', 'planeswalker', 'battle'),
            compare_values('eq', attack.facts.get('declared'), True),
            compare_values('eq', attack.facts.get('attacking', True), True),
        )
    )


def _destination(choice: Member, defenders: Sequence[Defender] | None, actor: str | None) -> bool | None:
    """The supplied set of defenders is complete. None means no set was supplied."""
    target = _identity(choice.facts.get('attack_target'))
    kind = choice.facts.get('attack_target_kind')
    if kind is not None and kind not in ('player', 'planeswalker', 'battle'):
        return False
    if not target or not kind or defenders is None or actor is None:
        return None
    for seat in defenders:
        if not _identity(seat.player) or seat.player == actor:
            continue
        if kind == 'player' and target == seat.player:
            return True
        if kind == 'planeswalker' and target in seat.planeswalkers:
            return True
        if kind == 'battle' and target in seat.battles:
            return True
    return False


def attacking_tokens(
    graph: CompiledGraph,
    maker: Ability,
    attack: Observation,
    choices: Sequence[Member],
    *,
    defenders: Sequence[Defender] | None,
) -> TokenAttack:
    """Bind distinct entrants to one mandatory maker. Do not inherit the attacker's destination."""
    triggered = _declared(graph, maker, attack)
    port = maker.output
    result = maker.printed_result
    if not port or not isinstance(result, TokenResult) or port.subject != 'created':
        raise ValueError('Expected a token creation on this trigger')
    proposal = TokenAttack(
        maker, attack, triggered, None, (), tuple(choices), None if defenders is None else tuple(defenders)
    )
    tokens = [t for t in graph.tokens if t.maker == maker.key and not t.unresolved_rule]
    state = entry_facts(maker)
    if (
        len(tokens) != 1
        or 'attacking' not in state
        or 'declared' not in state
        or result.optional is not False
        or maker.requires
        or maker.after
        or maker.payment_id
        or maker.conditions
    ):
        return proposal
    token = tokens[0]
    controller = proposal.controller
    checks = [
        triggered,
        token.actor == 'you',
        compare_values('eq', len(choices), token.quantity),
        compile_fragment('t:creature -t:battle')(token.subject()),
    ]
    entries = []
    seen = {maker.object_id}
    for member in choices:
        key = _identity(member.identity)
        if key is None:
            checks.append(None)
            continue
        checks.extend(
            (
                key not in seen and key not in attack.objects,
                member.kind == 'object',
                compare_values('eq', member.token, True),
                compare_values('eq', member.controller, controller),
                _destination(member, defenders, controller),
            )
        )
        if 'attacking_player' in member.facts:
            checks.append(compare_values('eq', _identity(member.facts['attacking_player']), controller))
        # The creator owns each new token. Choices may name that seat or its relative role.
        for owner in (member.owner, member.facts.get('object_owner')):
            if owner is not None and owner != token.actor:
                checks.append(compare_values('eq', owner, controller, strict=True))
        seen.add(key)
        facts = dict(
            state,
            object=key,
            source=maker.object_id,
            actor=token.actor,
            object_controller=controller,
            token=True,
            occurrence=attack.facts.get('occurrence'),
            attack_target=member.facts.get('attack_target'),
            attack_target_kind=member.facts.get('attack_target_kind'),
            attack_target_actor='opponent',
            destination='battlefield',
            cast=False,
            defender_present=True,
        )
        checks.extend(
            compare_values('eq', member.facts[k], value, strict=True) for k, value in facts.items() if k in member.facts
        )
        event = Observation(
            port.event, facts, {key: token.subject()}, cause=maker.source_id, producer_key=maker.key, trigger=attack
        )
        checks.extend(
            (attack_evidence(facts, declaration=False), event.check(port, holder=maker.object_id, producer=True))
        )
        entries.append(
            replace(
                event,
                event='creature-enters-battlefield',
                facts=dict(facts, object_owner=token.actor, object_controller=token.actor),
            )
        )
    valid = conjunction(checks)
    return replace(proposal, valid=valid, entries=tuple(entries) if valid else ())


def battle_cry(
    graph: CompiledGraph,
    edge: Ability,
    attack: Observation,
    recipient: Member,
    *,
    creation: TokenAttack | None = None,
    creation_first: bool | None = None,
) -> Boost:
    """Check one member of the fixed resolution set. Order constrains only a linked new entrant."""
    if edge.keyword_rule != 'battle-cry' or not edge.output or edge.output.event != 'power-toughness-changed':
        raise ValueError('Expected a battle cry result')
    triggered = _declared(graph, edge, attack)
    key = _identity(recipient.identity)
    checks = [
        triggered,
        recipient.kind == 'object',
        recipient.zone in (None, 'battlefield'),
        compare_values('eq', recipient.facts.get('object', key), key),
        compare_values('eq', recipient.facts.get('source', edge.object_id), edge.object_id),
        compare_values('eq', _identity(recipient.facts.get('occurrence')), _identity(attack.facts.get('occurrence'))),
    ]
    if creation is not None:
        if not any(creation.maker is row for row in graph.abilities) or creation.maker.object_id != edge.object_id:
            return Boost(triggered, False)
        # Replay the exact assignment, including cardinality and maker. A supplied receipt cannot certify itself.
        replay = attacking_tokens(
            graph, creation.maker, creation.attack, creation.choices, defenders=creation.defenders
        )
        checks.extend(
            (
                replay.valid,
                replay == creation,
                compare_values('eq', creation_first, True),
                compare_values('eq', recipient.token, True),
                compare_values('eq', recipient.controller, creation.controller),
            )
        )
        for role in ('object', 'object_controller', 'occurrence', 'attack_target', 'attack_target_kind'):
            checks.append(compare_values('eq', creation.attack.facts.get(role), attack.facts.get(role)))
        if replay.valid and key:
            checks.append(any(entry.facts['object'] == key for entry in replay.entries))
    elif creation_first is not None:
        checks.append(None)
    facts = dict(recipient.facts, source=edge.object_id, object=key, object_controller=recipient.controller)
    current = {key: recipient.resolution} if key and recipient.resolution else {}
    event = _BoostChange(
        edge.output.event,
        facts,
        current,
        current,
        cause=edge.source_id,
        producer_key=edge.key,
        trigger=attack,
        edge=edge,
        combat=_identity(attack.facts.get('occurrence')),
        recipient=key,
        declaration=tuple(
            (role, attack.facts.get(role))
            for role in ('object', 'object_controller', 'actor', 'attack_target', 'attack_target_kind')
        ),
    )
    checks.append(event.check(edge.output, holder=edge.object_id, producer=True))
    applies = conjunction(checks)
    if not applies:
        return Boost(triggered, applies)
    return Boost(triggered, applies, event, StatDelta(power=1, toughness=0, per=None), 'end-of-turn')
