"""CR 702.116. Bind the attack to the recipient and keep each creation on its own trigger."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import corpus_triggers
from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction, sorcery_timing
from pipeline.transforms.strategy.combat_events import _identity, proposed_attack
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.provision_copies import CopyValues
    from pipeline.transforms.strategy.token_derivation import Token


def _equipped(grant: Ability) -> bool:
    """Only an unconditional continuous grant to the equipped creature supplies this listener."""
    result = grant.printed_result
    return bool(
        grant.output
        and grant.output.granted_keyword == 'myriad'
        and isinstance(grant.declaration, ac.StaticAbility)
        and isinstance(result, ev.GrantResult)
        and isinstance(result.subject, ev.Ref)
        and result.subject.origin == 'self'
        and result.subject.via == 'equipped'
        and result.until == 'while-source-applies'
        and not (
            grant.declaration.modifies
            or result.optional
            or result.grant_amount
            or result.guards
            or grant.conditions
            or grant.requires
            or grant.after
            or grant.holder
            or grant.granted_by
        )
    )


def granted(abilities: Sequence[Ability], cards: list[dict], rule_edges: Callable[..., list[Ability]]) -> list[Ability]:
    """Carry the issuer's attachment predicate onto each potential bearer's own declaration."""
    result = []
    rules = None
    for grant in abilities:
        if not grant.output or grant.output.granted_keyword != 'myriad' or not _equipped(grant):
            continue
        rules = rules or AttachmentRules(abilities)
        row = corpus_triggers.resolve('Myriad', 'Myriad', 1)
        issuer = Guard(condition=f'event.attachment == "{grant.position}"')
        for pos, card in enumerate(cards):
            if (
                not card.get('name')
                or rules.legal(
                    grant.object_id, cards[grant.position], card, recipient_id=str(pos), actor=None, token=False
                )
                is not True
            ):
                continue
            edges = rule_edges(row, [grant.evidence], card, pos, 1, keyword='myriad', occurrence=grant.occurrence)
            for edge in edges:
                assert edge.trigger
                guards = [*edge.trigger.guards, *grant.output.guards, issuer]
                bound = replace(
                    edge,
                    trigger=edge.trigger.model_copy(update={'guards': guards}),
                    branch=f'grant@{grant.key}-{edge.branch}',
                    line=grant.line,
                    granted_by=grant.key,
                    action_id=(grant.key, pos),
                    source_clause=grant.source_clause,
                )
                result.append(corpus_triggers.bind_holder(bound, card))
    return result


@dataclass(frozen=True)
class Choice:
    """One accepted offer. Omit an opponent to decline. Token IDs denote fresh incarnations."""

    opponent: str
    token: str
    planeswalker: str | None = None


@dataclass(frozen=True)
class _Resolution:
    """Keep the elected group separate from the mutable observations returned to the caller."""

    maker: Ability
    opponents: frozenset[str] | None
    choices: tuple[Choice, ...]
    entries: tuple[Observation, ...]
    cleanup: Ability
    copied: CopyValues | None


def _same(actual: object, expected: object) -> bool | None:
    """Missing evidence cannot establish a mismatch or discharge a requirement."""
    if actual is None and expected is not None:
        return None
    return type(actual) is type(expected) and actual == expected


def _receipt(actual: Observation | None, expected: Observation) -> bool | None:
    """Check the creation and its declaration against the same elected token."""
    if actual is None:
        return None
    return conjunction(
        (
            actual.event == expected.event,
            _same(actual.cause, expected.cause),
            _same(actual.producer_key, expected.producer_key),
            _same(actual.action, expected.action),
            _same(actual.resolution, expected.resolution),
            *(_same(actual.facts.get(k), v) for k, v in expected.facts.items()),
            *(_same(actual.objects.get(k), v) for k, v in expected.objects.items()),
            not (actual.facts.keys() - expected.facts.keys()),
            _receipt(actual.trigger, expected.trigger) if expected.trigger else actual.trigger is None,
        )
    )


@dataclass(frozen=True)
class Evidence:
    """An invalid resolution proposal cannot erase a declared attack or create a delayed trigger."""

    triggered: bool | None
    possible: bool | None
    controller: str | None
    defender: str | None
    entries: tuple[Observation, ...] = ()
    cleanup: Ability | None = None
    _resolution: _Resolution | None = field(default=None, repr=False)

    def exiles(self, entry: Observation, *, present: bool | None, combat: str | None, step: str | None) -> bool | None:
        """CR 603.7c. Check one creation receipt and its continued presence at delayed resolution."""
        if not self.cleanup:
            return None if self.possible is None or self.entries else False
        use = self._resolution
        if use is None:
            return None
        token = _identity(entry.facts.get('object'))
        issued = next((e for e in self.entries if e.facts.get('object') == token), None)
        return conjunction(
            (
                self.triggered,
                self.possible,
                self.cleanup is use.cleanup,
                _same(self.controller, use.entries[0].facts['object_controller']),
                self.cleanup.created_by == use.maker.key,
                self.cleanup.source_id == use.maker.source_id,
                compare_values('eq', step, 'end-of-combat'),
                _same(_identity(combat), use.entries[0].facts['occurrence']),
                compare_values('eq', present, True),
                disjunction(
                    conjunction(
                        (_receipt(entry, original), _receipt(issued, original) if issued is not entry else True)
                    )
                    for original in use.entries
                ),
            )
        )


@dataclass(kw_only=True)
class ExileObservation(Observation):
    """Supply the creation receipt as trigger and the current combat as occurrence."""

    proof: Evidence | None = None
    present: bool | None = None
    step: str | None = None


def bound_exile(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """A delayed edge alone cannot identify a particular resolution's surviving tokens."""
    if not isinstance(pending, ExileObservation) or pending.proof is None:
        return None
    proof = pending.proof
    use = proof._resolution
    if use is None:
        return False if proof.possible is False else None
    if pending.trigger is None:
        return None
    if edge is not use.cleanup or not any(a is use.maker for a in graph.abilities):
        return False
    declaration = use.entries[0].trigger
    assert declaration
    replay = evidence(
        graph,
        use.maker,
        declaration,
        chooser=proof.controller,
        opponents=use.opponents,
        choices=use.choices,
        copied=use.copied,
    )
    entry = pending.trigger
    token = _identity(entry.facts.get('object'))
    return conjunction(
        (
            replay.possible,
            replay.cleanup is edge and replay.entries == use.entries if replay.possible is True else None,
            _same(_identity(pending.facts.get('object')), token) if token else None,
            compare_values('eq', pending.facts.get('token'), True),
            proof.exiles(entry, present=pending.present, combat=pending.facts.get('occurrence'), step=pending.step),
        )
    )


def _defender(attack: Observation) -> tuple[str | None, bool | None]:
    """CR 508.5. Use the attacked permanent's controller or protector at declaration."""
    facts = attack.facts
    kind = facts.get('attack_target_kind')
    target = _identity(facts.get('attack_target'))
    player = _identity(facts.get('defending_player'))
    checks: list[bool | None] = []
    if kind == 'player':
        seat = target
    elif kind in ('planeswalker', 'battle'):
        permanent = attack.objects.get(target or '', {})
        if 'type_line' in permanent:
            checks.append(compile_fragment(f't:{kind}')(permanent))
        seat = _identity(permanent.get('controller' if kind == 'planeswalker' else 'protector'))
    else:
        return None, False if kind else None
    if seat and player:
        checks.append(seat == player)
    defender = seat or player
    checks.append(compare_values('ne', defender, facts.get('object_controller')))
    return defender, conjunction(checks)


def _destination(attack: Observation, opponent: str | None, kind: str | None, identity: str | None) -> bool | None:
    """The copy attacks the chosen opponent or a planeswalker they control at resolution."""
    if kind == 'player':
        return compare_values('eq', identity, opponent)
    if kind != 'planeswalker':
        return False if kind else None
    identity = _identity(identity)
    if identity is None:
        return None
    target = (attack.resolution or {}).get(identity, {})
    return conjunction(
        (
            compile_fragment('t:planeswalker')(target),
            compare_values('eq', target.get('controller'), opponent),
        )
    )


def _declaration(graph: CompiledGraph, maker: Ability, attack: Observation) -> bool | None:
    """Check the bearer and its grant at declaration, even for a single pending result."""
    facts = attack.facts
    triggers: list[bool | None] = [
        proposed_attack(graph, maker, attack),
        _same(facts.get('source', maker.object_id), maker.object_id),
        compare_values('eq', facts.get('declared'), True),
        compare_values('eq', facts.get('attacking', True), True),
    ]
    if attack.cause is not None or attack.producer_key is not None:
        # The attack has its own producer, distinct from the triggered ability.
        triggers.append(
            any(
                port.event == 'creature-attacks'
                and source.object_id == maker.object_id
                and attack.cause in (None, source.source_id)
                and attack.producer_key in (None, source.key)
                for source, port in graph.supplies
            )
        )
    if maker.granted_by:
        # An observed change to the Equipment can disprove attachment. A
        # change after this attack cannot undo an independent trigger.
        source = str(maker.granted_by[0])
        if source in attack.objects:
            equipment = attack.objects[source]
            triggers.append(compare_values('eq', equipment.get('zone', 'battlefield'), 'battlefield'))
            triggers.append(
                AttachmentRules(graph.abilities).legal(
                    source,
                    equipment,
                    attack.objects.get(maker.object_id, {}),
                    recipient_id=maker.object_id,
                    actor=None,
                    token=False,
                )
            )
        triggers.append(
            any(
                a.key == maker.granted_by
                and _equipped(a)
                and a.evidence == maker.evidence
                and a.occurrence == maker.occurrence
                for a in graph.abilities
            )
        )
    return conjunction(triggers)


def _copy_token(graph: CompiledGraph, maker: Ability) -> Token | None:
    """Require one copy and token definition on this trigger, including its grant."""
    copies = [
        e
        for e in graph.abilities
        if e.source_id == maker.source_id
        and e.keyword_rule == 'myriad'
        and e.output
        and e.output.event == 'creature-copied'
        and e.trigger == maker.trigger
    ]
    tokens = [t for t in graph.tokens if t.maker == maker.key and t.original == maker.position and t.tapped]
    return tokens[0] if len(copies) == len(tokens) == 1 else None


def bound_attack(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """Bind a copy or its token to the same combat as the attack that supplied it."""
    attack = pending.trigger
    if attack is None:
        return None
    facts = pending.facts
    defender, valid = _defender(attack)
    checks = [
        _declaration(graph, edge, attack),
        valid,
        compare_values('eq', _identity(facts.get('occurrence')), _identity(attack.facts.get('occurrence'))),
    ]
    if pending.event == 'token-created':
        controller = _identity(attack.facts.get('object_controller'))
        opponent = _identity(facts.get('defending_player'))
        # A relative label alone cannot identify an opponent in a team game.
        opponents = facts.get('opponents')
        checks.extend(
            (
                _copy_token(graph, edge) is not None,
                compare_values('eq', _identity(facts.get('object_controller')), controller),
                compare_values('ne', opponent, defender),
                compare_values('ne', opponent, controller),
                opponent in opponents and controller not in opponents
                if isinstance(opponents, (tuple, list, frozenset)) and opponent and controller
                else None,
                compare_values('eq', facts.get('attack_target_actor'), 'opponent'),
                _destination(attack, opponent, facts.get('attack_target_kind'), _identity(facts.get('attack_target'))),
                compare_values('eq', facts.get('tapped'), edge.tapped),
                compare_values('eq', facts.get('attacking'), True),
                compare_values('eq', facts.get('declared'), False),
            )
        )
    return conjunction(checks)


def evidence(
    graph: CompiledGraph,
    maker: Ability,
    attack: Observation,
    *,
    chooser: str | None,
    opponents: frozenset[str] | None,
    choices: Sequence[Choice],
    copied: CopyValues | None = None,
) -> Evidence:
    """Test an election against the controller's supplied opponents, without inferring any board state.

    Supply attachment and attached_to at declaration for an equipped bearer. The attack
    retains the combat occurrence. For a bearer already copying another
    permanent, supply its accepted choice and the current or last battlefield
    identity. Temporary animation and the Equipment grant do not transfer.
    """
    if not (maker.keyword_rule == 'myriad' and maker.output and maker.output.event == 'token-created'):
        raise ValueError('Expected a Myriad token maker')
    triggered = _declaration(graph, maker, attack)
    if triggered is not True:
        return Evidence(triggered, triggered, None, None)

    facts = attack.facts
    controller = _identity(facts.get('object_controller'))
    defender, valid = _defender(attack)
    token = _copy_token(graph, maker)
    tests: list[bool | None] = [
        valid,
        compare_values('eq', _identity(chooser), controller),
        None if opponents is None else controller not in opponents,
        token is not None,
    ]
    subject = token.subject() if token else {}
    attacking: bool | None = True
    if copied is not None:
        from pipeline.transforms.strategy.provision_copies import copied_face

        allowed, subject = copied_face(graph, copied, maker.object_id)
        current = (attack.resolution or {}).get(maker.object_id, {})
        bearer = (
            attack.objects.get(maker.object_id, {}) if current.get('zone') not in (None, 'battlefield') else current
        )
        tests.extend((allowed, compare_values('eq', bearer.get('name'), subject.get('name'))))
        attacking = compile_fragment('t:creature')(subject)
        if attacking is None:
            tests.append(None)
    selected: set[str] = set()
    identities = {str(i) for i in range(len(graph.sources))} | attack.objects.keys() | (attack.resolution or {}).keys()
    for choice in choices:
        tests.extend(
            (
                None if opponents is None else choice.opponent in opponents,
                compare_values('ne', _identity(choice.opponent), defender),
                choice.opponent not in selected,
                choice.token not in identities if _identity(choice.token) else None,
                _destination(attack, choice.opponent, 'planeswalker', choice.planeswalker)
                if choice.planeswalker is not None
                else True,
            )
        )
        selected.add(choice.opponent)
        identities.add(choice.token)
    possible = conjunction(tests)
    if possible is not True or not choices:
        return Evidence(True, possible, controller, defender)

    assert token is not None
    entries = tuple(
        Observation(
            'creature-enters-battlefield' if attacking else 'permanent-enters-battlefield',
            {
                'source': maker.object_id,
                'object': choice.token,
                'object_controller': controller,
                'actor': 'you',
                'token': True,
                'tapped': maker.tapped,
                'attacking': attacking,
                'declared': False,
                'occurrence': facts['occurrence'],
                **(
                    {
                        'attack_target': choice.planeswalker or choice.opponent,
                        'attack_target_kind': 'planeswalker' if choice.planeswalker else 'player',
                        'attack_target_actor': 'opponent',
                        'defending_player': choice.opponent,
                        'opponents': tuple(sorted(opponents)) if opponents is not None else None,
                    }
                    if attacking
                    else {}
                ),
            },
            {choice.token: deepcopy(subject)},
            cause=maker.source_id,
            trigger=attack,
            producer_key=maker.key,
        )
        for choice in choices
    )
    delayed = [
        a
        for a in graph.abilities
        if a.created_by == maker.key
        and a.kind == 'delayed'
        and a.output
        and a.output.event == 'card-exiled'
        and a.source_id == maker.source_id
    ]
    cleanup = delayed[0] if len(delayed) == 1 else None
    use = _Resolution(maker, opponents, tuple(choices), deepcopy(entries), cleanup, copied) if cleanup else None
    return Evidence(True, True, controller, defender, entries, cleanup, use)


@dataclass(frozen=True)
class EquipEvidence:
    activated: bool | None
    attached: bool | None


def equip(graph: CompiledGraph, edge: Ability, target: Observation) -> EquipEvidence:
    """CR 702.6. Test ordinary Equip at the printed price against one proposed targeting occurrence.

    Supply both snapshots keyed by incarnation, including controller and zone. Priority
    and turn_player identify seats. An animated Equipment can still activate the ability.
    """
    if not (
        edge.keyword_rule == 'equip'
        and edge.output
        and edge.cost
        and edge.cost.mana
        and any(e is edge for e in graph.abilities)
    ):
        raise ValueError('Expected the Equip action in this graph')
    (targeting,) = [port for source, port in graph.supplies if source is edge and port.event == 'became-target']
    facts = target.facts
    source = edge.object_id
    recipient = _identity(facts.get('object'))
    controller = _identity(target.objects.get(source, {}).get('controller'))
    rules = AttachmentRules(graph.abilities)

    def legal(snapshot: dict[str, dict]) -> bool | None:
        """Recheck target legality relative to the original activating player."""
        obj = snapshot.get(recipient or '', {})
        attachment = snapshot.get(source, {})
        return conjunction(
            (
                compare_values('eq', attachment.get('zone'), 'battlefield'),
                compare_values('eq', obj.get('zone'), 'battlefield'),
                compare_values('eq', _identity(obj.get('controller')), controller),
                rules.target_legal(recipient or '', source=attachment, controller='you', object_controller='you'),
            )
        )

    timing = sorcery_timing(
        compare_values('eq', _identity(facts.get('priority')), controller),
        conjunction(
            (
                compare_values('eq', facts.get('main_phase'), True),
                compare_values('eq', _identity(facts.get('turn_player')), controller),
            )
        ),
        compare_values('eq', facts.get('empty_stack'), True),
    )
    activated = conjunction(
        (
            target.cause == edge.source_id if target.cause else None,
            target.producer_key == edge.key if target.producer_key else None,
            compare_values('eq', facts.get('source'), source),
            compare_values('eq', facts.get('mana_paid'), edge.cost.mana),
            target.check(targeting, holder=source, producer=True),
            timing,
            legal(target.objects),
        )
    )
    current = target.resolution or {}
    attached = replace(target, event=edge.output.event, objects=current)
    return EquipEvidence(
        activated,
        conjunction(
            (
                activated,
                legal(current),
                attached.check(edge.output, holder=source, producer=True),
                rules.legal(
                    source,
                    current.get(source, {}),
                    current.get(recipient or '', {}),
                    recipient_id=recipient or '',
                    actor='you',
                    token=False,
                ),
            )
        ),
    )
