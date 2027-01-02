"""Land play allowances and access to a particular zone are independent of using either."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import ConfigDict, Field, PositiveInt

from pipeline.transforms.strategy.ability_participants import Closed, Text
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction


class AdditionalPlays(Closed):
    """Increase the player's land allowance per turn. This supplies no origin permission."""

    kind: Literal['additional-plays']
    count: PositiveInt = Field(description='Additional plays, excluding the ordinary allowance.')


class LandOrigin(Closed):
    """Permit a land from the acting player's zone without increasing the number of plays."""

    kind: Literal['allow-origin']
    origin: Literal['graveyard', 'library-top']
    owner: Literal['actor'] = Field(description='The proposed card must belong to the acting player.')


class LandRule(Closed):
    """Change one term of a proposed land play on the acting player's own turn."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'operation': 'play-land',
                    'clause': 'You may play an additional land on each of your turns.',
                    'actor': 'you',
                    'fragment': 't:land',
                    'duration': 'while-source-applies',
                    'disposition': {'kind': 'additional-plays', 'count': 1},
                }
            ]
        }
    )
    kind: ClassVar[Literal['regulate']] = 'regulate'
    operation: Literal['play-land']
    clause: Text = Field(description='Cite the complete granting clause on its own line or embedded ability.')
    actor: Literal['you', 'either'] = Field(description='Use either for each player on their respective turns.')
    fragment: Text = Field(description='Scryfall land filter including t:land and all subtype restrictions.')
    duration: Literal['while-source-applies', 'end-of-turn']
    disposition: AdditionalPlays | LandOrigin

    def check_selector(self) -> None:
        """Limit this family to a conjunction of positive types containing the land type."""
        compile_fragment(self.fragment)
        terms = self.fragment.casefold().split()
        if not {'t:land', 'type:land'}.intersection(terms) or not all(
            t.startswith(('t:', 'type:')) and t.partition(':')[2].isalpha() for t in terms
        ):
            raise ValueError('Expected a positive land type selector')


class DisplayRule(Closed):
    """Continuously show the top card of your library while this source applies."""

    clause: Text
    kind: ClassVar[Literal['display']] = 'display'
    position: Literal['library-top']
    player: Literal['you']


def validate(rule: LandRule | DisplayRule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Verify the owner and citation without interpreting the words of the grant."""
    from pipeline.transforms.strategy.ability_contract import StaticAbility
    from pipeline.transforms.strategy.corpus_rules import _printed

    result = ability.effects[index]
    line = result.line or ability.line
    source = ability.source_clause or _printed(lines[line - 1])
    if (
        rule.clause != source
        or rule.clause not in lines[line - 1]
        or (isinstance(ability, StaticAbility) and (line != ability.line or ability.modifies))
    ):
        raise ValueError('Cite the complete land rule on its owning ability')
    if isinstance(rule, DisplayRule):
        if ability.kind != 'static':
            raise ValueError('A continuous library display needs a static ability')
        return
    rule.check_selector()
    if (ability.kind == 'static') != (rule.duration == 'while-source-applies'):
        raise ValueError('A continuous land rule needs a static ability and a temporary rule needs a resolution')


def _same(left: str | None, right: str | None) -> bool | None:
    """A wildcard player cannot identify a specific seat."""
    return None if 'either' in (left, right) else compare_values('eq', left, right)


def evaluate(
    graph: CompiledGraph,
    bound: BoundProvision,
    action: ProposedAction,
    card: Member,
    facts: PermissionFacts,
    *,
    charge_counters: int | None = None,
) -> bool | None:
    """Qualify only the printed change. Timing, available plays and costs remain independent.

    result_eligible carries the owning result's mode, dependencies and payment.
    A missing receipt cannot establish an eligible use. No query spends a play.
    """
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.library_selection import _ranks
    from pipeline.transforms.strategy.participant_assignments import _member_card

    if not bound.belongs_to(graph) or not isinstance(bound.rule, LandRule) or facts.position != bound.position:
        raise ValueError('Land evidence must belong to the same admitted result and position')
    edge, rule = bound.edge, bound.rule
    source = RestrictionFacts(edge.source_id, facts.source, charge_counters=charge_counters)
    face = card.resolution if card.resolution is not None else _member_card(graph, card)
    tests: list[bool | None] = [
        action.kind == rule.operation,
        card.kind == 'object',
        _same(facts.source, edge.object_id),
        _same(action.subject, card.identity),
        _same(action.actor, facts.turn_player),
        compare_values('eq', card.token, False),
        compile_fragment(rule.fragment)(face),
        graph.check_restrictions(edge, source).possible,
        facts.result_eligible,
    ]
    if rule.actor == 'you':
        tests.append(_same(action.actor, facts.controller))
    if rule.duration == 'while-source-applies':
        tests.append(facts.applies)
    else:
        tests.extend((facts.resolved, _same(facts.current_turn, facts.effect_turn)))
    if isinstance(rule.disposition, LandOrigin):
        top = rule.disposition.origin == 'library-top'
        zone = 'library' if top else 'graveyard'
        tests.extend((_same(action.actor, card.owner), _same(card.zone, zone)))
        if action.source_zone is not None:
            tests.append(_same(action.source_zone, zone))
        if top:
            tests.append(_ranks((card,), ordered=True))
    return conjunction(tests)


def available_play(played: int | None, additional: int | None) -> bool | None:
    """CR 305.2. Use the player's supplied total and active additional allowance.

    Neither figure can be inferred from the number of uses of one origin grant.
    """
    if type(played) is not int or type(additional) is not int or min(played, additional) < 0:
        return None
    return compare_values('lt', played, 1 + additional, strict=True)


def authorized_entry(
    graph: CompiledGraph,
    bound: BoundProvision,
    action: ProposedAction,
    card: Member,
    facts: PermissionFacts,
    entry: Observation,
) -> bool | None:
    """Join a qualified origin to its own native land move without relaxing other entries."""
    if not isinstance(bound.rule, LandRule) or not isinstance(bound.rule.disposition, LandOrigin):
        return False
    eligible = evaluate(graph, bound, action, card, facts)
    if card.position is None or card.zone is None or not card.identity:
        return conjunction((eligible, None))
    ports = [
        (source, port)
        for source, port in graph.native
        if source.position == card.position and port.event == 'land-enters-battlefield' and port.origin == 'hand'
    ]
    if len(ports) != 1:
        return conjunction((eligible, None))
    source, native = ports[0]
    face = entry.objects.get(card.identity)
    checks = [
        eligible,
        _same(source.object_id, card.identity),
        _same(entry.facts.get('object'), card.identity),
        _same(entry.facts.get('source'), source.object_id),
        _same(entry.facts.get('actor'), action.actor),
        _same(entry.facts.get('origin'), card.zone),
        compare_values('eq', entry.facts.get('played'), True, strict=True),
        compare_values('eq', entry.facts.get('cast', False), False, strict=True),
        compare_values('eq', entry.facts.get('token'), False, strict=True),
        compile_fragment(bound.rule.fragment)(face or {}),
        entry.check(native.model_copy(update={'origin': card.zone}), holder=source.object_id, producer=True),
    ]
    for field, expected in [('object_owner', card.owner), ('object_controller', action.actor)]:
        if field in entry.facts:
            checks.append(_same(entry.facts[field], expected))
    return conjunction(checks)
