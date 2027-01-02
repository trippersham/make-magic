"""The entrant reads the complete population immediately before entering."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, Population
from pipeline.transforms.strategy.regulations import Source
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical entry evidence')
LAND = 'land-enters-battlefield'
CHECK = card('Rootbound Crag', 'Land', 'This land enters tapped unless you control a Mountain or a Forest.')
BATTLE = card(
    'Prairie Stream', 'Land — Plains Island', 'This land enters tapped unless you control two or more basic lands.'
)
CROWD = card('Sea of Clouds', 'Land', 'This land enters tapped unless you have two or more opponents.')
BASIC = 't:basic t:land'
TYPES = 't:mountain or t:forest'


def rule(fragment: str | None, condition: str, *, name: str = 'group', **changes) -> dict:
    eligible = (
        dict(OBJ, fragment=fragment, controller='you', zone='battlefield', snapshot='resolution')
        if fragment
        else {'kind': 'player', 'player': 'opponent', 'guards': []}
    )
    slot = named(name, count={'kind': 'each'}, eligible=eligible) | changes
    tapped = {'from': name, 'property': 'count', 'condition': condition}
    entry = effect(event=LAND, subject=ref('self'), tapped=tapped, optional=False)
    return dict(STATIC, participants=[slot], effects=[entry])


def setup(source, fragment, condition):
    graph = deck((source, packet(rule(fragment, condition))))
    assert not graph.gaps
    (edge,) = [e for e in graph.abilities if e.output and e.output.event == LAND]
    assert edge.trigger and edge.trigger.subject == 'self' and edge.tapped is None
    facts = {'object': edge.object_id, 'actor': 'you', 'object_controller': 'you'}
    return graph, edge, Observation(LAND, facts, {edge.object_id: source})


def population(edge, *members, complete=True):
    return Population(edge, 'group', 'you', 'resolution', CandidatePool(members, complete))


def check(graph, edge, pending, proof, expected):
    proposal = replace(pending, population=proof)
    outcome = graph.replace_pending(edge, proposal, ())
    assert outcome.observed and outcome.observed.facts['tapped'] is expected
    lie = replace(proposal, facts=dict(proposal.facts, tapped=not expected))
    assert graph.replace_pending(edge, lie, ()).permitted is False


def land(name, types):
    return Member(name, 'object', controller='you', zone='battlefield', resolution={'type_line': types})


forest = land('Forest', 'Basic Land — Forest')
snow = land('Snow-Covered Plains', 'Basic Snow Land — Plains')
stomping = land('Stomping Ground', 'Land — Mountain Forest')


def test_nonbasic_dual_supplies_either_subtype_once():
    graph, edge, pending = setup(CHECK, TYPES, 'count < 1')
    for candidate in (forest, stomping, land('Mountain', 'Basic Land — Mountain')):
        proof = population(edge, candidate)
        assert graph.population_value(edge, proof, actor='you').members == (candidate.identity,)
        check(graph, edge, pending, proof, False)
    for other in (snow, replace(forest, controller='opponent'), replace(stomping, zone='graveyard')):
        check(graph, edge, pending, population(edge, other), True)


def test_basic_is_a_supertype_and_the_entrant_is_not_yet_present():
    graph, edge, pending = setup(BATTLE, BASIC, 'count < 2')
    check(graph, edge, pending, population(edge, forest, snow), False)
    check(graph, edge, pending, population(edge, forest, stomping), True)
    check(graph, edge, pending, population(edge), True)
    for invalid in (
        population(edge, forest, forest),
        population(edge, forest, replace(snow, identity=edge.object_id)),
        replace(population(edge), actor='opponent'),
        replace(population(edge), snapshot='objects'),
        replace(population(edge), edge=replace(edge)),
        replace(population(edge), name='elsewhere'),
    ):
        assert graph.replace_pending(edge, replace(pending, population=invalid), ()).observed is None


def test_missing_or_partial_evidence_cannot_supply_either_state():
    graph, edge, pending = setup(CHECK, TYPES, 'count < 1')
    for proof in (
        None,
        population(edge, complete=False),
        population(edge, forest, complete=False),
        population(edge, complete='false'),  # pyright: ignore[reportArgumentType]  # Malformed host evidence.
        population(edge, replace(forest, position=len(graph.cards))),
        population(edge, replace(forest, identity=None)),
        population(edge, replace(forest, resolution=None)),
        population(edge, replace(forest, controller=None)),
    ):
        for tapped in (None, True, False):
            facts = dict(pending.facts, tapped=tapped, count=1, lands_controlled=1)
            attempt = replace(pending, facts=facts, population=proof)
            assert graph.replace_pending(edge, attempt, ()).permitted is None
    check(graph, edge, pending, population(edge, forest), False)


def test_opponents_require_the_controllers_current_roster():
    graph, edge, pending = setup(CROWD, None, 'count < 2')
    candidates = population(edge, *(Member(name, 'player') for name in ('you', 'a', 'b', 'c')))
    pending.facts['players_lost'] = 2
    for opponents, tapped in [(('a', 'b'), False), (('c',), True), ((), True)]:
        source = Source(holder=edge.object_id, controller='you', active=True, opponents=opponents)
        check(graph, edge, pending, replace(candidates, affiliations=source), tapped)
    for opponents in (None, ('c', 'missing'), ('a', 'a'), ('you', 'a')):
        source = Source(holder=edge.object_id, controller='you', active=True, opponents=opponents)
        proof = replace(candidates, affiliations=source)
        assert (
            graph.replace_pending(
                edge, replace(pending, population=proof, facts=dict(pending.facts, tapped=True)), ()
            ).observed
            is None
        )


@pytest.mark.parametrize('changes', [{'count': {'kind': 'any'}}, {'id': 'other'}, {'distinct_from': ['self']}])
def test_a_subset_cannot_control_entry(changes):
    graph = deck((CHECK, packet(rule(TYPES, 'count < 1', **changes))))
    assert graph.gaps and not any(e.output and e.output.event == LAND for e in graph.abilities)


@pytest.mark.parametrize('zone', ['hand', 'graveyard'])
def test_another_effect_supplies_the_entrant_but_not_its_population(zone):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import spell

    slot = named(
        targeting=zone == 'graveyard',
        eligible=dict(OBJ, zone=zone, fragment='t:land', controller='either', token=False),
    )
    if zone == 'hand':
        source = card(
            'Growth Spiral', 'Instant', 'Draw a card. You may put a land card from your hand onto the battlefield.'
        )
        move = effect(
            event=LAND,
            subject=ref('chosen'),
            tapped=None,
            optional=True,
            conditions=['You may put a land card from your hand onto the battlefield.'],
        )
        action = dict(spell([slot], move), effects=[effect(DRAW), move])
    else:
        source = card(
            'Restore', 'Sorcery', 'Return target land card from a graveyard to the battlefield under your control.'
        )
        move = effect(
            event='recursion-from-graveyard',
            subject=ref('chosen'),
            destination='battlefield',
            entry_controller='you',
            tapped=None,
            optional=False,
        )
        action = spell([slot], move)
    graph = deck((source, packet(action)), (CHECK, packet(rule(TYPES, 'count < 1'))))
    assert not graph.gaps
    (mover,) = graph.select(Selector(0, move['event']))
    (entry,) = graph.select(Selector(1, LAND))
    member = Member('selected', 'object', 1, owner='you', zone=zone, token=False)
    choice = ParticipantEvidence(mover, {'chosen': (member,)}, {}, 'you')
    cards = {'selected': graph.cards[1]}
    facts = {
        'actor': 'you',
        'object': 'selected',
        'object_controller': 'you',
        'origin': zone,
        'destination': 'battlefield',
        'token': False,
        'object_owner': 'you',
    }
    pending = Observation(move['event'], facts, cards, resolution=cards, participants=choice)
    check(graph, mover, pending, population(entry), True)
    check(graph, mover, pending, population(entry, forest), False)
    forged = replace(pending, facts=dict(facts, tapped=False), population=population(mover, forest))
    assert graph.replace_pending(mover, forged, ()).permitted is None


def test_continuity_keeps_the_threshold_independent_of_the_local_selection_name():
    from pipeline.transforms.strategy.benchmark_continuity import snapshot

    def source(condition, name):
        graph = deck((BATTLE, packet(rule(BASIC, condition, name=name))))
        (operand,) = [row['value_source'] for row in snapshot(graph.traverse())['refs'] if 'value_source' in row]
        return operand

    # A wrong threshold on the same declaration must be visible during replay.
    assert source('count < 2', 'lands') == source('count < 2', 'group') != source('count > 2', 'group')


def test_conflicting_entrant_or_population_cannot_establish_zero():
    graph, edge, pending = setup(CHECK, TYPES, 'count < 1')
    empty = replace(pending, population=population(edge))
    for invalid in (
        replace(empty, objects={edge.object_id: BATTLE}),
        replace(empty, resolution={edge.object_id: BATTLE}),
        replace(empty, facts=dict(empty.facts, source='another')),
        replace(empty, facts=dict(empty.facts, controller='opponent')),
        replace(empty, facts=dict(empty.facts, object_controller=None)),
        replace(empty, population=population(edge, Member('seat', 'player'))),
    ):
        assert graph.replace_pending(edge, invalid, ()).observed is None
    check(graph, edge, pending, population(edge), True)


@pytest.mark.parametrize('condition', ['count <', 'count', 'true', 'event.lands_controlled < 2', 'count < "2"'])
def test_entry_requires_boolean_cel_bound_only_to_the_declared_count(condition):
    with pytest.raises(ValidationError):
        packet(rule(BASIC, condition))


def test_entry_rejects_custom_json_predicate():
    action = rule(BASIC, 'count < 2')
    action['effects'][0]['tapped'] = {'from': 'group', 'property': 'count', 'lt': 2}
    with pytest.raises(ValidationError):
        packet(action)


def test_other_lands_count_before_entry_in_both_directions():
    for name, quantifier, condition, states in (
        ('Haunted Ridge', 'more', 'count < 2', (True, False, False)),
        ('Blackcleave Cliffs', 'fewer', 'count > 2', (False, False, True)),
    ):
        source = card(name, 'Land', f'This land enters tapped unless you control two or {quantifier} other lands.')
        graph, edge, pending = setup(source, 't:land', condition)
        for n, tapped in enumerate(states, start=1):
            check(graph, edge, pending, population(edge, *(forest, snow, stomping)[:n]), tapped)


def test_opponent_proof_cannot_borrow_another_source_or_controller():
    graph, edge, pending = setup(CROWD, None, 'count < 2')
    proof = population(edge, Member('a', 'player'), Member('b', 'player'))
    for holder, controller in [('elsewhere', 'you'), (edge.object_id, 'other'), (edge.object_id, None)]:
        source = Source(holder=holder, controller=controller, active=True, opponents=('a', 'b'))
        proposal = replace(pending, population=replace(proof, affiliations=source))
        assert graph.replace_pending(edge, proposal, ()).observed is None


def test_entry_cannot_borrow_another_copy_of_the_same_card():
    doc = packet(rule(BASIC, 'count < 2'))
    graph = deck((BATTLE, doc), (BATTLE, doc))
    first, second = [e for e in graph.abilities if e.output and e.output.event == LAND]
    facts = {'object': first.object_id, 'actor': 'you', 'object_controller': 'you'}
    pending = Observation(LAND, facts, {first.object_id: BATTLE}, population=population(second))
    assert graph.replace_pending(first, pending, ()).observed is None
    assert graph.replace_pending(second, pending, ()).observed is None
    check(graph, first, pending, population(first), True)


@pytest.mark.parametrize(
    'changes',
    [
        {'zone': 'graveyard'},
        {'snapshot': 'objects'},
        {'destination': 'hand'},
    ],
)
def test_entry_requires_the_controllers_current_battlefield(changes):
    action = rule(BASIC, 'count < 2')
    action['participants'][0]['eligible'].update(changes)
    graph = deck((BATTLE, packet(action)))
    assert graph.gaps and not any(e.output and e.output.event == LAND for e in graph.abilities)


@pytest.mark.parametrize(
    'change, extra, printed, altered',
    [
        ({'controller': 'either'}, replace(snow, controller='another'), True, False),
        ({'token': False}, replace(snow, token=True), False, True),
    ],
)
def test_prairie_stream_exposes_incorrect_selection_on_entry(change, extra, printed, altered):
    """The reference counts your basic lands, including token copies with the supplied characteristics."""
    action = rule(BASIC, 'count < 2')
    for fields, tapped in [({}, printed), (change, altered)]:
        action['participants'][0]['eligible'].update(fields)
        graph = deck((BATTLE, packet(action)))
        assert not graph.gaps
        (edge,) = [e for e in graph.abilities if e.output and e.output.event == LAND]
        facts = {'object': edge.object_id, 'actor': 'you', 'object_controller': 'you'}
        pending = Observation(LAND, facts, {edge.object_id: BATTLE})
        proof = population(edge, replace(forest, token=False), extra)
        check(graph, edge, pending, proof, tapped)


def test_entry_rejects_optional_or_mismatched_operands():
    for changes in ({'optional': True}, {'subject': ref('group')}):
        action = rule(BASIC, 'count < 2')
        action['effects'][0].update(changes)
        graph = deck((BATTLE, packet(action)))
        assert graph.gaps and not any(e.output and e.output.event == LAND for e in graph.abilities)


def test_player_count_is_local_to_the_conditional_entry():
    from pipeline.transforms.strategy.ability_selection import population_slot
    from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

    doc = rule(None, 'count < 2')
    action = packet(doc).abilities[0]
    assert population_slot(action, 'group').id == 'group'
    doc['effects'][0]['tapped'] = True
    unrelated = packet(doc).abilities[0]
    with pytest.raises(RuleViolation, match='population'):
        population_slot(unrelated, 'group')
