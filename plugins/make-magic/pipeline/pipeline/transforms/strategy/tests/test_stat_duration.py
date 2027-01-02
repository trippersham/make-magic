"""A signed change keeps its recipient, payment and expiry on the compiled result."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    HASTE,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_restrictions import END, facts
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

CHANGE = 'power-toughness-changed'
TURN = 'until end of turn'
BODY = dict(OBJ, zone='battlefield', fragment='t:creature', controller='you')
A = Member('a', 'object', 1, controller='you', zone='battlefield', resolution={'type_line': 'Creature — Bear'})
B = Member('b', 'object', 2, controller='opponent', zone='battlefield', resolution={'type_line': 'Creature — Cat'})


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def change(power, toughness, subject='team', **fields):
    return (
        dict(
            RESULT,
            event=CHANGE,
            delta={'power': power, 'toughness': toughness, 'per': None},
            subject=ref(subject),
            conditions=[TURN],
            requires=[END],
            optional=False,
        )
        | fields
    )


def team(snapshot='resolution'):
    return named('team', eligible=dict(BODY, snapshot=snapshot), count={'kind': 'each'})


def build(source, action):
    return deck(
        (source, declaration(action)),
        (card('Grizzly Bears', 'Creature — Bear'), packet()),
        (card('Savannah Lions', 'Creature — Cat'), packet()),
    )


def bounded(graph, pair, **evidence):
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, CHANGE))
    assert graph.check_restrictions(edge, facts(edge, **evidence)).possible is None
    value = graph.population_value(edge)
    assert (value.power, value.toughness) == pair
    for cleanup, expected in [(False, True), (True, False), (None, None), (False, True)]:
        query = facts(edge, cleanup_reached=cleanup, **evidence)
        assert graph.check_restrictions(edge, query).possible is expected
        assert graph.check_restrictions(edge, replace(query, holder='wrong')).possible is False
    return edge


@pytest.mark.parametrize('chapter', [False, True])
def test_each_uses_the_controlled_pool_at_the_declared_snapshot(chapter):
    line = 'creatures you control get +1/+0 until end of turn.'
    if chapter:
        source = card('Founding of Omashu', 'Enchantment — Saga', 'III — ' + line.capitalize())
        heard = trigger('counter-placed', actor='either', subject='self')
    else:
        source = card(
            'Zhao, Ruthless Admiral',
            'Legendary Creature — Human Soldier',
            'Whenever you sacrifice another permanent, ' + line,
        )
        heard = trigger('permanent-sacrificed', subject='other')
    action = dict(
        TRIGGER,
        triggers=[heard],
        conditions=['III'] if chapter else [],
        targets=[team('resolution' if chapter else 'objects')],
        effects=[change(1, 0)],
    )
    graph = build(source, action)
    edge = bounded(graph, (1, 0), lore_before=2, lore_after=3, source_remained=False)
    assert not edge.targets and not graph.select(Selector(0, 'became-target'))
    if chapter:
        early = facts(edge, lore_before=1, lore_after=2, cleanup_reached=False)
        assert graph.check_restrictions(edge, early).possible is False
        assert graph.check_restrictions(edge, replace(early, lore_after=None)).possible is None
    else:
        assert edge.trigger and edge.trigger.event == 'permanent-sacrificed' and edge.trigger.subject == 'other'
    cases = [((A,), True, True), ((A, B), True, False), ((), True, False), ((A,), False, None)]
    for members, complete, expected in cases:
        pool = CandidatePool((A, B), complete)
        assert graph.participants(edge, {'team': members}, actor='you', pools={'team': pool}).possible is expected


def test_ally_guard_belongs_to_flying_and_both_results_use_one_controlled_target():
    source = card(
        'Yip Yip!',
        'Instant — Lesson',
        'Target creature you control gets +2/+2 until end of turn. '
        'If that creature is an Ally, it also gains flying until end of turn.',
    )
    target = named('one', eligible=BODY, targeting=True)
    test = {
        'participant': ref('one'),
        'guard': {'fragment': 't:ally', 'slot': 'object', 'snapshot': 'resolution', 'condition': None},
    }
    grant = dict(
        HASTE,
        subject=ref('one'),
        granted_keyword='flying',
        check=[test],
        optional=False,
        conditions=['If that creature is an Ally', TURN],
    )
    action = dict(SPELL, targets=[target], effects=[change(2, 2, 'one'), grant])
    graph = build(source, action)
    for wrong in [dict(BODY, controller='either'), dict(BODY, zone='graveyard'), dict(BODY, fragment='t:artifact')]:
        rejected = build(source, dict(action, targets=[dict(target, eligible=wrong)]))
        assert rejected.gaps and not rejected.select(Selector(0, CHANGE))
    edge = bounded(graph, (2, 2))
    (choice,) = graph.select(Selector(0, 'became-target'))
    (flying,) = graph.select(Selector(0, 'ability-granted'))
    assert graph.dependency_roles(edge) == graph.dependency_roles(flying) == {'subject': (choice,)}
    assert not choice.restrictions
    for who, expected in [(A, True), (B, False), (replace(A, controller=None), None)]:
        assert graph.participants(edge, {'one': (who,)}, actor='you').possible is expected
    for kind, expected in [('Creature — Ally', True), ('Creature — Bear', False), (None, None)]:
        for outcome, verdict in [(edge, True), (flying, expected)]:
            obs = Observation(
                outcome.output.event,
                {'object': 'a', 'origin': 'battlefield', 'actor': 'you'},
                {'a': graph.cards[1]},
                resolution={'a': {'type_line': kind}} if kind else None,
            )
            assert obs.check(outcome.output, holder=edge.object_id, producer=True) is verdict


@pytest.mark.parametrize('minimum', [1, 0])
def test_shared_targets_use_the_announced_bounds_without_requiring_successful_untap(minimum):
    title, count = ('Fancy Footwork', 'one or two') if minimum else ('Synchronized Strike', 'up to two')
    source = card(
        title,
        'Instant — Lesson' if minimum else 'Instant',
        f'Untap {count} target creatures. They each get +2/+2 until end of turn.',
    )
    limit = {'kind': 'range', 'minimum': 1, 'maximum': 2} if minimum else {'kind': 'up-to', 'amount': 2}
    group = named('pair', eligible=dict(BODY, controller='either'), targeting=True, count=limit)
    untap = dict(RESULT, event='untap', subject=ref('pair'), optional=False)
    action = dict(SPELL, targets=[group], effects=[untap, change(2, 2, 'pair')])
    graph = build(source, action)
    other = dict(group, count={'kind': 'range', 'minimum': 1 - minimum, 'maximum': 2})
    wrong = build(source, dict(action, targets=[other]))
    # Cardinality belongs to the declared selection. Make the eligibility
    # difference observable, even when the Event vocabulary is identical.
    (changed,) = wrong.select(Selector(0, CHANGE))
    assert wrong.participants(changed, {'pair': ()}, actor='you').possible is bool(minimum)
    assert wrong.select(Selector(0, 'untap'))
    edge = bounded(graph, (2, 2))
    (choice,) = graph.select(Selector(0, 'became-target'))
    (ready,) = graph.select(Selector(0, 'untap'))
    assert not ready.restrictions and not choice.restrictions
    assert graph.dependency_roles(edge) == graph.dependency_roles(ready) == {'subject': (choice,)}
    for members, expected in [
        ((), not minimum),
        ((A,), True),
        ((A, B), True),
        ((A, A), False),
        ((A, B, replace(A, identity='c')), False),
    ]:
        assert graph.participants(edge, {'pair': members}, actor='you').possible is expected
    for who, expected in [('a', True), ('b', True), ('unselected', False)]:
        uses = {(0, 'subject'): ('a', 'b'), (1, 'subject'): (who,)}
        assert graph.participants(edge, {'pair': (A, B)}, actor='you', uses=uses).possible is expected
    if not CANONICAL:
        return  # Pending participant binding is specific to the canonical builder.
    # CR 608.2b. A lost target does not disqualify the other one.
    chosen = (A, replace(B, resolution={'type_line': 'Land'}))
    evidence = ParticipantEvidence(edge, {'pair': chosen}, {}, 'you')
    for identity, expected in [('a', True), ('b', False), ('unselected', False)]:
        obs = Observation(
            CHANGE,
            {'object': identity, 'origin': 'battlefield', 'actor': 'you'},
            {identity: {'type_line': 'Creature'}},
            participants=evidence,
        )
        assert graph.bind_pending(edge, obs)[0] is expected


def moku() -> tuple[dict, dict]:
    source = card(
        'Moku, Meandering Drummer',
        'Legendary Creature — Human Bard Ally',
        'Whenever you cast a noncreature spell, you may pay {1}. '
        'If you do, Moku gets +2/+1 and creatures you control gain haste until end of turn.',
    )
    payment = {'id': 'pay', 'line': 1, 'cost': price(mana='{1}').model_dump(), 'optional': True, 'sacrifice_guards': []}
    paid = {'payment': 'pay', 'conditions': ['If you do', TURN]}
    haste = dict(HASTE, subject=ref('team'), optional=False, **paid)
    return source, dict(
        TRIGGER,
        conditions=['you may pay {1}'],
        payments=[payment],
        targets=[team()],
        triggers=[trigger('spell-cast', fragment='-t:creature')],
        effects=[change(2, 1, 'self', **paid), haste],
    )


def test_joint_duration_preserves_separate_recipients_and_one_payment():
    graph = build(*moku())
    edge = bounded(graph, (2, 1))
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    assert edge.output and grant.output and edge.cost and edge.trigger
    assert edge.printed_result and grant.printed_result
    assert edge.output.subject == 'self' and grant.output.subject == 'deck'
    assert edge.payment_id and edge.payment_id == grant.payment_id
    assert edge.cost == grant.cost and edge.cost.mana == '{1}'
    assert edge.printed_result.payment == grant.printed_result.payment == 'pay'
    assert edge.trigger == grant.trigger and edge.trigger.fragment == '-t:creature'
    assert graph.check_restrictions(grant, facts(grant, cleanup_reached=True)).possible is False


@pytest.mark.parametrize(
    'fault', ['price', 'different holder', 'other sentence', 'different recipient', 'different term']
)
def test_joint_duration_cannot_qualify_an_unrelated_result(fault):
    source, action = moku()
    first, grant = action['effects']
    if fault == 'price':
        first['payment'] = None
    elif fault == 'different holder':
        source['name'] = 'Another Bard'
    elif fault == 'other sentence':
        source['oracle_text'] = source['oracle_text'].replace(' and creatures', '. Creatures')
    elif fault == 'different recipient':
        first['subject'] = grant['subject']
    else:
        grant['until'] = 'next-turn'
    graph = build(source, action)
    assert graph.gaps and not graph.select(Selector(0, CHANGE))


def test_real_team_spell_needs_no_duplicate_duration_in_conditions():
    source = card('Bar the Door', 'Instant', 'Creatures you control get +0/+4 until end of turn.')
    graph = build(source, dict(SPELL, targets=[team()], effects=[change(0, 4, conditions=[])]))
    bounded(graph, (0, 4))


@pytest.mark.parametrize('fault', ['conditions only', 'wrong term', 'wrong axis', 'opponent', 'subset', 'other', 'two'])
def test_citations_cannot_supply_a_different_or_unsupported_team_change(fault):
    source = card('Righteous Charge', 'Sorcery', 'Creatures you control get +2/+2 until end of turn.')
    group = team()
    result = change(2, 2)
    base = SPELL
    if fault == 'conditions only':
        result['requires'] = []
    elif fault == 'wrong term':
        result['requires'] = [dict(END, until='while-source-on-battlefield')]
    elif fault == 'wrong axis':
        result['delta']['toughness'] = -2
    elif fault == 'opponent':
        group['eligible']['controller'] = 'opponent'
    elif fault == 'subset':
        group['count'] = {'kind': 'any'}
    elif fault == 'other':
        source = card(
            'Drogskol Shieldmate',
            'Creature — Spirit Soldier',
            'When this creature enters, other creatures you control get +0/+1 until end of turn.',
        )
        result = change(0, 1)
        base = dict(TRIGGER, triggers=[trigger('creature-enters-battlefield', subject='self')])
    else:
        source = card(
            'Phalanx Tactics',
            'Instant',
            'Target creature you control gets +2/+1 until end of turn. '
            'Each other creature you control gets +1/+1 until end of turn.',
        )
        result = change(2, 1)
        group = named('team', eligible=BODY, targeting=True)
    graph = build(source, dict(base, targets=[group], effects=[result]))
    assert graph.gaps and not graph.select(Selector(0, CHANGE))


@pytest.mark.parametrize('team_grant', [False, True])
def test_shared_keyword_duration_on_the_same_selection(team_grant):
    if team_grant:
        source = card('Tower Defense', 'Instant', 'Creatures you control get +0/+5 and gain reach until end of turn.')
        slot, pair, keyword = team(), (0, 5), 'reach'
    else:
        source = card('Flowstone Strike', 'Instant', 'Target creature gets +1/-1 and gains haste until end of turn.')
        slot = named('team', eligible=dict(BODY, controller='either'), targeting=True)
        pair, keyword = (1, -1), 'haste'
    grant = dict(HASTE, subject=ref('team'), optional=False, granted_keyword=keyword, conditions=[TURN])
    action = dict(SPELL, targets=[slot], effects=[change(*pair), grant])
    graph = build(source, action)
    bounded(graph, pair)
    grant['granted_keyword'] = 'flying'
    bad = build(source, action)
    assert bad.gaps and not bad.select(Selector(0, CHANGE))


def test_duration_cannot_hide_a_variable_bonus():
    source = card('Defile', 'Instant', 'Target creature gets -1/-1 until end of turn for each Swamp you control.')
    target = named('team', eligible=dict(BODY, controller='either'), targeting=True)
    graph = build(source, dict(SPELL, targets=[target], effects=[change(-1, -1)]))
    assert graph.gaps and not graph.select(Selector(0, CHANGE))


def test_self_change_does_not_need_a_team_selection():
    source = card(
        'Blind Creeper',
        'Creature — Zombie Beast',
        'Whenever a player casts a spell, this creature gets -1/-1 until end of turn.',
    )
    heard = trigger('spell-cast', actor='either')
    action = dict(TRIGGER, triggers=[heard], effects=[change(-1, -1, 'self')])
    edge = bounded(build(source, action), (-1, -1))
    assert edge.output and edge.output.subject == 'self' and not edge.targets


def test_unbound_condition_cannot_be_stripped_from_a_triggered_bonus():
    source = card(
        'Conditional',
        'Creature',
        'When this creature enters, if you control an Island, creatures you control get +1/+1 until end of turn.',
    )
    heard = trigger('creature-enters-battlefield', subject='self')
    action = dict(TRIGGER, triggers=[heard], targets=[team()], effects=[change(1, 1)])
    graph = build(source, action)
    assert graph.gaps and not graph.select(Selector(0, CHANGE))


@pytest.mark.skipif(not CANONICAL, reason='Canonical participant binding')
def test_untargeted_stat_change_can_only_apply_to_an_assigned_member():
    source = card('Bar the Door', 'Instant', 'Creatures you control get +0/+4 until end of turn.')
    graph = build(source, dict(SPELL, targets=[team()], effects=[change(0, 4)]))
    (edge,) = graph.select(Selector(0, CHANGE))
    assigned = {'team': (A,)}
    pools = {'team': CandidatePool((A, B), True)}
    evidence = ParticipantEvidence(edge, assigned, pools, 'you')
    for member, expected in [(A, True), (B, False)]:
        identity = member.identity
        assert edge.result_index is not None and identity and member.position is not None
        uses = {(edge.result_index, 'subject'): (identity,)}
        assert graph.participants(edge, assigned, pools=pools, actor='you', uses=uses).possible is expected
        observation = Observation(
            CHANGE,
            {'object': identity, 'origin': 'battlefield', 'actor': 'you', 'object_controller': member.controller},
            {identity: graph.cards[member.position]},
            resolution={identity: member.resolution or {}},
            participants=evidence,
        )
        assert graph.bind_pending(edge, observation)[0] is expected
        assert graph.replace_pending(edge, observation, ()).permitted is expected
