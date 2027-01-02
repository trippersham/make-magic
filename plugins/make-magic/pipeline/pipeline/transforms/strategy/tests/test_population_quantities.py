"""Quantities on real graph routes, with occurrence facts supplied separately."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import participant_assignments as pa
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    MAKE,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_tokens import direct
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

SIZE = {'from': 'team', 'property': 'count'}
STATIC = dict(ACTION, kind='static', modifies=None)
CHANGE = dict(RESULT, event='power-toughness-changed', subject=ref('self'))


@pytest.fixture(autouse=True)
def direct_builder(monkeypatch):
    direct(monkeypatch)


def slot(fragment='t:elf'):
    eligible = dict(OBJ, fragment=fragment, controller='you', zone='battlefield', snapshot='resolution')
    return named('team', count={'kind': 'each'}, eligible=eligible)


def member(identity, kind, controller='a'):
    return pa.Member(identity, 'object', controller=controller, zone='battlefield', resolution={'type_line': kind})


def swarm(selection):
    source = card(
        'Captain', 'Creature — Elf', 'Whenever Captain attacks, create a Spirit token for each Elf you control.'
    )
    action = dict(
        TRIGGER,
        triggers=[trigger('creature-attacks', subject='self')],
        targets=[selection],
        effects=[dict(MAKE, quantity=SIZE)],
    )
    return deck((source, packet(action, tokens=[{'definition': 'spirit', 'token': SPIRIT}])))


def setup_swarm():
    graph = swarm(slot())
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'token-created']
    attack = Observation(
        'creature-attacks', {'object': edge.object_id, 'actor': 'you', 'controller': 'you'}, {}, action=edge.source_id
    )
    pool = pa.CandidatePool(
        (
            member('one', 'Creature — Elf'),
            member('two', 'Kindred Artifact — Elf'),
            member('three', 'Creature — Elf', 'b'),
            member('four', 'Creature — Bird'),
            replace(member('five', 'Creature — Elf'), zone='graveyard'),
        ),
        True,
    )
    return graph, edge, pa.Population(edge, 'team', 'a', 'resolution', pool, attack)


def test_token_quantity_uses_eligible_occurrences_before_creation():
    graph, edge, evidence = setup_swarm()
    assert edge.quantity is None and not edge.targets

    def read(pool):
        return graph.population_value(edge, replace(evidence, pool=pool), actor='a', trigger=evidence.trigger)

    proof = read(evidence.pool)
    assert proof.amount == 2 and proof.members == ('one', 'two')
    assert read(pa.CandidatePool((), True)).amount == 0
    assert read(pa.CandidatePool(())).amount is None
    assert read(replace(evidence.pool, complete=False)).amount is None
    assert read(pa.CandidatePool((pa.Member('?', 'object', controller='a', zone='battlefield'),), True)).amount is None
    assert graph.population_value(edge).amount is None
    with pytest.raises(ValueError):
        read(pa.CandidatePool(evidence.pool.members * 2, True))


def test_population_quantity_rejects_wrong_scopes():
    graph, edge, evidence = setup_swarm()
    assert evidence.trigger
    for wrong in (
        {'edge': replace(edge)},
        {'name': 'group'},
        {'actor': 'b'},
        {'snapshot': 'objects'},
        {'trigger': replace(evidence.trigger)},
    ):
        with pytest.raises(ValueError):
            graph.population_value(edge, replace(evidence, **wrong), actor='a', trigger=evidence.trigger)
    with pytest.raises(ValueError):
        graph.population_value(replace(edge), evidence, actor='a', trigger=evidence.trigger)
    other = replace(evidence.trigger, facts={**evidence.trigger.facts, 'object': 'another'})
    with pytest.raises(ValueError):
        graph.population_value(edge, replace(evidence, trigger=other), actor='a', trigger=other)


@pytest.mark.parametrize(
    'change',
    [
        {'id': 'wrong'},
        {'count': {'kind': 'any'}},
        {'targeting': True},
        {'group_by': 'controller'},
        {'distinct_from': ['self']},
    ],
)
def test_collection_quantity_cannot_read_a_subset_or_missing_name(change):
    graph = swarm(dict(slot(), **change))
    assert graph.gaps
    assert not any(a.output and a.output.event == 'token-created' for a in graph.abilities)


def test_signed_quantity_belongs_to_enchanted_object():
    source = card('Frost', 'Enchantment — Aura', 'Enchanted creature gets -2/+0.')
    effect = dict(CHANGE, subject=ref('self', via='enchanted'), delta={'power': -2, 'toughness': 0, 'per': None})
    graph = deck((source, packet(dict(STATIC, effects=[effect]))))
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'power-toughness-changed']
    proof = graph.population_value(edge)
    assert (proof.power, proof.toughness) == (-2, 0)
    assert edge.output
    assert any(g.condition == 'event.attached_to == event.object' for g in edge.output.guards)


def test_token_stat_quantity_counts_holder_once_only_on_explicit_evidence():
    line = 'This token gets +2/+1 for each enchantment you control.'
    effect = dict(CHANGE, delta={'power': 2, 'toughness': 1, 'per': SIZE})
    ability = dict(STATIC, targets=[slot('t:enchantment')], effects=[effect])
    token = dict(SPIRIT, lines=[line], type_line='Enchantment Creature — Spirit', abilities=[ability])
    maker = card('Workshop', 'Sorcery', f'Create two Spirit tokens with "{line}"')
    graph = deck((maker, packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])))
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.holder and a.output and a.output.event == 'power-toughness-changed']
    assert edge.output and edge.output.subject == 'self'
    assert graph.population_value(edge).power is None
    holder = member(edge.object_id, 'Enchantment Creature — Spirit')
    pool = pa.CandidatePool((holder, member('other', 'Enchantment'), member('rock', 'Artifact')), True)
    facts = pa.Population(edge, 'team', 'a', 'resolution', pool)
    proof = graph.population_value(edge, facts, actor='a')
    assert (proof.power, proof.toughness) == (4, 2)
    assert proof.members == (edge.object_id, 'other')
    partial = graph.population_value(edge, replace(facts, pool=pa.CandidatePool((holder,))), actor='a')
    assert partial.power is partial.toughness is None
    assert partial.members == (edge.object_id,)
    # A complete battlefield must account for the holder of a continuous self effect.
    missing = replace(facts, pool=pa.CandidatePool(pool.members[1:], True))
    assert graph.population_value(edge, missing, actor='a').amount is None
    for wrong in (replace(holder, controller='b'), replace(holder, zone='hand')):
        with pytest.raises(ValueError):
            graph.population_value(edge, replace(facts, pool=pa.CandidatePool((wrong,), True)), actor='a')


def test_population_quantity_missing_trigger_facts_leave_total_unknown():
    graph, edge, evidence = setup_swarm()
    assert evidence.trigger
    trigger = replace(evidence.trigger, facts={'actor': 'you'})
    assert graph.population_value(edge, replace(evidence, trigger=trigger), actor='a', trigger=trigger).amount is None
    assert graph.population_value(edge, evidence, trigger=evidence.trigger).amount is None


def test_zero_bound_is_not_a_population():
    graph = swarm(dict(slot(), count={'kind': 'exact', 'amount': 0}))
    assert graph.gaps
    assert not any(a.output and a.output.event == 'token-created' for a in graph.abilities)


def test_static_participant_schema_excludes_targeting():
    from pipeline.transforms.strategy.tests.test_ability_contract import EMPTY, accepted, rejected

    result = dict(CHANGE, delta={'power': 1, 'toughness': 1, 'per': SIZE})
    static = dict(STATIC, targets=[slot()], effects=[result])
    accepted(dict(EMPTY, abilities=[static]))
    rejected(dict(EMPTY, abilities=[dict(static, targets=[dict(slot(), targeting=True)])]))


@pytest.mark.parametrize('typed', [True, False])
def test_static_self_requires_continuous_token_text(typed):
    for text, expected in [('This token gets +1/+2.', True), ('When this token dies, draw a card.', False)]:
        effect = dict(CHANGE, conditions=[text])
        if typed:
            effect['delta'] = {'power': 1, 'toughness': 2, 'per': None}
        ability = dict(STATIC, effects=[effect])
        token = dict(SPIRIT, lines=[text], abilities=[ability])
        maker = card('Jar', 'Sorcery', f'Create two Spirit tokens with "{text}"')
        graph = deck((maker, packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])))
        assert (
            any(a.holder and a.output and a.output.event == 'power-toughness-changed' for a in graph.abilities)
            is expected
        )
        assert bool(graph.gaps) is not expected


def test_population_quantity_missing_controller_identity_cannot_prove_a_number():
    graph, edge, evidence = setup_swarm()
    for actor, supplied in [('a', ''), (' ', 'a'), ('either', 'either')]:
        proof = graph.population_value(edge, replace(evidence, actor=supplied), actor=actor, trigger=evidence.trigger)
        assert proof.amount is None


def attached_count(via='equipped', snapshot='objects', **filters) -> tuple[dict, dict]:
    aura = via == 'enchanted'
    source = card(
        'Source',
        'Enchantment — Aura' if aura else 'Artifact — Equipment',
        f'{via.capitalize()} creature gets +2/-1 for each artifact you control.',
    )
    group = slot('t:artifact')
    group['eligible'].update(snapshot=snapshot, **filters)
    effect: dict = dict(
        CHANGE, subject=ref('self', via=via), optional=False, delta={'power': 2, 'toughness': -1, 'per': SIZE}
    )
    if aura:
        effect['guards'] = [{'fragment': 't:creature', 'condition': None, 'slot': 'object', 'snapshot': 'objects'}]
    return source, dict(STATIC, targets=[group], effects=[effect])


@pytest.mark.parametrize('via', ['equipped', 'enchanted'])
def test_counted_attachment_requires_current_holder_and_distinct_creature(via):
    source, action = attached_count(via)
    graph = deck((source, packet(action)), (card('Rock', 'Artifact'), packet()))
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == CHANGE['event']]
    assert edge.declaration and edge.declaration.model_dump()['targets'][0]['eligible']['snapshot'] == 'objects'
    port = edge.output
    assert port
    holder = member(edge.object_id, source['type_line'])
    rock = replace(member('rock', 'Artifact'), position=1)

    def read(*rows, complete=True):
        facts = pa.Population(edge, 'team', 'a', 'resolution', pa.CandidatePool(rows, complete))
        return graph.population_value(edge, facts, actor='a')

    expected = 2 if via == 'equipped' else 1
    proof = read(holder, rock)
    assert (proof.amount, proof.power, proof.toughness) == (expected, 2 * expected, -expected)
    assert read(rock).amount is None
    assert read(replace(holder, controller=None), rock).amount is None
    assert read(replace(holder, zone=None), rock).amount is None
    assert read(holder, rock, complete=False).amount is None
    assert read(holder, replace(rock, resolution=None)).amount is None
    assert read(holder, replace(rock, position=None)).amount is None
    assert read(holder, replace(rock, resolution={'type_line': 'Land'})).amount is None
    with pytest.raises(ValueError):
        read(holder, rock, rock)
    with pytest.raises(ValueError):
        read(replace(holder, controller='b'), rock)

    def recipient(obj, target, kind):
        facts = {'source': edge.object_id, 'object': obj, 'attached_to': target, 'origin': 'battlefield'}
        obs = Observation(port.event, facts, {obj: {'type_line': kind}} if kind else {})
        return obs.check(port, holder=edge.object_id, producer=True)

    assert recipient('one', 'one', 'Creature') is True
    assert recipient('one', 'two', 'Creature') is False
    assert recipient('one', 'one', 'Artifact') is False
    assert recipient(edge.object_id, edge.object_id, 'Creature') is False
    assert recipient('one', None, 'Creature') is None
    assert recipient('one', 'one', None) is None


@pytest.mark.parametrize(
    'filters', [{'fragment': 't:land'}, {'controller': 'either'}, {'token': True}, {'zone': 'hand'}]
)
def test_printed_population_cannot_substitute_another_filter(filters):
    source, action = attached_count(**filters)
    graph = deck((source, packet(action)))
    assert graph.gaps
    assert not any(a.output and a.output.event == CHANGE['event'] for a in graph.abilities)


@pytest.mark.parametrize('missing', ['guard', 'holder', 'sign', 'relation', 'exception'])
def test_collection_requires_the_same_source_and_recipient(missing):
    source, action = attached_count('enchanted')
    effect = action['effects'][0]
    if missing == 'guard':
        effect['guards'] = []
    elif missing == 'holder':
        source['type_line'] = 'Artifact — Equipment'
    elif missing == 'sign':
        effect['delta']['toughness'] = 1
    elif missing == 'relation':
        effect['subject'] = ref('self')
    else:
        source['oracle_text'] = source['oracle_text'].replace('each artifact', 'each other artifact')
    graph = deck((source, packet(action)))
    assert graph.gaps and not graph.abilities


def test_proposed_token_count_uses_the_same_complete_selection_as_the_population():
    graph, edge, population = setup_swarm()
    trigger = population.trigger
    assert trigger is not None
    members = population.pool.members[:2]

    def check(amount, *, pool=population.pool, selected=members, controller='a'):
        proof = pa.ParticipantEvidence(edge, {'team': selected}, {'team': pool}, 'a')
        attack = replace(trigger, facts={**trigger.facts, 'object_controller': controller})
        proposed = Observation(
            'token-created',
            {'object': 'new', 'actor': 'you', 'token': True, 'amount': amount},
            {'new': {'type_line': 'Creature — Spirit'}},
            participants=proof,
            trigger=attack,
        )
        return graph.replace_pending(edge, proposed, ()).permitted

    assert check(2) is True
    assert check(4) is False
    assert check(1, selected=members[:1]) is False
    assert check(2, pool=replace(population.pool, complete=False)) is None
    assert check(2, controller='b') is False
    assert check(2) is True
