"""A prevention is a positive, participant-bound Event with its own cause."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_trigger_quantities import HIT, outcome


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def guard(*bind, slot='object'):
    return {'slot': slot, 'fragment': '', 'snapshot': 'objects', 'mv_above': None, 'bind': list(bind)}


SAME_CAUSE = guard(
    {
        'left': {'from': 'event', 'property': 'source_ability'},
        'op': 'eq',
        'right': {'from': 'action', 'property': 'source_ability'},
    }
)
SQUIRE = 'Whenever damage that would be dealt to you is prevented, put that many +1/+1 counters on this creature.'
VINDICATOR = (
    'If damage would be dealt to this creature, prevent that damage. '
    'When damage is prevented this way, this creature deals that much damage to any other target.'
)
GRAVE = "When Vigor is put into a graveyard from anywhere, shuffle it into its owner's library."


def squire():
    entry = dict(trigger('damage-prevented', subject='player', amount=None), role='recipient')
    effect = dict(RESULT, event='counter-placed', subject=ref('self'), quantity=HIT, counter_kind='+1/+1', placer=None)
    return card('Selfless Squire', 'Creature — Human Soldier', SQUIRE), packet(
        dict(TRIGGER, triggers=[entry], effects=[effect])
    )


def test_prevention_is_a_shared_observation_never_an_authored_result():
    assert 'damage-prevented' in EXTRA_EVENTS
    _, doc = squire()
    checked_document(doc.model_dump_json(by_alias=True).encode(), Extraction.model_json_schema())
    with pytest.raises(ValueError):
        packet(
            dict(
                SPELL,
                effects=[dict(RESULT, event='damage-prevented', source=ref('self'), recipient=ref('you'), amount=3)],
            )
        )


def test_squire_observes_positive_prevention_from_other_sources_only_on_its_player():
    graph = deck(squire())
    assert not graph.gaps
    (listener,) = graph.select(Selector(0, 'counter-placed'))
    source = listener.source_id._replace(position=2)
    receipt = Observation(
        'damage-prevented',
        {'dealer': 'spell', 'object': 'me', 'actor': 'you', 'victim_type': 'player', 'amount': 3},
        {},
        cause=source,
    )

    def check(expected, event='damage-prevented', /, **facts):
        supplied = replace(receipt, event=event, facts={**receipt.facts, **facts})
        assert graph.damage_listener(listener, supplied) is expected
        proposal = outcome(listener, supplied, object='0', actor='you', counter_kind='+1/+1')
        proof = graph.trigger_quantity(listener, supplied, proposal)
        assert proof.possible is expected
        assert proof.amount == (3 if expected else None)

    check(True)
    assert graph.damage_listener(listener, replace(receipt, cause=None)) is True
    check(False, actor='opponent')
    check(False, victim_type='creature')
    check(False, 'damage-dealt')
    check(False, amount=0)
    check(False, amount=True)
    for field in ('actor', 'dealer', 'object', 'amount', 'victim_type'):
        check(None, **{field: None})


def test_prior_prevention_is_evidence_for_a_requirement_without_creating_a_trigger():
    clause = 'if damage that would be dealt to you was prevented this turn'
    requirement = {
        'endpoint': {
            'event': 'damage-prevented',
            'subject': 'player',
            'fragment': '',
            'actor': 'you',
            'origin': None,
            'token': None,
        },
        'clause': clause,
        'window': 'this-turn',
    }
    graph = deck(
        (
            card('Review', 'Sorcery', f'Draw a card {clause}.'),
            packet(dict(SPELL, effects=[dict(DRAW, requires=[requirement], conditions=[clause])])),
        )
    )
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert not draw.trigger
    (prior,) = draw.requires
    event = Observation(
        'damage-prevented',
        {'object': 'me', 'actor': 'you', 'victim_type': 'player', 'dealer': 'spell', 'amount': 2},
        {},
    )

    def earlier(observation):
        return prior.compatible(observation, holder=draw.object_id, earlier_this_turn=True)

    assert prior.compatible(event, holder=draw.object_id) is None
    assert prior.compatible(event, holder=draw.object_id, earlier_this_turn=False) is False
    assert earlier(event) is True
    assert earlier(replace(event, event='damage-dealt')) is False
    assert earlier(replace(event, facts=dict(event.facts, amount=0))) is False
    assert earlier(replace(event, facts=dict(event.facts, object=None))) is None


def test_graveyard_owner_shuffle_survives_independently_of_the_return():
    put = dict(RESULT, event='recursion-from-graveyard', destination='library', tapped=None, subject=ref('trigger'))
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('trigger', via='owner'))
    entry = trigger('card-enters-graveyard', subject='self')
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[entry], effects=[put, shuffle]))
    graph = deck((card('Vigor', 'Creature', GRAVE), doc))
    assert not graph.gaps
    (move,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (mix,) = graph.select(Selector(0, 'library-shuffled'))
    assert move.output and mix.output and mix.trigger
    assert move.output.destination == 'library' and move.output.origin == 'graveyard'
    assert move.trigger == mix.trigger and not graph.dependency_roles(mix)
    assert mix.output.actor == 'you' and mix.output.subject == 'player'
    arrival = Observation('card-enters-graveyard', {'actor': 'you', 'object': '0', 'object_controller': 'opponent'}, {})
    assert arrival.check(mix.trigger, holder='0') is True
    assert replace(arrival, facts=dict(arrival.facts, object='1')).check(mix.trigger, holder='0') is False
    assert replace(arrival, event='card-exiled').check(mix.trigger, holder='0') is False


def vindicator(*modifiers):
    from pipeline.transforms.strategy.tests.test_ability_selection import PERMANENT, PLAYER
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    entry = dict(trigger('damage-prevented', subject='self', guards=[SAME_CAUSE], amount=None), role='recipient')
    other = guard({'fact': 'object', 'op': 'ne', 'value': '$source'})
    target = named(
        'other', targeting=True, eligible={'one_of': {'player': PLAYER, 'permanent': dict(PERMANENT, guards=[other])}}
    )
    effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('other'), amount=HIT)
    if modifiers:
        modifiers = (dict(modifiers[0], id='shield'),)
    return card('Phyrexian Vindicator', 'Creature — Phyrexian Horror', VINDICATOR), packet(
        *modifiers,
        dict(
            TRIGGER,
            triggers=[entry],
            targets=[target],
            effects=[effect],
            occurrence=2 if modifiers else 1,
            created_by=ref('shield', 'action') if modifiers else None,
        ),
    )


def test_same_source_listener_checks_ability_identity_and_incoming_amount():
    from pipeline.transforms.strategy.participant_assignments import Member

    graph = deck(vindicator())
    edges = graph.select(Selector(0, 'damage-dealt'))
    assert {e.output.subject for e in edges if e.output} == {'deck', 'player'}
    listener = next(e for e in edges if e.output and e.output.subject == 'player')
    victim = Member('them', 'player')

    def check(cause, expected):
        supplied = Observation(
            'damage-prevented',
            {'object': '0', 'actor': 'you', 'victim_type': 'creature', 'dealer': 'spell', 'amount': 4},
            {},
            cause=cause,
        )
        assert graph.damage_listener(listener, supplied) is expected
        result = outcome(listener, supplied, object='them', victim_type='player', dealer='0', amount=4)
        read = graph.trigger_quantity(listener, supplied, result, assignments={'other': (victim,)}, actor='me')
        assert read.possible is expected
        assert read.amount == (4 if expected else None)

    check(listener.source_id, True)
    check(listener.source_id._replace(position=2), False)
    check(listener.source_id._replace(occurrence=2), False)
    check(listener.source_id._replace(holder=(2, 1, 'copy')), False)
    check(None, None)


def test_reflexive_trigger_cannot_drop_its_cause_comparison():
    source, doc = vindicator()
    unguarded = doc.model_dump(mode='json', by_alias=True)
    unguarded['abilities'][0]['triggers'][0]['match']['guards'] = []
    graph = deck((source, Extraction.model_validate(unguarded)))
    assert graph.gaps and not graph.select(Selector(0, 'damage-dealt'))


def test_owner_cannot_follow_former_controller_to_the_wrong_library():
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('trigger', via='owner'))
    entry = trigger('card-enters-graveyard', subject='self')
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[entry], effects=[shuffle]))
    graph = deck((card('Vigor', 'Creature', GRAVE), doc))
    (mix,) = graph.select(Selector(0, 'library-shuffled'))
    invalid = Observation('card-enters-graveyard', {'object': '0', 'actor': 'you', 'object_owner': 'opponent'}, {})
    assert mix.trigger and invalid.check(mix.trigger, holder='0') is False


def test_sacrifice_controller_does_not_override_the_graveyard_owner():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ

    entry = trigger('card-enters-graveyard', subject='self')
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('trigger', via='owner'))
    put = dict(RESULT, event='recursion-from-graveyard', destination='library', tapped=None, subject=ref('trigger'))
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[entry], effects=[put, shuffle]))
    sacrifice = dict(
        RESULT,
        event='permanent-sacrificed',
        subject=dict(OBJ, zone='battlefield', controller='opponent', fragment='t:creature'),
    )
    graph = deck(
        (card('Edict', 'Sorcery', 'Each opponent sacrifices a creature.'), packet(dict(SPELL, effects=[sacrifice]))),
        (card('Vigor', 'Creature', GRAVE), doc),
    )
    assert not graph.gaps
    assert {
        p.target.output.event
        for p in graph.traverse().paths
        if p.source.position == 0 and p.target.position == 1 and p.target.output
    } == {'recursion-from-graveyard', 'library-shuffled'}
