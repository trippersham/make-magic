"""A reflexive trigger observes the exact result, even when its own target is independent."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.ability_compiler import Receipt
from pipeline.transforms.strategy.ability_contract import TriggeredAbility
from pipeline.transforms.strategy.ability_resolution import Supply
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, inspect_card
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    CREATURE,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.token_rules import Cost
from pipeline.transforms.strategy.trigger_links import TriggerWitnesses, matches_trigger, resolve_trigger

EXILE = '{T}: Exile target card from a graveyard.'
CLAUSE = 'When a creature card is exiled this way, put a +1/+1 counter on target creature you control.'
RELIC = card('Relic', 'Artifact', f'{EXILE} {CLAUSE}')
OTHER = card('Other', 'Artifact', EXILE)
BODY = card('Body', 'Creature')
ROCK = card('Rock', 'Artifact')


def activation(fragment='', name: str | None = 'gone'):
    chosen = dict(CREATURE, id='first_card', zone='graveyard', destination='exile', fragment=fragment)
    exile = dict(RESULT, event='card-exiled', result_id=name, subject=ref('first_card'))
    return dict(ACT, id='move', cost=Cost(tap=True).model_dump(), targets=[chosen], effects=[exile])


def reaction(**changes):
    entry = trigger('card-exiled', fragment='t:creature', origin='graveyard')
    entry.update(role='subject', same_as=ref('gone', 'subject'))
    counter = dict(RESULT, event='counter-placed', subject=ref('body'), counter_kind='+1/+1', quantity=1, placer=None)
    action = dict(
        TRIGGER,
        occurrence=2,
        source_clause=CLAUSE,
        created_by=ref('move'),
        targets=[dict(CREATURE, controller='you')],
        triggers=[entry],
        effects=[counter],
    )
    return action | changes


def record(source, declaration):
    data = card_input(source)
    return CardRecord(
        oracle_id=data['oracle_id'],
        fingerprint=fingerprint(data),
        source_name=data['name'],
        lines=data['lines'],
        extraction_version=machine_vocab.EXTRACTION_VERSION,
        model_id='offline',
        extraction=declaration,
    )


def test_inspect_trigger_and_output_have_separate_dependencies():
    saved = record(RELIC, packet(activation(), reaction()))
    snapshot = inspect_card(RELIC, saved, set(load_assets().events))
    assert not snapshot.gaps
    (exile,) = snapshot.select(Selector(0, 'card-exiled'))
    (choice,) = snapshot.select(Selector(0, 'became-target', trigger='card-exiled'))
    (counter,) = snapshot.select(Selector(0, 'counter-placed'))
    assert exile.action_id != counter.action_id == choice.action_id
    assert snapshot.dependency_roles(choice) == {'trigger': (exile,)}
    assert snapshot.dependency_roles(counter) == {'trigger': (exile,), 'subject': (choice,)}


def test_traversal_requires_local_producer_and_one_matching_participant():
    """An unrelated exile remains usable by an ordinary listener throughout the controls."""
    listener, observes = watcher('card-exiled', origin='graveyard', fragment='t:creature')
    cards = [RELIC, OTHER, BODY, ROCK, listener]

    def paths(*actions):
        docs = [packet(*actions), packet(activation()), packet(), packet(), observes]
        records = {c['oracle_id']: record(c, d) for c, d in zip(cards, docs, strict=True)}
        graph = compile_graph(cards, records, set(load_assets().events)).traverse()
        return {
            (p.source.position, p.target.position, p.position, p.target.output.event)
            for p in graph.paths
            if p.event == 'card-exiled' and p.target.output
        }

    unrelated = {(1, 4, 2, 'draw-a-card')}
    ordinary = unrelated | {(0, 4, 2, 'draw-a-card')}
    linked = ordinary | {(0, 0, 2, 'became-target'), (0, 0, 2, 'counter-placed')}
    assert paths(activation(), reaction()) == linked
    assert paths(reaction()) == unrelated
    assert paths(activation(name=None), reaction()) == ordinary
    assert paths(activation('t:artifact'), reaction()) == unrelated
    assert paths(activation(), reaction()) == linked


SUPPLY = Supply('object', {'subject': 'deck'}, receipt='exile', event='card-exiled')
RECEIPT = Receipt(ability=0, route=0, effect=0)


def resolve(*, supply=SUPPLY, receipt=RECEIPT, producer=None, **changes):
    doc = packet(producer or activation(), reaction(**changes))
    action = doc.abilities[1]
    assert isinstance(action, TriggeredAbility)
    return resolve_trigger(action.triggers[0], 1, doc, {'gone': [supply]}, {'exile': receipt})


def test_resolve_checks_each_name_and_keeps_alternative_routes():
    assert resolve() == ('exile',)
    entry = dict(trigger('card-exiled'), same_as=ref(['gone', 'another']))
    second = dict(activation(name='another'), id='other_move', line=2)
    doc = packet(activation(), second, reaction(created_by=None, triggers=[entry]))
    ports = {'gone': [SUPPLY], 'another': [replace(SUPPLY, receipt='alternate')]}
    evidence = {'exile': RECEIPT, 'alternate': Receipt(ability=1, route=0, effect=0)}
    action = doc.abilities[2]
    assert isinstance(action, TriggeredAbility)
    route = action.triggers[0]
    assert resolve_trigger(route, 2, doc, ports, evidence) == ('exile', 'alternate')
    with pytest.raises(ValueError):
        resolve_trigger(route, 2, doc, {'gone': [SUPPLY]}, evidence)
    with pytest.raises(ValueError):
        resolve_trigger(route, 2, doc, ports, {'exile': RECEIPT, 'alternate': RECEIPT})


@pytest.mark.parametrize(
    'changes',
    [
        {'supply': replace(SUPPLY, receipt=None)},
        {'supply': replace(SUPPLY, receipt='missing')},
        {'supply': replace(SUPPLY, kind='player')},
        {'supply': replace(SUPPLY, selection=True)},
        {'supply': replace(SUPPLY, event='card-revealed')},
        {'supply': replace(SUPPLY, mode='option')},
        {'supply': replace(SUPPLY, row=2)},
        {'receipt': Receipt(ability=0, route=0, slot='first_card')},
        {'receipt': Receipt(ability=1, route=0, effect=0)},
        {'receipt': Receipt(ability=0, route=0, effect=1)},
        {'receipt': Receipt(ability=0, route=99, effect=0)},
        {'producer': activation(name='another')},
        {'producer': dict(activation(), line=2)},
        {
            'producer': dict(
                activation(), effects=[dict(RESULT, event='spell-cast', result_id='gone', subject=ref('action'))]
            ),
            'supply': replace(SUPPLY, event='spell-cast'),
            'triggers': [dict(trigger('spell-cast'), same_as=ref('gone'))],
        },
        {'created_by': ref('other_action')},
        {'created_by': ref('move', 'subject')},
        {'created_by': ref('move', via='controller')},
        {'triggers': [trigger('card-exiled')]},
        {'triggers': [dict(trigger('card-revealed'), same_as=ref('gone'))]},
        {'triggers': [dict(trigger('card-exiled'), same_as=ref('gone', 'recipient'))]},
        {'triggers': [dict(trigger('card-exiled'), same_as=ref('gone', via='owner'))]},
        {'triggers': [dict(trigger('card-exiled'), same_as=ref('gone'), role='source')]},
    ],
)
def test_bad_link_cannot_become_an_ordinary_trigger(changes):
    with pytest.raises(ValueError):
        resolve(**changes)


def test_damage_link_requires_the_recipient_on_both_sides():
    damage = dict(
        RESULT, event='damage-dealt', source=ref('self'), recipient=ref('first_card'), amount=1, result_id='gone'
    )
    owner = dict(activation(), effects=[damage])
    receipt = replace(SUPPLY, role='recipient', event='damage-dealt')
    entry = dict(trigger('damage-dealt', amount=1), role='recipient', same_as=ref('gone', 'recipient'))

    def linked(**fields):
        return resolve(producer=owner, supply=receipt, triggers=[entry | fields])

    assert linked() == ('exile',)
    with pytest.raises(ValueError):
        linked(role='source')
    with pytest.raises(ValueError):
        linked(same_as=ref('gone'))
    with pytest.raises(ValueError):
        linked(match=trigger('damage-dealt', amount=1, subject='player')['match'])


def test_unlinked_trigger_needs_no_receipt():
    assert resolve(created_by=None, triggers=[trigger('card-exiled')]) == ()


def test_trigger_only_observes_the_original_output_on_the_correct_holder():
    port = Endpoint(event='card-exiled', actor='you', subject='deck', fragment='')
    source = Ability('Relic', 0, 1, 'exile', EXILE, 'Relic', output=port)
    target = Ability('Relic', 0, 1, 'place', CLAUSE, 'Relic', trigger=port)
    assert matches_trigger(source, target, port, ('other', 'exile'))
    assert not matches_trigger(source, target, port.model_copy(), ('exile',))
    assert not matches_trigger(source, target, port, ('other',))
    for other in (
        replace(source, holder=(0, 1, 'token')),
        replace(source, granted_by=(0, 1, 'grant')),
        replace(source, position=1),
    ):
        assert not matches_trigger(other, target, port, ('exile',))
        assert matches_trigger(other, target, port, ())


def test_downstream_requires_an_eligible_trigger_witness():
    """The exiled artifact creature unlocks targeting a different creature."""
    listener, observes = watcher('became-target', fragment='t:creature')
    source = card('Device', 'Artifact', f'{{T}}: Exile target artifact card from a graveyard. {CLAUSE}')
    device = packet(activation('t:artifact'), reaction())
    witness = card('Construct', 'Artifact Creature')

    def targets(*bodies):
        cards = [source, OTHER, BODY, listener, *bodies]
        docs = [device, packet(activation()), packet(), observes, *(packet() for _ in bodies)]
        records = {c['oracle_id']: record(c, d) for c, d in zip(cards, docs, strict=True)}
        graph = compile_graph(cards, records, set(load_assets().events)).traverse()
        return {
            p.position
            for p in graph.paths
            if p.source.position == 0 and p.target.position == 3 and p.event == 'became-target'
        }

    assert 2 in targets(witness)
    assert targets() == set()
    assert 2 in targets(witness)


def test_witnesses_stay_on_the_observed_branch_and_object():
    port = Endpoint(event='card-exiled', actor='you', subject='deck', fragment='')
    result = Ability('Relic', 0, 1, 'place', CLAUSE, 'Relic', trigger=port, trigger_from=('exile',))
    same = replace(result, branch='return', relation='same')
    first, second = ('printed', 2), ('printed', 3)
    witnesses = TriggerWitnesses()
    witnesses.record(result, None)
    assert not witnesses.allows(result, first)
    witnesses.record(result, first)
    assert witnesses.allows(result, second)
    assert not witnesses.allows(replace(result, position=1), second)
    assert not witnesses.allows(same, first)
    witnesses.record(same, first)
    assert witnesses.allows(same, first)
    assert not witnesses.allows(same, second)
    assert witnesses.allows(replace(same, trigger_from=()), second)
