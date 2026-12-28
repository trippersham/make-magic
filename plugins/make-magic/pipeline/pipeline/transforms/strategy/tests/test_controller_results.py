"""Join a spell to a player through one legally selected object in the deck consumer."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_compiler, instructions, machine_vocab
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, inspect_card, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    live_reply,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.token_rules import definitions

SWORDS = card('Swords to Plowshares', 'Instant', 'Exile target creature. Its controller gains life equal to its power.')
BODY = card('Savannah Lions', 'Creature — Cat', power='2')
ROCK = card('Sol Ring', 'Artifact')
YOU = card('Your reward', 'Enchantment', 'Whenever you gain life, draw a card.')
THEM = card('Their reward', 'Enchantment', 'Whenever an opponent gains life, draw a card.')


def spell(controller='either', *, recipient='body', power='body', alias=None):
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    body = named(
        'body', targeting=True, eligible=dict(OBJ, controller=controller, zone='battlefield', fragment='t:creature')
    )
    return packet(
        dict(
            SPELL,
            moves_library=False,
            targets=[body],
            effects=[
                dict(RESULT, line=1, event='card-exiled', result_id=alias, subject=ref('body')),
                dict(
                    RESULT,
                    line=1,
                    event='lifegain',
                    subject=ref(recipient, via='controller-before-move'),
                    quantity={'from': ref(power), 'property': 'power'},
                ),
            ],
        )
    )


def listener(actor):
    return packet(dict(TRIGGER, triggers=[trigger('lifegain', subject='player', actor=actor)], effects=[DRAW]))


class Saved:
    def __init__(self, docs):
        self.docs = docs
        self.calls = 0

    def generate(self, prompt, *, schema):
        self.calls += 1
        return live_reply(self.docs[json.loads(prompt.splitlines()[-1])['name']])


def setup_graph(tmp_path, doc, *bodies):
    cards = [SWORDS, YOU, THEM, *bodies]
    answers = {SWORDS['name']: doc, YOU['name']: listener('you'), THEM['name']: listener('opponent')}
    for body in bodies:
        name = body['name']
        text = body['oracle_text']
        if text:
            rule = {'name': text.lower(), 'clause': text, 'value': None, 'mana': None, 'land_type': None}
            answers[name] = packet(keywords=[dict(BASE, keyword=rule)])
        else:
            answers[name] = packet()
    materialize_card_edges(cards, backend=Saved(answers), model_id='saved', store_dir=tmp_path)
    return compile_graph(cards, machine_vocab.load_store(tmp_path).cards, set(load_assets().events))


def gains(snapshot):
    return {
        (p.target.position, p.player_role, p.prior_object)
        for p in snapshot.traverse().paths
        if p.source.position == 0 and p.event == 'lifegain'
    }


def test_controller_and_listener_round_trip_without_archived_instructions(tmp_path, monkeypatch):
    """Both cards bypass archive decoding and name resolution. They share the rule expander."""

    def forbidden(*args, **kwargs):
        raise RuntimeError('Used the instruction compiler')

    definitions()  # Shared token assets are separate from the source under test.
    backend = Saved({SWORDS['name']: spell()})
    with monkeypatch.context() as guard:
        guard.setattr(ability_compiler, 'compile_abilities', forbidden)
        guard.setattr(instructions.Instructions, 'compile', forbidden)
        guard.setattr(instructions.Instruction, 'expand', forbidden)
        guard.setattr(instructions, 'resolve_sources', forbidden)
        for _ in range(2):
            materialize_card_edges([SWORDS], backend=backend, model_id='saved', store_dir=tmp_path)
            record = machine_vocab.load_store(tmp_path).cards[SWORDS['oracle_id']]
            snap = inspect_card(SWORDS, record, set(load_assets().events))
            assert not snap.gaps
            select, exile, gain = (a for a in snap.abilities if a.line)
            assert [a.output.event if a.output else None for a in (select, exile, gain)] == [
                'became-target',
                'card-exiled',
                'lifegain',
            ]
            assert gain.declaration is exile.declaration is select.declaration
            assert gain.printed_result == spell().abilities[0].effects[1]
            assert gain.quantity is None
            assert snap.dependencies(gain) == (select,)
            assert snap.dependencies(exile) == (select,)
        assert backend.calls == 1
        materialize_card_edges(
            [YOU], backend=Saved({YOU['name']: listener('you')}), model_id='saved', store_dir=tmp_path
        )
        records = machine_vocab.load_store(tmp_path).cards
        assert all(isinstance(value.raw, ability_compiler.ResolvedCard) for value in records.values())
        graph = compile_graph([SWORDS, YOU, BODY], records, set(load_assets().events))
        assert gains(graph) == {(1, 'you', ('printed', 2))}
        with pytest.raises(RuntimeError, match='instruction compiler'):
            instructions.Instructions(instructions=[], unsupported=[]).compile([])


@pytest.mark.parametrize('role', ['you', 'opponent', 'either'])
def test_only_the_selected_permanents_controller_can_gain(tmp_path, role):
    snap = setup_graph(tmp_path, spell(role), BODY, ROCK)
    expected = {
        (i, actor, ('printed', 3)) for i, actor in enumerate(('you', 'opponent'), 1) if role in (actor, 'either')
    }
    assert gains(snap) == expected
    for i, actor in enumerate(('you', 'opponent'), 1):
        actual = observe(snap, Selector(0, 'lifegain'), Selector(i, trigger='lifegain'), participant=actor)
        actual.verify()
        assert bool(actual.witnesses) == (role in ('either', actor))
    deck = {'cards': [SWORDS, YOU, THEM, BODY, ROCK]}
    full = identify_engines(deck, store_dir=tmp_path).conditional
    assert {(p.target.position, p.player_role, p.prior_object) for p in full.paths if p.event == 'lifegain'} == expected


def test_same_assignment_no_cross_match_and_restoration(tmp_path):
    protected = card('Hidden', 'Creature', 'Shroud', power='3')
    hexproof = card('Guarded', 'Creature', 'Hexproof', power='3')
    snap = setup_graph(tmp_path, spell(alias='moved', recipient='moved'), ROCK, protected, hexproof, BODY)
    assert gains(snap) == {(1, 'you', ('printed', 5)), (1, 'you', ('printed', 6)), (2, 'opponent', ('printed', 6))}
    records = machine_vocab.load_store(tmp_path).cards
    cards = [SWORDS, YOU, THEM, ROCK, protected]
    assert not gains(compile_graph(cards, records, set(load_assets().events)))
    assert gains(compile_graph([*cards, BODY], records, set(load_assets().events))) == {
        (1, 'you', ('printed', 5)),
        (2, 'opponent', ('printed', 5)),
    }


@pytest.mark.parametrize('change', [{'recipient': 'other'}, {'power': 'other'}])
def test_bad_reference_withholds_only_the_dependent_result(tmp_path, change):
    snap = setup_graph(tmp_path, spell(**change), BODY)
    assert snap.select(Selector(0, 'card-exiled'))
    assert not snap.select(Selector(0, 'lifegain'))
    assert snap.incomplete == (0,)
    assert not gains(snap)


def test_query_names_the_creature_and_the_receiving_player(tmp_path):
    guarded = card('Guarded', 'Creature', 'Hexproof', power='3')
    snap = setup_graph(tmp_path, spell(), guarded, BODY, ROCK)

    def ask(index):
        result = observe(
            snap,
            Selector(0, 'lifegain'),
            Selector(2, trigger='lifegain'),
            participant='opponent',
            prior_object=index,
        )
        result.verify()
        return result

    assert ask(3).status == 'incompatible'
    supported = ask(4)
    assert supported.status == 'supported'
    assert [p.prior_object for p in supported.witnesses] == [('printed', 4)]
    assert ask(5).status == 'unknown'
    assert ask(6).status == 'missing'
    with pytest.raises(ValueError, match='Invalid evidence'):
        replace(supported, witnesses=(replace(supported.witnesses[0], prior_object=('printed', 3)),)).verify()


def test_opposing_caster_selects_their_own_hexproof_creature(tmp_path):
    guarded = card('Guarded', 'Creature', 'Hexproof', power='3')
    snap = setup_graph(tmp_path, spell('you'), guarded)
    assert gains(snap) == {(1, 'you', ('printed', 3))}
    records = machine_vocab.load_store(tmp_path).cards
    deck = compile_graph(
        [SWORDS, YOU, THEM, guarded], records, set(load_assets().events), opposing_targeters=frozenset({0})
    )
    assert gains(deck) == {(2, 'opponent', ('printed', 3))}


@pytest.mark.parametrize('alias', ['you', 'self', 'action', 'body'])
def test_invalid_move_name_cannot_replace_verified_card(tmp_path, alias):
    setup_graph(tmp_path, spell(), BODY)
    backend = Saved({SWORDS['name']: spell(alias=alias, recipient=alias)})
    with pytest.raises(ValueError, match='Incomplete evidence'):
        materialize_card_edges([SWORDS], backend=backend, model_id='saved', store_dir=tmp_path, force=True)
    original = machine_vocab.load_store(tmp_path).cards[SWORDS['oracle_id']]
    assert original.packet == spell()


@pytest.mark.parametrize('prefix', [True, False])
def test_omitted_payment_blocks_dependent_results(tmp_path, prefix):
    payment = 'You may pay {1}. If you do, '
    move = 'Exile target creature. '
    gain = 'Its controller gains life equal to its power.'
    text = payment + move.lower() + gain if prefix else move + payment + gain.lower()
    source = card('Paid removal', 'Instant', text)
    records = materialize_card_edges(
        [source], backend=Saved({source['name']: spell()}), model_id='saved', store_dir=tmp_path
    )
    snapshot = inspect_card(source, records[source['oracle_id']], set(load_assets().events))
    assert snapshot.incomplete == (0,)
    assert not snapshot.select(Selector(0, 'lifegain'))
    assert bool(snapshot.select(Selector(0, 'card-exiled'))) == (not prefix)


def test_second_result_is_independent_of_malformed_sibling(tmp_path):
    source = card(
        'Removal',
        'Sorcery',
        'Exile target artifact creature. Its controller gains life equal to its power. Its controller draws two cards.',
    )
    payload = spell(power='missing').model_dump(by_alias=True)
    ability = payload['abilities'][0]
    ability['targets'][0]['eligible']['fragment'] = 't:artifact t:creature'
    ability['effects'].append(dict(DRAW, line=1, subject=ref('body', via='controller-before-move'), quantity=2))
    doc = packet(ability)
    records = materialize_card_edges(
        [source], backend=Saved({source['name']: doc}), model_id='saved', store_dir=tmp_path
    )
    snapshot = inspect_card(source, records[source['oracle_id']], set(load_assets().events))
    assert snapshot.incomplete == (0,)
    assert not snapshot.select(Selector(0, 'lifegain'))
    (draw,) = snapshot.select(Selector(0, 'draw-a-card'))
    assert draw.quantity == 2
    assert snapshot.dependencies(draw) == snapshot.select(Selector(0, 'became-target'))


def test_removed_listener_cannot_hear_the_subsequent_gain(tmp_path):
    creature = card('Watcher', 'Creature', THEM['oracle_text'], power='2')
    cards = [SWORDS, creature, BODY]
    answers = {SWORDS['name']: spell(), creature['name']: listener('opponent'), BODY['name']: packet()}
    records = materialize_card_edges(cards, backend=Saved(answers), model_id='saved', store_dir=tmp_path)
    events = set(load_assets().events)
    assert not gains(compile_graph(cards[:2], records, events))
    assert gains(compile_graph(cards, records, events)) == {(1, 'opponent', ('printed', 2))}


@pytest.mark.parametrize('change', [{'event': 'draw-a-card'}, {'quantity': None}, {'quantity': 2}])
def test_wrong_result_cannot_replace_symbolic_gain(tmp_path, change):
    setup_graph(tmp_path, spell(), BODY)
    raw = spell().model_dump(by_alias=True)['abilities'][0]
    raw['effects'][1].update(change)
    backend = Saved({SWORDS['name']: packet(raw)})
    with pytest.raises(ValueError, match='Incomplete evidence'):
        materialize_card_edges([SWORDS], backend=backend, model_id='saved', store_dir=tmp_path, force=True)
    assert machine_vocab.load_store(tmp_path).cards[SWORDS['oracle_id']].packet == spell()
