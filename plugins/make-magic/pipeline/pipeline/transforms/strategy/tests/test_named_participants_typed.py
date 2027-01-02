"""Exercise separate participant roles through the typed compiler and listener."""

import json

from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    CREATURE,
    HASTE,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card
from pipeline.transforms.strategy.token_rules import Cost


def test_channel_grant_needs_its_own_creation_after_declaration_replay(tmp_path):
    source = card(
        'Channel land',
        'Land',
        'Channel — {3}{R}, Discard this card: Create two 1/1 colorless Spirit creature tokens. '
        'They gain haste until end of turn.',
    )
    price = Cost(mana='{3}{R}', discard=1)
    tokens = [{'definition': 'spirit', 'token': SPIRIT}]
    other = (
        card('Other', 'Sorcery', 'Create two 1/1 colorless Spirit creature tokens.'),
        packet(dict(SPELL, effects=[MAKE]), tokens=tokens),
    )
    listener = watcher('ability-granted', fragment='t:spirit', granted_keyword=None, grant_amount=None)

    def channel(*effects):
        return packet(dict(ACT, cost=price.model_dump(), effects=list(effects)), tokens=tokens)

    cards = [source, other[0], listener[0]]
    documents = [channel(MAKE, HASTE), other[1], listener[1]]
    answers = {c['name']: doc.model_dump_json() for c, doc in zip(cards, documents, strict=True)}

    class Saved:
        def generate(self, prompt, *, schema):
            return answers.pop(json.loads(prompt.splitlines()[-1])['name'])

    def replay(deck):
        materialize_card_edges(deck, backend=Saved(), model_id='fixture', store_dir=tmp_path)
        return identify_engines({'cards': deck}, store_dir=tmp_path).conditional

    result = replay(cards)
    assert not answers and not result.incomplete
    assert len(result.tokens) == 2
    (path,) = result.paths
    assert path.event == 'ability-granted' and path.target.card == 'Listener'
    assert path.support and path.support.position == path.source.position == 0
    assert path.participant == ('token', path.support.key)
    assert path.support.quantity == 2
    assert path.source.cost == price and path.source.payment_id == path.support.payment_id
    assert not replay(cards[1:]).paths
    assert replay(cards) == result
    assert not graph((source, channel(HASTE)), other, listener).paths
    assert not graph((source, channel(dict(MAKE, result_id=None), HASTE)), other, listener).paths


def test_directed_damage_needs_two_legal_selections():
    source = card(
        'Rebuke',
        'Sorcery',
        'Target creature you control deals damage equal to its power to target creature an opponent controls.',
    )
    targets = [dict(CREATURE, id='dealer', controller='you'), dict(CREATURE, id='victim', controller='opponent')]
    effect = dict(
        RESULT,
        event='damage-dealt',
        source=ref('dealer'),
        recipient=ref('victim'),
        amount={'from': ref('dealer'), 'property': 'power'},
    )
    spell = source, packet(dict(SPELL, targets=targets, effects=[effect]))
    shroud = dict(BASE, keyword={'name': 'shroud', 'clause': 'Shroud', 'value': None, 'mana': None, 'land_type': None})
    hidden = card('Hidden', 'Creature', 'Shroud'), packet(keywords=[shroud])
    listener = watcher('damage-dealt', actor='opponent', amount=None)
    first = card('First', 'Creature'), packet()
    second = card('Second', 'Creature'), packet()

    def hits(*bodies):
        result = graph(spell, hidden, *bodies, listener)
        assert not result.incomplete
        return {(p.linked.card, p.subject) for p in result.paths if p.linked and p.target.card == 'Listener'}

    assert hits(first, second) == {('First', 'Second'), ('Second', 'First')}
    assert not hits(first)
    assert hits(second, first) == {('First', 'Second'), ('Second', 'First')}


def test_damage_to_a_player_still_needs_the_dealers_controller():
    source = card('Command', 'Instant', 'Target creature deals 1 damage to you.')
    damage = dict(RESULT, event='damage-dealt', source=ref('body'), recipient=ref('you'), amount=1)
    spell = source, packet(dict(SPELL, targets=[CREATURE], effects=[damage]))
    hexproof = dict(
        BASE, keyword={'name': 'hexproof', 'clause': 'Hexproof', 'value': None, 'mana': None, 'land_type': None}
    )
    shield = card('Shield', 'Creature', 'Hexproof'), packet(keywords=[hexproof])
    body = card('Body', 'Creature'), packet()
    listener = watcher('damage-dealt', subject='player', amount=None)
    result = graph(spell, shield, body, listener)
    assert not result.incomplete
    assert {(p.linked.card, p.linked.controller) for p in result.paths if p.linked} == {
        ('Shield', 'you'),
        ('Body', 'you'),
        ('Body', 'opponent'),
    }
