"""Exercise author declarations and assigned graph witnesses at the same boundary."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction, TriggeredAbility
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    DRAW,
    EMPTY,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(params=['reader', 'direct'])
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


def compile_pair(*pairs):
    records = {c['oracle_id']: record(c, d) for c, d in pairs}
    return compile_graph([c for c, _ in pairs], records, set(load_assets().events))


def rejected(doc):
    assert not Draft202012Validator(Extraction.model_json_schema()).is_valid(doc)
    with pytest.raises(ValidationError):
        Extraction.model_validate_json(json.dumps(doc))


@pytest.mark.parametrize(
    'event,role',
    [
        ('spell-cast', 'copy'),
        ('scry', 'source'),
        ('untap', 'recipient'),
        ('discard', 'target'),
        ('damage-dealt', 'original'),
    ],
)
def test_unrelated_trigger_roles_are_unrepresentable(event, role):
    match = trigger(event, subject='player' if event == 'scry' else 'any')
    if event == 'damage-dealt':
        match['match']['amount'] = None
    action = dict(TRIGGER, triggers=[match], effects=[DRAW])
    packet(action)
    rejected(dict(EMPTY, abilities=[dict(action, triggers=[dict(match, role=role)])]))


def discard(zone='hand', destination: str | None = 'graveyard', controller='you'):
    return dict(
        RESULT,
        event='discard',
        subject=dict(OBJ, zone=zone, destination=destination, controller=controller),
        quantity=1,
    )


@pytest.mark.parametrize('zone,destination', [('battlefield', 'graveyard'), ('hand', 'exile'), ('library', None)])
def test_impossible_discard_routes_fail_the_wire_contract(zone, destination):
    rejected(dict(EMPTY, abilities=[dict(SPELL, effects=[discard(zone, destination)])]))


def test_discard_default_and_literal_destination_reach_same_listener(builder):
    looter = card('Looter', 'Creature', '{T}: Draw a card, then discard a card.')
    watcher = card('Listener', 'Creature', 'Whenever you discard a creature card, draw a card.')
    listener = packet(
        dict(TRIGGER, triggers=[trigger('discard', origin='hand', fragment='t:creature')], effects=[DRAW])
    )
    creature = card('Body', 'Creature')
    land = card('Field', 'Land')

    def check(*extra):
        doc = packet(dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW, *extra]))
        deck = compile_pair((looter, doc), (watcher, listener), (creature, packet()), (land, packet()))
        (draw,) = deck.select(Selector(0, 'draw-a-card'))
        assert draw.cost and draw.cost.tap
        verdicts = []
        for participant in (2, 3):
            actual = observe(deck, Selector(0, 'discard'), Selector(1, 'draw-a-card'), participant=participant)
            actual.verify()
            verdicts.append(actual.status)
        return verdicts

    assert check(discard()) == check(discard(destination=None)) == ['supported', 'incompatible']
    assert check() == ['missing', 'missing']
    assert check(discard(controller='opponent')) == ['incompatible', 'incompatible']
    assert check(discard())[0] == 'supported'


@pytest.mark.parametrize('actor', ['you', 'either', 'opponent'])
def test_self_damage_needs_the_same_dealer_and_player_victim(builder, actor):
    guard = dict(SOURCE, slot='recipient', fragment='', bind=[{'fact': 'kind', 'op': 'eq', 'value': 'player'}])
    hit = dict(trigger('combat-damage-dealt', subject='self', actor=actor, guards=[guard]), role='source')
    source = card('Attacker', 'Creature', 'Whenever this creature deals combat damage to a player, draw a card.')
    act = dict(TRIGGER, triggers=[hit], effects=[DRAW])
    deck = compile_pair((source, packet(act)))
    if actor == 'opponent':
        assert deck.gaps and not deck.select(Selector(0, 'draw-a-card'))
        return
    (draw,) = deck.select(Selector(0, 'draw-a-card'))
    port = draw.trigger
    assert port

    def check(dealer: str | None = 'holder', victim: str | None = 'player', controller='you'):
        return Observation(
            'combat-damage-dealt',
            {'actor': 'opponent', 'dealer': dealer, 'dealer_controller': controller, 'victim_type': victim},
            {},
        ).check(port, holder='holder')

    assert check() is True
    assert check(dealer='other') is False
    assert check(controller='opponent') is False
    assert check(victim='creature') is False
    assert check(victim=None) is None
    assert check(dealer=None) is None


@pytest.mark.parametrize('role', ['copy', 'original'])
def test_replicate_identifies_only_its_own_spell(builder, role):
    spell = card('Blast', 'Instant', 'Replicate {2}')
    receipt = dict(
        BASE, keyword={'name': 'replicate', 'clause': 'Replicate {2}', 'mana': None, 'land_type': None, 'value': None}
    )
    listener = card('Scholar', 'Creature', 'Whenever you cast or copy an instant or sorcery spell, draw a card.')
    other = card('Shock', 'Instant')
    pair = [trigger(event, fragment='(t:instant or t:sorcery)') for event in ['spell-cast', 'spell-copied']]
    pair[1]['role'] = role
    doc = packet(dict(TRIGGER, triggers=pair, effects=[DRAW]))

    def check(kw, doc=doc):
        deck = compile_pair((spell, packet(keywords=kw)), (listener, doc), (other, packet()))

        def query(event, source, participant):
            ans = observe(
                deck, Selector(source, event), Selector(1, 'draw-a-card', trigger=event), participant=participant
            )
            ans.verify()
            return ans.status

        assert query('spell-cast', 2, 2) == 'supported'
        return [query('spell-copied', 0, p) for p in (0, 2)]

    assert check([receipt]) == ['supported', 'incompatible']
    assert check([]) == ['missing', 'missing']
    # The second result needs an identity this cast/copy predicate does not supply.
    dependent = dict(DRAW, subject=ref('trigger', role, 'controller'))
    assert check([receipt], packet(dict(TRIGGER, triggers=pair, effects=[DRAW, dependent]))) == ['supported', 'unknown']
    assert check([receipt], packet(dict(TRIGGER, triggers=pair, effects=[dependent, DRAW]))) == ['supported', 'unknown']


def test_discard_trigger_uses_the_same_zone_as_the_result():
    rejected(
        dict(EMPTY, abilities=[dict(TRIGGER, triggers=[trigger('discard', origin='battlefield')], effects=[DRAW])])
    )


@pytest.mark.parametrize('zone', ['hand', None])
@pytest.mark.parametrize('destination', ['graveyard', None])
def test_discard_moves_the_named_card_before_its_next_use(builder, zone, destination):
    first = dict(discard(zone, destination), result_id='discarded')

    def resolve(text, following):
        source = card('Flow', 'Sorcery', text)
        return compile_pair(
            (source, packet(dict(SPELL, effects=[first, following]))),
            (card('Other', 'Creature'), packet()),
            (
                card('Watcher', 'Creature', 'Whenever you discard a card, draw a card.'),
                packet(dict(TRIGGER, triggers=[trigger('discard')], effects=[DRAW])),
            ),
        )

    returned = resolve(
        'Discard a card, then return that card from your graveyard to your hand.',
        dict(RESULT, event='recursion-from-graveyard', subject=ref('discarded'), destination='hand', tapped=None),
    )
    (back,) = returned.select(Selector(0, 'recursion-from-graveyard'))
    assert back.output and back.output.origin == 'graveyard' and back.from_results
    repeated = resolve(
        'Discard a card, then discard that same card.', dict(first, subject=ref('discarded'), result_id=None)
    )
    result = observe(repeated, Selector(0, 'discard'), Selector(2, 'draw-a-card'), participant=1)
    result.verify()
    assert len(result.witnesses) == 1 and repeated.gaps


def test_explicit_discard_cannot_prove_a_different_destination():
    from pipeline.transforms.strategy.card_rules import Endpoint

    out = Endpoint(event='discard', subject='deck', actor='you', fragment='', origin='hand', destination='graveyard')
    for destination, want in [('graveyard', True), ('exile', False), (None, True)]:
        facts = {'actor': 'you', 'origin': 'hand', 'destination': destination}
        assert Observation('discard', facts, {}).check(out, holder=None, producer=True) is want


@pytest.mark.parametrize('event,role', [('creature-becomes-blocked', 'blocker'), ('counter-placed', 'placer')])
def test_a_secondary_participant_without_a_supplier_is_an_explicit_gap(builder, event, role):
    from pipeline.transforms.strategy.ability_resolution import qualified_trigger

    declaration = dict(TRIGGER, triggers=[dict(trigger(event), role=role)], effects=[DRAW])
    doc = packet(declaration)
    ability = doc.abilities[0]
    assert isinstance(ability, TriggeredAbility)
    with pytest.raises(ValueError, match=role):
        qualified_trigger(ability.triggers[0], ability)
    source = card(
        'Seer',
        'Creature',
        'Whenever a creature you control becomes blocked, draw a card.'
        if role == 'blocker'
        else 'Whenever an opponent puts a counter on a creature, draw a card.',
    )
    view = compile_pair((source, doc))
    assert view.gaps and not view.select(Selector(0, 'draw-a-card'))
