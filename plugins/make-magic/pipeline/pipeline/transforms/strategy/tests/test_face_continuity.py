"""Keep one printed face, one price and one battlefield holder through the graph."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.selected_face import ReviewedBack
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE as PRICE
from pipeline.transforms.strategy.tests.test_restrictions import LIMIT, TIMING
from pipeline.transforms.strategy.tests.test_selected_face import flat
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def adventure(**changes):
    card = flat() | changes
    doc = packet(unsupported=[{'line': n, 'reason': 'unverified'} for n in (1, 3, 4)], ignored=[2])
    return inspect_card(card, record(card, doc), set(load_assets().events))


@pytest.mark.parametrize(('index', 'price', 'lines'), [(0, '{1}{B}', (1,)), (1, '{2}{B}', (3, 4))])
def test_adventure_spell_and_normal_card_have_distinct_views(index, price, lines):
    names = flat()['name'].split(' // ')
    graph = adventure(selected_face=names[index])
    assert graph.sources[0].lines == lines
    assert graph.cards[0]['name'] == names[index]
    assert graph.cards[0].get('mana_cost') == price
    normal = graph.card_at_rest(0)
    assert normal['name'] == names[0] and normal['type_line'] == 'Enchantment'
    assert normal['mana_cost'] == '{1}{B}' and normal['oracle_text'] == 'Populate.'


@pytest.mark.parametrize('bad', [None, 3, '{B}', '{B} // ', 'oops // {2}{B}', '{B} // {2}{B} // {3}'])
def test_unverified_cost_on_either_side_cannot_price_a_face(bad):
    graph = adventure(mana_cost=bad)
    assert 'mana_cost' not in graph.cards[0]
    assert graph.sources[0].lines == (3, 4)


def test_joined_spell_types_alone_do_not_prove_an_adventure():
    for graph in (adventure(type_line='Instant // Sorcery'), adventure(layout='split')):
        assert compile_fragment('t:enchantment')(graph.card_at_rest(0)) is None


FRONT = 'Etali, Primal Conqueror'
BACK = 'Etali, Primal Sickness'
FLIP = 'permanent-transformed'


def etali(face=FRONT, *, transform=True, **changes):
    # Only the activation and the face boundary are relevant to this projection.
    card = {
        'name': FRONT,
        'selected_face': face,
        'oracle_id': '7514e401-7aa1-405d-9f7a-312b4e630cc2',
        'type_line': 'Legendary Creature — Elder Dinosaur // Legendary Creature — Phyrexian Elder Dinosaur',
        'oracle_text': '{9}{G/P}: Transform Etali. Activate only as a sorcery.\n//\nTrample, indestructible',
        'cmc': 7.0,
        'mana_cost': '{5}{R}{R}',
    } | changes
    card['_reviewed_back'] = ReviewedBack(fingerprint(card_input(card)), BACK)
    output = effect(event=FLIP, subject=ref('self'), optional=False)
    action = dict(ACT, conditions=[TIMING], requires=[LIMIT], cost=Cost(mana='{9}{G/P}').model_dump(), effects=[output])
    if CANONICAL:
        for key in ('sacrifice_guards', 'moves_library', 'targets'):
            del action[key]
        action.update(participants=[], cost=dict(PRICE, mana='{9}{G/P}'))
    gaps = [{'line': n, 'reason': 'unverified'} for n in ((3,) if transform else (1, 3))]
    doc = packet(*([action] if transform else []), ignored=[2], unsupported=gaps)
    return inspect_card(card, record(card, doc), set(load_assets().events))


def test_self_transform_corroborates_reviewed_back_without_copying_front_cost():
    back = etali(BACK)
    assert back.sources[0].lines == (3,)
    assert not back.select(Selector(0, FLIP))
    assert compile_fragment('mv=7')(back.cards[0]) is True
    assert 'mana_cost' not in back.cards[0]
    assert compile_fragment('mv=7')(etali().cards[0]) is True
    for other in (etali(BACK, transform=False), etali(BACK, layout='modal_dfc'), etali(BACK, cmc=3)):
        assert compile_fragment('mv=7')(other.cards[0]) is None


def test_pending_self_transform_checks_the_same_battlefield_holder():
    graph = etali()
    (flip,) = graph.select(Selector(0, FLIP))
    front, back = graph.cards[0], etali(BACK).cards[0]
    here = dict(front, zone='battlefield')

    def permitted(before=here, current=here, **changes):
        facts = {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'zone': 'battlefield'} | changes
        pending = Observation(FLIP, facts, {'0': before}, {'0': current})
        return graph.replace_pending(flip, pending, ()).permitted

    assert permitted() is True
    assert permitted(front, back) is True
    assert permitted(object='1') is False
    for key in ('origin', 'destination', 'zone'):
        assert permitted(**{key: 'graveyard'}) is False
    assert permitted(before=dict(front, zone='hand')) is False
    assert permitted(current=dict(front, zone='exile')) is False
    assert permitted(current=dict(back, zone='battlefield')) is False
    assert permitted(current=dict(here, oracle_id='different')) is False
    assert permitted(current=dict(here, name='unknown')) is True
    assert permitted(current=dict(back, zone='battlefield', oracle_id=None)) is True
    assert permitted(current=dict(here, type_line=back['type_line'])) is True
    assert permitted() is True
