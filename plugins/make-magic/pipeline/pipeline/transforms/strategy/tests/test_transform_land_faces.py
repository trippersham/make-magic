"""Exercise ordinary face use independently of omitted printed abilities."""

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical structured face costs')

# Scryfall face projections. Leave the printed transformations unsupported so
# that a face selection cannot itself establish a transformation or an entry.
AMULET = (
    '8e4d0da0-c7d8-4a20-9bfd-02c1331a7a49',
    'Primal Amulet',
    'Artifact',
    '{4}',
    4,
    'Instant and sorcery spells you cast cost {1} less to cast.',
    'Primal Wellspring',
    'Land',
    '{T}: Add one mana of any color. When that mana is spent to cast an instant or sorcery spell, '
    'copy that spell and you may choose new targets for the copy.',
)
MAP = (
    '0b55eac6-a745-4bf4-8926-5ce83bc38d7d',
    'Treasure Map',
    'Artifact',
    '{2}',
    2,
    '{1}, {T}: Scry 1. Put a landmark counter on this artifact. Then if there are three or more landmark '
    'counters on it, remove those counters, transform this artifact, and create three Treasure tokens.',
    'Treasure Cove',
    'Land',
    '{T}: Add {C}.',
)
RITES = (
    'ea9c459a-6047-43aa-968f-a582be4000e8',
    'Growing Rites of Itlimoc',
    'Legendary Enchantment',
    '{2}{G}',
    3,
    'At the beginning of your end step, if you control four or more creatures, transform Growing Rites of Itlimoc.',
    'Itlimoc, Cradle of the Sun',
    'Legendary Land',
    '{T}: Add {G}.',
)
MAULING = (
    '37783ce6-af58-4ef6-8ab4-587079970307',
    'Hagra Mauling',
    'Instant',
    '{2}{B}{B}',
    4,
    'Destroy target creature.',
    'Hagra Broodpit',
    'Land',
    '{T}: Add {B}.',
)


def view(pair, side=1, **changes):
    identity, first, kind, price, value, text, second, land, add = pair
    faces: list[dict] = [
        {'name': first, 'type_line': kind, 'mana_cost': price, 'oracle_text': text},
        {'name': second, 'type_line': land, 'mana_cost': '', 'oracle_text': add},
    ]
    source = {
        'name': f'{first} // {second}',
        'oracle_id': identity,
        'type_line': f'{kind} // {land}',
        'layout': 'transform',
        'cmc': value,
        'selected_face': faces[side]['name'],
        'card_faces': faces,
    } | changes
    lines = card_input(source)['lines']
    doc = packet(unsupported=[{'line': n, 'reason': 'Face projection only'} for n in range(1, len(lines) + 1)])
    return deck((source, doc))


@pytest.mark.parametrize('pair', [AMULET, MAP, RITES])
def test_transform_land_has_no_ordinary_play_or_entry(pair):
    front = view(pair, 0)
    back = view(pair)
    assert any(port.event == 'spell-cast' and port.origin == 'hand' for _, port in front.native)
    assert not back.native
    assert back.card_at_rest(0)['name'] == front.cards[0]['name']
    assert back.sources[0].lines == (2,)
    assert back.cards[0]['mana_cost'] == ''
    assert not back.abilities


@pytest.mark.parametrize('pair', [AMULET, MAP, RITES])
def test_transformed_land_uses_only_verified_front_mana_value(pair):
    for side in (0, 1):
        graph = view(pair, side)
        match = compile_fragment(f'mv={pair[4]}')
        assert match(graph.cards[0]) is True
        assert match(view(pair, side, cmc=9).cards[0]) is None
        assert match(view(pair, side, cmc=None).cards[0]) is None


@pytest.mark.parametrize('layout', ['modal_dfc', None])
def test_no_transform_rule_from_a_land_type_alone(layout):
    graph = view(MAULING, layout=layout)
    assert any(p.event == 'land-enters-battlefield' and p.origin == 'hand' for _, p in graph.native)
    assert compile_fragment('mv=4')(graph.cards[0]) is None


def test_no_value_transfer_from_missing_cost_or_inconsistent_characteristics():
    faces: list[dict] = [
        {'name': MAP[1], 'type_line': MAP[2], 'oracle_text': MAP[5]},
        {'name': MAP[6], 'type_line': MAP[7], 'mana_cost': '', 'oracle_text': MAP[8]},
    ]
    match = compile_fragment('mv=2')
    assert match(view(MAP, card_faces=faces, mana_cost='{2}').cards[0]) is None
    faces[0].update(mana_cost='{2}', cmc=3)
    assert match(view(MAP, card_faces=faces).cards[0]) is None
    faces[0].update(mana_cost='{2}', cmc=2)
    assert match(view(MAP, card_faces=faces).cards[0]) is True


def test_transform_creature_can_attack_but_has_no_ordinary_cast_or_entry_from_hand():
    back = view(
        (
            'edd531b9-f615-4399-8c8c-1c5e18c4acbf',
            'Delver of Secrets',
            'Creature — Human Wizard',
            '{U}',
            1,
            'At the beginning of your upkeep, look at the top card of your library. You may reveal that card. '
            'If an instant or sorcery card is revealed this way, transform this creature.',
            'Insectile Aberration',
            'Creature — Human Insect',
            'Flying',
        )
    )
    assert [e.event for _, e in back.native] == ['creature-attacks']
    assert compile_fragment('mv=1')(back.cards[0]) is True
