"""One static permission pays for the cast and keeps the chosen spell's restrictions."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, OBJ, RESULT, card, graph, packet, watcher
from pipeline.transforms.strategy.tests.test_contingent_payments import fee
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.token_rules import Cost

TIMING = 'Once during each of your turns'
OTHER = 'in addition to paying its other costs'
TEXT = f'{TIMING}, you may cast a permanent spell from your graveyard by sacrificing a land {OTHER}.'
STATIC = dict(ACTION, kind='static', modifies=None, moves_library=False)
PRICE = fee(Cost(sacrifice='t:land', sacrifice_count=1))
SPELL = {'kind': 'spell', 'controller': 'you', 'zone': 'graveyard', 'fragment': 'is:permanent', 'guards': []}
CAST = dict(RESULT, event='spell-cast', line=1, payment='fee', subject=SPELL, conditions=['from your graveyard', OTHER])
PAID = dict(STATIC, conditions=[TIMING], payments=[PRICE], effects=[CAST])
PLAY = dict(
    RESULT,
    event='card-played',
    subject=dict(OBJ, fragment='t:land'),
    actor='you',
    attribute='play-additional-land',
    additional_plays=1,
    until='while-source-applies',
    from_top=None,
)
SIBLING = dict(STATIC, line=2, conditions=['on each of your turns'], effects=[PLAY])


def inspect(ability=PAID, text=TEXT):
    source = card('Archive', 'Artifact', f'{text}\nYou may play an additional land on each of your turns.')
    snapshot = inspect_card(source, record(source, packet(ability, SIBLING)), set(load_assets().events))
    (play,) = snapshot.select(Selector(0, line=2))
    assert play.permission and not play.cost
    return snapshot


def test_only_direct_binds_the_price_and_the_restricted_cast(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    control = inspect()
    assert control.gaps and not control.select(Selector(0, line=1))
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    snapshot = inspect()
    assert not snapshot.gaps
    (paid,) = snapshot.select(Selector(0, 'permanent-sacrificed', actor='you', subject='deck'))
    (cast,) = snapshot.select(Selector(0, 'spell-cast', actor='you', subject='deck', origin='graveyard'))
    assert snapshot.payments == (paid,)
    assert paid.output and paid.output.fragment == 't:land'
    assert paid.cost == cast.cost == Cost(sacrifice='t:land')
    assert paid.payment_id and paid.payment_id == cast.payment_id
    assert paid.action_id == cast.action_id and paid.source_id == cast.source_id
    assert paid.declaration == cast.declaration == packet(PAID).abilities[0]
    assert cast.conditions == (TIMING, 'from your graveyard', OTHER)
    assert cast.output
    eligible = compile_fragment(cast.output.fragment)
    for kind in ('Artifact', 'Battle', 'Creature', 'Enchantment', 'Planeswalker'):
        assert eligible({'type_line': kind}) is True
    for kind in ('Sorcery', 'Instant', 'Land', 'Artifact Land', 'Land Creature'):
        assert eligible({'type_line': kind}) is False
    assert eligible({}) is None


@pytest.mark.parametrize(
    'changes',
    [
        {'payments': [], 'effects': [dict(CAST, payment=None, subject=dict(SPELL, fragment='t:creature'))]},
        {'payments': []},
        {'effects': [dict(CAST, payment=None)]},
        {'effects': [dict(CAST, payment='other')]},
        {'effects': [CAST, dict(CAST, payment=None)]},
        {'payments': [PRICE, PRICE]},
        {'payments': [dict(PRICE, line=2)]},
        {'payments': [dict(PRICE, optional=False)]},
        {'payments': [fee(Cost(sacrifice='t:creature'))]},
        {'payments': [fee(Cost(sacrifice='t:land', sacrifice_count=2))]},
        {'payments': [fee(Cost(sacrifice='t:land', sacrifice_token=False))]},
        {'payments': [fee(Cost(sacrifice='t:land', mana='{1}'))]},
        {'effects': [dict(CAST, subject=dict(SPELL, zone='exile'))]},
        {'effects': [dict(CAST, subject=dict(SPELL, controller='opponent'))]},
        {'effects': [dict(CAST, subject=dict(SPELL, fragment='-t:land'))]},
        {'effects': [dict(CAST, subject=dict(SPELL, fragment='t:permanent'))]},
        {'conditions': []},
    ],
)
def test_no_partial_price_or_unpriced_cast(monkeypatch, changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    snapshot = inspect(PAID | changes)
    assert any(1 in gap.lines for gap in snapshot.gaps)
    assert not snapshot.select(Selector(0, line=1))


@pytest.mark.parametrize(
    'text',
    [
        TEXT.replace('a land', 'a basic land'),
        TEXT.replace('a land', 'two lands'),
        TEXT.replace('a land', 'a land or an artifact'),
        TEXT.replace('your graveyard', 'a graveyard'),
        TEXT.replace('a permanent spell', 'a creature spell'),
        TEXT.replace(OTHER, 'rather than paying its mana cost'),
        f'Creatures you control have "{TEXT}"',
    ],
)
def test_requires_the_entire_printed_offer(monkeypatch, text):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    snapshot = inspect(text=text)
    assert snapshot.gaps and not snapshot.select(Selector(0, line=1))


def test_graveyard_cast_listener_loses_the_witness_without_the_payment(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    source = card('Archive', 'Artifact', TEXT)
    listener = watcher('spell-cast', origin='graveyard', fragment='t:creature')
    candidates = [(card(kind, kind), packet()) for kind in ('Creature', 'Land Creature', 'Land', 'Instant')]

    def matches(ability):
        result = graph((source, packet(ability)), listener, *candidates)
        return [p.position for p in result.paths if p.source.position == 0 and p.target.position == 1]

    assert matches(PAID) == [2]
    assert matches(dict(PAID, payments=[], effects=[dict(CAST, payment=None)])) == []
    assert matches(PAID) == [2]


@pytest.mark.parametrize(
    'text, conditions, zone, fragment, price, expected',
    [
        (
            f'You may cast a creature spell from exile by sacrificing an artifact token {OTHER}.',
            [],
            'exile',
            't:creature',
            Cost(sacrifice='t:artifact', sacrifice_token=True),
            'Creature',
        ),
        (
            'During your turn, you may cast an artifact spell from your graveyard '
            f'by sacrificing a nontoken creature {OTHER}.',
            ['During your turn'],
            'graveyard',
            't:artifact',
            Cost(sacrifice='t:creature', sacrifice_token=False, sacrifice_count=1),
            'Artifact',
        ),
    ],
)
def test_cast_and_sacrifice_selectors_transfer_together(monkeypatch, text, conditions, zone, fragment, price, expected):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    spell = dict(SPELL, fragment=fragment, zone=zone)
    effect = dict(CAST, subject=spell, conditions=[OTHER], payment='offer')
    ability = dict(PAID, conditions=conditions, payments=[fee(price, id='offer')], effects=[effect])
    snapshot = inspect(ability, text)
    assert not snapshot.gaps
    (paid,) = snapshot.select(Selector(0, 'permanent-sacrificed', line=1))
    (cast,) = snapshot.select(Selector(0, 'spell-cast', line=1, origin=zone))
    assert paid.output and paid.output.fragment == price.sacrifice and paid.output.token is price.sacrifice_token
    assert cast.output and cast.output.fragment == fragment
    assert paid.payment_id and paid.payment_id == cast.payment_id
    assert cast.cost == paid.cost == price.model_copy(update={'sacrifice_count': None})
    assert cast.conditions == (*conditions, OTHER)
    source = card('Archive', 'Enchantment', text)
    listener = watcher('spell-cast', origin=zone)
    kinds = ['Creature', 'Artifact', 'Land Creature', 'Artifact Land', 'Sorcery']
    candidates = [(card(kind, kind), packet()) for kind in kinds]
    result = graph((source, packet(ability)), listener, *candidates)
    hits = [p.position for p in result.paths if p.source.position == 0 and p.target.position == 1]
    assert hits == [2 + kinds.index(expected)]

    for change in (
        {'payments': [fee(Cost(sacrifice=price.sacrifice), id='offer')]},
        {'payments': [], 'effects': [dict(effect, payment=None)]},
        {'effects': [dict(effect, subject=dict(spell, fragment='t:battle'))]},
        {'effects': [dict(effect, subject=dict(spell, zone='hand'))]},
    ):
        rejected = inspect(ability | change, text)
        assert rejected.gaps and not rejected.select(Selector(0, line=1))
