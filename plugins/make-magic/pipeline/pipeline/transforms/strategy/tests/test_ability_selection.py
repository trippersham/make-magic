"""Exercise selection identity and mode ownership through the typed reader."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SLOT,
    SPELL,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card

PLAYER = {'kind': 'player', 'player': 'either', 'guards': []}
PERMANENT = dict(OBJ, zone='battlefield', fragment='t:creature or t:battle or t:planeswalker')
MANA = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='R', spell_filter=None, quantity=3)
DAMAGE = dict(RESULT, event='damage-dealt', source=ref('self'))
TEXT = 'Burst deals 5 damage to any target and 3 damage to any other target. Add {R}{R}{R}.'


def burst(option, other='first'):
    first = dict(SLOT, id='first', one_of={'player': PLAYER, 'permanent': option})
    second = dict(first, id='second', distinct_from=[other] if other else [])
    effects = [dict(DAMAGE, recipient=ref(name), amount=n) for name, n in [('first', 5), ('second', 3)]]
    return packet(dict(SPELL, targets=[first, second], effects=[*effects, MANA]))


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('name', [None, 'hit', 'renamed'])
def test_naming_any_target_damage_keeps_both_routes_on_one_action(monkeypatch, builder, name):
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    slot = named('victim', targeting=True, eligible={'one_of': {'player': PLAYER, 'permanent': PERMANENT}})
    hit = dict(DAMAGE, recipient=ref('victim'), amount=1, result_id=name)
    doc = packet(dict(SPELL, targets=[slot], effects=[hit]))
    result = graph((card('Spark', 'Instant', 'This spell deals 1 damage to any target.'), doc))
    assert not result.incomplete
    (target,) = [a for a in result.abilities if a.output and a.output.event == 'became-target']
    hits = [a for a in result.abilities if a.output and a.output.event == 'damage-dealt']
    assert len(hits) == 2
    assert all(a.action_id == target.action_id and a.printed_result == doc.abilities[0].effects[0] for a in hits)
    assert {a.output.subject: a.from_results for a in hits if a.output} == {'player': (), 'deck': (target.branch,)}


def test_duplicate_alternatives_never_supply_an_undeclared_permanent_or_duplicate_damage():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        burst(PLAYER)


def test_identical_object_alternatives_do_not_duplicate_damage():
    slot = dict(SLOT, id='first', one_of=[PERMANENT, PERMANENT])
    hit = dict(DAMAGE, recipient=ref('first'), amount=5)
    doc = packet(dict(SPELL, targets=[slot], effects=[hit, MANA]))
    raw = compile_abilities(doc, [TEXT], source_name='Burst')
    assert raw.unsupported == [1]
    branches = raw.compile().branches
    assert [b.output.amount for b in branches if b.output and b.output.event == 'damage-dealt'] == [5]
    assert [b.production.symbol for b in branches if b.production] == ['R']


def test_same_filter_has_distinct_receipts_and_a_checked_exclusion():
    raw = compile_abilities(burst(PERMANENT), [TEXT], source_name='Burst')
    selectors = [b for b in raw.compile().branches if b.output and b.output.event == 'became-target']
    first, second = selectors
    assert [raw.evidence[b.branch].slot for b in selectors] == ['first', 'second']
    assert first.output and second.output and first.output.fragment == second.output.fragment == PERMANENT['fragment']
    assert not first.output.guards
    (exclusion,) = second.output.guards
    assert exclusion.check({'object': 'x'}, {}) is None
    assert exclusion.check({'object': 'x', 'selection_first': 'x'}, {}) is False
    assert exclusion.check({'object': 'y', 'selection_first': 'x'}, {}) is True
    assert raw.unsupported == [1]
    assert [
        (b.output.amount, b.from_results)
        for b in raw.compile().branches
        if b.output and b.output.event == 'damage-dealt' and b.output.subject == 'deck'
    ] == [(5, (first.branch,)), (3, (second.branch,))]


@pytest.mark.parametrize('other', ['unknown', 'second', 'self'])
def test_unresolved_distinctness_never_becomes_an_unrestricted_choice(other):
    raw = compile_abilities(burst(PERMANENT, other), [TEXT], source_name='Burst')
    assert raw.unsupported == [1]
    assert [b.output.amount for b in raw.compile().branches if b.output and b.output.event == 'damage-dealt'] == [5, 5]
    assert [b.quantity for b in raw.compile().branches if b.production] == [3]


HEADER = 'Choose one. If you control a commander as you cast this spell, you may choose both instead.'
MODES = [
    "• Add {R} for each card in target opponent's hand.",
    '• Exile the top three cards of your library. You may play them this turn.',
]


def choice(gaps=(), mode='mana', *, unavailable=False):
    choices = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'mana', 'line': 2, 'cost': None}, {'id': 'play', 'line': 3, 'cost': None}],
    }
    slot = dict(SLOT, id='rival', mode=mode, kind='player', player='opponent', guards=[])
    mana = dict(MANA, mode='mana', line=2, quantity=None, conditions=["for each card in target opponent's hand"])
    if unavailable:
        mana = dict(RESULT, mode='mana', line=2, unavailable='Mana amount unknown')
    exile = dict(
        RESULT,
        mode='play',
        line=3,
        event='card-exiled',
        result_id='cards',
        subject=dict(OBJ, zone='library', destination='exile', token=False),
    )
    play = dict(
        RESULT,
        mode='play',
        line=3,
        event='card-played',
        subject=ref('cards'),
        actor='you',
        attribute=None,
        additional_plays=None,
        until='end-of-turn',
        from_top=None,
    )
    return packet(
        dict(SPELL, targets=[slot], choices=choices, moves_library=True, effects=[mana, exile, play]),
        unsupported=[{'line': n, 'reason': 'Partial coverage'} for n in gaps],
    )


def test_modal_player_target_cannot_erase_or_qualify_another_mode():
    raw = compile_abilities(choice(), ['Choose one —', *MODES], source_name='Choice')
    assert not raw.diagnostics
    mana, exile, play = raw.compile().branches
    assert (mana.line, mana.mode, mana.targets, mana.single_target, mana.target_player) == (
        2,
        'mana',
        True,
        True,
        'opponent',
    )
    assert mana.production and mana.production.symbol == 'R' and mana.quantity is None
    for b in (exile, play):
        assert (b.line, b.mode, b.targets, b.single_target, b.target_player) == (3, 'play', False, None, None)
        assert b.action == mana.action
    assert play.from_results == (exile.branch,)
    assert play.output and play.output.origin == 'exile'


def test_additional_permission_cannot_erase_an_independent_mode_or_excuse_a_missing_price():
    def read(header):
        source = card('Choice', 'Sorcery', '\n'.join([header, *MODES]))
        result = graph((source, choice([1, 2, 3])))
        assert result.incomplete == (0,)
        return [(a.mode, a.target_player, a.production.symbol) for a in result.abilities if a.production]

    assert read(HEADER) == [('mana', 'opponent', 'R')]
    assert not read('As an additional cost to cast this spell, discard a card. ' + HEADER)
    assert not read('Choose one. If you control a commander, pay {2}.')
    assert not read('Choose one —')


def test_a_player_target_cannot_borrow_a_different_modes_source():
    raw = compile_abilities(choice(mode='play'), ['Choose one —', *MODES], source_name='Choice')
    assert raw.diagnostics
    assert not any(b.target_player for b in raw.compile().branches)


def test_unavailable_targeted_mode_does_not_require_exile_to_supply_its_target():
    lines = ['Choose one —', *MODES]
    raw = compile_abilities(choice(unavailable=True), lines, source_name='Choice')
    assert raw.unsupported == [2]
    exile, play = raw.compile().branches
    assert not exile.targets and not play.targets
    assert play.from_results == (exile.branch,)


def test_distinct_selector_cannot_supply_a_path_without_the_other_assignment():
    def read(exclusions):
        result = graph(
            (card('Burst', 'Instant', TEXT), burst(PERMANENT, exclusions)),
            (card('Body', 'Creature'), packet()),
            watcher('became-target', fragment='t:creature'),
        )
        return {p.source.branch for p in result.paths}, {p.source.branch for p in result.unresolved}

    allowed, missing = read('first')
    both, unresolved = read(None)
    assert len(allowed) == len(missing) == 1
    assert allowed.isdisjoint(missing) and allowed | missing == both
    assert not unresolved
