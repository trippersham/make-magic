"""A one-shot reveal selects a named library card without predicting which card is on top."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, inspect_card, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_permissions import LINES, SHOW, STATIC
from pipeline.transforms.strategy.tests.test_controller_results import Saved
from pipeline.transforms.strategy.token_rules import Cost

LIBRARY = dict(OBJ, zone='library')
REVEAL = dict(SHOW, result_id='seen')
COMMAND = 'Reveal the top card of your library.'
CAST_TRIGGER = trigger('spell-cast', origin='hand')
X_REVEAL = "reveal the top X cards of your library, where X is that spell's mana value."
CAST = 'You may cast a spell with mana value X or less from among cards revealed this way without paying its mana cost.'
REST = 'Put the rest on the bottom of your library in a random order.'
SUNBIRD = f'Whenever you cast a spell from your hand, {X_REVEAL} {CAST} {REST}'


def invocation(route, position: bool | None = True):
    """Round five, case 0249. Change only the supplied trigger or library position."""
    effects = [
        dict(REVEAL, line=1, result_id='revealed', conditions=[X_REVEAL], from_top=position),
        dict(RESULT, line=1, event='spell-cast', subject=ref('revealed'), conditions=[CAST]),
        dict(
            RESULT,
            line=1,
            unavailable=f'{REST} The schema has no operation for randomly ordering the remaining revealed cards '
            'on the bottom of the same library.',
        ),
    ]
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[route], effects=effects))
    return compile_abilities(doc, [SUNBIRD], source_name="Sunbird's Invocation")


def test_corrected_trigger_keeps_the_named_reveal_and_reports_the_unavailable_ordering():
    checked = invocation(CAST_TRIGGER)
    branches = checked.compile().branches
    (reveal,) = [b for b in branches if b.output and b.output.event == 'card-revealed']
    assert reveal.trigger and (reveal.trigger.event, reveal.trigger.origin) == ('spell-cast', 'hand')
    assert reveal.output and reveal.output.origin == 'library'
    assert reveal.conditions == [X_REVEAL]
    assert any(REST in gap.reason for gap in checked.diagnostics)
    assert not any('Unavailable earlier reference' in gap.reason for gap in checked.diagnostics)
    casts = [b for b in branches if b.output and b.output.event == 'spell-cast']
    if casts:
        (cast,) = casts
        assert cast.from_results == (reveal.branch,) and cast.conditions == [CAST]
    else:
        assert any(gap.reason.startswith('Effect 2:') for gap in checked.diagnostics)


@pytest.mark.parametrize('event', ['investigate', 'amass-orcs', 'discover', 'surveil'])
def test_mismatched_keyword_trigger_cannot_supply_the_reveal(event):
    checked = invocation(trigger(event, subject='player'))
    assert checked.unsupported == [1] and not checked.compile().branches


def test_missing_top_position_blocks_the_named_result_and_its_use():
    checked = invocation(CAST_TRIGGER, None)
    assert not checked.compile().branches
    assert any('Missing library position' in gap.reason for gap in checked.diagnostics)
    assert any('Unavailable earlier reference revealed' in gap.reason for gap in checked.diagnostics)


@pytest.mark.parametrize(
    ('action', 'line'),
    [
        (SPELL, COMMAND),
        (dict(ACT, cost=Cost(tap=True).model_dump()), '{T}: ' + COMMAND),
        (
            dict(TRIGGER, triggers=[trigger('draw-a-card', subject='player')]),
            'Whenever you draw a card, ' + COMMAND.lower(),
        ),
    ],
)
def test_named_reveal_is_an_operation_on_each_action_kind(action, line):
    doc = packet(dict(action, effects=[REVEAL]))
    checked = compile_abilities(doc, [line], source_name='Study')
    assert not checked.diagnostics
    branches = checked.compile().branches
    (branch,) = [b for b in branches if b.output and b.output.event == 'card-revealed']
    assert branch.output and branch.output.origin == 'library'
    if action['kind'] == 'activated':
        (tap,) = [b for b in branches if b.output and b.output.event == 'became-tapped']
        assert tap.action == branch.action and branch.cost == Cost(tap=True)
    assert branch.kind == action['kind']
    if action['kind'] == 'triggered':
        assert branch.trigger and branch.trigger.event == 'draw-a-card'


@pytest.mark.parametrize(
    ('action', 'line', 'effect'),
    [
        (STATIC, LINES[1], REVEAL),
        (SPELL, LINES[1], REVEAL),
        (SPELL, 'Look at the top card of your library.', REVEAL),
        (SPELL, 'Reveal the top card of their library.', REVEAL),
        (SPELL, 'Reveal the top card of your library only if you control a land.', REVEAL),
        (SPELL, 'If you control a land, reveal the top card of your library.', REVEAL),
        (SPELL, 'Creatures have "{T}: Reveal the top card of your library."', REVEAL),
        (SPELL, X_REVEAL, REVEAL),
        (SPELL, COMMAND, dict(REVEAL, subject=ref('self'))),
        (SPELL, COMMAND, dict(REVEAL, subject=ref('self'), from_top=None)),
        (SPELL, COMMAND, dict(REVEAL, subject=dict(LIBRARY, token=True))),
        (SPELL, COMMAND, dict(REVEAL, subject=dict(LIBRARY, snapshot='resolution'))),
        (SPELL, COMMAND, dict(REVEAL, subject=dict(OBJ, zone='hand'))),
        (SPELL, COMMAND, dict(REVEAL, subject=dict(LIBRARY, destination='hand'))),
        (SPELL, COMMAND, dict(REVEAL, subject=dict(LIBRARY, fragment='t:land'))),
        (SPELL, COMMAND, dict(REVEAL, subject=dict(LIBRARY, controller='opponent'))),
    ],
)
def test_unverified_command_cannot_create_a_named_selection(action, line, effect):
    checked = compile_abilities(packet(dict(action, effects=[effect])), [line], source_name='Study')
    assert checked.unsupported == [1] and not checked.compile().branches


def test_revealed_card_must_meet_the_following_operations_own_filter(tmp_path):
    text = 'Reveal the top two cards of your library. Exile a creature card revealed this way.'
    source = card('Study', 'Sorcery', text)
    listener = card('Observer', 'Enchantment', 'Whenever a card is exiled from your library, draw a card.')
    cards = [source, listener, card('Cat', 'Creature'), card('Rock', 'Artifact')]
    guard = {'fragment': 't:creature', 'bind': [], 'slot': 'object', 'snapshot': 'objects', 'mv_above': None}
    exile = dict(RESULT, event='card-exiled', subject=ref('seen'), guards=[guard])
    observer = trigger('card-exiled', origin='library', actor='either')
    events = set(load_assets().events)
    operation = Selector(0, 'card-exiled', origin='library')
    target = Selector(1, 'draw-a-card', trigger='card-exiled')

    def build(folder, effects):
        docs = {
            'Study': packet(dict(SPELL, moves_library=True, effects=effects)),
            'Observer': packet(dict(TRIGGER, triggers=[observer], effects=[DRAW])),
            'Cat': packet(),
            'Rock': packet(),
        }
        records = materialize_card_edges(cards, backend=Saved(docs), model_id='saved', store_dir=tmp_path / folder)
        return inspect_card(source, records['Study'], events), compile_graph(cards, records, events)

    def check(folder):
        single, deck = build(folder, [REVEAL, exile])
        assert not deck.incomplete
        (reveal,) = single.select(Selector(0, 'card-revealed', origin='library'))
        (move,) = single.select(operation)
        assert reveal.permission is None and reveal.declaration
        assert reveal.printed_result == reveal.declaration.effects[0]
        assert single.dependencies(move) == (reveal,)
        assert observe(deck, operation, target, participant=2).status == 'supported'
        assert observe(deck, operation, target, participant=3).status == 'incompatible'

    check('intact')
    broken, missing = build('missing', [dict(REVEAL, result_id='other'), exile])
    assert broken.incomplete == (0,) and not broken.select(operation)
    assert observe(missing, operation, target, participant=2).status == 'missing'
    check('restored')


def test_missing_selection_does_not_disable_a_separate_reveal_trigger():
    lines = [
        'Whenever you cast a spell, reveal the top card of your library.',
        'Whenever you draw a card, reveal the top card of your library.',
    ]
    doc = packet(
        dict(TRIGGER, triggers=[trigger('spell-cast')], effects=[dict(REVEAL, from_top=None)]),
        dict(
            TRIGGER,
            line=2,
            triggers=[trigger('draw-a-card', subject='player')],
            effects=[dict(REVEAL, result_id='next')],
        ),
    )
    checked = compile_abilities(doc, lines, source_name='Study')
    assert checked.unsupported == [1]
    (branch,) = checked.compile().branches
    assert branch.line == 2 and branch.trigger and branch.trigger.event == 'draw-a-card'
    assert branch.output and branch.output.event == 'card-revealed'


@pytest.mark.parametrize(
    ('event', 'phrase'),
    [('investigate', 'investigate'), ('amass-orcs', 'amass Orcs'), ('discover', 'discover'), ('surveil', 'surveil')],
)
def test_trigger_keyword_must_be_in_the_cause(event, phrase):
    from pipeline.transforms.strategy.corpus_rules import check_trigger_action

    check_trigger_action(event, f'Whenever you {phrase}, draw a card.')
    with pytest.raises(ValueError, match='Missing source'):
        check_trigger_action(event, f'Whenever you attack, {phrase}.')
