"""CR 701.66a. Each Earthbend selects one land on the original action."""

import pytest

from pipeline.transforms.strategy.instructions import Instructions
from pipeline.transforms.strategy.mechanic_grounding import grounding
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

BEND = {'output': None, 'earthbend': True}
DRAW = end('draw-a-card', 'player')


def compile_action(text, *effects, **fields):
    receipt = {'line': 1, 'effects': list(effects), **fields}
    return Instructions.model_validate({'instructions': [receipt], 'unsupported': []}).compile([text])


def test_paid_selection_and_both_conditional_returns_reach_only_the_eligible_land(tmp_path):
    cards = [
        card('Source', 'Artifact', '{2}{G}, {T}: Earthbend 2. Activate only as a sorcery.'),
        card('Plain', 'Land'),
        card('Hidden', 'Land', 'Shroud'),
        card('Other', 'Creature'),
        card('Placement', 'Enchantment', 'Whenever you put a +1/+1 counter on a permanent, draw a card.'),
        card('Entry', 'Enchantment', 'Whenever a land you control enters tapped, draw a card.'),
    ]
    use = {
        'line': 1,
        'kind': 'activated',
        'cost': {'mana': '{2}{G}', 'tap': True},
        'targets': True,
        'single_target': True,
        'conditions': ['Activate only as a sorcery.'],
        'effects': [BEND],
    }
    counter = end('counter-placed', 'any', guards=[{'condition': 'event.counter_kind == "+1/+1"'}])
    entry = end('land-enters-battlefield', 'any', guards=[{'condition': 'event.tapped'}])
    author = Author(
        Source=[use],
        Hidden=[{'line': 1, 'keyword': {'name': 'shroud', 'clause': 'Shroud'}}],
        Placement=[action(DRAW, trigger=counter)],
        Entry=[action(DRAW, trigger=entry)],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    source = [a for a in graph.abilities if a.position == 0]
    assert {a.payment_id for a in source} == {a.action_id for a in source} == {(0, 1)}
    assert all(a.cost and a.cost.tap and a.cost.mana == '{2}{G}' for a in source)
    assert all('Activate only as a sorcery.' in a.conditions for a in source)
    assert sum(a.output.event == 'became-tapped' for a in source if a.output) == 1
    paths = [p for p in graph.paths if p.source.position == 0]
    assert sorted((p.subject, p.event, p.producer.origin) for p in paths) == [
        ('Plain', 'counter-placed', 'battlefield'),
        ('Plain', 'land-enters-battlefield', 'exile'),
        ('Plain', 'land-enters-battlefield', 'graveyard'),
    ]
    assert read(tmp_path, cards, author) == graph and author.calls == 4


def test_repeated_commands_bind_to_their_own_selector_and_keep_the_trigger():
    trigger = end('creature-enters-battlefield', 'self')
    result = compile_action(
        'When this creature enters, earthbend 1, then earthbend X. (Target land you control becomes a creature.)',
        BEND,
        BEND,
        kind='triggered',
        trigger=trigger,
    )
    assert not result.unsupported
    assert len(result.branches) == 8
    for b in result.branches:
        assert b.trigger and b.trigger.event == 'creature-enters-battlefield' and b.trigger.subject == 'self'
        assert b.targets and b.action == 1
    for name in ('instruction-1-effect-1', 'instruction-1-effect-2'):
        (selected,) = [b for b in result.branches if b.branch == name]
        assert selected.output and selected.output.event == 'became-target' and not selected.from_results
        assert (
            selected.output.fragment == 't:land'
            and selected.output.guards[0].condition == 'event.object_controller == "you"'
        )
        results = [b for b in result.branches if b.from_results == (name,)]
        assert len(results) == 3
        returns = {b.output.origin: b for b in results if b.output and b.output.is_battlefield_entry}
        assert set(returns) == {'graveyard', 'exile'} and all(b.tapped for b in returns.values())
        assert 'dies' in ' '.join(returns['graveyard'].conditions)
        assert 'exile' in ' '.join(returns['exile'].conditions)


def test_modal_earthbend_names_the_land_for_a_separate_follow_up():
    effects = [
        {**BEND, 'result_id': 'land', 'line': 2, 'mode': 'bend'},
        {'output': end('untap', 'deck'), 'line': 2, 'mode': 'bend', 'relation': {'from': ['land']}},
        {'output': DRAW, 'line': 3, 'mode': 'draw'},
    ]
    receipt = {'line': 1, 'kind': 'spell', 'targets': True, 'effects': effects}
    result = Instructions.model_validate({'instructions': [receipt], 'unsupported': []}).compile(
        ['Choose one —', '• Earthbend 3, then untap that land.', '• Draw a card.']
    )
    assert not result.unsupported
    *bend, draw = result.branches
    assert len(bend) == 5 and all(b.mode == 'bend' and b.ability_line == 1 and b.line == 2 for b in bend)
    assert all(b.from_results == ('instruction-1-effect-1',) for b in bend[1:])
    assert draw.mode == 'draw' and not draw.from_results


@pytest.mark.parametrize(
    'text',
    [
        'Whenever you earthbend, draw a card.',
        'Whenever you earthbend 2, draw a card.',
        'Draw a card. (Earthbend 2.)',
        'Lands you control have "{T}: Earthbend 2."',
        'Earthbend 2 | Draw a card.',
        'Earthbend twice.',
    ],
)
def test_mentions_are_neither_a_command_nor_a_coverage_gap(text):
    assert not compile_action(text, {'output': DRAW}).unsupported
    with pytest.raises(ValueError, match='Earthbend'):
        compile_action(text, BEND, kind='spell')


def test_missing_receipt_leaves_a_gap_without_inventing_a_selection():
    result = compile_action('Draw a card. Then earthbend X.', {'output': DRAW})
    assert result.unsupported == [1]
    assert [b.output.event for b in result.branches if b.output] == ['draw-a-card']
    ignored = Instructions(instructions=[], ignored=[1], unsupported=[]).compile(['Earthbend 4.'])
    assert ignored.unsupported == [1] and not ignored.ignored


@pytest.mark.parametrize(
    'text, effects, fields',
    [
        ('Earthbend 1.', [BEND, BEND], {}),
        ('Earthbend 1.', [{**BEND, 'output': DRAW}], {}),
        ('Earthbend 1.', [{**BEND, 'quantity': 5}], {}),
        ('Earthbend 1.', [BEND], {'targets': False}),
        ('Earthbend 1.', [BEND], {'targets': True, 'kind': 'spell', 'target_player': 'you'}),
        ('{T}: Earthbend 2.', [BEND], {'kind': 'spell'}),
        ('Earthbend 2.', [BEND], {'kind': 'activated', 'cost': {'tap': True}}),
        ('{2}, {T}: Earthbend 2.', [BEND], {'kind': 'activated', 'cost': {'mana': '{2}'}}),
        ('At the beginning of your end step, earthbend 2.', [BEND], {'kind': 'spell'}),
        ('When this creature enters, earthbend 2.', [BEND], {'kind': 'spell'}),
        (
            'Draw a card. (Target land you control.)',
            [{'output': DRAW}],
            {'single_target': True, 'targets': True, 'kind': 'spell'},
        ),
    ],
)
def test_contradictory_claims_cannot_supply_the_action(text, effects, fields):
    with pytest.raises(ValueError):
        compile_action(text, *effects, **fields)


def test_reference_only_for_printed_actions_without_a_standalone_keyword():
    (rule,) = grounding({'lines': ['(Earthbend 1.)', 'Earthbend X.']})
    assert rule['term'] == 'Earthbend' and rule['lines'] == [2]
    assert rule['cr'] == '701.66a' and rule['disposition'] == 'partial' and 'standalone' not in rule
    assert {'became-target', 'counter-placed', 'recursion-from-graveyard', 'permanent-enters-battlefield'} == set(
        rule['ports']
    )


def test_prior_event_qualifies_each_result_of_the_scheduled_action():
    schedule = 'At the beginning of your end step'
    condition = 'if you gained life this turn'
    required = {'window': 'this-turn', 'clause': condition, 'endpoint': end('lifegain', 'player')}
    result = compile_action(
        f'{schedule}, {condition}, earthbend 2.',
        {**BEND, 'conditions': [condition], 'requires': required},
        kind='triggered',
        conditions=[schedule],
    )
    assert len(result.branches) == 4
    for branch in result.branches:
        assert branch.conditions[:2] == [schedule, condition]
        assert branch.trigger is None and branch.requires[0].clause == condition


def test_each_selection_can_supply_a_counter_even_with_two_identical_target_filters(tmp_path):
    cards = [
        card('Source', 'Sorcery', 'Earthbend 1, then earthbend 1.'),
        card('Land', 'Land'),
        card('Other', 'Artifact'),
        card('Watch', 'Enchantment', 'Whenever you put counters on a permanent, draw a card.'),
    ]
    use = {'line': 1, 'kind': 'spell', 'effects': [BEND, BEND]}
    watch = action(DRAW, trigger=end('counter-placed', 'any'))
    graph = read(tmp_path, cards, Author(Source=[use], Watch=[watch]))
    assert sorted((p.subject, p.source.from_results) for p in graph.paths) == [
        ('Land', ('instruction-1-effect-1',)),
        ('Land', ('instruction-1-effect-2',)),
    ]


def test_one_command_cannot_supply_two_copies_of_the_same_action():
    use = {'line': 1, 'kind': 'spell', 'effects': [BEND]}
    with pytest.raises(ValueError, match='Earthbend'):
        Instructions.model_validate({'instructions': [use, use], 'unsupported': []}).compile(['Earthbend 2.'])


def test_only_the_earthbend_placement_sees_a_creature_land(tmp_path):
    cards = [
        card('Lesson', 'Sorcery', 'Put a +1/+1 counter on each land you control. Then earthbend 4.'),
        card('Grove', 'Basic Land — Forest'),
        card('Creature', 'Artifact', 'Whenever you put a +1/+1 counter on a creature, draw a card.'),
        card('Other', 'Artifact', 'Whenever you put a +1/+1 counter on a noncreature permanent, draw a card.'),
        card('Forest', 'Artifact', 'Whenever you put a +1/+1 counter on a Forest, draw a card.'),
        card('Aim', 'Artifact', 'Whenever a noncreature land becomes a target, draw a card.'),
        card('Entry', 'Artifact', 'Whenever a noncreature land enters, draw a card.'),
    ]
    use = action(end('counter-placed', 'deck', 't:land', origin='battlefield'), kind='spell', targets=True)
    use['effects'].append(BEND)
    watch = Author(
        Lesson=[use],
        Creature=[action(DRAW, trigger=end('counter-placed', 'any', 't:creature'))],
        Other=[action(DRAW, trigger=end('counter-placed', 'any', '-t:creature'))],
        Forest=[action(DRAW, trigger=end('counter-placed', 'any', 't:land t:forest'))],
        Aim=[action(DRAW, trigger=end('became-target', 'any', 't:land -t:creature'))],
        Entry=[action(DRAW, trigger=end('land-enters-battlefield', 'any', '-t:creature'))],
    )
    graph = read(tmp_path, cards, watch)
    assert not graph.incomplete
    paths = [p for p in graph.paths if p.source.position == 0]
    assert {p.subject for p in paths} == {'Grove'}
    assert sorted((p.target.card, p.producer.origin, bool(p.source.from_results)) for p in paths) == [
        ('Aim', 'battlefield', False),
        ('Creature', 'battlefield', True),
        ('Entry', 'exile', True),
        ('Entry', 'graveyard', True),
        ('Forest', 'battlefield', False),
        ('Forest', 'battlefield', True),
        ('Other', 'battlefield', False),
    ]


@pytest.mark.parametrize('text', ['Earthbend 3.', 'Earthbend 3. (Target land you control becomes a creature.)'])
def test_marker_cannot_authorize_an_extra_permanent_target(text):
    extra = {'output': end('became-target', 'deck', 't:creature', origin='battlefield')}
    with pytest.raises(ValueError, match='target'):
        compile_action(text, BEND, extra, kind='spell', targets=True, single_target=True)


def test_independent_printed_target_keeps_its_own_filter():
    extra = {'output': end('became-target', 'deck', 't:artifact', origin='battlefield')}
    result = compile_action('Tap target artifact. Then earthbend 2.', extra, BEND, kind='spell', targets=True)
    assert [b.output.fragment for b in result.branches if b.output and b.output.event == 'became-target'] == [
        't:artifact',
        't:land',
    ]


def test_delayed_command_cannot_borrow_the_original_spells_target():
    text = 'Choose target creature. When that creature dies this turn, you earthbend 3.'
    selected = {'output': end('became-target', 'deck', 't:creature', origin='battlefield')}
    with pytest.raises(ValueError, match='trigger'):
        compile_action(text, selected, BEND, kind='spell', targets=True, single_target=True)
    spell = {'line': 1, 'kind': 'spell', 'effects': [selected], 'targets': True}
    later = {
        'line': 1,
        'kind': 'delayed',
        'trigger': end('permanent-dies', 'any', 't:creature', actor='either'),
        'conditions': ['When that creature dies this turn'],
        'effects': [BEND],
    }
    result = Instructions.model_validate({'instructions': [spell, later], 'unsupported': []}).compile([text])
    first, *delayed = result.branches
    assert first.output and first.output.fragment == 't:creature' and first.kind == 'spell'
    assert len(delayed) == 4 and delayed[0].output and delayed[0].output.fragment == 't:land'
    assert all(b.trigger and b.trigger.event == 'permanent-dies' and b.kind == 'delayed' for b in delayed)


@pytest.mark.parametrize('with_marker', [False, True])
@pytest.mark.parametrize(
    'extra',
    [
        end('became-target', 'deck', 't:creature', origin='battlefield'),
        end('permanent-enters-battlefield', 'deck', origin='exile'),
        end('recursion-from-graveyard', 'deck', origin='graveyard', destination='battlefield'),
    ],
)
def test_bare_command_cannot_supply_handwritten_results(extra, with_marker):
    effects = [BEND] if with_marker else []
    effects.append({'output': extra})
    with pytest.raises(ValueError, match='Earthbend'):
        compile_action('Earthbend 4. (When that land dies, return it tapped.)', *effects, kind='spell')


def test_separately_printed_return_survives_the_marker_check():
    restore = end('permanent-enters-battlefield', 'deck', 't:artifact', origin='exile')
    result = compile_action(
        'Earthbend 2. Return an artifact card you own from exile to the battlefield.',
        BEND,
        {'output': restore},
        kind='spell',
    )
    sibling = result.branches[-1]
    assert sibling.output and sibling.output.fragment == 't:artifact' and not sibling.from_results
