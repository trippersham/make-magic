"""A copy inherits the selected spell's choices, even when that spell is itself a copy."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_copies as copies
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

TEXT = (
    "Copy target instant or sorcery spell, then return it to its owner's hand. You may choose new targets for the copy."
)
STACK = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': '(t:instant or t:sorcery)', 'guards': []}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def reversal_action() -> dict:
    """Supply the archived roles before the chosen author contract validates the spell."""
    slot = named('chosen', targeting=True, eligible=STACK)
    duplicate = dict(
        RESULT,
        event='spell-copied',
        original=ref('chosen'),
        copy=dict(STACK, controller='you'),
        result_id='duplicate',
        optional=False,
    )
    change = dict(
        RESULT,
        after=[ref('duplicate', 'action')],
        provision={
            'kind': 'copy-targets',
            'clause': 'You may choose new targets for the copy.',
            'copied': ref('duplicate', 'copy'),
            'targets': 'inherited',
            'optional': True,
        },
    )
    move = dict(
        RESULT,
        after=[ref('duplicate', 'action')],
        provision={
            'kind': 'return-original',
            'clause': "return it to its owner's hand",
            'original': ref('duplicate', 'original'),
            'recipient': 'owner',
            'destination': 'hand',
        },
    )
    return dict(SPELL, targets=[slot], effects=[duplicate, change, move])


def source():
    return declaration(reversal_action())


def test_selected_spell_must_be_another_instant_or_sorcery_on_the_stack():
    graph = deck(
        (card("Narset's Reversal", 'Instant', TEXT), source()),
        (card('Creature', 'Creature'), packet()),
        (card('Other', 'Sorcery'), packet()),
    )
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, 'spell-copied'))
    original = Member('selected', 'spell', 2, 'B', 'C', 'stack')
    for change, expected in [
        ({}, True),
        ({'position': 1}, False),
        ({'kind': 'ability'}, False),
        ({'identity': 'source'}, False),
        ({'zone': 'hand'}, False),
        ({'identity': None}, None),
        ({'position': 0}, True),
    ]:
        chosen = replace(original, **change)
        assert graph.participants(edge, {'chosen': (chosen,)}, stack_identity='source').possible is expected


def scenario(*, untargeted=False, counter=False, document=None):
    if untargeted:
        spell = declaration(dict(SPELL, effects=[DRAW]))
        text, event = 'Draw a card.', 'draw-a-card'
    elif counter:
        slot = named('other', targeting=True, eligible=STACK)
        text, event = 'Counter target instant or sorcery spell.', 'spell-countered'
        spell = declaration(
            dict(
                SPELL,
                targets=[slot],
                effects=[dict(RESULT, event=event, subject=ref('other'), unrestricted=True, optional=False)],
            )
        )
    else:
        slot = named(
            'bodies',
            targeting=True,
            count={'kind': 'up-to', 'amount': 3},
            eligible=dict(OBJ, controller='you', fragment='t:creature', zone='battlefield'),
        )
        text = 'Selected deals 4 damage divided as you choose among up to three target creatures you control.'
        event = 'damage-dealt'
        spell = declaration(
            dict(
                SPELL,
                targets=[slot],
                effects=[dict(RESULT, event=event, source=ref('self'), recipient=ref('bodies'), amount=4)],
            )
        )
    graph = deck(
        (card("Narset's Reversal", 'Instant', TEXT), document or source()),
        (card('Selected', 'Instant', text), spell),
        (card('Bear', 'Creature'), packet()),
        (card('Decoy', 'Artifact'), packet()),
        (card('Another', 'Sorcery', 'Draw a card.'), declaration(dict(SPELL, effects=[DRAW]))),
    )
    assert not graph.gaps, graph.gaps
    (spell_edge,) = graph.select(Selector(1, event))
    (copy_edge,) = graph.select(Selector(0, 'spell-copied'))
    return graph, copy_edge, spell_edge


FIRST = Member('first', 'object', 2, 'B', zone='battlefield')
SECOND = replace(FIRST, identity='second')
NEW = replace(FIRST, identity='third', controller='A')
GONE = replace(FIRST, zone='graveyard')
OLD = {'bodies': (FIRST, SECOND)}
CHANGE = {'bodies': (GONE, NEW)}
DIVISION = {'bodies': (1, 3)}
ORIGINAL = Member('selected', 'spell', 1, 'B', 'C', 'stack', facts={'counterable': False})


def test_partial_change_keeps_a_target_that_is_no_longer_legal():
    graph, _, spell = scenario()
    assert graph.participants(spell, OLD, actor='B').possible is True
    assert graph.participants(spell, CHANGE, actor='A').possible is False
    assert (
        copies.check_retarget(
            graph,
            spell,
            original_identity='selected',
            stack_identity='copy',
            old=OLD,
            new=CHANGE,
            actor='A',
            original_actor='B',
            division=DIVISION,
        )
        is True
    )


def resolve(case, **changes):
    graph, edge, spell = case
    proposal = {
        'spell': spell,
        'original': ORIGINAL,
        'actor': 'A',
        'stack_identity': 'source',
        'copy_identity': 'copy',
        'old': OLD,
        'new': CHANGE,
        'division': DIVISION,
        'original_is_card': True,
    }
    return copies.selected_copy(graph, edge, **(proposal | changes))


def test_controller_gets_the_copy_and_owner_gets_only_the_original():
    case = scenario()
    graph, edge, spell = case
    result = resolve(case)
    assert result.possible is result.targets_valid is True
    assert result.copied is edge and result.spell is spell
    assert result.copy == Member('copy', 'spell', 1, 'A', 'A', 'stack')
    assert result.targets == CHANGE and result.division == DIVISION
    assert result.returned == 'selected' and result.hand_owner == 'C'
    assert result.card_in_hand is True
    for event in ['spell-countered', 'card-exiled', 'permanent-returned', 'spell-cast']:
        assert not [e for e in graph.select(Selector(0, event)) if e.line]
    assert resolve(case, original=replace(ORIGINAL, owner=None)).hand_owner is None
    assert resolve(case, original=replace(ORIGINAL, owner=None)).copy == result.copy
    assert resolve(case, new=None).targets == OLD


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'stack_identity': 'selected'}, False),
        ({'stack_identity': None}, None),
        ({'copy_identity': 'selected'}, False),
        ({'copy_identity': 'source'}, False),
        ({'copy_identity': ' '}, None),
        ({'actor': None}, None),
        ({'original': replace(ORIGINAL, kind='ability')}, False),
        ({'original': replace(ORIGINAL, zone='graveyard')}, False),
        ({'original': replace(ORIGINAL, position=4)}, False),
        ({'original': replace(ORIGINAL, identity=None)}, None),
    ],
)
def test_copy_requires_the_actual_stack_occurrences(changes, expected):
    result = resolve(scenario(), **changes)
    assert result.possible is expected
    assert result.copy is result.returned is result.targets is None


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'new': {'bodies': (NEW,)}}, False),
        ({'new': {'bodies': (GONE, NEW, replace(NEW, identity='fourth'))}}, False),
        ({'new': {'bodies': (GONE, GONE)}}, False),
        ({'new': {'bodies': (GONE, replace(NEW, controller='B'))}}, False),
        ({'new': {'bodies': (GONE, replace(NEW, controller=None))}}, None),
        ({'new': {'bodies': (GONE, replace(NEW, position=3))}}, False),
        ({'new': {'bodies': (GONE, replace(NEW, identity=None))}}, None),
        ({'new': {'chosen': (ORIGINAL,)}}, False),
        ({'old': {'bodies': (GONE, SECOND)}}, False),
        ({'old': {'bodies': (FIRST, FIRST)}}, False),
        ({'new_division': {'bodies': (3, 1)}}, False),
        ({'new_division': {'bodies': (True, 3)}}, False),
        ({'division': {'bodies': (1,)}}, False),
        ({'new_division': DIVISION}, True),
    ],
)
def test_only_legal_changes_preserve_the_approved_slots(changes, expected):
    case = scenario()
    result = resolve(case, **changes)
    assert result.targets_valid is expected
    assert (result.targets is not None) == (expected is True)
    assert resolve(case).targets_valid is True


def test_copy_of_an_untargeted_copy_leaves_no_card_in_hand():
    case = scenario(untargeted=True)
    args = {
        'original': replace(ORIGINAL, controller='A', owner='A'),
        'old': {},
        'new': None,
        'division': None,
        'original_is_card': False,
    }
    result = resolve(case, **args)
    assert result.targets == {}
    assert result.copy and result.copy.identity == 'copy'
    assert result.returned == 'selected' and result.hand_owner == 'A' and result.card_in_hand is False
    assert resolve(case, **(args | {'new': CHANGE})).targets_valid is False


def test_cr_115_5_applies_to_the_copy_and_the_original_separately():
    case = scenario(counter=True)

    def target(identity, position=1):
        return {'other': (replace(ORIGINAL, identity=identity, position=position),)}

    for identity, position, expected in [('source', 0, True), ('source', 1, False), ('selected', 4, False)]:
        result = resolve(case, old=target('other'), new=target(identity, position), division=None)
        assert result.targets_valid is expected

    for old, new, expected in [
        ('other', 'copy', False),
        ('selected', 'other', False),
        ('other', 'selected', True),
        ('other', 'another', True),
        ('other', None, None),
    ]:
        assert resolve(case, old=target(old), new=target(new), division=None).targets_valid is expected


def test_foreign_spell_or_copy_cannot_prove_a_binding():
    case = scenario()
    foreign = scenario()
    with pytest.raises(ValueError):
        resolve(case, spell=foreign[2])
    with pytest.raises(ValueError):
        resolve((case[0], foreign[1], case[2]))


@pytest.mark.parametrize('removed', [1, 2])
def test_movement_and_target_changes_need_their_own_bound_provisions(removed):
    raw = reversal_action()
    del raw['effects'][removed]
    case = scenario(document=declaration(raw))
    result = resolve(case)
    assert result.copy and result.targets_valid is (removed == 2)
    assert resolve(case, new=None).targets == OLD
    assert result.returned == ('selected' if removed == 1 else None)


@pytest.mark.parametrize(
    ('index', 'field', 'wrong'),
    [
        (1, 'copied', ref('chosen', 'copy')),
        (2, 'original', ref('chosen', 'original')),
        (1, 'targets', ['chosen']),
        (1, 'copied', ref('duplicate', 'action')),
    ],
)
def test_a_wrong_copy_port_cannot_supply_the_dependent_clause(index, field, wrong):
    raw = reversal_action()
    raw['effects'][index]['provision'][field] = wrong
    graph = deck((card('Redirect', 'Instant', TEXT), declaration(raw)))
    assert graph.gaps
    assert not any(bound.result_index == index for bound in graph.provisions)
    assert graph.select(Selector(0, 'spell-copied'))


def test_a_new_announcement_cannot_supply_the_copy():
    from pipeline.transforms.strategy.action_values import action_values

    slot = named(
        'bodies',
        targeting=True,
        count={'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}},
        eligible=dict(OBJ, zone='battlefield', fragment='t:creature'),
    )
    spell = declaration(dict(SPELL, targets=[slot], effects=[dict(RESULT, event='untap', subject=ref('bodies'))]))
    graph = deck(
        (card('Redirect', 'Instant', TEXT), source()),
        (card('Selected', 'Instant', 'Untap X target creatures.', mana_cost='{X}{U}'), spell),
        (card('Body', 'Creature'), packet()),
    )
    (copy,) = graph.select(Selector(0, 'spell-copied'))
    (edge,) = graph.select(Selector(1, 'untap'))
    case = graph, copy, edge
    prior = action_values(graph, edge, identity='cast', actor='B', chosen_x=2)
    decoy = action_values(graph, edge, identity='other', actor='A', chosen_x=3)
    assert resolve(case, division=None, original_context=prior.context()).targets_valid is True
    assert resolve(case, division=None).targets_valid is None
    assert (
        resolve(case, division=None, original_context=prior.context(), context=decoy.context()).targets_valid is False
    )


def test_known_stack_occurrence_supplies_its_own_printing_even_without_a_target_position():
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    case = scenario(counter=True)
    graph, _, _ = case
    old = {'other': (replace(ORIGINAL, identity='prior'),)}
    context = PredicateContext({}, {'source': graph.cards[3], 'unrelated': graph.cards[3]})
    for identity, expected in [('source', True), ('unrelated', False)]:
        new = {'other': (Member(identity, 'spell', zone='stack'),)}
        assert resolve(case, old=old, new=new, division=None, context=context).targets_valid is expected
