"""Static pregame and next-turn windows retain their actual owning action."""

import importlib
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, ACTION, OBJ, RESULT, packet, ref
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture
def w():
    return importlib.import_module('pipeline.transforms.strategy.provision_windows')


def skip_doc():
    return {
        'kind': 'next-turn-skip',
        'clause': 'Skip your next turn.',
        'player': ref('you'),
        'window': 'next-turn-to-begin',
    }


def pregame_doc():
    return {
        'kind': 'pregame-option',
        'clause': "If this card is in your opening hand and you're not the starting player",
        'player': ref('you'),
        'card': ref('self'),
        'starting': 'nonstarting',
        'window': 'after-mulligans-before-first-turn',
        'entry': ref('opening_entry', 'action'),
        'consequence': ref('opening_exile', 'action'),
    }


def entry_doc():
    return {
        'kind': 'entry-with-counters',
        'clause': 'with a luck counter on it',
        'entry': ref('opening_entry', 'action'),
        'placement': ref('opening_counter', 'action'),
    }


def opening():
    effects = [
        dict(RESULT, event='land-enters-battlefield', result_id='opening_entry', subject=ref('self'), tapped=None),
        dict(
            RESULT,
            event='counter-placed',
            result_id='opening_counter',
            subject=ref('self'),
            counter_kind='luck',
            quantity=1,
            placer=None,
        ),
        dict(
            RESULT,
            event='card-exiled',
            result_id='opening_exile',
            subject=dict(OBJ, zone='hand', destination='exile', controller='you', token=False),
            after=[ref('opening_entry', 'action')],
        ),
    ]
    effects.append(dict(RESULT, unavailable='Window relationship.'))
    return packet(dict(ACTION, kind='static', modifies=None, effects=effects)).abilities[0]


def activation():
    return packet(
        dict(
            ACT,
            cost=Cost(mana='{U}', tap=True).model_dump(),
            effects=[
                dict(RESULT, event='counter-placed', subject=ref('self'), quantity=1, counter_kind='eon', placer=None),
            ],
        )
    ).abilities[0]


def test_closed_schema_and_typed_operands(w):
    from pydantic import TypeAdapter, ValidationError

    adapter = TypeAdapter(w.Rule)
    for row in (skip_doc(), pregame_doc(), entry_doc()):
        rule = adapter.validate_python(row)
        assert rule.model_dump(by_alias=True) == row
        with pytest.raises(ValidationError):
            adapter.validate_python(dict(row, invented=True))
    with pytest.raises(ValidationError):
        adapter.validate_python(dict(skip_doc(), window='ongoing-turn'))


def test_validate_skip_requires_activator_and_mandatory_independent_scope(w):
    rule = w.NextTurnSkip.model_validate(skip_doc())
    w.validate(rule, activation(), 0, ('Skip your next turn.',))
    with pytest.raises(ValueError, match='activated'):
        w.validate(rule, opening(), 0, ('Skip your next turn.',))
    with pytest.raises(ValueError, match='activator'):
        w.validate(w.NextTurnSkip.model_validate(dict(skip_doc(), player=ref('opponent'))), activation(), 0, ())


def test_validate_pregame_references_and_mandatory_consequence(w):
    action = opening()
    rule = w.PregameOption.model_validate(pregame_doc())
    w.validate(rule, action, 3, ())
    for field, value in [('entry', ref('missing', 'action')), ('consequence', ref('opening_counter', 'action'))]:
        with pytest.raises(ValueError):
            w.validate(w.PregameOption.model_validate(dict(pregame_doc(), **{field: value})), action, 3, ())
    for field in ('after', 'payment'):
        changed = action.effects[2].model_copy(update={field: [] if field == 'after' else 'optional'})
        with pytest.raises(ValueError):
            w.validate(
                rule, action.model_copy(update={'effects': [*action.effects[:2], changed, action.effects[3]]}), 3, ()
            )


def test_entry_qualification_is_same_object_and_not_after_success(w):
    action = opening()
    rule = w.EntryWithCounters.model_validate(entry_doc())
    w.validate(rule, action, 3, ())
    from pipeline.transforms.strategy.ability_events import TriggerAmount

    for update in (
        {'quantity': TriggerAmount.model_validate({'from': 'trigger', 'property': 'amount'})},
        {'after': [w.p.Operation.model_validate(ref('opening_entry', 'action'))]},
        {'subject': w.p.ObjectRef.model_validate(ref('other'))},
    ):
        changed = action.effects[1].model_copy(update=update)
        with pytest.raises(ValueError):
            w.validate(
                rule, action.model_copy(update={'effects': [action.effects[0], changed, *action.effects[2:]]}), 3, ()
            )


def test_pregame_query_rejects_wrong_player_and_keeps_missing_facts_unknown(w):
    rule = w.PregameOption.model_validate(pregame_doc())
    facts = w.PregameFacts(
        source_position=0,
        source_identity='land-A',
        player='p0',
        opening_hand=('land-A',),
        starting_player='p1',
        mulligans_complete=True,
        first_turn_started=False,
    )
    assert w._pregame_eligibility(rule, facts) is True
    for update, expected in [
        ({'starting_player': 'p0'}, False),
        ({'opening_hand': ()}, False),
        ({'mulligans_complete': False}, False),
        ({'first_turn_started': True}, False),
        ({'starting_player': None}, None),
        ({'source_identity': None}, None),
        ({'opening_hand': None}, None),
        ({'player': None}, None),
    ]:
        assert w._pregame_eligibility(rule, replace(facts, **update)) is expected


@pytest.mark.parametrize('extra', [False, True, None])
def test_turn_skip_applies_to_extra_turn_but_not_ongoing_or_other_player(w, extra):
    rule = w.NextTurnSkip.model_validate(skip_doc())
    window = w.TurnWindow(player='p0', beginning=True, next_for_player=True, extra=extra)
    assert w._turn_eligibility(rule, window, activator='p0') is True
    assert w._turn_eligibility(rule, replace(window, player='p1'), activator='p0') is False
    assert w._turn_eligibility(rule, replace(window, beginning=False), activator='p0') is False
    assert w._turn_eligibility(rule, replace(window, next_for_player=False), activator='p0') is False
    assert w._turn_eligibility(rule, window, activator=None) is None
    assert w._turn_eligibility(rule, replace(window, next_for_player=None), activator='p0') is None


def compiled(kind):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    if kind == 'pregame':
        ability = opening().model_dump(by_alias=True)
        ability['effects'][-1] = dict(RESULT, provision=pregame_doc())
        ability['effects'].append(dict(RESULT, provision=entry_doc()))
        text = (
            "If this card is in your opening hand and you're not the starting player, "
            'you may begin the game with this land on the battlefield with a luck counter on it. '
            'If you do, exile a card from your hand.'
        )
    else:
        ability = activation().model_dump(by_alias=True)
        ability['effects'].append(dict(RESULT, provision=skip_doc()))
        text = '{U}, {T}: Put an eon counter on this land. Skip your next turn.'
    graph = deck((card('Window holder', 'Land', text), packet(ability)))
    assert not graph.gaps, graph.gaps
    return graph


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_pregame_bound_query_and_entry_qualification_compile(w):
    graph = compiled('pregame')
    option = next(b for b in graph.provisions if isinstance(b.rule, w.PregameOption))
    facts = w.PregameFacts(0, 'card-occurrence', 'p0', ('card-occurrence',), 'p1', True, False)
    result = w.query(graph, option, pregame=facts)
    assert result.possible is True
    assert result.provision.declaration is option.declaration
    assert result.dependencies == ('opening_entry', 'opening_exile')
    assert w.query(graph, option, pregame=replace(facts, starting_player='p0')).possible is False
    with pytest.raises(ValueError, match='holder'):
        w.query(graph, option, pregame=replace(facts, source_position=1))
    with pytest.raises(ValueError, match='graph'):
        w.query(compiled('pregame'), option, pregame=facts)
    qualification = next(b for b in graph.provisions if isinstance(b.rule, w.EntryWithCounters))
    entry = w.EntryFacts(0, 'card-occurrence', 'card-occurrence', 'opening_entry', 'opening_counter')
    assert w.query(graph, qualification, entry=entry).possible is True
    assert w.query(graph, qualification, entry=replace(entry, counter_identity='another')).possible is False
    assert w.query(graph, qualification, entry=replace(entry, entrant_identity=None)).possible is None
    assert w.query(graph, qualification, entry=replace(entry, entry_result='other-entry')).possible is False


def test_skip_bound_query_preserves_activation_and_ignores_counter_success(w):
    graph = compiled('skip')
    (bound,) = graph.provisions
    window = w.TurnWindow('p0', True, True, True)
    receipt = w.WindowActivation(0, bound.declaration, 'activation-A', 'p0')
    result = w.query(graph, bound, turn=window, activation=receipt)
    assert result.possible is True
    assert result.dependencies == ()
    assert 'activated' in result.conditional_on
    assert w.query(graph, bound, turn=window).possible is None
    assert w.query(graph, bound, turn=window, activation=replace(receipt, identity=None)).possible is None
    assert w.query(graph, bound, turn=window, activation=replace(receipt, identity=' ')).possible is None
    assert w.query(graph, bound, turn=replace(window, player='p1'), activation=receipt).possible is False
    with pytest.raises(ValueError, match='activation'):
        w.query(graph, bound, turn=window, activation=replace(receipt, source_position=1))


@pytest.mark.parametrize(
    'field,value',
    [
        ('after', [ref('counter', 'action')]),
        ('payment', 'bonus'),
        ('conditions', ['if a counter was placed']),
    ],
)
def test_compiler_rejects_dependent_or_optional_skip(w, field, value):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    action = activation().model_dump(by_alias=True)
    action['effects'][0]['result_id'] = 'counter'
    action['effects'].append(dict(RESULT, provision=skip_doc(), **{field: value}))
    graph = deck(
        (card('Holder', 'Land', '{U}, {T}: Put an eon counter on this land. Skip your next turn.'), packet(action))
    )
    assert not graph.provisions
    assert graph.gaps


def test_pregame_incomplete_occurrence_cannot_establish_hand_membership(w):
    facts = w.PregameFacts(0, ' ', 'p0', (' ',), 'p1', True, False)
    assert w._pregame_eligibility(w.PregameOption.model_validate(pregame_doc()), facts) is None


def test_compiler_retains_skip_when_counter_result_is_missing(w):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    action = activation().model_dump(by_alias=True)
    action['effects'] = [dict(RESULT, provision=skip_doc())]
    graph = deck(
        (card('Holder', 'Land', '{U}, {T}: Put an eon counter on this land. Skip your next turn.'), packet(action))
    )
    assert graph.gaps  # The omitted printed counter remains a visible gap.
    (bound,) = graph.provisions
    receipt = w.WindowActivation(0, bound.declaration, 'activation-A', 'p0')
    assert w.query(graph, bound, turn=w.TurnWindow('p0', True, True), activation=receipt).possible is True


def test_rejected_required_exile_cannot_support_pregame_provision(w):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    action = opening().model_dump(by_alias=True)
    action['effects'][2]['subject']['fragment'] = 'oracle:unsupported'
    action['effects'][-1] = dict(RESULT, provision=pregame_doc())
    text = (
        "If this card is in your opening hand and you're not the starting player, "
        'you may begin the game with this land on the battlefield with a luck counter on it. '
        'If you do, exile a card from your hand.'
    )
    graph = deck((card('Holder', 'Land', text), packet(action)))
    assert graph.gaps
    (bound,) = graph.provisions
    facts = w.PregameFacts(0, 'holder-A', 'p0', ('holder-A',), 'p1', True, False)
    assert w.query(graph, bound, pregame=facts).possible is None


def test_independent_skips_require_successive_supplied_beginnings(w):
    graph = compiled('skip')
    (bound,) = graph.provisions
    first = w.WindowActivation(0, bound.declaration, 'activation-A', 'p0')
    second = w.WindowActivation(0, bound.declaration, 'activation-B', 'p0')
    first_turn = w.TurnWindow('p0', True, True, extra=True, ordinal=1)
    second_turn = replace(first_turn, extra=False, ordinal=2)
    assert w.query(graph, bound, turn=first_turn, activation=first).possible is True
    assert w.query(graph, bound, turn=second_turn, activation=second, earlier_skips=(first,)).possible is True
    assert w.query(graph, bound, turn=first_turn, activation=second, earlier_skips=(first,)).possible is False
    assert w.query(graph, bound, turn=second_turn, activation=first, earlier_skips=(first,)).possible is False
    assert w.query(graph, bound, turn=second_turn, activation=second).possible is False
    assert (
        w.query(
            graph, bound, turn=replace(second_turn, ordinal=None), activation=second, earlier_skips=(first,)
        ).possible
        is None
    )
    assert (
        w.query(
            graph, bound, turn=second_turn, activation=second, earlier_skips=(replace(first, activator='p1'),)
        ).possible
        is False
    )
