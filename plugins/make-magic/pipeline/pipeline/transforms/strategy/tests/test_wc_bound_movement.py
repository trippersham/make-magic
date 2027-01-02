"""An admitted transfer belongs to its exact result and a rule is not its exercise."""

import pytest

from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.regulations import Activate, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_ability_permissions import LINES
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_siblings import MISSING
from pipeline.transforms.strategy.tests.test_pending_replacement import BATCH, MINUS, VIZIER
from pipeline.transforms.strategy.tests.test_provision_windows import skip_doc
from pipeline.transforms.strategy.tests.test_wc_land import rule as land_rule
from pipeline.transforms.strategy.tests.test_wc_movement_evidence import GREEN, activation
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import source

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')


def test_turn_skip_does_not_hide_mana_or_a_sibling_move() -> None:
    skip = effect(operation=skip_doc())
    for extra, expected in [([], True), ([DRAW], False), ([MISSING], None), ([], True)]:
        text = '{T}: Add {G}. Skip your next turn.' + (' Draw a card.' if extra else '')
        graph = deck((card('Clock', 'Artifact', text), packet(activation(GREEN, skip, *extra))))
        mana = graph.select(Selector(0, 'mana-produced'))
        (tap,) = graph.select(Selector(0, 'became-tapped'))
        assert bool(graph.gaps) is (expected is None)
        assert tap.is_mana_ability is expected
        assert [edge.is_mana_ability for edge in mana] == ([] if expected is None else [expected])


def test_a_count_adjustment_cannot_prove_the_origin_of_a_substitution() -> None:
    clause = 'If a card would be put into a graveyard from anywhere, exile it instead.'
    exile = effect(event='card-exiled', subject=ref('trigger', 'subject'), optional=False)
    adjustment = {'kind': 'pending', 'match': BATCH, 'clause': VIZIER, 'disposition': MINUS}
    substitute = {
        'kind': 'pending',
        'match': trigger('card-enters-graveyard', actor='either')['match'],
        'clause': clause,
        'disposition': {'kind': 'substitute', 'result': exile},
    }
    for rule, expected in [(adjustment, False), (substitute, None), (adjustment, False)]:
        doc = packet(dict(STATIC, effects=[effect(replace=rule)]))
        graph = deck((card('Rule', 'Enchantment', rule['clause']), doc))
        assert not graph.gaps
        (modifier,) = graph.modifiers
        assert modifier.declaration and modifier.declaration.moves_library is expected


def test_extra_land_allowance_never_supplies_a_play() -> None:
    doc = packet(dict(STATIC, effects=[effect(regulate=land_rule())]))
    graph = deck((card('Guide', 'Creature', LINES[0]), doc))
    assert not graph.gaps and not graph.select(Selector(0, 'card-played'))
    assert doc.abilities[0].moves_library is False


def test_an_explicit_nonlibrary_origin_differs_from_an_unknown_origin() -> None:
    for zone, expected in [('graveyard', False), (None, None), ('library', None), ('graveyard', False)]:
        play = effect(event='card-played', actor='you', subject=dict(OBJ, zone=zone))
        cast = effect(
            event='spell-cast',
            subject={'kind': 'spell', 'controller': 'you', 'zone': zone, 'fragment': '', 'guards': []},
        )
        for operation in (play, cast):
            assert packet(dict(STATIC, effects=[operation])).abilities[0].moves_library is expected


@pytest.mark.parametrize('zone, expected', [('library', True), ('graveyard', False)])
def test_only_admitted_results_can_supply_the_missing_zone(zone: str, expected: bool) -> None:
    from pipeline.transforms.strategy.movement_evidence import library_movement

    for supplier in ('selected', 'renamed'):
        if zone == 'library':
            first = effect(
                event='search-library',
                subject=ref('you'),
                found=dict(OBJ, zone=zone),
                library_owner=None,
                maximum=1,
                result_id=supplier,
            )
            second = effect(event='card-exiled', subject=ref(supplier, 'found'))
            text = '{T}: Add {G}. Search your library for a card, then exile it.'
        else:
            first = effect(event='card-exiled', subject=dict(OBJ, zone=zone), result_id=supplier)
            second = effect(event='permanent-enters-battlefield', subject=ref(supplier), tapped=None)
            text = '{T}: Add {G}. Exile a card from your graveyard, then return it to the battlefield.'
        holder = card('Engine', 'Artifact', text)
        for result, valid in [(second, True), (dict(second, subject=ref('absent')), False), (second, True)]:
            doc = packet(activation(GREEN, first, result))
            action = doc.abilities[0]
            assert action.moves_library is None
            report = compile_card(doc, [text], holder, 0)
            assert bool(report.gaps) is not valid
            if valid:
                (port,) = [edge.output for edge in report.abilities if edge.result_index == 2 and edge.output]
                assert port.origin == ('library' if expected else 'exile')
            assert library_movement(action, compilation=report) is (expected if valid else None)
            assert library_movement(action.model_copy(deep=True), compilation=report) is None


def test_only_a_verified_opening_hand_rule_supplies_the_entry_origin() -> None:
    from pipeline.transforms.strategy.ability_migration import (
        migrate_evidence,
        migrate_operations,
        migrate_requirements,
    )
    from pipeline.transforms.strategy.movement_evidence import library_movement
    from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY
    from pipeline.transforms.strategy.tests.test_pregame_selection import OFFER, setup_action
    from pipeline.transforms.strategy.tests.test_provision_windows import pregame_doc

    text = f'{pregame_doc()["clause"]}, {OFFER}. If you do, exile a card from your hand.'
    holder = card('Gate', 'Artifact', text)
    raw = migrate_requirements(dict(EMPTY, abilities=[setup_action()]))
    action = migrate_evidence(migrate_operations(raw))[0]['abilities'][0]
    for valid in (True, False, True):
        enter, exile, option = action['effects']
        if not valid:
            option = dict(option, setup=dict(option['setup'], entry=ref('missing', 'action')))
        doc = packet(dict(action, effects=[enter, exile, option]))
        report = compile_card(doc, [text], holder, 0)
        assert bool(report.gaps) is not valid
        assert doc.abilities[0].moves_library is None
        assert library_movement(doc.abilities[0], compilation=report) is (False if valid else None)


def _return_pair(zone, name):
    return (
        effect(event='card-exiled', subject=dict(OBJ, zone=zone), result_id=name),
        effect(event='permanent-enters-battlefield', subject=ref(name), tapped=None),
    )


def _under_split_second(text, *actions, **fields):
    split = dict(BASE, keyword={'name': 'split-second', 'clause': 'Split second'})
    interruption = card('Interruption', 'Instant', 'Split second'), packet(keywords=[split])
    return deck((card('Engine', 'Artifact', text), packet(*actions, **fields)), interruption)


def _check_activation(graph, line, expected, productions=1):
    (tap,) = graph.select(Selector(0, 'became-tapped', line=line))
    outputs = [e for e in graph.select(Selector(0, 'mana-produced')) if e.action_id == tap.action_id]
    assert len(outputs) == productions
    for edge in [tap, *outputs]:
        assert edge.payment_id == tap.payment_id
        action = Activate(
            kind='activate',
            actor='b',
            subject=edge.object_id,
            ability=edge.source_id,
            mana_ability=edge.is_mana_ability,
        )
        (ban,) = graph.regulations_for(action)
        decision = resolve(graph, action, [ban.bind(graph, action, source(ban))], ordinary=True)
        assert (edge.is_mana_ability, decision) == (expected, expected)


MOVE = 'Exile a card from your graveyard, then return it to the battlefield.'


@pytest.mark.parametrize('zone, expected', [('graveyard', True), ('library', False), (None, None)])
def test_every_linked_move_counts_on_its_own_activation(zone, expected):
    other = MOVE.replace('your graveyard', f'your {zone}' if zone else 'a zone')
    text = f'{{T}}: Add {{G}}. {MOVE}\n{{T}}: Add {{G}}. {MOVE} {other}'
    first = activation(GREEN, *_return_pair('graveyard', 'first'))
    second = activation(GREEN, *_return_pair('graveyard', 'second'), *_return_pair(zone, 'third'), line=2)
    graph = _under_split_second(text, first, second)
    assert not graph.gaps
    _check_activation(graph, 2, expected)
    _check_activation(graph, 1, True)


def test_a_gap_only_withholds_its_own_activation():
    text = f'{{T}}: Add {{G}}. {MOVE}\n{{T}}: Add {{G}}. Draw a card.'
    first = activation(GREEN, *_return_pair('graveyard', 'first'))
    graph = _under_split_second(text, first, activation(GREEN, MISSING, line=2))
    assert [gap.lines for gap in graph.gaps] == [(2,)]
    _check_activation(graph, 2, None)
    _check_activation(graph, 1, True)


def test_all_modes_need_admitted_results_even_without_a_reported_gap():
    from pipeline.transforms.strategy.movement_evidence import library_movement

    lines = ['{T}: Choose one —', '• Add {G}.', f'• {MOVE}', '• Add {R}.']
    text = '\n'.join(lines)
    options = [{'id': name, 'line': n, 'cost': None} for n, name in enumerate(('green', 'move', 'red'), 2)]
    choices = {'minimum': 1, 'maximum': 1, 'repeatable': False, 'options': options}
    green = dict(GREEN, line=2, mode='green')
    move = [dict(e, line=3, mode='move') for e in _return_pair('graveyard', 'chosen')]
    red = dict(GREEN, symbol='R', line=4, mode='red')
    missing = dict(MISSING, line=4, mode='red')
    for extra, ignored, expected in [([], [4], None), ([missing], [], None), ([red], [], True)]:
        action = activation(green, *move, *extra, choices=choices)
        doc = packet(action, ignored=ignored)
        report = compile_card(doc, lines, card('Engine', 'Artifact', text), 0)
        assert library_movement(doc.abilities[0], compilation=report) is (False if expected else None)
        graph = _under_split_second(text, action, ignored=ignored)
        assert bool(graph.gaps) is (extra == [missing])
        _check_activation(graph, 1, expected, productions=2 if expected else 1)


@pytest.mark.parametrize('roll', [False, True])
def test_a_withheld_alternative_cannot_prove_a_mana_ability(roll):
    if roll:
        text = '{T}: Roll a d6.\n1-3 | Add {G}.\n4-6 | Draw a card.'
        action = activation(dict(GREEN, line=2))
    else:
        text = '{T}: Choose one —\n• Add {G}.\n• Draw a card.'
        choices = {
            'minimum': 1,
            'maximum': 1,
            'repeatable': False,
            'options': [{'id': 'green', 'line': 2, 'cost': None}],
        }
        action = activation(dict(GREEN, line=2, mode='green'), choices=choices)
    graph = _under_split_second(text, action, unsupported=[{'line': 3, 'reason': 'Unavailable result.'}])
    assert [gap.lines for gap in graph.gaps] == [(3,)]
    _check_activation(graph, 1, None)


def _mana_replacement():

    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT
    from pipeline.transforms.strategy.tests.test_replacement_graph import guard

    text = '{T}: Add {C}. If this land has a luck counter on it, instead add one mana of any color.'
    normal = dict(GREEN, symbol='C', result_id='ordinary')
    lucky = dict(normal, result_id='lucky', symbol='any-color')
    change = dict(
        RESULT,
        guards=[guard('event.luck_counter >= 1')],
        replace={
            'kind': 'local',
            'pending': ref('ordinary', 'action'),
            'displaced': 'result',
            'outcome': 'lucky',
            'optional': False,
            'clause': text.partition('. ')[2],
        },
    )
    return text, activation(normal, lucky, change)


def test_folded_local_replacement_requires_both_qualified_results() -> None:
    from dataclasses import replace

    from pipeline.transforms.strategy.movement_evidence import library_movement

    text, action = _mana_replacement()
    doc = packet(action)
    report = compile_card(doc, [text], card('Land', 'Land', text), 0)
    assert not report.gaps and not report.diagnostics
    assert library_movement(doc.abilities[0], compilation=report) is False
    assert [e.is_mana_ability for e in report.abilities] == [True] * 3
    for index in (0, 1):
        stripped = [replace(e, replacement=None) if e.result_index == index else e for e in report.abilities]
        assert library_movement(doc.abilities[0], compilation=replace(report, abilities=stripped)) is None


def _selection_copy():

    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, RESULT, TOKEN

    create = dict(MAKE, rule='populate', definition=None, quantity=None, result_id='duplicate')
    copy = dict(
        RESULT,
        event='creature-copied',
        original=dict(TOKEN, zone='battlefield', fragment='t:creature', snapshot='resolution', controller='you'),
        copy=ref('duplicate'),
    )
    return create, copy


def test_folded_copy_is_evidenced_only_by_the_named_creation() -> None:
    from dataclasses import replace

    from pipeline.transforms.strategy.movement_evidence import library_movement

    text = '{T}: Populate.'
    doc = packet(activation(*_selection_copy()))
    report = compile_card(doc, [text], card('Source', 'Artifact', text), 0)
    assert not report.gaps and not report.diagnostics
    assert library_movement(doc.abilities[0], compilation=report) is False
    stripped = [e for e in report.abilities if e.result_index != 0]
    assert library_movement(doc.abilities[0], compilation=replace(report, abilities=stripped)) is None


@pytest.mark.parametrize('damage', ['misplaced', 'swapped', 'orphaned', 'output', 'production', 'route', 'rule'])
def test_withdrawing_folded_evidence_withholds_split_second_approval(monkeypatch, damage):
    from dataclasses import replace

    from pipeline.transforms.strategy import movement_evidence as movement

    text, action = _mana_replacement()
    if damage == 'rule':
        text = '{T}: Add {G}. Populate.'
        action = activation(GREEN, *_selection_copy())

    classify = movement.activation_movement

    def withdraw(owner, edges, lines, gaps):
        tap, first, second = edges
        if damage == 'rule':
            second = replace(second, rule=None)
        elif damage == 'misplaced':
            tap = replace(tap, replacement=first.replacement)
            first = replace(first, replacement=None)
        elif damage == 'swapped':
            first, second = (
                replace(first, replacement=second.replacement),
                replace(second, replacement=first.replacement),
            )
        elif damage == 'orphaned':
            group = (tap.key, 2)
            first = replace(first, replacement=replace(first.replacement, source=tap.key, group=group))
            second = replace(second, replacement=replace(second.replacement, source=tap.key, group=group))
        elif damage == 'route':
            second = replace(second, route_index=99)
        elif damage == 'production':
            second = replace(second, production=None)
        else:
            second = replace(second, output=None)
        return classify(owner, [tap, first, second], lines, gaps)

    ports = 1 if damage == 'rule' else 2
    with monkeypatch.context() as altered:
        altered.setattr(movement, 'activation_movement', withdraw)
        _check_activation(_under_split_second(text, action), 1, None, ports)
    _check_activation(_under_split_second(text, action), 1, True, ports)


def test_one_graveyard_exit_has_both_observations_for_either_declaration() -> None:
    from pipeline.transforms.strategy.benchmark_continuity import snapshot
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import spell

    holder = card('Exit', 'Sorcery', 'Exile target card from a graveyard.')
    target = named('pick', targeting=True, eligible=dict(OBJ, controller='either', zone='graveyard', token=False))
    explicit = effect(event='recursion-from-graveyard', subject=ref('pick'), destination='exile', tapped=None)
    direct = effect(event='card-exiled', subject=ref('pick'))
    snapshots = []
    for result in (explicit, direct, explicit):
        graph = deck((holder, packet(spell([target], result))))
        assert not graph.gaps
        (exit_edge,) = graph.select(Selector(0, 'recursion-from-graveyard'))
        assert exit_edge.output and exit_edge.output.destination == 'exile'
        assert [(edge is exit_edge, port.origin) for edge, port in graph.supplies if port.event == 'card-exiled'] == [
            (True, 'graveyard')
        ]
        snapshots.append(snapshot(graph.traverse()))
    assert snapshots[0] == snapshots[1] == snapshots[2]


@pytest.mark.parametrize('zone', ['library', 'hand', None])
def test_exile_alone_does_not_establish_a_graveyard_origin(zone: str | None) -> None:
    subject = dict(OBJ, zone=zone, token=False)
    exile = effect(event='card-exiled', subject=subject)
    graph = deck((card('Exit', 'Artifact', '{T}: Add {G}. Exile a card.'), packet(activation(GREEN, exile))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'card-exiled'))
    assert edge.output and edge.output.origin == zone
    assert not graph.select(Selector(0, 'recursion-from-graveyard'))


@pytest.mark.parametrize('explicit', [True, False])
def test_neither_spelling_of_exile_can_reverse_a_printed_hand_return(explicit):
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import spell

    target = named('pick', targeting=True, eligible=dict(OBJ, controller='you', zone='graveyard', token=False))
    move = effect(event='card-exiled', subject=ref('pick'))
    if explicit:
        move.update(event='recursion-from-graveyard', destination='exile', tapped=None)
    for verb, accepted in [('Exile', True), ('Return', False), ('Exile', True)]:
        destination = '' if accepted else ' to your hand'
        source = card('Recover', 'Instant', f'{verb} target creature card from your graveyard{destination}.')
        graph = deck((source, packet(spell([target], move))))
        assert bool(graph.gaps) is not accepted
        assert bool(graph.select(Selector(0, 'card-exiled'))) is accepted


def test_a_known_departure_zone_restricts_the_bound_card_even_if_the_slot_omits_it():
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import spell

    target = named('pick', targeting=True, eligible=dict(OBJ, controller='either', token=False))
    move = effect(event='recursion-from-graveyard', subject=ref('pick'), destination='exile', tapped=None)
    source = card('Exile', 'Sorcery', 'Exile target card from a graveyard.')
    graph = deck((source, packet(spell([target], move))), (card('Piece', 'Creature'), packet()))
    assert not graph.gaps
    (exit_edge,) = graph.select(Selector(0, 'card-exiled'))
    for zone, ok in [('graveyard', True), ('hand', False), (None, None), ('graveyard', True)]:
        member = Member('item', 'object', 1, zone=zone, owner='Ada', token=False)
        selected = graph.participants(exit_edge, {'pick': (member,)}, actor='Ada', uses={(0, 'subject'): ('item',)})
        assert selected.possible is ok


def test_two_issued_reducers_are_distinct_even_when_their_text_is_identical():
    """Exercise the canonical replacement declaration independently of the legacy fixture."""
    from dataclasses import replace

    from pipeline.transforms.strategy.replacement_rules import apply_pending
    from pipeline.transforms.strategy.tests.test_pending_replacement import proposed

    claim = {'kind': 'pending', 'clause': VIZIER, 'match': BATCH, 'disposition': MINUS}
    row = (
        card('Vizier of Remedies', 'Creature — Human Cleric', VIZIER),
        packet(dict(STATIC, effects=[effect(replace=claim)])),
    )
    graph = deck(row, row)
    assert not graph.gaps
    first, second = graph.modifiers
    for applications, expected in [([first], 2), ([first, second], 1), ([second, first], 1), ([first], 2)]:
        result = apply_pending(None, proposed(3), applications)
        assert result.observed and result.observed.facts['amount'] == expected
    assert apply_pending(None, proposed(3), [first, replace(first)]).status == 'rejected'


@pytest.mark.parametrize('tapped', [None, True])
def test_only_the_found_card_can_enter_even_without_an_x_cost(tapped):
    from dataclasses import replace

    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation

    player = {'kind': 'player', 'player': 'you', 'guards': []}
    found = dict(OBJ, fragment='t:forest', zone='library', destination='battlefield', token=False, controller='you')
    search = effect(
        event='search-library',
        subject=player,
        result_id='search',
        found=found,
        library_owner=player,
        maximum=1,
        optional=False,
    )
    enter = effect(event='land-enters-battlefield', subject=ref('search', 'found'), optional=False, tapped=tapped)
    shuffle = effect(event='library-shuffled', subject=player, optional=False)
    action = dict(STATIC, kind='spell', additional=None, participants=[], effects=[search, enter, shuffle])
    name, text = ("Nature's Lore", 'a Forest card')
    if tapped:
        name, text = ('Into the North', 'a snow land card')
        search['found'] = dict(found, fragment='t:snow t:land')
    line = f'Search your library for {text}, put it onto the battlefield{" tapped" if tapped else ""}, then shuffle.'
    graph = deck((card(name, 'Sorcery', line), packet(action)))
    assert not graph.gaps
    (find,) = graph.select(Selector(0, 'search-library'))
    (put,) = graph.select(Selector(0, 'land-enters-battlefield'))
    (mix,) = graph.select(Selector(0, 'library-shuffled'))
    faces = {k: {'type_line': 'Basic Snow Land — Forest'} for k in ('A', 'B')}
    facts = {
        'actor': 'you',
        'object': 'A',
        'origin': 'library',
        'object_owner': 'you',
        'cast_id': 'one',
        'token': False,
    }
    ok, witness = graph.bind_pending(find, Observation('search-library', facts, faces, faces))
    assert ok is True and witness.selection
    fields = dict(facts, object_controller='you', destination='battlefield', tapped=bool(tapped))
    arrival = Observation('land-enters-battlefield', fields, faces, faces, selection=witness.selection)
    assert graph.bind_pending(put, arrival)[0] is True
    for change in (
        {'object': 'B'},
        {'cast_id': 'two'},
        {'tapped': not tapped},
        {'played': True},
        {'object_controller': 'opponent'},
    ):
        assert graph.bind_pending(put, replace(arrival, facts={**fields, **change}))[0] is False
    assert graph.bind_pending(put, replace(arrival, selection=None))[0] is None
    assert graph.bind_pending(put, arrival)[0] is True
    payment = CastPaymentTotal('one', '0', 'you', 2)
    proposal = Observation(
        'library-shuffled',
        {'cast_id': 'one', 'caster': 'you', 'actor': 'you', 'object': 'you'},
        {},
        cast_payment=payment,
    )
    assert graph.bind_pending(mix, proposal)[0] is True
    assert graph.bind_pending(mix, replace(proposal, cast_payment=replace(payment, cast_id='other')))[0] is False
