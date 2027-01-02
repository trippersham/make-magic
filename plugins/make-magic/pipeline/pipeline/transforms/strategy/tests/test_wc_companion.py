"""CR 103.2b and 116.2g keep deck eligibility, choice and transfer independent."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.companion_rules import Companion, SpecialAction
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.regulations import Activate
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast
from pipeline.transforms.strategy.token_rules import Cost

CLAUSE = 'Companion — Each permanent card in your starting deck has mana value 2 or less.'
LINE = (
    CLAUSE + ' (If this card is your chosen companion, you may put it into your hand '
    'from outside the game for {3} as a sorcery.)'
)
EACH = {'kind': 'each', 'fragment': 't:permanent', 'condition': 'mana_value <= 2'}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def printed(condition=EACH, *, clause=CLAUSE, line=LINE):
    citation = dict(BASE, keyword=KeywordUse(name='companion', clause=clause).model_dump())
    if condition is not None:
        citation['keyword']['starting_deck'] = condition
    sibling = dict(BASE, line=2, keyword=KeywordUse(name='lifelink', clause='Lifelink').model_dump())
    return card('Candidate', 'Creature', line + '\nLifelink'), packet(keywords=[citation, sibling])


def test_missing_condition_keeps_citation_and_sibling_without_supplying_a_route():
    graph = deck(printed(None))
    assert graph.gaps
    assert graph.traverse().with_property('lifelink')
    assert graph.traverse().with_property('companion')
    assert not graph.discover_regulations()


def test_cited_keyword_supplies_one_regulation_without_a_cast_or_activation():
    graph = deck(printed())
    assert not graph.gaps
    (edge,) = graph.traverse().with_property('companion')
    assert (edge.line, edge.keyword_rule, edge.source_clause) == (1, 'companion', CLAUSE)
    (rule,) = graph.discover_regulations(source=edge)
    assert rule.edge is edge
    assert not (edge.output or edge.activation or edge.requires or edge.trigger)


def roster(*, condition=EACH, value: int | None = 2, kind='Legendary Creature', complete=True):
    cards = [('Small', 'Artifact', 2), ('Large', 'Sorcery', 6), ('Leader', kind, value), ('Spare', 'Artifact', 4)]
    members = []
    pairs = [printed(condition)]
    for position, ((name, types, mv), zone) in enumerate(
        zip(cards, ('library', 'library', 'command', 'sideboard'), strict=True), 1
    ):
        pairs.append((dict(card(name, types), cmc=mv), packet()))
        members.append(Member(str(position), 'object', position, owner='Ada', zone=zone))
    graph = deck(*pairs)
    assert not graph.gaps
    (rule,) = graph.discover_regulations()
    assert isinstance(rule, Companion)
    return graph, rule, CandidatePool(tuple(members), complete)


OUTSIDE = Member('0', 'object', 0, owner='Ada', zone='outside')


@pytest.mark.parametrize('kind', ['Creature', 'Artifact', 'Enchantment', 'Land', 'Planeswalker', 'Battle'])
def test_every_starting_permanent_includes_commander_but_not_sideboard(kind):
    for value, expected in [(2, True), (3, False), (None, None), (0, True)]:
        graph, rule, pool = roster(kind=kind, value=value)
        assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=0) is expected


def test_completeness_does_not_override_a_known_violation_or_fill_a_missing_value():
    graph, rule, pool = roster(complete=False)
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=0) is None
    assert rule.reveal(graph, 'Ada', OUTSIDE, replace(pool, complete=True), prior=0) is True
    *rest, spare = pool.members
    for zone in ('command', 'library'):
        wrong = replace(pool, members=(*rest, replace(spare, zone=zone)))
        assert rule.reveal(graph, 'Ada', OUTSIDE, wrong, prior=0) is False
    assert rule.reveal(graph, 'Ada', OUTSIDE, None, prior=0) is None
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=0) is None


def test_one_owned_outside_card_per_player_and_no_borrowed_deck_or_holder():
    graph, rule, pool = roster()
    for changes, expected in [
        ({'owner': 'Ben'}, False),
        ({'owner': None}, None),
        ({'zone': 'hand'}, False),
        ({'zone': None}, None),
        ({'identity': '1'}, False),
        ({'position': 1}, False),
        ({'token': True}, False),
        ({}, True),
    ]:
        assert rule.reveal(graph, 'Ada', replace(OUTSIDE, **changes), pool, prior=0) is expected
    assert rule.reveal(graph, 'Ben', replace(OUTSIDE, owner='Ben'), pool, prior=0) is False
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=1) is False
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool) is None
    other, _, _ = roster()
    with pytest.raises(ValueError):
        rule.reveal(other, 'Ada', OUTSIDE, pool, prior=0)


@pytest.mark.parametrize(
    'condition, expected',
    [
        (dict(EACH, condition='mana_value < 2'), False),
        (dict(EACH, condition='2 >= mana_value'), True),
        (dict(EACH, fragment='t:sorcery'), False),
        (EACH, True),
    ],
)
def test_rule_uses_the_authored_selector_and_cel(condition, expected):
    graph, rule, pool = roster(condition=condition)
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=0) is expected


@pytest.mark.parametrize(
    'change',
    [
        {'condition': dict(EACH, condition='true || actor == controller')},
        {'condition': dict(EACH, condition='mana_value')},
        {'condition': dict(EACH, fragment='t:impossible-type')},
        {'clause': CLAUSE.replace('2', '3')},
        {'line': 'Flying (' + CLAUSE + ')'},
    ],
)
def test_bad_field_or_receipt_has_a_local_gap_and_no_authority(change):
    graph = deck(printed(**change))
    assert [gap.lines for gap in graph.gaps] == [(1,)]
    assert graph.traverse().with_property('lifelink')
    assert not graph.discover_regulations()


def proposal(**changes):
    fields = {
        'kind': 'companion',
        'actor': 'Ada',
        'subject': '0',
        'origin': 'outside',
        'turn_player': 'Ada',
        'priority_player': 'Ada',
        'main_phase': True,
        'empty_stack': True,
    }
    return SpecialAction(**(fields | changes))


def test_chosen_holder_and_payment_go_to_that_players_hand_without_using_stack():
    graph = deck(printed(), printed())
    first, second = graph.traverse().with_property('companion')
    action = proposal()
    (rule,) = graph.discover_regulations(action)
    assert isinstance(rule, Companion)
    assert rule.edge is first and graph.discover_regulations(source=first) == (rule,)
    assert not graph.discover_regulations(action, source=second)
    assert not graph.discover_regulations(cast())
    assert not graph.discover_regulations(Activate(kind='activate', actor='Ada', subject='0', mana_ability=False))
    other = proposal(subject=second.object_id)
    (other_rule,) = graph.discover_regulations(other)
    assert isinstance(other_rule, Companion)
    assert other_rule.edge is second
    with pytest.raises(ValueError):
        rule.bind(graph, other, chosen=OUTSIDE, prior=0)
    assert other_rule.bind(graph, other, chosen=OUTSIDE, prior=0).permitted is False
    with pytest.raises(ValueError):
        rule.bind(deck(printed()), action, chosen=OUTSIDE, prior=0)

    for payment, paid in [
        (None, None),
        ((proposal(), Cost(mana='{3}')), False),
        ((action, Cost(mana='{2}')), False),
        ((action, Cost(mana='{3}')), True),
    ]:
        result = rule.bind(graph, action, chosen=OUTSIDE, prior=0, payment=payment)
        assert result.permitted is True and result.paid is paid and result.moved is paid
        assert result.hand == (replace(OUTSIDE, zone='hand') if paid else None)
        assert rule.cost == Cost(mana='{3}') and not rule.uses_stack


@pytest.mark.parametrize(
    'changes, chosen, prior, expected',
    [
        ({}, None, 0, None),
        ({}, replace(OUTSIDE, owner='Ben'), 0, False),
        ({}, replace(OUTSIDE, identity='1'), 0, False),
        ({'actor': 'Ben', 'turn_player': 'Ben', 'priority_player': 'Ben'}, OUTSIDE, 0, False),
        ({'origin': 'exile'}, OUTSIDE, 0, False),
        ({'origin': None}, OUTSIDE, 0, None),
        ({'empty_stack': False}, OUTSIDE, 0, False),
        ({'main_phase': False}, OUTSIDE, 0, False),
        ({'priority_player': 'Ben'}, OUTSIDE, 0, False),
        ({'turn_player': 'Ben'}, OUTSIDE, 0, False),
        ({'turn_player': None}, OUTSIDE, 0, None),
        ({'priority_player': None}, OUTSIDE, 0, None),
        ({'empty_stack': False}, None, None, False),
        ({}, OUTSIDE, 1, False),
        ({}, OUTSIDE, None, None),
        ({}, OUTSIDE, 0, True),
    ],
)
def test_special_action_needs_its_own_evidence(changes, chosen, prior, expected):
    graph, rule, pool = roster()
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=0) is True
    action = proposal(**changes)
    result = rule.bind(graph, action, chosen=chosen, prior=prior, payment=(action, Cost(mana='{3}')))
    assert result.permitted is expected and result.moved is expected
    assert result.hand == (replace(OUTSIDE, zone='hand') if expected else None)


def test_sideboard_can_be_omitted_and_a_missing_partition_cannot_exclude_a_card():
    graph, rule, pool = roster()
    *starting, spare = pool.members
    without_sideboard = replace(pool, members=tuple(starting))
    assert rule.reveal(graph, 'Ada', OUTSIDE, without_sideboard, prior=0) is True
    uncertain = replace(pool, members=(*starting, replace(spare, zone=None)))
    assert rule.reveal(graph, 'Ada', OUTSIDE, uncertain, prior=0) is None
    assert rule.reveal(graph, 'Ada', OUTSIDE, pool, prior=0) is True


def test_decoy_cannot_supply_missing_characteristics_or_a_different_starting_card():
    graph, rule, pool = roster(value=None)
    small, spell, leader, spare = pool.members
    for changes, expected in [
        ({'facts': {'mana_value': 1}, 'resolution': {'cmc': 1}}, None),
        ({'position': small.position}, False),
        ({'position': None}, None),
    ]:
        altered = replace(pool, members=(small, spell, replace(leader, **changes), spare))
        assert rule.reveal(graph, 'Ada', OUTSIDE, altered, prior=0) is expected


def test_extra_field_and_nonuniversal_deck_scope_cannot_enter_the_contract():
    for condition in (dict(EACH, actor='Ada'), dict(EACH, kind='any')):
        with pytest.raises(ValidationError) as failure:
            printed(condition)
        assert any(error['loc'][-1] in ('actor', 'kind') for error in failure.value.errors())


def test_only_a_companion_property_can_supply_the_condition():
    other = KeywordUse(name='lifelink', clause='Lifelink').model_dump()
    with pytest.raises(ValidationError):
        packet(keywords=[dict(BASE, keyword=dict(other, starting_deck=EACH))])


@pytest.mark.parametrize(
    'action', [cast(subject='0'), Activate(kind='activate', actor='Ada', subject='0', mana_ability=False)]
)
def test_another_operation_cannot_bind_the_special_action_even_on_the_same_holder(action):
    graph, rule, _ = roster()
    with pytest.raises(ValueError):
        rule.bind(graph, action, chosen=OUTSIDE, prior=0)


def test_transfer_keeps_the_exact_proposal_and_printed_source():
    graph, rule, _ = roster()
    action = proposal()
    result = rule.bind(graph, action, chosen=OUTSIDE, prior=0, payment=(action, Cost(mana='{3}')))
    assert result.moved is True
    assert result.regulation.edge is rule.edge and result.action is action
