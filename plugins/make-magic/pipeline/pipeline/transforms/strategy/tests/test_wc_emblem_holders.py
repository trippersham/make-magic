"""One emblem issuer can supply several independent command-zone objects."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.command_holders import CommandObservation
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical command operations')


def ultimate(variable):
    """Use the printed loyalty abilities from two Chandras with different damage suppliers."""
    if variable:
        name = 'Chandra, Dressed to Kill'
        before = 'Exile the top five cards of your library. You may cast red spells from among them this turn. '
        clause = (
            'Whenever you cast a red spell, this emblem deals X damage to any target, '
            'where X is the amount of mana spent to cast that spell.'
        )
    else:
        name = 'Chandra, Torch of Defiance'
        before = ''
        clause = 'Whenever you cast a spell, this emblem deals 5 damage to any target.'
    source = card(name, 'Legendary Planeswalker — Chandra', f'\u22127: {before}You get an emblem with "{clause}"')
    rule = {'kind': 'emblem', 'clause': 'You get an emblem', 'zone': 'command', 'owner': 'you', 'controller': 'you'}
    maker = activate(dict(BASE, loyalty=-7), effect(operation=rule, result_id='mark'))
    maker['id'] = 'ultimate'
    if variable:
        slot = named(
            'top',
            count={'kind': 'library', 'owner': 'you', 'top': 5},
            eligible=dict(OBJ, zone='library', destination='exile', token=False),
        )
        maker['participants'] = [slot]
        maker['effects'].insert(0, effect(event='card-exiled', subject=ref('top'), result_id='five'))
    permanent = dict(
        OBJ, zone='battlefield', controller='either', fragment='(t:creature or t:planeswalker or t:battle)'
    )
    player = {'kind': 'player', 'player': 'either', 'guards': []}
    target = named('victim', targeting=True, eligible={'one_of': {'player': player, 'permanent': permanent}})
    amount = {'from': 'trigger', 'property': 'mana-spent'} if variable else 5
    hit = effect(event='damage-dealt', amount=amount, source=ref('mark'), recipient=ref('victim'))
    child = dict(
        ACTION,
        kind='triggered',
        occurrence=2,
        created_by=ref('ultimate', 'action'),
        source_clause=clause,
        participants=[target],
        missing_trigger=None,
        triggers=[trigger('spell-cast', fragment='c:r' if variable else '')],
        effects=[hit],
    )
    return source, packet(maker, child)


@pytest.fixture
def board(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(ultimate(True), ultimate(False))
    assert not graph.gaps, graph.gaps
    return graph


def emblem(identity):
    return Member(identity, 'object', controller='A', owner='A', zone='command')


def proposal(graph, position=0):
    (hit,) = graph.select(Selector(position, 'damage-dealt', subject='player'))
    (issuer,) = (p for p in graph.provisions if p.position == position and p.rule.kind == 'emblem')
    cast = Observation(
        'spell-cast',
        {'actor': 'you', 'object': 'bolt', 'cast_id': 'cast', 'caster': 'A', 'origin': 'hand'},
        {'bolt': card('Lightning Bolt', 'Instant', 'Lightning Bolt deals 3 damage to any target.', colors=['R'])},
        action=hit.source_id,
        cast_payment=CastPaymentTotal('cast', 'bolt', 'A', 1),
    )
    selection = ParticipantEvidence(hit, {'victim': (Member('B', 'player'),)}, {}, 'A')
    facts = {
        'object': 'B',
        'victim_type': 'player',
        'actor': 'opponent',
        'dealer_controller': 'you',
        'combat': False,
        'source': 'second',
        'dealer': 'second',
        'stack_identity': 'ability',
    }
    return hit, CommandObservation(
        'damage-dealt',
        facts,
        {},
        action=hit.source_id,
        cause=hit.source_id,
        trigger=cast,
        participants=selection,
        issuer=issuer,
        holder=emblem('second'),
        others=(emblem('first'),),
    )


@pytest.mark.parametrize(('position', 'amount'), [(0, 1), (1, 5)])
def test_current_holder_owns_both_source_and_dealer(board, position, amount):
    edge, use = proposal(board, position)

    def check(test, expected):
        if position == 0:
            proof = board.trigger_quantity(edge, test.trigger, test)
            assert proof.possible is expected
            assert proof.amount == (amount if expected else None)
        result = board.replace_pending(edge, test, ())
        assert result.permitted is expected
        if expected:
            assert result.observed and result.observed.completed
            assert result.observed.producer_key == edge.key
            assert result.observed.facts['amount'] == amount
            assert result.observed.facts['source'] == result.observed.facts['dealer'] == test.holder.identity

    check(use, True)
    other = replace(use, holder=emblem('first'), others=(emblem('second'),))
    check(replace(other, facts=dict(use.facts, source='first', dealer='first')), True)
    for wrong in ({'source': 'first'}, {'dealer': 'first'}, {'source': 'first', 'dealer': 'first'}):
        check(replace(use, facts=use.facts | wrong), False)
    check(replace(use, others=(emblem('second'),)), False)
    check(replace(use, others=(emblem('first'), emblem('first'))), False)
    check(replace(use, others=(emblem(None),)), None)
    check(replace(use, facts=dict(use.facts, dealer=None)), None)
    check(replace(use, facts=dict(use.facts, source=None)), None)
    check(replace(use, facts=dict(use.facts, dealer_controller='opponent')), False)
    check(replace(use, facts=dict(use.facts, dealer_controller_id='another')), False)
    sibling, peer = proposal(board, 1 - position)
    assert use.trigger
    check(replace(use, trigger=replace(use.trigger, action=sibling.source_id)), False)
    check(replace(use, trigger=None), None)
    if position == 0:
        assert use.trigger.cast_payment
        wrong = replace(use.trigger.cast_payment, cast_id='unrelated')
        check(replace(use, trigger=replace(use.trigger, cast_payment=wrong)), False)
        check(replace(use, trigger=replace(use.trigger, cast_payment=None)), None)
    for alias in ('0', sibling.object_id, 'bolt', 'ability', 'A', 'B'):
        check(replace(use, holder=emblem(alias), facts=dict(use.facts, source=alias, dealer=alias)), False)
    check(replace(use, holder=emblem(None)), None)
    check(replace(use, holder=replace(use.holder, zone='battlefield')), False)
    check(replace(use, holder=replace(use.holder, controller='B')), False)
    check(replace(use, holder=replace(use.holder, owner='B')), False)
    check(replace(use, holder=replace(use.holder, owner=None)), None)
    check(replace(use, issuer=None), None)
    check(replace(use, issuer=peer.issuer), False)
    check(use, True)


def test_losing_the_exact_supplier_leaves_the_other_ultimate_independent(board):
    edge, use = proposal(board)
    other, other_use = proposal(board, 1)
    assert use.issuer
    removed = replace(board, abilities=tuple(a for a in board.abilities if a is not use.issuer.edge))
    for graph, expected in ((board, True), (removed, None), (board, True)):
        assert graph.trigger_quantity(edge, use.trigger, use).possible is expected
        assert graph.replace_pending(edge, use, ()).permitted is expected
        assert graph.replace_pending(other, other_use, ()).permitted is True


def test_same_citation_on_another_graph_cannot_issue_this_holder(board):
    edge, use = proposal(board)
    _, foreign = proposal(deck(ultimate(True), ultimate(False)))
    assert use.issuer
    assert board.trigger_quantity(edge, use.trigger, use).possible is True
    for issuer in (foreign.issuer, replace(use.issuer, line=2)):
        offered = replace(use, issuer=issuer)
        assert board.trigger_quantity(edge, use.trigger, offered).possible is False
        assert board.replace_pending(edge, offered, ()).permitted is False
    assert board.trigger_quantity(edge, use.trigger, use).possible is True


def test_matching_strings_alone_cannot_create_another_holder(board):
    edge, use = proposal(board)
    for name, expected in ((edge.object_id, True), ('second', False), (edge.object_id, True)):
        plain = Observation(
            use.event,
            dict(use.facts, source=name, dealer=name),
            use.objects,
            action=use.action,
            cause=use.cause,
            trigger=use.trigger,
            participants=use.participants,
        )
        assert board.trigger_quantity(edge, use.trigger, plain).possible is expected
        assert board.replace_pending(edge, plain, ()).permitted is expected
