"""A replacement cannot certify the effect of an action whose price is prohibited."""

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_payment_components import druid
from pipeline.transforms.strategy.tests.test_pending_replacement import BATCH, MINUS, VIZIER, modifier, prohibitions
from pipeline.transforms.strategy.token_rules import Cost


def test_effect_checks_its_own_proposed_price_before_certifying_a_receipt(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = druid(Cost(put_counter='-1/-1', put_count=1), modifier('Vizier', VIZIER, BATCH, MINUS), prohibitions())
    assert not graph.gaps
    _, _, placed, untap = graph.abilities[:4]
    vizier, player_ban, body_ban = graph.modifiers
    facts = {'object': placed.object_id, 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    move = Observation('untap', facts, {placed.object_id: graph.cards[0]})
    cost = Observation('counter-placed', facts, move.objects)
    for modifiers in ([body_ban], [vizier, body_ban], [body_ban, vizier]):
        assert graph.replace_pending(placed, cost, modifiers).permitted is False
        forbidden = graph.replace_pending(untap, move, modifiers)
        assert forbidden.permitted is False and forbidden.observed is None
        assert forbidden.status == 'prohibited'
    legal = graph.replace_pending(placed, cost, [vizier])
    assert legal.permitted is True and legal.observed is None
    for modifiers in ([], [player_ban], [vizier]):
        effect = graph.replace_pending(untap, move, modifiers)
        assert effect.permitted is True and effect.observed and effect.observed.completed


def test_equivalent_controller_guard_is_an_executable_constraint(monkeypatch):
    from pipeline.transforms.strategy.tests.test_named_counters import guard

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    controlled = {**BATCH, 'actor': 'either', 'guards': [*BATCH['guards'], guard('event.controller == "you"')]}
    for side in ('you', 'opponent'):
        match = {**controlled, 'guards': [*BATCH['guards'], guard(f'event.controller == "{side}"')]}
        graph = druid(Cost(put_counter='-1/-1', put_count=1), modifier('Vizier', VIZIER, match, MINUS))
        if side == 'opponent':
            assert graph.gaps
            continue
        assert not graph.gaps
        placement = graph.payments[1]
        facts = {'object': placement.object_id, 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
        proposal = Observation('counter-placed', facts, {placement.object_id: graph.cards[0]})
        outcome = graph.replace_pending(placement, proposal, graph.modifiers)
        assert outcome.status == 'modified' and outcome.observed is None
