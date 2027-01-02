"""A replacement cannot certify the effect of an action whose price is prohibited."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    OBJ,
    archived_packet,
    card,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_components import PRICE, UNTAP, druid
from pipeline.transforms.strategy.tests.test_pending_replacement import (
    BAN,
    BATCH,
    MINUS,
    VIZIER,
    modifier,
    prohibitions,
    static,
)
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
    tap = graph.payment_components[0]
    assert graph.replace_pending(tap, Observation('became-tapped', facts, move.objects), [body_ban]).permitted is True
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


@pytest.mark.parametrize('zone', ['graveyard', 'exile'])
@pytest.mark.parametrize('event', ['counter-placed', 'untap'])
def test_counter_price_cannot_use_a_conflicting_recipient_zone(monkeypatch, zone, event):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card('Devoted Druid', 'Creature — Elf Druid', f'{PRICE}: Untap this creature.')
    cost = dict(BASE, events=[PUT])
    graph = deck((source, archived_packet(dict(ACT, cost=cost, effects=[UNTAP]))), prohibitions())
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    facts = {'object': edge.object_id, 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    pending = Observation(event, facts, {edge.object_id: dict(source, zone=zone)})
    result = graph.replace_pending(edge, pending, graph.modifiers)
    assert result.status in ('prohibited', 'rejected') and result.observed is None


def test_prohibited_component_blocks_the_same_activations_tap_and_draw(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'Put a charge counter on this artifact, Tap an untapped artifact you control, {T}: Draw a card.'
    source = card('Engine', 'Artifact', text)
    selected = dict(OBJ, zone='battlefield', controller='you', fragment='t:artifact')
    events = [dict(PUT, counter_kind='charge'), dict(TAP, subject=selected, symbol=None, quantity=1), TAP]
    cost = dict(BASE, events=events)
    engine = archived_packet(dict(ACT, moves_library=True, cost=cost, effects=[DRAW]))
    text = "Counters can't be put on creatures."
    match = trigger('counter-placed', actor='either', fragment='t:creature')['match']
    creatures = card('Creatures', 'Enchantment', text), archived_packet(static(text, match, BAN))
    line = "Artifacts can't be tapped."
    match = trigger('became-tapped', actor='either', fragment='t:artifact')['match']
    taps = card('Taps', 'Enchantment', line), archived_packet(static(line, match, BAN))
    graph = deck((source, engine), prohibitions(), watcher('became-tapped'), creatures, taps)
    assert not graph.gaps
    _, _, tap = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (listen,) = graph.select(Selector(2, 'draw-a-card'))
    objects = {tap.object_id: source}
    facts = {
        'object': tap.object_id,
        'actor': 'you',
        'origin': 'battlefield',
        'object_controller': 'you',
        'tapped': False,
    }
    proposal = Observation('became-tapped', facts, objects)
    reward = Observation('draw-a-card', {'object': 'you', 'actor': 'you'}, objects)
    _, ban, creatures_only, tap_ban = graph.modifiers
    for rules, expected in [([], True), ([creatures_only], True), ([ban], False)]:
        assert graph.replace_pending(draw, reward, rules).permitted is expected
        result = graph.replace_pending(tap, proposal, rules)
        assert graph.matches_outcome(listen, result) is expected
        assert result.permitted is expected and (result.observed is not None) is expected
    # The symbol itself is prohibited even without evidence about the selected tap.
    assert graph.replace_pending(tap, proposal, [tap_ban]).status == 'prohibited'
    missing = Observation('became-tapped', facts, {tap.object_id: {}})
    unknown = graph.replace_pending(tap, missing, [ban])
    assert unknown.permitted is None and unknown.observed is None
    assert graph.matches_outcome(listen, unknown) is None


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
