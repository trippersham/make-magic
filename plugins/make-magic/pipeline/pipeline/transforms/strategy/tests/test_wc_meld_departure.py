"""One printed exile instruction precedes meld. One permanent can later leave as two cards."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import meld_rules as meld
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests import test_meld as angels
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import record

EXILE = 'card-exiled'
RATS = ('Graf Rats', 'Midnight Scavengers', 'Chittering Host')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def setup(rats=False):
    """Use the cited Oracle clauses and reciprocal links. Omit unrelated abilities."""
    first, second, face = angels.catalog()
    action = angels.instruction()
    step = 'end-step'
    if rats:
        front, other, back = RATS
        step = 'beginning-of-combat'
        condition = f'if you both own and control this creature and a creature named {other}'
        clause = f'meld them into {back}.'
        action['conditions'] = [condition]
        action['targets'][0]['eligible']['fragment'] = f't:creature !"{other}"'
        action['triggers'][0]['step'] = step
        action['effects'][2]['provision']['clause'] = clause
        text = f'At the beginning of combat on your turn, {condition}, exile them, then {clause}'
        first = dict(first, **card(front, 'Creature — Rat', text))
        second = dict(second, **card(other, 'Creature — Human Rogue'))
        face = dict(face, **card(back, 'Creature — Eldrazi Horror', 'Haste'))
        for row in (first, second, face):
            for part, name in zip(row['all_parts'], RATS, strict=True):
                part['name'] = name
    exile = dict(RESULT, event=EXILE, subject=ref('victim'), optional=False)
    spell = dict(SPELL, targets=[named('victim', targeting=True)], effects=[exile])
    graph = deck(
        (first, archived_packet(action)),
        (card('Final Death', 'Instant', 'Exile target creature.'), archived_packet(spell)),
        (second, packet()),
    )
    assert not graph.gaps
    (bound,) = graph.provisions
    left, right = graph.select(Selector(0, EXILE))

    def member(i):
        return Member(str(i), 'object', i, 'you', 'you', 'battlefield', False, resolution=graph.cards[i])

    def moved(edge, obj):
        after = replace(obj, identity='exiled-' + obj.identity, zone='exile', controller=None, resolution=None)
        return meld.Exile(edge, 'join', obj.identity, after, True)

    pair = meld.Pair(member(0), member(2))
    facts = meld.MeldFacts('you', 'join', step, 'you', pair, pair, moved(left, pair.source), moved(right, pair.partner))
    inputs: dict = {'catalog': (first, second, face), 'records': {face['oracle_id']: record(face, packet())}}
    return graph, bound, facts, inputs


@pytest.mark.parametrize('rats', [False, True])
def test_one_exile_command_depends_on_recheck_before_either_receipt(rats):
    graph, bound, facts, inputs = setup(rats)
    pair = facts.resolution
    assert pair and facts.partner_exile

    def check(**updates):
        return meld.resolve_meld(graph, bound, replace(facts, **updates), **inputs)

    left, right = graph.select(Selector(0, EXILE))
    both = ((left, pair.source), (right, pair.partner))
    assert check().exile_batch == both
    assert check(resolution=replace(pair, source=replace(pair.source, controller='opponent'))).exile_batch == ()
    assert check(resolution=replace(pair, partner=replace(pair.partner, zone='hand'))).exile_batch == ()
    assert check(trigger=None).exile_batch is None
    assert check(action=None).exile_batch is None
    assert check(resolution=None).exile_batch is None
    # One proposed instruction remains even when the second receipt is absent or belongs to another action.
    missing = check(source_exile=None, partner_exile=None)
    assert missing.exile_batch == both and missing.exiles == (None, None) and missing.entry is None
    foreign = check(partner_exile=replace(facts.partner_exile, action='other'))
    assert foreign.exile_batch == both and foreign.exiles == (True, False) and foreign.entry is None
    restored = check()
    assert restored.exile_batch == both and restored.entry
    assert restored.graph.dependencies(restored.entry) == graph.select(Selector(0, EXILE))


def departure(graph, target):
    (producer,) = graph.select(Selector(1, EXILE))
    evidence = ParticipantEvidence(producer, {'victim': (target,)}, {}, 'you')
    facts = {
        'object': target.identity,
        'object_controller': 'you',
        'actor': 'you',
        'origin': 'battlefield',
        'destination': 'exile',
        'token': False,
        'source': '1',
    }
    return producer, Observation(EXILE, facts, {target.identity: target.resolution}, participants=evidence)


@pytest.mark.parametrize('rats', [False, True])
def test_exile_one_holder_follows_both_physical_fronts_only_on_its_own_departure(rats):
    graph, bound, facts, inputs = setup(rats)
    joined = meld.resolve_meld(graph, bound, facts, **inputs)
    view = joined.graph
    assert joined.entry and facts.resolution
    who = f'linked:{joined.entry.key}'
    victim = Member(who, 'object', None, 'you', 'you', 'battlefield', False, resolution=inputs['catalog'][2])
    producer, pending = departure(view, victim)

    def cards(proposal=pending):
        return meld.exiled_cards(view, producer, proposal, ())

    assert cards() == {0, 2}
    for front in (facts.resolution.source, facts.resolution.partner):
        assert meld.exiled_cards(graph, *departure(graph, front), ()) == {front.position}
        assert meld.exiled_cards(view, *departure(view, front), ()) == {front.position}
    assert cards(replace(pending, participants=None)) is None
    assert cards(replace(pending, facts=pending.facts | {'object': '0'})) == set()
    other = replace(victim, identity='unrelated')
    assert meld.exiled_cards(view, *departure(view, other), ()) is None
    # A card in hand is no longer the permanent being exiled.
    assert meld.exiled_cards(view, *departure(view, replace(victim, zone='hand')), ()) == set()
    assert cards() == {0, 2}
    outcome = view.replace_pending(producer, pending, ())
    assert outcome.observed and outcome.observed.facts['object'] == who
    assert not outcome.consequences


def test_exile_cannot_recover_a_lost_meld_route_or_accept_a_token():
    graph, bound, facts, inputs = setup()
    result = meld.resolve_meld(graph, bound, facts, **inputs)
    assert result.entry
    view = result.graph
    victim = Member(
        f'linked:{result.entry.key}',
        'object',
        None,
        'you',
        'you',
        'battlefield',
        False,
        resolution=inputs['catalog'][2],
    )
    producer, pending = departure(view, victim)
    for missing in (bound.edge, result.entry, *graph.select(Selector(0, EXILE))):
        partial = replace(view, abilities=tuple(edge for edge in view.abilities if edge is not missing))
        assert meld.exiled_cards(partial, producer, pending, ()) is None
    token = replace(pending, facts=pending.facts | {'token': True})
    assert meld.exiled_cards(view, producer, token, ()) == set()
    assert meld.exiled_cards(view, producer, pending, ()) == {0, 2}


def test_two_mandatory_exile_suppliers_cannot_stand_in_for_a_grouped_command():
    """Both movements still exist if a declaration loses just the meld operation."""
    action = angels.instruction()
    action['effects'].pop()
    partial = deck((angels.source(), archived_packet(action)))
    left, right = partial.select(Selector(0, EXILE))
    assert left.action_id == right.action_id and left.optional is right.optional is False
    assert not partial.provisions
    assert not partial.select(Selector(0, 'permanent-enters-battlefield'))
