"""Damage requires a joint assignment of the dealer and recipient selections."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.benchmark_contract import dependency
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    RESULT,
    SPELL,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card

DAMAGE = 'damage-dealt'
HIT = Selector(0, DAMAGE)
TARGET = Selector(0, 'became-target')


def spell(recipient):
    targets = [dict(CREATURE, id='first', controller='you')]
    text = 'Target creature you control deals 1 damage to '
    if recipient == 'first':
        text += 'itself.'
    else:
        targets.append(dict(CREATURE, id='second', controller='you'))
        text += 'target creature you control.'
    hit = dict(RESULT, event=DAMAGE, source=ref('first'), recipient=ref(recipient), amount=1)
    return card('Strike', 'Instant', text), packet(dict(SPELL, targets=targets, effects=[hit]))


@pytest.mark.parametrize(
    'recipient,expected',
    [
        ('first', {(1, 1), (2, 2)}),
        ('second', {(1, 1), (2, 2), (1, 2), (2, 1)}),
        (['first', 'second'], {(1, 1), (2, 2), (1, 2), (2, 1)}),
    ],
)
def test_only_the_reused_selection_binds_the_same_permanent(recipient, expected):
    # Equal names and filters cannot establish identity. Positions can.
    body = card('Body', 'Creature'), packet()
    result = graph(spell(recipient), body, body, watcher(DAMAGE, amount=None))
    assert not result.incomplete
    assert {(int(p.linked.object_id), p.position) for p in result.paths if p.linked and p.event == DAMAGE} == expected


@pytest.fixture
def directed(tmp_path):
    source, doc = spell('second')

    class Saved:
        def generate(self, prompt, *, schema):
            return doc.model_dump_json(by_alias=True)

    records = materialize_card_edges([source], backend=Saved(), model_id='fixture', store_dir=tmp_path)
    deck = inspect_card(source, records[source['oracle_id']], set(load_assets().events))
    assert not deck.gaps
    first, second = deck.select(TARGET)
    (hit,) = deck.select(HIT)
    # Give equal-type selections distinct citations for independent benchmark questions.
    return replace(first, line=2), replace(second, line=3), hit, deck


def test_both_selections_are_required_without_a_listener(directed):
    dealer, recipient, hit, deck = directed
    snapshot = replace(deck, abilities=(hit, recipient, dealer))
    assert {a.line for a in snapshot.dependencies(hit) if a} == {2, 3}
    assert dependency(snapshot, HIT, replace(TARGET, line=2)) == 'supported'
    assert dependency(snapshot, HIT, replace(TARGET, line=3)) == 'supported'
    assert dependency(snapshot, HIT, replace(TARGET, line=4)) == 'mismatch'


def test_missing_dealer_is_explicit_and_cannot_certify_the_result(directed):
    _, recipient, hit, deck = directed
    snapshot = replace(deck, abilities=(hit, recipient))
    assert None in snapshot.dependencies(hit)
    assert dependency(snapshot, HIT, TARGET) == 'unknown'


def test_recipient_alternatives_do_not_bypass_the_dealer(directed):
    dealer, recipient, hit, deck = directed
    alternative = replace(recipient, branch='alternative', line=4)
    either = replace(hit, from_results=(recipient.branch, alternative.branch))
    snapshot = replace(deck, abilities=(dealer, recipient, alternative, either))
    assert dependency(snapshot, HIT, replace(TARGET, line=2)) == 'supported'
    assert dependency(snapshot, HIT, replace(TARGET, line=3)) == 'mismatch'
    assert dependency(snapshot, HIT, TARGET) == 'supported'
    bypass = replace(hit, branch='independent', output=hit.output.model_copy(update={'dealer_from': ()}))
    mixed = replace(snapshot, abilities=(*snapshot.abilities, bypass))
    assert dependency(mixed, HIT, replace(TARGET, line=2)) == 'mismatch'


def test_dealer_alternatives_cannot_establish_one_specific_dealer(directed):
    dealer, recipient, hit, deck = directed
    alternative = replace(dealer, branch='alternative', line=4)
    port = hit.output.model_copy(update={'dealer_from': (dealer.branch, alternative.branch)})
    either = replace(hit, output=port)
    snapshot = replace(deck, abilities=(dealer, recipient, alternative, either))
    assert snapshot.dependency_roles(either) == {'recipient': (recipient,), 'dealer': (dealer, alternative)}
    assert dependency(snapshot, HIT, replace(TARGET, line=2)) == 'mismatch'
    assert dependency(snapshot, HIT, replace(TARGET, line=3)) == 'supported'
    absent = replace(snapshot, abilities=(dealer, recipient, either))
    assert dependency(absent, HIT, replace(TARGET, line=2)) == 'unknown'
    assert dependency(absent, HIT, replace(TARGET, line=4)) == 'mismatch'


def test_another_actions_selection_cannot_supply_the_dealer(directed):
    dealer, recipient, hit, deck = directed
    unrelated = replace(dealer, action_id=(0, 99))
    snapshot = replace(deck, abilities=(unrelated, recipient, hit))
    assert dependency(snapshot, HIT, replace(TARGET, line=2)) == 'unknown'
    assert snapshot.dependency_roles(hit)['dealer'] == (None,)
