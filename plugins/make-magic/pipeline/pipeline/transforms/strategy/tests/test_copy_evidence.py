"""Check live entry choices and physical cards on spell returns."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_copies as copies
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_wc_reversal import CHANGE, DIVISION, ORIGINAL, resolve, scenario
from pipeline.transforms.strategy.typed_guards import PredicateContext


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('named', [False, True])
def test_entry_choice_uses_current_characteristics_only_for_the_original(named):
    graph, _ = candidate_graph('entry', named_original=named)
    bound = next(b for b in graph.provisions if isinstance(b.rule, copies.EntryCopyValues))
    (edge,) = graph.select(Selector(0, 'creature-copied'))
    entrant = Member('entrant', 'object', 0, 'A', zone='battlefield')
    original = Member('other', 'object', 1, 'B', zone='battlefield')
    creature = {'type_line': 'Land Creature — Elemental'}
    land = {'type_line': 'Land'}

    def choose(member, current=None):
        return copies.copy_values(
            bound,
            graph,
            edge,
            entrant=entrant,
            original=member,
            accept=True,
            actor='A',
            context=PredicateContext({}, current or {}),
        )

    assert choose(original).possible is True
    assert choose(replace(original, resolution=land)).possible is True
    assert choose(original, {'other': land}).possible is False
    assert choose(original, {'unrelated': land}).possible is True
    assert choose(original, {'other': {}}).possible is None
    live = replace(original, position=3, resolution=creature)
    assert choose(live).possible is False
    receipt = choose(live, {'other': creature})
    assert receipt.possible is True and receipt.ability == 'namesakes'
    assert receipt.copied is edge and receipt.original_identity == 'other'
    assert choose(live, {'other': land}).possible is False
    assert choose(replace(live, controller='A'), {'other': creature, 'entrant': creature}).possible is False
    assert choose(replace(live, zone='graveyard'), {'other': creature, 'entrant': creature}).possible is False
    assert choose(replace(live, identity='entrant'), {'other': creature, 'entrant': creature}).possible is False
    with pytest.raises(IndexError):
        choose(replace(live, position=100), {'other': creature})
    assert choose(live).possible is False


@pytest.mark.parametrize('facts', [{'copy': True, 'is_card': False}, {'copy': True}, {'is_card': False}])
def test_cardless_spell_cannot_supply_a_hand_card(facts):
    case = scenario()
    baseline = resolve(case)
    assert baseline.card_in_hand is True
    assert resolve(case, original_is_card=None).card_in_hand is None
    virtual = replace(ORIGINAL, facts=facts)
    for change in ({'original': virtual}, {'selected': virtual}):
        answer = resolve(case, original_is_card=True, **change)
        assert answer.card_in_hand is False
        assert answer.possible is answer.targets_valid is True
        assert answer.returned == ORIGINAL.identity and answer.hand_owner == ORIGINAL.owner
        assert answer.targets == CHANGE and answer.division == DIVISION
        assert answer.copy == baseline.copy
    assert resolve(case, original=replace(virtual, zone='hand')).returned is None
