"""Only an initial placement can use its own entrant's prospective characteristics."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import replacement_rules
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, OBJECTS
from pipeline.transforms.strategy.tests.test_pending_replacement import prohibitions as legacy_prohibitions
from pipeline.transforms.strategy.tests.test_wc_incoming_entry import counters, incoming
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect

ENTRY = 'land-enters-battlefield'


def prohibitions():
    if not CANONICAL:
        return legacy_prohibitions()
    match = trigger('counter-placed', actor='either', fragment='(t:artifact or t:creature or t:enchantment or t:land)')
    claim = {'kind': 'pending', 'match': match['match'], 'clause': OBJECTS, 'disposition': BAN}
    return card('Solemnity', 'Enchantment', OBJECTS), packet(dict(STATIC, effects=[effect(replace=claim)]))


def attempt(original, final, *, entrant='1', destination='battlefield'):
    facts = {
        'object': '1',
        'source': '1',
        'actor': 'you',
        'object_controller': 'you',
        'origin': 'hand',
        'destination': destination,
    }
    start = {'1': {'type_line': original}}
    end = {entrant: {'type_line': final}} if final else {}
    arrival = Observation('permanent-enters-battlefield', dict(facts, object=entrant), start, end)
    return Observation('counter-placed', dict(facts, amount=2, counter_kind='depletion'), start, end, trigger=arrival)


@pytest.mark.parametrize(
    'original,final,allowed', [('Battle', 'Artifact Battle', False), ('Land', 'Battle', True), ('Battle', None, None)]
)
def test_only_the_matching_entry_supplies_the_prospective_type(monkeypatch, original, final, allowed):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(prohibitions())
    pending = attempt(original, final)
    result = replacement_rules.apply_pending(None, pending, graph.modifiers)
    assert result.permitted is allowed
    assert result.proposed.objects['1']['type_line'] == original
    if result.observed:
        assert result.observed.objects == pending.objects
    for other in (replace(pending, trigger=None), attempt(original, final, entrant='2')):
        assert replacement_rules.apply_pending(None, other, graph.modifiers).permitted is (original != 'Land')
    away = attempt(original, final, destination='exile')
    assert replacement_rules.apply_pending(None, away, graph.modifiers).permitted is True


@pytest.mark.skipif(not CANONICAL, reason='Canonical static entry selectors')
def test_remote_farm_is_evaluated_as_the_land_that_will_enter():
    clause = 'This land enters tapped with two depletion counters on it.'
    wire = incoming(
        trigger(ENTRY, subject='self'),
        dict(RESULT, event=ENTRY, subject=ref('self'), tapped=True),
        counters('depletion', 2),
    )
    graph = deck(prohibitions(), (card('Remote Farm', 'Land', clause), Extraction.model_validate(wire)))
    (edge,) = graph.select(Selector(1, 'counter-placed'))
    pending = attempt('Planeswalker', 'Land')
    assert pending.trigger
    arrival = replace(pending.trigger, event=ENTRY)
    offered = replace(pending, trigger=arrival)
    assert graph.replace_pending(edge, offered, ()).observed
    result = graph.replace_pending(edge, offered, graph.modifiers)
    assert result.status == 'prohibited' and result.proposed.facts['amount'] == 2
