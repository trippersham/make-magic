"""One entry owns its tapped state, copiable exception or placement of counters."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, EMPTY, RESULT, card, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Direct author contract')


def tapped():
    pending = trigger('land-enters-battlefield', subject='self')
    entry = dict(RESULT, event='land-enters-battlefield', subject=ref('self'), tapped=True, optional=False)
    return dict(EMPTY, abilities=[dict(ACTION, kind='static', modifies=pending, effects=[entry])])


def issue(doc):
    return migration.migrate_evidence(migration.migrate_operations(migration.migrate_requirements(doc)))[0]


def test_static_entry_only_identifies_the_entrant_once():
    raw = tapped()
    saved = deepcopy(raw)
    wire = issue(raw)
    assert saved == raw and migration.migrate_evidence(wire) == (wire, ())
    assert 'modifies' not in wire['abilities'][0]
    both = deepcopy(wire)
    both['abilities'][0]['modifies'] = raw['abilities'][0]['modifies']
    with pytest.raises(ValidationError):
        Extraction.model_validate(both)
    document = Extraction.model_validate(wire)
    for name in ('Magosi, the Waterveil', 'Seaside Citadel'):
        graph = deck((card(name, 'Land', 'This land enters tapped.'), document))
        assert not graph.gaps
        (entry,) = graph.abilities
        assert entry.output and entry.trigger
        assert entry.trigger.event == entry.output.event == 'land-enters-battlefield'
        assert entry.trigger.subject == entry.output.subject == 'self'
        assert entry.tapped is True


@pytest.mark.parametrize(
    'field,value', [('actor', 'opponent'), ('subject', 'other'), ('origin', 'hand'), ('token', True)]
)
def test_migration_never_drops_a_condition_on_the_entering_object(field, value):
    raw = tapped()
    raw['abilities'][0]['modifies']['match'][field] = value
    with pytest.raises(ValueError, match='/abilities/0/modifies'):
        issue(raw)


def test_pregame_entry_identifies_its_required_result_without_a_payment():
    from pipeline.transforms.strategy.tests.test_pregame_selection import setup_action

    raw = dict(EMPTY, abilities=[setup_action()])
    wire = issue(raw)
    entry, exile, choice = wire['abilities'][0]['effects']
    assert 'modifies' not in wire['abilities'][0]
    assert choice['setup']['required_result']['from'] == exile['result_id']
    assert choice['setup']['entry']['from'] == entry['result_id']
    assert 'consequence' not in choice['setup']
    assert not exile['optional'] and not exile['payment']
    assert exile['requires'] == [{'succeeded': entry['result_id']}]
    assert migration.migrate_evidence(wire) == (wire, ())
