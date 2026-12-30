"""CR 702.8a changes the timing of one otherwise legal spell."""

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.provision_regulation import AllowTiming, CastRule
from pipeline.transforms.strategy.regulations import Activate, Regulation, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import (
    ban_facts,
    cast,
    grant,
    restriction,
    source,
    split_second,
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def printed(name='Visitor', kind='Creature', text='Flash'):
    citation = dict(BASE, keyword=KeywordUse(name='flash', clause='Flash').model_dump(exclude_none=CANONICAL))
    face = dict(card(name, kind, text, mana_cost='{2}', keywords=['Flash']), cmc=2)
    return face, packet(keywords=[citation])


def test_flash_changes_only_known_timing_for_its_own_spell():
    graph = deck(printed(), (card('Neighbor', 'Creature', keywords=['Flash']), packet()))
    assert not graph.gaps
    action = cast(subject='0', origin='hand')
    assert resolve(graph, action, [], ordinary=True, timing=False) is True
    assert resolve(graph, action, [], ordinary=True, timing=None) is None
    assert resolve(graph, action, [], ordinary=None, timing=False) is None
    assert resolve(graph, cast(subject='0'), [], ordinary=False, timing=True) is False
    assert resolve(graph, cast(subject='0'), [], ordinary=False, timing=False) is False
    for subject, expected in [('1', False), ('Visitor', False), ('either', None), ('0', True)]:
        other = cast(subject=subject, origin='hand')
        assert resolve(graph, other, [], ordinary=True, timing=False) is expected


def test_flash_is_one_discoverable_regulation_without_an_extra_cast():
    graph = deck(printed(), watcher('spell-cast', origin='graveyard'))
    (prop,) = graph.traverse().with_property('flash')
    action = cast(subject='0', origin='hand')
    (rule,) = graph.regulations_for(action)
    assert isinstance(rule, Regulation) and isinstance(rule.rule, CastRule)
    assert isinstance(rule.rule.disposition, AllowTiming)
    assert rule.rule.clause == 'Flash' and rule.edge.source_id == prop.source_id
    assert graph.discover_regulations(source=prop) == graph.discover_regulations(action) == (rule,)
    assert not graph.regulations_for(Activate(kind='activate', actor='a', subject='0', mana_ability=False))
    assert not (rule.edge.output or rule.edge.trigger or rule.edge.requires or graph.dependencies(rule.edge))
    for active in (True, False, None):
        decision = rule.bind(graph, action, source(rule, active=active))
        assert resolve(graph, action, [decision], ordinary=True, timing=False) is active
    (listener,) = graph.select(Selector(1, 'draw-a-card', trigger='spell-cast'))
    assert not any(path.target == listener for path in graph.traverse().paths)
    assert [p.origin for e, p in graph.supplies if e.position == 0 and p.event == 'spell-cast'] == ['hand']
    with pytest.raises(ValueError):
        deck(printed()).discover_regulations(source=prop)


@pytest.mark.parametrize('priority', [False, None, True])
def test_flash_requires_priority(priority):
    action = cast(subject='0', origin='hand', priority=priority)
    assert resolve(deck(printed()), action, [], ordinary=True, timing=False) is priority


def test_a_graveyard_grant_and_an_actual_price_remain_independent():
    graph = deck(printed(), grant('Access', scope=None))
    assert not graph.gaps
    assert check(graph, 'U', 'R', spent=2, timing=False).permitted is True
    assert check(graph, 'U', spent=1, timing=False).permitted is False
    assert check(graph, 'U', 'R', spent=2, timing=False, player='other').permitted is False
    assert check(deck(printed()), 'U', 'R', spent=2, timing=False).permitted is False


def test_flash_cannot_replace_a_missing_or_applicable_prohibition():
    graph = deck(printed(), split_second())
    action = cast(subject='0', origin='hand')
    (ban,) = [r for r in graph.regulations_for(action) if r.edge.position == 1]
    with pytest.raises(ValueError):
        resolve(graph, action, [], ordinary=True, timing=False)
    for active, expected in [(True, False), (None, None), (False, True)]:
        decision = ban.bind(graph, action, source(ban, active=active))
        assert resolve(graph, action, [decision], ordinary=True, timing=False) is expected

    graph = deck(printed(), restriction())
    (legacy,) = [r for r in graph.discover_regulations(action) if r.edge.position == 1]
    assert resolve(graph, action, [], ordinary=True, timing=False) is None
    for applies, expected in [(True, False), (False, True)]:
        bans = [(action, legacy.edge, ban_facts(legacy, applies=applies))]
        assert resolve(graph, action, [], ordinary=True, timing=False, bans=bans) is expected


def test_only_a_verified_keyword_on_the_chosen_spell_can_supply_the_window():
    action = cast(subject='0', origin='hand')
    invalid = deck(printed(text='Creatures you control have flash.'))
    assert invalid.gaps and not invalid.regulations
    assert resolve(invalid, action, [], ordinary=True, timing=False) is False
    graph = deck(printed(kind='Artifact'))
    assert resolve(graph, action, [], ordinary=True, timing=False) is True
    for change in [{'permanent_spell': False}, {'mana_value': 3}]:
        wrong = action.model_copy(update=change)
        assert resolve(graph, wrong, [], ordinary=True, timing=False) is False
    (rule,) = graph.regulations_for(action)
    with pytest.raises(ValueError):
        rule.bind(deck(printed(kind='Artifact')), action, source(rule))
    with pytest.raises(ValueError):
        rule.bind(graph, action, source(rule, holder='different'))


def test_another_copy_cannot_supply_a_suppressed_ability_or_reuse_its_decision():
    graph = deck(printed(), printed())
    first, second = graph.regulations
    action = cast(subject='0', origin='hand')
    other = cast(subject='1', origin='hand')
    suppressed = first.bind(graph, action, source(first, active=False))
    assert second.bind(graph, action, source(second)).applicable is False
    assert resolve(graph, action, [suppressed], ordinary=True, timing=False) is False
    assert resolve(graph, action, [suppressed], ordinary=True, timing=True) is True
    assert resolve(graph, other, [], ordinary=True, timing=False) is True
    with pytest.raises(ValueError):
        resolve(graph, other, [suppressed], ordinary=True, timing=False)
    with pytest.raises(ValueError):
        resolve(graph, action, [suppressed, suppressed], ordinary=True, timing=False)
    assert resolve(graph, action, [], ordinary=True, timing=False) is True


def test_flash_on_a_linked_occurrence_keeps_the_selected_face_evidence():
    graph = deck(printed())
    (route,) = graph.regulations
    for mana_value, permanent, expected in [(2, True, True), (3, True, False), (2, False, False)]:
        action = cast(subject='linked', origin='exile', mana_value=mana_value, permanent_spell=permanent)
        decision = route.bind(graph, action, source(route))
        assert resolve(graph, action, [decision], ordinary=True, timing=False, subject_position=0) is expected
        assert resolve(graph, action, [decision], ordinary=True, timing=False) is False
