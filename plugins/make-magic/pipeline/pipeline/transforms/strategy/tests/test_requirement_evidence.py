"""Observed graph requirements preserve the supplier even when two actions look alike."""

import pytest

from pipeline.transforms.strategy.card_rules import RequiredEvent
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_delayed_draws import WHEN as UPKEEP
from pipeline.transforms.strategy.tests.test_delayed_draws import scheduled
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck, search
from pipeline.transforms.strategy.tests.test_inherited_activations import DONORS, relic
from pipeline.transforms.strategy.tests.test_prior_selection import CONTROL, RETURN, restore
from pipeline.transforms.strategy.tests.test_wc_entrant_copy import WHEN as END_STEP
from pipeline.transforms.strategy.tests.test_wc_entrant_copy import copyist, edges


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_requires_retains_the_exact_operation_across_identical_searches():
    source = search([ref('search', 'action')])
    graph = deck(source, source)
    assert not graph.gaps
    for position in (0, 1):
        (find,) = graph.select(Selector(position, 'search-library'))
        (shuffle,) = graph.select(Selector(position, 'library-shuffled'))
        (land,) = graph.select(Selector(position, 'land-enters-battlefield'))
        assert graph.requires(shuffle) == (find,)
        assert not graph.requires(land)  # Same card binding, no independent success test.
        assert graph.dependency_roles(land)['subject'] == (find,)
        assert graph.requires(find) == ()
    with pytest.raises(ValueError):
        graph.requires(deck(source).select(Selector(0, 'library-shuffled'))[0])


@pytest.mark.parametrize('ending, accepted', [('', True), ('.', True), (',', False)])
def test_prior_event_remains_a_filter_on_the_same_selected_object(ending, accepted):
    text, activation = restore('creature')
    activation['effects'][0]['conditions'] = [CONTROL + ending]
    graph = deck((card('Caller', 'Creature', text), packet(activation)))
    if not accepted:
        assert graph.gaps
        return
    assert not graph.gaps
    (move,) = graph.select(Selector(0, RETURN))
    (required,) = graph.requires(move)
    assert isinstance(required, RequiredEvent)
    assert required.window == 'this-turn'
    assert required.endpoint.event == 'card-milled'
    assert move.output and move.output.actor == 'you'


@pytest.mark.parametrize('ending, valid', [('', True), ('.', True), (',', False), ('..', False)])
def test_delayed_evidence_must_be_on_the_cited_command(ending, valid):
    graph = scheduled(action={'conditions': [UPKEEP + ending]})
    assert bool(graph.select(Selector(0, 'draw-a-card', line=1))) is valid
    assert graph.select(Selector(0, 'draw-a-card', line=2))


def test_payment_and_creator_bind_the_copy_across_citation_boundaries():
    source, doc = copyist()
    parent, child = doc.abilities
    parent.effects[0].conditions[:] = ['If you do,']
    child.conditions[:] = [END_STEP + '.', 'If you do,']
    graph = deck((source, doc))
    assert not graph.gaps
    maker, grant, exile = edges(graph)
    assert graph.requires(grant) == (maker,)
    assert exile.created_by == maker.key
    assert child.conditions == [END_STEP + '.', 'If you do,']
    parent.effects[0] = parent.effects[0].model_copy(update={'payment': None})
    broken = deck((source, doc))
    assert broken.gaps and not broken.select(Selector(0, 'token-created'))


@pytest.mark.parametrize('ending,valid', [('.', True), (',', False)])
def test_grant_keeps_the_source_and_counter_requirement(ending, valid):
    source, doc = relic()
    doc.abilities[0].effects[0].conditions[1] = DONORS + ending
    graph = deck((source, doc))
    assert bool(graph.gaps) is not valid


def test_temporary_prevention_uses_verified_scope_after_compilation():
    from pipeline.transforms.strategy.tests.test_scoped_prevention import fog, proposed

    source, doc = fog()
    doc.abilities[0].effects[0].conditions[:] = ['this turn.']
    graph = deck((source, doc))
    assert not graph.gaps
    (modifier,) = graph.modifiers
    assert modifier.conditions == ('this turn.',)
    assert modifier.replacement and modifier.replacement.duration == 'this-turn'
    hit = proposed(player=True, combat=True)
    assert graph.external_damage(hit, [modifier]).status == 'prevented'
    assert graph.external_damage(hit, []).observed
    assert graph.external_damage(proposed(player=True, combat=False), [modifier]).observed


@pytest.mark.parametrize('suffix, accepted', [('', True), (',', True), ('.', False)])
def test_once_per_turn_applies_to_payment_and_cast(suffix, accepted):
    from pipeline.transforms.strategy.tests.test_direct_price import PAID, TIMING, inspect

    graph = inspect(dict(PAID, conditions=[TIMING + suffix]))
    if not accepted:
        assert graph.gaps
        return
    assert not graph.gaps
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    (price,) = graph.payments
    assert cast.restrictions == price.restrictions
    assert [r.kind for r in cast.restrictions] == ['once-own-turn']
