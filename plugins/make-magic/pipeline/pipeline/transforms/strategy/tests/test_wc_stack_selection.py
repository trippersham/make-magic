"""Nontargeting removes the target restriction while preserving the selected occurrence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_stack import ABILITY, EVENT, LEGEND
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def selection(source_type, *, targeting=False, activated=False):
    """One choice can name either an ability or a legendary spell."""
    slot = named('focus', targeting=targeting, eligible={'one_of': [LEGEND, ABILITY]})
    result = dict(RESULT, event=EVENT, subject=ref('focus'), unrestricted=True, optional=False)
    action = dict(ACT, cost=Cost(tap=True).model_dump()) if activated else SPELL
    text = (
        'Counter target legendary spell or ability.'
        if targeting
        else 'Choose a legendary spell or ability. Counter it.'
    )
    source = card('Intercede', source_type, ('{T}: ' if activated else '') + text)
    graph = deck(
        (source, packet(dict(action, targets=[slot], effects=[result]))),
        (card('Relic', 'Legendary Artifact'), packet()),
        (card('Stone', 'Artifact'), packet()),
    )
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, EVENT))

    def check(member, *, acting: str | None = 'acting', pool=None, context=None):
        pools = {} if pool is None else {'focus': CandidatePool((pool,), complete=True)}
        return graph.participants(
            edge, {'focus': (member,)}, stack_identity=acting, pools=pools, context=context
        ).possible

    return check


@pytest.mark.parametrize('targeting', [True, False])
def test_only_a_nontargeting_choice_can_select_its_own_eligible_occurrence(targeting):
    spell = selection('Legendary Instant', targeting=targeting)
    ability = selection('Artifact', targeting=targeting, activated=True)
    for check, member in [
        (spell, Member('acting', 'spell', 0, zone='stack')),
        (ability, Member('acting', 'ability', 0, zone='stack')),
    ]:
        assert check(member) is (not targeting)
        assert check(member, acting=None) is (None if targeting else True)
        assert check(replace(member, identity='copy')) is True
        assert check(replace(member, identity=None)) is None
        assert check(member) is (not targeting)


def test_nontargeting_cannot_change_the_kind_or_make_the_acting_spell_legendary():
    check = selection('Instant')
    legend = Member('other', 'spell', 1, zone='stack')
    activation = Member('activation', 'ability', 2, zone='stack')
    assert check(legend) is check(activation) is True
    assert check(replace(legend, identity='acting', position=0)) is False
    assert check(replace(legend, identity='acting')) is False
    assert check(replace(activation, identity='acting')) is False
    assert check(legend) is check(activation) is True


@pytest.mark.parametrize('position', [1, 2])
def test_a_legendary_actor_cannot_lend_its_printing_to_a_conflicting_selection(position):
    check = selection('Legendary Instant')
    member = Member('acting', 'spell', 0, zone='stack')
    assert check(member) is True
    assert check(replace(member, position=position)) is False
    assert check(member) is True


def test_a_complete_pool_and_selection_must_agree_on_the_same_spell():
    check = selection('Legendary Instant')
    member = Member('other', 'spell', 1, zone='stack')
    assert check(member, pool=member) is True
    assert check(member, pool=replace(member, position=0)) is False
    assert check(member, pool=member) is True


@pytest.mark.parametrize('targeting', [False, True])
def test_an_activation_holder_position_cannot_supply_the_chosen_spell(targeting):
    check = selection('Artifact', activated=True, targeting=targeting)
    member = Member('0', 'spell', 1, zone='stack')
    assert check(replace(member, identity='copy')) is True
    assert check(member) is True
    assert check(replace(member, position=None)) is None
    assert check(replace(member, position=2)) is False
    assert check(member) is True


def test_a_missing_spell_snapshot_cannot_borrow_a_context_holder():
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    check = selection('Legendary Artifact', activated=True)
    context = PredicateContext({'source': '0', 'object': 'incoming'}, {'0': {'type_line': 'Legendary Artifact'}})
    member = Member('0', 'spell', zone='stack')
    assert check(replace(member, position=1), context=context) is True
    assert check(member, context=context) is None
    assert check(replace(member, position=2), context=context) is False
    assert check(replace(member, position=1), context=context) is True
