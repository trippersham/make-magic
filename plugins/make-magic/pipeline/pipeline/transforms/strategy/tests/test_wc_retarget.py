"""The copy and exchange paths must agree on evidence for the selected spell's targets."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_exchange import TargetChoice
from pipeline.transforms.strategy.tests import test_wc_exchange as trade
from pipeline.transforms.strategy.tests import test_wc_reversal as copy
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_stack import ABILITY, EVENT, LEGEND


@pytest.fixture(params=['copy', 'exchange'])
def retarget(request, monkeypatch):
    """Run each proposal on a real admitted edge. The outer spell is always position zero."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    copying = request.param == 'copy'
    source = (card('Duplicate', 'Instant', copy.TEXT), copy.source()) if copying else trade.sudden()

    def build(text, slot, effect):
        graph = deck(
            source,
            (card('Selected', 'Instant', text), packet(dict(SPELL, targets=[slot], effects=[effect]))),
            (card('Peer', 'Creature'), packet()),
            (card('Relic', 'Legendary Artifact'), packet()),
        )
        assert not graph.gaps, graph.gaps
        (spell,) = graph.select(Selector(1, effect['event']))

        def check(old, new, division=None):
            if copying:
                (edge,) = graph.select(Selector(0, 'spell-copied'))
                result = copy.resolve(
                    (graph, edge, spell), stack_identity='acting', old=old, new=new, division=division
                )
                assert result.possible is True and result.returned == 'selected'
                return result.targets_valid
            choice = TargetChoice(spell, 'first', 'C', old, new, division)
            result = trade.run(graph, trade.STACK, choice=choice)
            assert result.controllers == (('first', 'C'), ('second', 'B'))
            return result.choice_allowed

        return check

    return build


@pytest.fixture
def mixed(retarget):
    return retarget(
        'Counter target activated ability, triggered ability, or legendary spell.',
        named('focus', targeting=True, eligible={'one_of': [ABILITY, LEGEND]}),
        dict(RESULT, event=EVENT, subject=ref('focus'), unrestricted=True, optional=False),
    )


def focus(member):
    return {'focus': (member,)}


LEGENDARY = Member('legend', 'spell', 3, zone='stack')
ABILITY_TARGET = Member('activation', 'ability', 2, zone='stack')


@pytest.mark.parametrize('decoy', [replace(LEGENDARY, identity='acting'), Member('acting', 'ability', 0, zone='stack')])
def test_acting_spell_cannot_borrow_a_different_position_or_kind(mixed, decoy):
    old = focus(ABILITY_TARGET)
    assert mixed(old, focus(LEGENDARY)) is True
    assert mixed(old, focus(replace(LEGENDARY, identity='acting', position=0))) is False
    assert mixed(old, focus(decoy)) is False
    assert mixed(focus(decoy), None) is False
    assert mixed(old, focus(LEGENDARY)) is True


@pytest.mark.parametrize('prior', [LEGENDARY, ABILITY_TARGET])
def test_retained_mixed_target_need_not_still_be_on_the_stack(mixed, prior):
    old = focus(prior)
    gone = replace(prior, zone='graveyard')
    assert mixed(old, None) is True
    assert mixed(old, focus(gone)) is True
    assert mixed(old, focus(replace(gone, identity='another'))) is False
    assert mixed(focus(gone), None) is False
    assert mixed(old, focus(replace(gone, position=1))) is False
    assert mixed(old, focus(replace(gone, kind='object'))) is False
    assert mixed(old, focus(replace(gone, identity='another', zone='stack'))) is True


@pytest.mark.parametrize('amount', [4, None])
def test_only_a_known_damage_amount_constrains_the_initial_division(retarget, amount):
    slot = named(
        'bodies',
        targeting=True,
        count={'kind': 'up-to', 'amount': 3},
        eligible=dict(OBJ, zone='battlefield', fragment='t:creature'),
    )
    check = retarget(
        'Selected deals 4 damage divided as you choose among up to three target creatures.',
        slot,
        dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('bodies'), amount=amount),
    )
    one = Member('one', 'object', 2, zone='battlefield')
    old = {'bodies': (one, replace(one, identity='two'))}
    new = {'bodies': (one, replace(one, identity='three'))}
    assert check(old, new, {'bodies': (1, 3)}) is True
    assert check(old, new, {'bodies': (1, 4)}) is (amount is None)
    assert check(old, None, {'bodies': (1, 2)}) is (amount is None)
    assert check(old, new, {'bodies': (0, 4)}) is False
    assert check(old, new, {'bodies': (2, 2)}) is True
