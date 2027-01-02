"""Each hit reads X from the acting spell, even when the recipient is an opponent."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_events import DamageResult
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_ability_selection import PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_damage_rules import proposed
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
X = {'from': 'action', 'property': 'effective_x'}
GEYSER = card('Volcanic Geyser', 'Instant', 'Volcanic Geyser deals X damage to any target.', mana_cost='{X}{R}{R}')
CRACKLE = card(
    'Crackle with Power',
    'Sorcery',
    'Crackle with Power deals five times X damage to each of up to X targets.',
    mana_cost='{X}{X}{X}{R}{R}',
)


def damage(amount):
    return effect(event='damage-dealt', recipient=ref('victims'), source=ref('self'), amount=amount, optional=False)


def build(source=GEYSER, amount=X, count=None):
    eligible = {'one_of': {'player': PLAYER, 'permanent': dict(PERMANENT, controller='either')}}
    victims = named('victims', targeting=True, eligible=eligible, count=count)
    return deck((source, packet(spell([victims], damage(amount)))))


def player(graph):
    return next(e for e in graph.select(Selector(0, 'damage-dealt')) if e.output.subject == 'player')


def hit(use, target='opponent', **fields):
    proposal = proposed(player=True, actor='opponent', object=target, cast_id='one')
    del proposal.facts['amount']
    return replace(proposal, announcement=use, facts=proposal.facts | fields)


def test_geyser_needs_the_effective_value_on_this_cast():
    graph = build()
    assert not graph.gaps
    edge = player(graph)
    assert edge.output and edge.output.amount is None
    use = action_values(graph, edge, identity='one', actor='you', chosen_x=3)
    other = build()
    foreign = action_values(other, player(other), identity='one', actor='you', chosen_x=3)
    for choice, fields, valid, expected in [
        (use, {}, True, 3),
        (replace(use, chosen_x=7), {}, True, 7),
        (None, {'amount': 3}, None, None),
        (foreign, {}, None, None),
        (replace(use, resolved=None), {'amount': 3}, None, None),
        (replace(use, chosen_x=None), {'quantity': 3}, None, None),
        (use, {'cast_id': None}, None, None),
        (use, {'cast_id': 'two'}, False, None),
        (use, {'caster': 'opponent'}, False, None),
        (replace(use, actor='alice'), {'caster': 'alice'}, True, 3),
        (replace(use, actor='alice'), {'caster': 'alice', 'dealer_controller_id': 'bob'}, False, None),
        (replace(use, actor='alice'), {}, None, None),
        (use, {'dealer_controller': None}, None, None),
        (replace(use, actor='opponent'), {}, False, None),
        (use, {'dealer': 'other'}, False, None),
        (use, {'amount': 1}, False, None),
        (use, {'quantity': 2}, False, None),
        (use, {'amount': True}, False, None),
        (replace(use, chosen_x=0), {}, False, 0),
        (use, {'quantity': 3}, True, 3),
    ]:
        pending = hit(choice, **fields)
        result = graph.replace_pending(edge, pending, ())
        assert result.permitted is valid, (choice, fields)
        if expected is not None:
            assert result.proposed.facts['amount'] == expected
        if valid:
            assert result.observed and result.observed.facts['amount'] == expected
        else:
            assert result.observed is None


def test_crackle_scales_each_selected_recipient_without_dividing_or_repricing():
    count = {'kind': 'up-to', 'amount': dict(X, property='chosen_x')}
    graph = build(CRACKLE, {'factor': 5, 'per': X}, count)
    assert not graph.gaps
    edge = player(graph)
    use = action_values(graph, edge, identity='one', actor='you', chosen_x=2)
    targets = (Member('a', 'player'), Member('b', 'player'))
    for selected in (targets, targets[:1]):
        proof = graph.participants(edge, {'victims': selected}, actor='you', context=use.context())
        assert proof.possible is True and proof.evidence
        for member in selected:
            assert member.identity
            pending = replace(hit(use, member.identity), participants=proof.evidence)
            result = graph.replace_pending(edge, pending, ())
            assert result.observed and result.observed.facts['amount'] == 10
            assert graph.bind_pending(edge, replace(pending, announcement=replace(use, chosen_x=3)))[0] is False
            assert graph.bind_pending(edge, replace(pending, facts=pending.facts | {'object': 'c'}))[0] is False


@pytest.mark.parametrize(
    'bad',
    [
        dict(X, property='chosen_x'),
        {'factor': True, 'per': X},
        {'factor': 1, 'per': X},
        {'factor': 5, 'per': dict(X, property='chosen_x')},
    ],
)
def test_damage_does_not_accept_an_announcement_or_invalid_factor(bad):
    with pytest.raises(ValidationError):
        DamageResult.model_validate(damage(bad))


def test_a_fixed_price_cannot_supply_the_variable_on_a_hit():
    bolt = card('Lightning Bolt', 'Instant', 'Lightning Bolt deals 3 damage to any target.', mana_cost='{R}')
    fixed = build(bolt, 3)
    assert not fixed.gaps
    graph = build(bolt)
    edge = player(graph)
    with pytest.raises(ValueError, match='X'):
        action_values(graph, edge, identity='one', actor='you', chosen_x=3)
    assert graph.replace_pending(edge, hit(None, amount=3), ()).permitted is not True
