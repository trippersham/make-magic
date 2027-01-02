"""A turn-based untap and a holder's intervening condition have independent witnesses."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction, evaluate
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_resolution_checks import TRIGGERED

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical bound evidence')


def restriction(timing='controller == turn_player'):
    return effect(
        regulate={
            'operation': 'untap',
            'disposition': {
                'kind': 'prohibit',
                'clause': "This artifact doesn't untap during your untap step.",
                'timing': timing,
            },
        }
    )


@pytest.mark.parametrize('name', ['Mana Vault', 'Basalt Monolith'])
def test_static_self_prohibition_filters_only_normal_untapping(name):
    result = restriction()
    text = result['regulate']['disposition']['clause']
    graph = deck((card(name, 'Artifact', text), packet(dict(STATIC, effects=[result]))))
    assert not graph.gaps
    proposal = ProposedAction('untap', 'a', '0', cause='turn-based')
    (route,) = graph.discover_regulations(proposal)
    assert isinstance(route, ProvisionRegulation)
    assert route.operation == 'untap' and route.verb == 'regulate'
    assert graph.discover_regulations(source=route.edge) == (route,)
    holder = route.edge.object_id
    proposal = replace(proposal, subject=holder)
    facts = PermissionFacts(0, holder, 'a', applies=True, result_eligible=True, turn_player='a')

    def check(action=proposal, evidence=facts):
        return evaluate(route.bound, action, evidence).applies

    assert check() is True
    for cause in ['instruction', 'cost']:
        assert check(replace(proposal, cause=cause)) is False
    assert check(replace(proposal, cause=None)) is None
    assert check(replace(proposal, subject='another')) is False
    assert check(evidence=replace(facts, source='another')) is False
    assert check(evidence=replace(facts, turn_player=None)) is None
    assert check(evidence=replace(facts, applies=False)) is False
    assert check(replace(proposal, actor='b'), replace(facts, turn_player='b')) is False
    assert check(replace(proposal, actor='b')) is False
    assert check(replace(proposal, kind='activate')) is False


def test_self_prohibition_cannot_read_payment_as_a_turn():
    with pytest.raises(ValidationError):
        packet(dict(STATIC, effects=[restriction('mana_spent > 0')]))


def draw_step(mine, condition):
    step = {'step': 'draw-step', 'player': 'either' if mine else 'you', 'intervening_if': condition}
    if mine:
        text = (
            "At the beginning of each player's draw step, if this artifact is untapped, "
            'that player draws an additional card.'
        )
        output = effect(event='draw-a-card', subject=ref('trigger'), quantity=1)
    else:
        text = 'At the beginning of your draw step, if this artifact is tapped, it deals 1 damage to you.'
        output = effect(event='damage-dealt', recipient=ref('you'), source=ref('self'), amount=1)
    return card('Howling Mine' if mine else 'Mana Vault', 'Artifact', text), packet(
        dict(TRIGGERED, triggers=[step], effects=[output])
    )


@pytest.mark.parametrize('mine', [True, False])
def test_intervening_condition_requires_same_holder_at_both_windows(mine):
    graph = deck(draw_step(mine, '!event.tapped' if mine else 'event.tapped'))
    assert not graph.gaps
    event = 'draw-a-card' if mine else 'damage-dealt'
    (edge,) = graph.select(Selector(0, event))
    key = edge.object_id
    facts = {'actor': 'you', 'object': 'you', 'tapped': not mine}
    if not mine:
        facts.update(combat=False, dealer=key, dealer_controller='you', victim_type='player')
    eligible = {key: {'tapped': not mine}}
    hit = Observation(event, facts, eligible, eligible)
    assert graph.bind_pending(edge, hit)[0] is True
    if not mine:
        # A player cannot also appear in the permanent roster.
        assert graph.bind_pending(edge, replace(hit, objects={'you': {'tapped': True}}))[0] is False
    for window in ['objects', 'resolution']:
        for other, verdict in [
            ({key: {'tapped': mine}}, False),
            ({'other': {'tapped': not mine}}, None),
            ({}, None),
            ({key: {'tapped': 1}}, None),
        ]:
            assert graph.bind_pending(edge, replace(hit, **{window: other}))[0] is verdict


@pytest.mark.parametrize('expression', ['event.paid', 'event.tapped || event.paid', 'event.tapped > 0', 'true'])
def test_step_checks_can_only_read_holder_state(expression):
    with pytest.raises(ValidationError):
        draw_step(False, expression)


def test_holder_balance_requires_separate_start_and_resolution_evidence():
    text = (
        'At the beginning of your draw step, if this artifact has three or more charge counters on it, '
        'it deals 1 damage to you.'
    )
    _, ability = draw_step(False, 'holder.counters["charge"] >= 3')
    graph = deck((card('Capacitor', 'Artifact', text), ability))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    key = edge.object_id
    facts = {
        'actor': 'you',
        'object': 'you',
        'dealer': key,
        'combat': False,
        'dealer_controller': 'you',
        'victim_type': 'player',
    }
    enough = {key: {'counters': {'charge': 3}}}
    low = {key: {'counters': {'charge': 2}}}
    hit = Observation('damage-dealt', facts, enough, enough)
    assert graph.bind_pending(edge, hit)[0] is True
    for window in ('objects', 'resolution'):
        assert graph.bind_pending(edge, replace(hit, **{window: low}))[0] is False
        assert graph.bind_pending(edge, replace(hit, **{window: {}}))[0] is None
