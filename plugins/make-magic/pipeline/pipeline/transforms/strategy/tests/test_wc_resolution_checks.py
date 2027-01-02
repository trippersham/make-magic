"""A resolution condition belongs to its named holder, including in a shared election."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct participant requirements')
TRIGGERED = dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None)


def check(condition, who='self'):
    guard = {'slot': 'object', 'snapshot': 'resolution', 'fragment': '', 'condition': condition}
    return {'participant': ref(who), 'guard': guard}


@pytest.mark.parametrize('mine', [False, True])
def test_draw_step_checks_the_artifact_at_resolution_instead_of_the_player(mine):
    if mine:
        name = 'Howling Mine'
        text = (
            "At the beginning of each player's draw step, if this artifact is untapped, "
            'that player draws an additional card.'
        )
        result = effect(event='draw-a-card', subject=ref('trigger'), quantity=1, requires=[check('!event.tapped')])
    else:
        name = 'Mana Vault'
        text = 'At the beginning of your draw step, if this artifact is tapped, it deals 1 damage to you.'
        result = effect(
            event='damage-dealt', recipient=ref('you'), source=ref('self'), amount=1, requires=[check('event.tapped')]
        )
    step = {'step': 'draw-step', 'player': 'either' if mine else 'you'}
    action = dict(TRIGGERED, triggers=[step], effects=[result])
    graph = deck((card(name, 'Artifact', text), packet(action)))
    (edge,) = graph.select(Selector(0, result['event']))
    assert edge.output and edge.output.subject == 'player' and edge.printed_result and edge.printed_result.check
    key = edge.object_id
    facts = {'actor': 'you', 'object': 'you', 'dealer': key, 'victim_type': 'player', 'tapped': not mine}
    if not mine:
        facts.update(combat=False, dealer_controller='you')
    for state, expected in [(not mine, True), (mine, False), (None, None), (1, None)]:
        current = {'you': {'tapped': not mine}, 'other': {'tapped': not mine}}
        if state is not None:
            current[key] = {'tapped': state}
        hit = Observation(result['event'], facts, {key: {'tapped': not mine}}, current)
        assert graph.bind_pending(edge, hit)[0] is expected


def amulet(participant='self', *, after=False, condition='event.charge_counters >= 4'):
    threshold = 'if there are four or more charge counters on it'
    offer = 'you may remove those counters and transform it.'
    text = (
        'Whenever you cast an instant or sorcery spell, put a charge counter on this artifact. '
        f'Then {threshold}, {offer}'
    )
    source = card('Primal Amulet', 'Artifact', text)
    counter = {'subject': ref('self'), 'counter_kind': 'charge', 'placer': None}
    put = effect(event='counter-placed', quantity=1, optional=False, **counter)
    remove = effect(
        event='counter-removed',
        quantity=None,
        result_id='remove',
        optional=True,
        conditions=[threshold, offer],
        requires=[check(condition, participant)],
        **counter,
    )
    put['result_id'] = 'placed'
    if after:
        remove['requires'].append({'succeeded': 'placed'})
    turn = effect(
        event='permanent-transformed',
        subject=ref('self'),
        optional=ref('remove', 'action'),
        conditions=[threshold, offer],
    )
    match = trigger('spell-cast', fragment='(t:instant or t:sorcery)')
    return deck((source, packet(dict(TRIGGERED, triggers=[match], effects=[put, remove, turn]))))


def test_the_optional_instruction_uses_one_threshold_on_the_same_artifact():
    graph = amulet()
    (put,) = graph.select(Selector(0, 'counter-placed'))
    (remove,) = graph.select(Selector(0, 'counter-removed'))
    (turn,) = graph.select(Selector(0, 'permanent-transformed'))
    assert remove.optional_choice and remove.optional_choice == turn.optional_choice
    assert graph.dependency_roles(turn) == {'choice': (remove,)}
    assert put.quantity == 1 and not put.optional and remove.quantity is None
    holder = put.object_id
    facts = {'actor': 'you', 'object': holder, 'stack_identity': 'ability', 'choice': 'accept'}
    assert graph.bind_pending(put, Observation('counter-placed', facts, {}))[0] is True
    for edge in (remove, turn):
        assert edge.output
        for n, want in [(3, False), (4, True), (6, True), (None, None), (True, None)]:
            current = {holder: {'charge_counters': n}, 'other': {'charge_counters': 6}}
            pending = Observation(edge.output.event, facts, {}, current)
            assert graph.bind_pending(edge, pending)[0] is want
        current = {holder: {'charge_counters': 4}}
        for change in ({'object': 'other'}, {'source': 'other'}, {'choice': 'decline'}):
            pending = Observation(edge.output.event, facts | change, {}, current)
            assert graph.bind_pending(edge, pending)[0] is False
    wrong = Observation('counter-removed', dict(facts, counter_kind='luck'), {}, current)
    assert graph.bind_pending(remove, wrong)[0] is False
    exact = Observation('counter-removed', dict(facts, amount=1), {}, current)
    assert graph.bind_pending(remove, exact)[0] is None
    partial = replace(graph, abilities=(put, turn))
    pending = Observation('permanent-transformed', facts, {}, current)
    assert partial.bind_pending(turn, pending)[0] is None
    for supplier in (None, put.branch):
        broken = replace(turn, choice_from=supplier)
        partial = replace(graph, abilities=(put, remove, broken))
        assert partial.bind_pending(broken, pending)[0] is None


@pytest.mark.parametrize(
    'change',
    [
        {'participant': 'absent'},
        {'condition': 'event.charge_counters >= 4 || event.paid'},
        {'condition': 'event.object == event.source'},
        {'condition': 'event.attached_to == event.attack_target'},
    ],
)
def test_rejected_check_blocks_the_shared_choice_but_not_placement(change):
    graph = amulet(**change)
    assert graph.gaps and graph.select(Selector(0, 'counter-placed'))
    assert not graph.select(Selector(0, 'counter-removed'))
    assert not graph.select(Selector(0, 'permanent-transformed'))


def test_a_named_placement_can_supply_the_same_holder_only_on_its_success_route():
    graph = amulet('placed', after=True)
    (put,) = graph.select(Selector(0, 'counter-placed'))
    (remove,) = graph.select(Selector(0, 'counter-removed'))
    assert graph.dependency_roles(remove) == {'after': (put,)}
    assert remove.output and remove.output.subject == 'self'
    assert not amulet('placed').select(Selector(0, 'counter-removed'))


def test_landmark_counter_checks_use_only_the_same_holders_object_facts():
    from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
    from pipeline.transforms.strategy.tests.test_transform_land_faces import MAP

    source = card(MAP[1], MAP[2], MAP[5])
    cost = dict(BASE, mana='{1}', events=[TAP])
    condition = 'event.counter_kind == "landmark" && event.counter_count >= 3'
    threshold = 'if there are three or more landmark counters on it'
    turn = effect(
        event='permanent-transformed', subject=ref('self'), conditions=[threshold], requires=[check(condition)]
    )
    use = dict(ACTION, kind='activated', participants=[], cost=cost, effects=[turn])
    graph = deck((source, packet(use, unsupported=[{'line': 1, 'reason': 'Isolate the transformation condition.'}])))
    (edge,) = graph.select(Selector(0, 'permanent-transformed'))
    for kind, count, expected in [('landmark', 3, True), ('charge', 3, False), ('landmark', 2, False), (None, 4, None)]:
        current = {edge.object_id: {'counter_kind': kind, 'counter_count': count}}
        facts = {'object': edge.object_id, 'actor': 'you'}
        assert graph.bind_pending(edge, Observation('permanent-transformed', facts, {}, current))[0] is expected
