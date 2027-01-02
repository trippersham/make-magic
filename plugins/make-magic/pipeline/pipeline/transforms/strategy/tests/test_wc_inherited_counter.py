"""A recipient's typed counter test can supply the restriction on a linked grant."""

import pytest

from pipeline.transforms.strategy.card_rules import RequiredEvent
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_recovery import CAULDRON
from pipeline.transforms.strategy.tests.test_trigger_links import CLAUSE, OTHER, activation
from pipeline.transforms.strategy.tests.test_wc_inherited_recipient import (
    CONDITION,
    KIND,
    POSITIVE,
    PRESENT,
    declarations,
    graph_for,
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def typed(condition=POSITIVE, actor='either'):
    actions = declarations(condition, clause=CLAUSE, actor=actor)
    actions[1]['effects'][0]['conditions'] = []
    return actions


@pytest.mark.parametrize('condition', [POSITIVE, PRESENT])
def test_guard_alone_preserves_the_named_activation_and_holder_proof(condition):
    actions = typed(condition)
    move, counter = actions[-2:]
    move['id'] = 'collect'
    move['effects'][0]['result_id'] = 'collected'
    counter['created_by'] = ref('collect', 'action')
    counter['triggers'][0]['same_as'] = ref('collected')
    graph = graph_for(actions, (OTHER, packet(activation())))
    assert not graph.gaps
    (route,) = graph.traverse().inherited_activations
    assert route.grant.declaration == packet(*actions).abilities[1]
    assert not route.grant.conditions and CONDITION in route.grant.evidence
    assert route.exile.position == route.grant.position == 0
    assert graph.dependency_roles(route.recipient.source)['trigger'] == (route.exile,)
    assert route.recipient.participant == ('printed', 3)
    assert route.donor.position == 1 and route.donor.cost and route.donor.cost.tap
    assert route.donor.output and route.donor.output.event == 'draw-a-card'
    assert not graph.select(Selector(3, 'draw-a-card'))

    (need,) = graph.requires(route.grant)
    assert isinstance(need, RequiredEvent) and need.window == 'on-holder' and need.clause == CONDITION
    placed = Observation('counter-placed', {'object': 'ally', 'counter_kind': '+1/+1'}, {})
    assert need.compatible(placed, holder='ally') is True
    assert need.compatible(placed, holder='other') is False
    assert need.compatible(placed) is None
    assert need.compatible(Observation('counter-placed', {'object': 'ally'}, {}), holder='ally') is None
    wrong = Observation('counter-placed', {'object': 'ally', 'counter_kind': 'charge'}, {})
    assert need.compatible(wrong, holder='ally') is False
    assert need.compatible(placed, holder='ally') is True


@pytest.mark.parametrize(
    'condition',
    [KIND, f'{KIND} && event.counter_count >= 0', f'{PRESENT} && event.token', POSITIVE.replace('+1/+1', 'charge')],
)
def test_omitted_prose_cannot_hide_an_invalid_restriction(condition):
    graph = graph_for(typed(condition))
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
    assert not graph.traverse().inherited_activations
    assert graph.select(Selector(0, 'counter-placed')) and graph.provisions


@pytest.mark.parametrize('broken', ['issuer', 'recipient', 'exile', 'donor', 'extra'])
def test_grant_still_needs_the_same_printed_recipient_and_exile_group(broken):
    actions = typed()
    grant = actions[1]['effects'][0]
    source = CAULDRON
    if broken == 'issuer':
        source = dict(source, name='Other issuer')
    elif broken == 'recipient':
        grant['subject']['controller'] = 'either'
    elif broken == 'exile':
        grant['inherit']['source'] = ref('gone')
    elif broken == 'donor':
        grant['inherit']['eligible']['fragment'] = 't:artifact'
    else:
        grant['conditions'] = [CONDITION, 'you control']
    graph = graph_for(actions, source=source)
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
    assert not graph.traverse().inherited_activations
    assert graph.select(Selector(0, 'counter-placed')) and graph.provisions


def test_actor_restriction_survives_on_the_trigger_without_narrowing_the_exile():
    objects = {'donor': card('Scribe', 'Creature')}
    facts = {'object': 'donor', 'origin': 'graveyard', 'token': False}
    for actor, allowed in [('either', True), ('you', False), ('either', True)]:
        graph = graph_for(typed(actor=actor))
        assert not graph.gaps
        (route,) = graph.traverse().inherited_activations
        trigger = route.recipient.source.trigger
        assert trigger and route.exile.output
        holder = route.exile.object_id
        other = Observation('card-exiled', dict(facts, actor='opponent'), objects)
        assert other.check(route.exile.output, holder=holder, producer=True) is True
        assert other.check(trigger, holder=holder) is allowed
        if actor == 'you':
            assert Observation('card-exiled', facts, objects).check(trigger, holder=holder) is None
            own = Observation('card-exiled', dict(facts, actor='you'), objects)
            assert own.check(trigger, holder=holder) is True


def test_linked_grant_requires_the_same_exiling_source():
    from dataclasses import replace

    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts

    graph = graph_for(typed())
    (loan,) = graph.traverse().inherited_activations
    source = loan.grant
    present = RestrictionFacts(
        source.source_id,
        source.object_id,
        source_remained=True,
        zone_at_trigger='battlefield',
        zone_at_resolution='battlefield',
    )
    assert graph.check_restrictions(source, present).possible is True
    assert graph.check_restrictions(source, replace(present, source_remained=None)).possible is None
    assert graph.check_restrictions(source, replace(present, source_remained=False)).possible is False
    assert graph.check_restrictions(source, replace(present, zone_at_resolution='graveyard')).possible is False
    assert graph.check_restrictions(source, present).possible is True


def test_linked_keyword_gives_one_ability_without_turning_a_cost_into_a_result():
    from pipeline.transforms.strategy.tests.test_wc_keyword_identity import printed

    graph = graph_for(typed(), printed())
    loans = [
        r
        for r in graph.traverse().inherited_activations
        if r.donor.position == 4 and r.recipient.participant == ('printed', 3)
    ]
    (loan,) = loans
    assert loan.donor.keyword_rule == 'commander-ninjutsu'
    assert loan.donor.cost and loan.donor.cost.mana == '{U}{B}'
    assert [r.output.event for r in loan.results if r.output] == ['creature-enters-battlefield']
    assert all(r.action_id == loan.donor.action_id for r in loan.results)
    assert not graph.select(Selector(3, 'creature-enters-battlefield', origin='hand'))
