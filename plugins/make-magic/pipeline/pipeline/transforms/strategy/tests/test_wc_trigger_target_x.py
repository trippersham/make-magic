"""A trigger can identify the affected objects without owning the X that limits them."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    EMPTY,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_entry_bindings import issue
from pipeline.transforms.strategy.typed_guards import AnnouncedValue, PredicateContext

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
X = {'from': 'action', 'property': 'effective_x'}
ENTRY = 'creature-enters-battlefield'
BUDGET = {'kind': 'total-mana-value', 'maximum': X, 'snapshot': 'objects'}
LIMIT = {'kind': 'up-to', 'amount': X}


def document(action, count, result, fragment='t:creature', **fields):
    obj = dict(OBJ, zone='battlefield', fragment=fragment, controller='either')
    slot = named('victims', targeting=True, count=count, eligible=obj, **fields)
    return Extraction.model_validate(issue(dict(EMPTY, abilities=[dict(action, targets=[slot], effects=[result])])))


@pytest.mark.parametrize('budget', [False, True])
def test_entry_has_conditional_ports_but_cannot_borrow_an_unbound_cast(budget):
    if budget:
        text = (
            'When this creature enters, destroy any number of target artifacts and/or enchantments '
            'with total mana value X or less.'
        )
        source = card('Rampaging Yao Guai', 'Creature — Bear Mutant', text, mana_cost='{X}{G}{G}{G}')
        effect = dict(RESULT, event='permanent-destroyed', subject=ref('victims'))
        candidate = dict(card('Sol Ring', 'Artifact'), cmc=1)
        fragment, count, field, event = '(t:artifact or t:enchantment)', BUDGET, 'maximum', ENTRY
    else:
        text = 'When The Rollercrusher Ride enters, it deals X damage to each of up to X target creatures.'
        source = card('The Rollercrusher Ride', 'Legendary Enchantment', text, mana_cost='{X}{2}{R}')
        effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('victims'), amount=None)
        candidate = dict(card('Dusk Legion Duelist', 'Creature — Vampire Soldier'), cmc=2)
        fragment, count, field, event = 't:creature', LIMIT, 'amount', 'permanent-enters-battlefield'
    action = dict(TRIGGER, triggers=[trigger(event, subject='self')])
    packet = document(action, count, effect, fragment)
    graph = deck((source, packet), (candidate, Extraction.model_validate(EMPTY)))
    query = Selector(0, 'permanent-destroyed' if budget else 'damage-dealt', line=1, trigger=event)
    result = observe(graph, Selector(0, event, line=0), query, participant=0)
    assert result.status == 'supported'
    result.verify()
    (edge,) = graph.select(query)
    (target,) = graph.select(Selector(0, 'became-target', trigger=event))
    assert edge.source_id == target.source_id and edge.action_id == target.action_id
    assert edge.trigger and edge.output and target.selection_id == 'victims'
    assert edge.payment_id is None and not graph.gaps
    unpriced = compile_card(packet, [text], dict(source, mana_cost=None), 0)
    assert unpriced.gaps == {1}
    (diagnostic,) = unpriced.diagnostics
    assert diagnostic.code == 'trigger-target-x-unsupported'
    assert diagnostic.pointer == f'/abilities/0/participants/0/count/{field}'
    objects = {'0': source, '1': candidate, 'other': card('Command Tower', 'Land')}
    incoming = Observation(event, {'actor': 'you', 'object': '0'}, objects)
    assert incoming.check(edge.trigger, holder='0') is True
    assert incoming.check(edge.trigger, holder='another') is False
    assert incoming.check(edge.trigger, holder=None) is None
    (cast,) = [a for a, p in graph.native if a.position == 0 and p.event == 'spell-cast']
    paid = CastPaymentTotal('cast', cast.object_id, 'you', 4)
    use = action_values(graph, cast, actor='you', identity='cast', chosen_x=1, payment=paid)
    assert use.owns(graph, cast) and not use.owns(graph, edge) and use.payment == paid
    fake = AnnouncedValue(edge.source_id, 'cast', 1)
    member = Member('1', 'object', 1, controller='opponent', zone='battlefield')
    for port in (target, edge):
        with pytest.raises(ValueError, match='admitted spell action'):
            action_values(graph, port, actor='you', identity='cast', chosen_x=1)

        def check(members, context=None, port=port):
            return graph.participants(
                port,
                {'victims': members},
                actor='you',
                context=context,
                scalars={('action', 'effective_x'): 9, ('announcement', 'X'): 9},
            )

        for ctx in (
            None,
            use.context(),
            replace(use.context(), action=port.source_id),
            PredicateContext(use.context().facts, objects, action=port.source_id, announcement=fake),
        ):
            for selection in ((), (member,), (member, replace(member, identity='second'))):
                answer = check(selection, ctx)
                assert answer.possible is None and answer.evidence is None
        assert check((member, member)).possible is False
        assert check((replace(member, zone='graveyard'),)).possible is False
        assert port.output
        facts: dict = {
            'source': '0',
            'actor': 'you' if port is target else 'opponent',
            'object': '1',
            'origin': 'battlefield',
        }
        if port is edge and not budget:
            facts.update(amount=7, dealer='0', dealer_controller='you', combat=False, victim_type='creature')
        pending = Observation(port.output.event, facts, objects, action=port.source_id, trigger=incoming)
        assert pending.check(port.output, holder='0', producer=True) is True
        for proposal in (
            pending,
            replace(pending, announcement=fake),
            replace(pending, cast_payment=paid),
            replace(pending, announcement=use, cast_payment=paid),
        ):
            assert graph.bind_pending(port, proposal)[0] is None
        assert graph.bind_pending(port, replace(pending, facts=dict(facts, object='other')))[0] is False


@pytest.mark.parametrize('action', [SPELL, dict(ACT, cost=dict(BASE, mana='{X}'))])
@pytest.mark.parametrize('count', [LIMIT, BUDGET, dict(LIMIT, amount=dict(X, plus=1))])
def test_priced_targets_still_lock_at_announcement(action, count):
    text = ('' if action is SPELL else '{X}: ') + 'Untap up to X target creatures.'
    source = card('Selection', 'Instant' if action is SPELL else 'Creature', text, mana_cost='{X}{U}')
    untap = dict(RESULT, event='untap', subject=ref('victims'))
    packet = document(action, count, untap)
    compiled = compile_card(packet, [text], source, 0)
    assert not compiled.abilities and compiled.gaps == {1}
    assert any(d.reason == 'A target count locks chosen_x before resolution' for d in compiled.diagnostics)
    field = 'maximum' if 'maximum' in count else 'amount'
    chosen = {**count, field: dict(count[field], property='chosen_x')}
    valid = document(action, chosen, untap)
    assert not compile_card(valid, [text], source, 0).gaps


@pytest.mark.parametrize(
    'count,group',
    [(dict(LIMIT, kind='exact'), None), (dict(LIMIT, amount=dict(X, plus=1)), None), (LIMIT, 'controller')],
)
def test_only_results_depending_on_a_trigger_target_need_its_bound(count, group):
    text = 'When this creature enters, untap target creatures. Draw a card.'
    action = dict(TRIGGER, triggers=[trigger(ENTRY, subject='self')])
    untap = dict(RESULT, event='untap', subject=ref('group'))
    slot = named('group', count=count, targeting=True, group_by=group)
    action.update(targets=[slot], effects=[untap, DRAW])
    source = card('Group', 'Creature', text)
    packet = Extraction.model_validate(issue(dict(EMPTY, abilities=[action])))
    graph = deck((source, packet))
    (edge,) = graph.select(Selector(0, 'untap'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.participants(edge, {'group': ()}).possible is None
    assert (
        graph.bind_pending(
            edge, Observation('untap', {'actor': 'you', 'object': '0', 'origin': 'battlefield'}, {'0': source})
        )[0]
        is None
    )
    assert graph.bind_pending(draw, Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {}))[0] is True


def test_non_targeting_trigger_keeps_its_own_evidence():
    text = 'When this creature enters, untap up to X creatures.'
    slot = named('group', count=LIMIT, targeting=False)
    effect = dict(RESULT, event='untap', subject=ref('group'))
    action = dict(TRIGGER, triggers=[trigger(ENTRY, subject='self')], targets=[slot], effects=[effect])
    source = card('Choice', 'Creature', text)
    graph = deck((source, Extraction.model_validate(issue(dict(EMPTY, abilities=[action])))))
    (edge,) = graph.select(Selector(0, 'untap'))
    assert not graph.gaps and not graph.select(Selector(0, 'became-target'))
    assert graph.participants(edge, {'group': ()}).possible is None
    assert (
        graph.bind_pending(
            edge, Observation('untap', {'actor': 'you', 'object': '0', 'origin': 'battlefield'}, {'0': source})
        )[0]
        is True
    )
