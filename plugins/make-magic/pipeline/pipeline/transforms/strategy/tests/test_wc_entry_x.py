"""The native cast fixes X before the entering permanent's trigger selects its targets."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import ActionValues, action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_x import Resolution
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_ability_selection import PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_modify_x import TEXT, native
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import CHOSEN, EFFECTIVE, multiplier, upgrade
from pipeline.transforms.strategy.tests.test_wc_trigger_target_x import BUDGET, ENTRY, document

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
ENTERS = 'permanent-enters-battlefield'
RIDE = card(
    'The Rollercrusher Ride',
    'Legendary Enchantment',
    'When The Rollercrusher Ride enters, it deals X damage to each of up to X target creatures.',
    mana_cost='{X}{2}{R}',
)
HIT = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('victims'), amount=EFFECTIVE)
BODY = card('Llanowar Elves', 'Creature — Elf Druid')
ONE = Member('a', 'object', 1, controller='opponent', zone='battlefield')
TWO = replace(ONE, identity='b')


def ride(amount, subject='self'):
    action = dict(TRIGGER, triggers=[trigger(ENTERS, subject=subject)])
    return document(action, {'kind': 'up-to', 'amount': amount}, HIT)


def arrival(graph, event=ENTERS, *, x=1):
    cast = native(graph, 0)
    use = action_values(graph, cast, actor='you', identity='first', chosen_x=x)
    facts = {'object': '0', 'actor': 'you', 'origin': 'stack', 'cast': True, 'caster': 'you', 'cast_id': 'first'}
    return Observation(event, facts, {'0': graph.cards[0]}, announcement=use)


def select(graph, edge, entry, members):
    query = Observation(edge.output.event, {}, {}, trigger=entry, action=edge.source_id)
    return graph.participants(edge, {'victims': members}, actor='you', context=query.context())


@pytest.mark.parametrize('amount', [CHOSEN, EFFECTIVE])
def test_entry_uses_the_modified_value_for_both_target_count_and_damage(amount):
    rule = card('Unbound Flourishing', 'Enchantment', TEXT)
    graph = deck((RIDE, ride(amount)), (BODY, packet()), (rule, packet(upgrade(multiplier()))))
    assert not graph.gaps
    (hit,) = graph.select(Selector(0, 'damage-dealt', trigger=ENTERS))
    (target,) = graph.select(Selector(0, 'became-target', trigger=ENTERS))
    assert graph.dependencies(hit) == (target,)
    entry = arrival(graph)
    assert isinstance(entry.announcement, ActionValues)
    (bound,) = graph.provisions
    proof = Resolution(bound, native(graph, 0), 'first', 'you')
    use = replace(entry.announcement, resolved=(proof,))
    assert (use.chosen_x, use.effective_x) == (1, 2)
    doubled = replace(entry, announcement=use)
    for edge in (hit, target):
        assert select(graph, edge, entry, (ONE, TWO)).possible is False
        assert select(graph, edge, doubled, (ONE, TWO, replace(ONE, identity='c'))).possible is False
        assert select(graph, edge, doubled, ()).possible is True
        group = select(graph, edge, doubled, (ONE, TWO))
        assert group.possible is True and group.evidence
        assert edge.output
        facts: dict = {'actor': 'you', 'object': 'a', 'origin': 'battlefield'}
        if edge is hit:
            facts.update(actor='opponent', dealer='0', dealer_controller='you', victim_type='creature', combat=False)
        pending = Observation(
            edge.output.event,
            facts,
            {'0': RIDE, 'a': BODY, 'b': BODY, 'c': BODY},
            trigger=doubled,
            participants=group.evidence,
        )
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is True and outcome.observed
        if edge is hit:
            assert outcome.observed.facts['amount'] == 2
            assert graph.bind_pending(edge, replace(pending, facts=dict(facts, amount=1)))[0] is False
        assert graph.bind_pending(edge, replace(pending, facts=dict(facts, object='c')))[0] is False
        assert graph.bind_pending(edge, replace(pending, participants=None))[0] is None
        assert graph.bind_pending(edge, replace(pending, trigger=entry))[0] is False
        other = replace(use, identity='second', resolved=(replace(proof, identity='second'),))
        separate = replace(doubled, announcement=other, facts=dict(entry.facts, cast_id='second'))
        assert select(graph, edge, separate, (ONE, TWO)).possible is True
        assert graph.bind_pending(edge, replace(pending, trigger=separate))[0] is False
        unknown = replace(doubled, announcement=None)
        assert graph.bind_pending(edge, replace(pending, trigger=unknown))[0] is None


def test_entry_cannot_take_x_from_a_different_cast_or_an_unresolved_choice():
    graph = deck((RIDE, ride(CHOSEN)), (BODY, packet()), (RIDE, ride(CHOSEN)))
    (hit,) = graph.select(Selector(0, 'damage-dealt'))
    entry = arrival(graph)
    assert isinstance(entry.announcement, ActionValues)
    other = action_values(graph, native(graph, 2), actor='you', identity='first', chosen_x=1)
    for changed in (
        None,
        other,
        replace(entry.announcement, chosen_x=None),
        replace(entry.announcement, resolved=None),
    ):
        assert select(graph, hit, replace(entry, announcement=changed), (ONE,)).possible is None
    for fields, expected in [
        ({'cast_id': None}, None),
        ({'cast': None}, None),
        ({'origin': None}, None),
        ({'cast_id': 'other'}, False),
        ({'object': '2'}, False),
        ({'caster': 'opponent'}, False),
        ({'cast': False}, False),
        ({'origin': 'graveyard'}, False),
        ({'token': True}, False),
    ]:
        assert select(graph, hit, replace(entry, facts=entry.facts | fields), (ONE,)).possible is expected
    assert select(graph, hit, entry, (ONE,)).possible is True
    zero = replace(entry, announcement=replace(entry.announcement, chosen_x=0))
    assert select(graph, hit, zero, ()).possible is True
    assert select(graph, hit, zero, (ONE,)).possible is False
    assert select(graph, hit, replace(entry, event=ENTRY), (ONE,)).possible is False
    for source, doc in [(dict(RIDE, mana_cost='{3}{R}'), ride(CHOSEN)), (RIDE, ride(CHOSEN, 'other'))]:
        failed = deck((source, doc))
        assert failed.gaps and not failed.select(Selector(0, 'damage-dealt'))


def test_same_entry_evidence_limits_an_artifact_target_budget():
    text = (
        'When this creature enters, destroy any number of target artifacts and/or enchantments '
        'with total mana value X or less.'
    )
    source = card('Rampaging Yao Guai', 'Creature — Bear Mutant', text, mana_cost='{X}{G}{G}{G}')
    action = dict(TRIGGER, triggers=[trigger(ENTRY, subject='self')])
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('victims'))
    doc = document(action, BUDGET, destroy, '(t:artifact or t:enchantment)')
    graph = deck((source, doc), (dict(card('Sol Ring', 'Artifact'), cmc=1), packet()))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'permanent-destroyed'))
    entry = arrival(graph, ENTRY)
    assert select(graph, edge, entry, (ONE, TWO)).possible is False
    group = select(graph, edge, entry, (ONE,))
    assert group.possible is True and group.evidence
    facts = {'actor': 'opponent', 'object': 'a', 'origin': 'battlefield'}
    pending = Observation(
        'permanent-destroyed', facts, {'a': graph.cards[1]}, trigger=entry, participants=group.evidence
    )
    assert graph.bind_pending(edge, pending)[0] is True


def test_one_target_is_fixed_while_entry_damage_uses_the_cast():
    source = card(
        "Ajani's Anguish",
        'Enchantment',
        'When this enchantment enters, it deals X damage to any target.',
        mana_cost='{X}{R}',
    )
    eligible = {'one_of': {'player': PLAYER, 'permanent': dict(PERMANENT, controller='either')}}
    victim = named('victims', targeting=True, eligible=eligible)
    action = dict(
        ACTION,
        kind='triggered',
        triggers=[trigger(ENTERS, subject='self')],
        created_by=None,
        missing_trigger=None,
        participants=[victim],
        effects=[effect(HIT, optional=False)],
    )
    graph = deck((source, packet(action)), (BODY, packet()))
    assert not graph.gaps
    entry = arrival(graph, x=3)
    assert isinstance(entry.announcement, ActionValues)
    absent = replace(entry, announcement=None)
    (target,) = graph.select(Selector(0, 'became-target'))
    target_facts = {'actor': 'you', 'object': 'a', 'origin': 'battlefield'}
    objects = {'0': source, 'a': BODY}
    assert graph.bind_pending(target, Observation('became-target', target_facts, objects, trigger=absent))[0] is True
    hits = graph.select(Selector(0, 'damage-dealt'))
    assert len(hits) == 2
    for hit in hits:
        assert hit.output
        player = hit.output.subject == 'player'
        member = Member('rival', 'player') if player else ONE
        assert select(graph, hit, absent, (member,)).possible is True
        assert select(graph, hit, absent, ()).possible is False
        assert select(graph, hit, entry, (ONE, TWO)).possible is False
        valid = select(graph, hit, entry, (member,))
        assert valid.possible is True and valid.evidence
        facts: dict = {
            'actor': 'opponent',
            'object': member.identity,
            'combat': False,
            'dealer': '0',
            'dealer_controller': 'you',
        }
        if player:
            facts.update(victim_type='player')
        else:
            facts.update(victim_type='creature', origin='battlefield')
        proposal = Observation('damage-dealt', facts, objects, trigger=entry, participants=valid.evidence)
        result = graph.replace_pending(hit, proposal, ())
        assert result.observed and result.observed.facts['amount'] == 3
        assert graph.bind_pending(hit, replace(proposal, trigger=absent))[0] is None
        assert graph.bind_pending(hit, replace(proposal, facts=dict(facts, amount=2)))[0] is False
        assert graph.bind_pending(hit, replace(proposal, facts=dict(facts, object='someone-else')))[0] is False
        next_cast = replace(entry.announcement, identity='second')
        other = replace(entry, announcement=next_cast, facts=dict(entry.facts, cast_id='second'))
        assert graph.bind_pending(hit, replace(proposal, trigger=other))[0] is False
