"""A chosen damage source supplies one hit. Both amounts need that same prevention."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import damage_rules
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_damage_prevention import SAME_CAUSE
from pipeline.transforms.strategy.tests.test_damage_rules import YOU, damage, proposed, spark
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_mixed_prevention_selection import reflection
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_quantities import HIT, outcome

CLAUSE = 'The next time a source of your choice would deal damage to you this turn, prevent that damage.'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_citing_a_preventer_cannot_turn_a_pending_hit_into_its_receipt():
    source, doc = reflection()
    graph, producer = spark((source, doc))
    (rule,) = graph.modifiers
    edge = next(e for e in graph.select(Selector(1, 'damage-dealt')) if e.output and e.output.subject == 'player')
    hit = replace(proposed(object='1'), objects={'1': source})
    (saved,) = graph.replace_pending(producer, hit, [rule]).consequences
    assert graph.damage_listener(edge, saved) is True
    alleged = Observation('damage-prevented', saved.facts, saved.objects, cause=rule.source_id)
    assert graph.damage_listener(edge, alleged) is not True
    assert graph.damage_listener(edge, replace(saved, producer_key=producer.key)) is False
    assert graph.damage_listener(edge, replace(saved, facts=dict(saved.facts, amount=4))) is False
    assert graph.damage_listener(edge, saved) is True


def mirror(name='Mirror', slot='choice'):
    text = (
        f'{CLAUSE} When damage is prevented this way, {name} deals that much damage to '
        "that source's controller and you draw that many cards."
    )
    choice = named(slot, eligible=OBJ)
    disposition = {'kind': 'prevent-next', 'chosen': ref(slot), 'duration': 'this-turn'}
    claim = {'kind': 'pending', 'match': damage('you', 'player'), 'clause': CLAUSE, 'disposition': disposition}
    protect = dict(SPELL, id='shield', moves_library=False, targets=[choice], effects=[dict(RESULT, replace=claim)])
    entry = trigger('damage-prevented', subject='player', amount=None, guards=[SAME_CAUSE])
    reflect = dict(
        RESULT,
        event='damage-dealt',
        source=ref('self'),
        amount=HIT,
        recipient=ref('trigger', 'source', 'controller'),
        optional=False,
    )
    draw = dict(DRAW, subject=YOU, quantity=HIT, optional=False)
    effects = dict(
        TRIGGER,
        occurrence=2,
        created_by=ref('shield', 'action'),
        moves_library=True,
        triggers=[entry],
        effects=[reflect, draw],
    )
    return card(name, 'Instant', text), packet(protect, effects)


def scope(rule, dealer='bolt'):
    return damage_rules.NextPrevention(rule, 'cast-a', 'turn-a', 'turn-a', 0, Member(dealer, 'object'), 'me')


def incoming(**changes):
    facts = {'dealer': 'bolt', 'dealer_controller': 'opponent', 'dealer_controller_id': 'rival', 'source': 'other'}
    return proposed(player=True, **(facts | changes))


def test_only_the_first_matching_hit_for_this_cast_is_eligible():
    graph, producer = spark(mirror(), player=True)
    (rule,) = graph.modifiers
    witness = scope(rule, '0')
    hit = proposed(player=True)
    assert graph.matches_replacement(rule, producer, hit) is None
    assert graph.replace_pending(producer, hit, [rule]).status == 'unknown'

    def check(**changes):
        return graph.replace_pending(producer, hit, [rule], preventions=[replace(witness, **changes)])

    assert check().prevented == 3
    for change in (
        {'prior': 1},
        {'hit_turn': 'turn-b'},
        {'protected': 'them'},
        {'chosen': Member('different', 'object')},
        {'chosen': Member('0', 'player')},
    ):
        result = check(**change)
        assert result.observed and result.prevented == 0 and rule.key not in result.applied
    for change in (
        {'prior': None},
        {'turn': None},
        {'hit_turn': None},
        {'cast_id': None},
        {'protected': None},
        {'chosen': Member(None, 'object')},
    ):
        result = check(**change)
        assert result.status == 'unknown' and not result.consequences
    assert check(cast_id='cast-b').prevented == check().prevented == 3


def test_unpreventable_hit_survives_without_a_source_choice():
    graph = deck(mirror())
    (rule,) = graph.modifiers
    assert graph.external_damage(incoming(), [rule]).status == 'unknown'
    for choices in ([], [scope(rule)]):
        result = graph.external_damage(incoming(preventable=False), [rule], preventions=choices)
        assert result.observed and result.observed.facts['amount'] == 3
        assert result.prevented == 0 and all(e.event != 'damage-prevented' for e in result.consequences)


def test_prevention_schema_exposes_only_the_choice_and_duration():
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input

    source, doc = mirror(slot='chosen')
    schema = Extraction.model_json_schema()
    checked_document(doc.model_dump_json(by_alias=True).encode(), schema)
    fields = schema['$defs']['PreventNext']['properties']
    assert set(fields) == {'kind', 'chosen', 'duration'}
    assert all(field.get('description') for field in fields.values())
    (example,) = fields['chosen']['examples']
    raw = doc.model_dump(mode='json', by_alias=True)
    disposition = raw['abilities'][0]['effects'][0]['replace']['disposition']
    assert disposition['chosen'] == example
    assert 'event.trigger_dealer_controller' in ability_prompt(card_input(source))
    for invalid in ({'amount': None}, {'result': None}, {'duration': 'next-turn'}, {'chosen': ref('chosen', 'source')}):
        with pytest.raises(ValueError):
            ev.PreventNext.model_validate(disposition | invalid)


def test_controller_is_the_dealers_at_the_hit_not_the_preventer_or_another_opponent():
    graph = deck(mirror(slot='marked'))
    assert not graph.gaps
    (rule,) = graph.modifiers
    (damage_edge,) = graph.select(Selector(0, 'damage-dealt'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    choice = scope(rule)
    choice = replace(choice, chosen=replace(choice.chosen, controller='old-controller'))

    def apply(**changes):
        return graph.external_damage(incoming(**changes), [rule], preventions=[choice])

    resolved = apply()
    (receipt,) = resolved.consequences
    assert resolved.prevented == 3 and resolved.observed is None
    assert receipt.trigger and receipt.trigger.facts['source'] == 'other'
    assert isinstance(receipt, damage_rules.PreventionReceipt)
    assert receipt.scope is choice and receipt.producer_key == rule.key and receipt.cause == rule.source_id
    assert receipt.facts['source'] == rule.object_id and receipt.facts['dealer'] == 'bolt'
    assert receipt.facts['object'] == 'me' and receipt.facts['dealer_controller_id'] == 'rival'
    assert graph.matches_outcome(damage_edge, resolved) is graph.matches_outcome(draw, resolved) is True

    def returned(saved, **changes):
        facts = {
            'object': 'rival',
            'actor': 'opponent',
            'dealer': rule.object_id,
            'dealer_controller': 'you',
            'combat': False,
            'victim_type': 'player',
        }
        return outcome(damage_edge, saved, **(facts | changes))

    def check(saved, **changes):
        return graph.trigger_quantity(damage_edge, saved, returned(saved, **changes), actor='me').possible

    reflected = returned(receipt)
    drawn = outcome(draw, receipt, object='me', actor='you')
    for edge, result in ((damage_edge, reflected), (draw, drawn)):
        proof = graph.trigger_quantity(edge, receipt, result, actor='me')
        assert proof.possible is True and proof.trigger is receipt and proof.amount == 3
        confirmed = graph.replace_pending(edge, result, [])
        assert confirmed.observed and confirmed.observed.facts['amount'] == 3
        for field in ('amount', 'quantity'):
            wrong = replace(result, facts=dict(result.facts, **{field: 4}))
            assert graph.trigger_quantity(edge, receipt, wrong).possible is False
        (other,) = apply().consequences
        assert graph.trigger_quantity(edge, other, result).possible is False
        assert graph.trigger_quantity(edge, None, replace(result, trigger=None)).possible is None
        for bad in (
            replace(receipt, scope=replace(choice, prior=1)),
            replace(receipt, scope=replace(choice, chosen=Member('other', 'object'))),
            replace(receipt, pending_damage=True),
            replace(receipt, completed=False),
            replace(receipt, cause=edge.source_id),
            replace(receipt, facts=dict(receipt.facts, amount=0)),
        ):
            assert graph.trigger_quantity(edge, bad, replace(result, trigger=bad)).possible is False
    assert check(receipt, object='me', actor='you') is False
    assert check(receipt, object='another') is False
    assert check(receipt, object='old-controller') is False
    assert check(receipt, actor='you') is False
    assert check(receipt, dealer='bolt') is False
    assert graph.trigger_quantity(draw, receipt, outcome(draw, receipt, object='them', actor='you')).possible is False
    (unknown,) = apply(dealer_controller_id=None).consequences
    assert check(unknown) is None
    assert graph.trigger_quantity(draw, unknown, replace(drawn, trigger=unknown)).amount == 3
    (own,) = apply(dealer_controller='you', dealer_controller_id='me').consequences
    assert check(own, object='me', actor='you') is True
    assert check(own) is False
    assert check(receipt) is True


@pytest.mark.parametrize('event', ['damage-dealt', 'combat-damage-dealt', 'damage-prevented'])
def test_dealer_controller_requires_both_an_identity_and_a_consistent_side(event):
    condition = {
        'damage-dealt': 'a source deals damage to you',
        'combat-damage-dealt': 'a source deals combat damage to you',
        'damage-prevented': 'damage that would be dealt to you is prevented',
    }[event]
    source = card(
        'Rebound', 'Enchantment', f"Whenever {condition}, Rebound deals that much damage to that source's controller."
    )
    entry = (
        trigger(event, subject='player')
        if event == 'combat-damage-dealt'
        else trigger(event, subject='player', amount=None)
    )
    effect = dict(
        RESULT, event='damage-dealt', source=ref('self'), amount=HIT, recipient=ref('trigger', 'source', 'controller')
    )
    graph = deck((source, packet(dict(TRIGGER, triggers=[entry], effects=[effect]))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))

    def check(
        *,
        side: str | None = 'opponent',
        player: str | None = 'rival',
        target='rival',
        actor: str | None = 'opponent',
        victim: str | None = 'player',
    ):
        hit = replace(
            incoming(dealer_controller=side, dealer_controller_id=player, combat=True),
            event=event,
            action=edge.source_id,
        )
        result = outcome(edge, hit, object=target, actor=actor, dealer=edge.object_id, victim_type=victim)
        return graph.trigger_quantity(edge, hit, result, actor='me').possible

    assert check() is True
    assert check(target='second') is False
    assert check(actor='you') is False
    assert check(side=None) is None
    assert check(side=None, actor='you') is False
    assert check(side='opponent', player='me', target='me', actor=None) is False
    assert check(actor=None) is None
    assert check(player=None) is None
    assert check(side='you', player=None, target='me', actor='you') is None
    assert check(side='you', player='rival', actor='you') is False
    assert check(side='you', player='me', actor='you', target='me') is True
    assert check(victim='creature') is False
    assert check(victim=None) is None


def test_only_the_applying_spell_can_supply_its_own_linked_results():
    graph = deck(mirror(), mirror('Prism', 'selected'))
    assert not graph.gaps
    first, second = graph.modifiers
    a, b = scope(first), replace(scope(second), cast_id='cast-b')
    hit = replace(incoming(combat=True), event='combat-damage-dealt', objects={'bolt': {'type_line': 'Creature'}})

    def apply(*choices, **changes):
        return graph.external_damage(replace(hit, facts=hit.facts | changes), graph.modifiers, preventions=choices)

    result = apply(replace(a, prior=1), b)
    assert result.applied == (second.key,) and result.prevented == 3
    (receipt,) = result.consequences
    restored = apply(a, b)
    assert restored.applied == (first.key,) and restored.prevented == 3
    for event in ('damage-dealt', 'draw-a-card'):
        (left,) = graph.select(Selector(0, event))
        (right,) = graph.select(Selector(1, event))
        assert graph.matches_outcome(left, result) is False
        assert graph.matches_outcome(right, result) is True
        assert graph.matches_outcome(left, restored) is True
        assert graph.matches_outcome(right, restored) is False
        assert graph.damage_listener(left, replace(receipt, cause=first.source_id)) is False
    for change in ({'dealer': 'unrelated'}, {'object': 'someone-else'}, {'preventable': False}, {'amount': 0}):
        miss = apply(a, b, **change)
        assert not any(o.event == 'damage-prevented' for o in miss.consequences)
    assert apply(b).status == 'unknown'
    with pytest.raises(ValueError):
        apply(a, a)
    with pytest.raises(ValueError):
        apply(replace(a, rule=replace(first)))
    with pytest.raises(ValueError):
        apply(replace(a, prior=-1))


@pytest.mark.parametrize('patch', [{'targeting': True}, {'id': 'other'}, {'count': {'kind': 'exact', 'amount': 2}}])
def test_unadmitted_choice_cannot_leave_an_unconditional_shield_or_results(patch):
    source, doc = mirror()
    data = doc.model_dump(by_alias=True, mode='json')
    data['abilities'][0]['targets'][0].update(patch)
    rejected = deck((source, Extraction.model_validate(data)))
    assert rejected.gaps and not rejected.modifiers
    assert not rejected.select(Selector(0, 'draw-a-card'))
    assert not rejected.select(Selector(0, 'damage-dealt'))
    assert not deck((source, doc)).gaps
