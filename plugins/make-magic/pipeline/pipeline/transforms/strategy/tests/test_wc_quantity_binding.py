"""One action supplies the locked price and the effective magnitude of its results."""

from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_x import Resolution
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    EMPTY,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_modify_x import RULE, TEXT, native
from pipeline.transforms.strategy.tests.test_wc_payment_contract import BASE, sacrifice
from pipeline.transforms.strategy.tests.test_wc_schedule_siblings import INVESTIGATE, VALUE

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
CHOSEN = {'from': 'action', 'property': 'chosen_x'}
EFFECTIVE = {'from': 'action', 'property': 'effective_x'}
PRICE = 'Sacrifice X Treasures'
CHANGE = 'Target creature gets -X/-X until end of turn.'


def activation() -> dict:
    cost = dict(BASE, mana='{B}', events=[sacrifice(quantity=None, fragment='t:treasure')])
    stat = dict(RESULT, event='power-toughness-changed', subject=ref('victim'), conditions=[CHANGE], optional=False)
    count = dict(RESULT, provision={'kind': 'activation-sacrifice-count', 'amount': CHOSEN, 'clause': PRICE})
    delta = dict(
        RESULT,
        provision={
            'kind': 'signed-stat-value',
            'amount': EFFECTIVE,
            'clause': CHANGE,
            'power': -1,
            'toughness': -1,
            'until': 'end-of-turn',
            'result_index': 0,
        },
    )
    return dict(
        ACT, cost=cost, conditions=[PRICE], targets=[named('victim', targeting=True)], effects=[stat, count, delta]
    )


def spell(name='victims') -> dict:
    slot = named(name, targeting=True, count={'kind': 'exact', 'amount': CHOSEN})
    exile = dict(RESULT, event='card-exiled', subject=ref(name), result_id='gone')
    return dict(SPELL, targets=[slot], effects=[exile, deepcopy(INVESTIGATE), deepcopy(VALUE)])


def multiplier():
    return dict(
        TRIGGER, triggers=[trigger('spell-cast', fragment='is:permanent')], effects=[dict(RESULT, provision=RULE)]
    )


def historic(action):
    return migration.migrate_operations(migration.migrate_requirements(dict(EMPTY, abilities=[action])))


def upgrade(action) -> dict:
    raw = historic(action)
    saved = deepcopy(raw)
    wire, _ = migration.migrate_evidence(raw)
    assert raw == saved and migration.migrate_evidence(wire) == (wire, ())
    assert Extraction.model_validate(wire).model_dump(mode='json') == wire
    return wire['abilities'][0]


@pytest.mark.parametrize('example', [activation, spell, multiplier])
def test_legacy_annotations_are_archive_only(example):
    wire = historic(example())
    (action,) = wire['abilities']
    del action['moves_library']
    action.pop('sacrifice_guards', None)
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)


def test_grim_hireling_charges_chosen_x_and_applies_signed_effective_x():
    action = upgrade(activation())
    (fee,) = action['cost']['events']
    assert fee['quantity'] == CHOSEN and fee['clause'] == PRICE
    (stat,) = action['effects']
    assert stat['delta'] == {'power': -1, 'toughness': -1, 'per': EFFECTIVE, 'until': 'end-of-turn', 'clause': CHANGE}
    source = card('Grim Hireling', 'Creature — Tiefling Rogue', f'{{B}}, {PRICE}: {CHANGE}')
    body = (card('Target', 'Creature'), packet())
    graph = deck((source, packet(action)), body)
    assert not graph.gaps
    price, change = graph.provisions
    (charge,) = graph.payment_components
    (event,) = graph.select(Selector(0, 'power-toughness-changed'))
    assert charge.payment_id == price.edge.payment_id == change.edge.payment_id == event.payment_id
    assert charge.cost and charge.cost.mana == '{B}' and charge.cost.sacrifice == 't:treasure'
    victim = Member('one', 'object', position=1, zone='battlefield')
    for count, paid, resolved, expected, signed in [
        (3, 3, (), True, -3),
        (3, 2, (), False, -3),
        (3, None, (), None, -3),
        (3, 3, None, None, None),
        (None, 3, (), None, None),
        (0, 0, (), True, 0),
        (3, 3, (), True, -3),
    ]:
        use = action_values(graph, charge, actor='you', identity='activation', chosen_x=count, resolved=resolved)
        ctx = values.ValueContext(event.source_id, action=use, sacrificed=paid, resolves=True)
        proof = values.propose(graph, event, ctx, {'victim': (victim,)})
        cost, result = proof.values
        assert proof.possible is expected and cost.amount == count
        assert result.result_index == event.result_index and result.power == result.toughness == signed
        assert use.price.base_mana == '{B}'
    with pytest.raises(ValueError):
        action_values(graph, charge, actor='you', identity='activation', chosen_x=-1)
    missing = deepcopy(action)
    missing['cost']['events'][0].update(quantity=None)
    del missing['cost']['events'][0]['clause']
    weakened = deck((source, packet(missing)), body)
    assert weakened.gaps and not weakened.provisions


def inquiry(name='victims'):
    source = card(
        'Disorder in the Court', 'Instant', 'Exile X target creatures, then investigate X times.', mana_cost='{X}{W}{U}'
    )
    graph = deck((source, packet(upgrade(spell(name)))), (card('Target', 'Creature'), packet()))
    assert not graph.gaps
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (clue,) = graph.select(Selector(0, 'token-created'))
    assert clue.investigate and clue.rule == 'clue' and clue.action_id == exile.action_id
    return graph, exile, clue


def test_disorder_locks_targets_before_partial_exile_and_keeps_the_operation():
    exile, investigate = upgrade(spell())['effects']
    assert exile['subject'] == ref('victims') and investigate['quantity'] == EFFECTIVE
    for name in ('victims', 'creatures'):
        graph, move, clue = inquiry(name)
        use = action_values(graph, move, identity='first', actor='you', chosen_x=2)
        members = tuple(Member(key, 'object', position=1, zone='battlefield') for key in ('one', 'two'))
        for selected, valid in [(members, True), (members[:1], False), (members, True)]:
            proof = graph.participants(
                move, {name: selected}, actor='you', context=use.context(), uses={(0, 'subject'): ('one',)}
            )
            assert proof.possible is valid
        (bound,) = graph.provisions
        ctx = values.ValueContext(clue.source_id, action=use, resolves=True)
        proof = values.evaluate(bound, ctx)
        assert proof.amount == 2 and proof.result_index == clue.result_index
        assert values.evaluate(bound, replace(ctx, resolves=False)).possible is False
        with pytest.raises(ValueError):
            values.propose(graph, clue, ctx, {name: members}, context=replace(use, identity='second').context())


def test_clue_creation_consumes_only_the_same_cast_even_with_an_offered_count():
    graph, move, clue = inquiry()
    use = action_values(graph, move, identity='first', actor='you', chosen_x=2)
    other, foreign, _ = inquiry()
    decoy = action_values(other, foreign, identity='first', actor='you', chosen_x=2)
    facts = {'object': 'token', 'actor': 'you', 'cast_id': 'first', 'token': True}
    objects = {'token': {'type_line': 'Artifact — Clue'}}
    for receipt, fields, valid, expected in [
        (use, {}, True, 2),
        (use, {'amount': 1}, False, None),
        (use, {'quantity': -1}, False, None),
        (None, {'amount': 1}, None, None),
        (replace(use, chosen_x=None), {'amount': 1}, None, None),
        (replace(use, resolved=None), {}, None, None),
        (decoy, {}, None, None),
        (replace(use, identity='other'), {}, None, None),
        (replace(use, actor='opponent'), {}, None, None),
        (replace(use, chosen_x=0), {}, True, 0),
        (use, {}, True, 2),
    ]:
        pending = Observation('token-created', facts | fields, objects, announcement=receipt)
        verdict, observed = graph.bind_pending(clue, pending)
        assert verdict is valid
        outcome = graph.replace_pending(clue, pending, [])
        assert outcome.permitted is valid
        if valid:
            assert observed.facts.get('amount') == outcome.proposed.facts.get('amount') == expected
        if expected:
            assert outcome.observed and outcome.observed.facts['amount'] == expected
        else:
            assert outcome.observed is None


def test_unbound_flourishing_modifies_one_triggering_cast_after_payment():
    action = upgrade(multiplier())
    (change,) = action['effects']
    assert change['target'] == {'from': 'trigger', 'property': 'effective_x'}
    assert change['modify'] == RULE
    graph = deck(
        (card('Unbound Flourishing', 'Enchantment', TEXT), packet(action)),
        (card('Walking Ballista', 'Artifact Creature — Construct', mana_cost='{X}{X}'), packet()),
    )
    assert not graph.gaps
    (bound,) = graph.provisions
    cast = native(graph, 1)
    exact = Resolution(bound, cast, 'one', 'you')
    paid = CastPaymentTotal('one', cast.object_id, 'you', 6)
    use = action_values(graph, cast, identity='one', actor='you', chosen_x=3, payment=paid, resolved=(exact,))
    assert (use.chosen_x, use.effective_x, use.payment) == (3, 6, paid)
    assert replace(use, resolved=(replace(exact, identity='other'),)).effective_x == 3
    assert replace(use, resolved=(replace(exact, actor=None),)).effective_x is None
    assert replace(use, resolved=None).effective_x is None
    with pytest.raises(ValueError):
        replace(use, resolved=(exact, exact))
    with pytest.raises(ValidationError):
        packet(dict(action, effects=[dict(change, target=CHOSEN)]))
    broken = dict(action, triggers=[trigger('spell-copied')])
    assert not deck((card('Unbound Flourishing', 'Enchantment', TEXT), packet(broken))).provisions


def test_locked_target_count_cannot_read_effective_x():
    source = card(
        'Disorder in the Court', 'Instant', 'Exile X target creatures, then investigate X times.', mana_cost='{X}{W}{U}'
    )
    for amount in (EFFECTIVE, dict(EFFECTIVE, plus=1)):
        action = upgrade(spell())
        action['participants'][0]['count']['amount'] = amount
        broken = deck((source, packet(action)))
        assert broken.gaps and not broken.provisions


def test_a_later_multiplier_changes_clues_but_cannot_change_the_targets_or_price():
    action = upgrade(multiplier())
    action['triggers'] = [trigger('spell-cast', fragment='t:instant')]
    source = card(
        'Disorder in the Court', 'Instant', 'Exile X target creatures, then investigate X times.', mana_cost='{X}{W}{U}'
    )
    listener = card('Test listener', 'Enchantment', TEXT.replace('a permanent', 'an instant'))
    graph = deck((source, packet(upgrade(spell()))), (card('Target', 'Creature'), packet()), (listener, packet(action)))
    assert not graph.gaps
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (clue,) = graph.select(Selector(0, 'token-created'))
    (bound,) = (b for b in graph.provisions if b.position == 2)
    cast = native(graph, 0)
    paid = CastPaymentTotal('first', cast.object_id, 'you', 4)
    proof = Resolution(bound, cast, 'first', 'you')
    use = action_values(graph, exile, identity='first', actor='you', chosen_x=2, payment=paid, resolved=(proof,))
    members = tuple(Member(key, 'object', position=1, zone='battlefield') for key in 'abcd')
    ctx = values.ValueContext(exile.source_id, action=use, resolves=True)
    for group, valid in [(members[:2], True), (members, False), (members[:2], True)]:
        proposal = values.propose(graph, exile, ctx, {'victims': group})
        assert proposal.possible is valid and proposal.values[0].amount == 4
    pending = Observation(
        'token-created',
        {'actor': 'you', 'object': 'clue', 'cast_id': 'first', 'token': True},
        {'clue': {'type_line': 'Artifact — Clue'}},
        announcement=use,
        cast_payment=paid,
    )
    ok, creation = graph.bind_pending(clue, pending)
    assert ok is True and creation.facts['amount'] == 4 and creation.cast_payment == paid
    assert proposal.selection and proposal.selection.evidence
    selected = replace(pending, participants=proposal.selection.evidence)
    assert graph.bind_pending(clue, selected)[0] is True
    other = replace(use, identity='second', payment=replace(paid, cast_id='second'))
    crossed = replace(
        selected, announcement=other, cast_payment=other.payment, facts=dict(selected.facts, cast_id='second')
    )
    assert graph.bind_pending(clue, crossed)[0] is False
    assert graph.bind_pending(clue, replace(selected, facts=dict(selected.facts, object_owner='opponent')))[0] is False
    assert graph.bind_pending(clue, replace(pending, cast_payment=replace(paid, mana_spent=3)))[0] is False


def test_invalid_action_and_citation_cannot_supply_a_signed_magnitude():
    action = upgrade(activation())
    (stat,) = action['effects']
    for change in ({'power': True}, {'toughness': 0}, {'per': CHOSEN}):
        with pytest.raises(ValidationError):
            packet(dict(action, effects=[dict(stat, delta=stat['delta'] | change)]))
    source = card('Grim Hireling', 'Creature', f'{{B}}, {PRICE}: {CHANGE}')
    invalid = dict(stat, delta=dict(stat['delta'], clause='unrelated clause'))
    broken = deck((source, packet(dict(action, effects=[invalid]))))
    assert broken.gaps and [b.rule.kind for b in broken.provisions] == ['activation-sacrifice-count']
    wrong = upgrade(multiplier())
    wrong.update(participants=action['participants'], effects=[stat])
    triggered = card(
        'Observer', 'Creature', 'Whenever you cast a permanent spell, target creature gets -X/-X until end of turn.'
    )
    wrong['effects'][0]['delta']['clause'] = 'target creature gets -X/-X until end of turn.'
    wrong['effects'][0]['conditions'] = []
    assert not deck((triggered, packet(wrong))).provisions


def test_incompatible_migration_keeps_the_source_sealed():
    for action in (spell(), activation()):
        for update in ({'payment': 'other'}, {'line': 2}, {'conditions': ['foreign clause']}, {'optional': True}):
            broken = deepcopy(action)
            broken['effects'][-1].update(update)
            with pytest.raises(ValueError):
                upgrade(broken)
        for update in ({'result_index': 99}, {'amount': CHOSEN}):
            broken = deepcopy(action)
            broken['effects'][-1]['provision'].update(update)
            with pytest.raises(ValueError):
                upgrade(broken)
        duplicate = deepcopy(action)
        duplicate['effects'].append(deepcopy(duplicate['effects'][-1]))
        with pytest.raises(ValueError):
            upgrade(duplicate)


def test_selected_and_incoming_amounts_retain_their_own_suppliers():
    from pipeline.transforms.strategy.tests.test_library_contract import library_slot
    from pipeline.transforms.strategy.tests.test_library_participants import row
    from pipeline.transforms.strategy.tests.test_player_exclusions import RECIPIENT, bound
    from pipeline.transforms.strategy.tests.test_trigger_quantities import HIT, outcome
    from pipeline.transforms.strategy.tests.test_wc_selected_amount import TEXT as reveal_text
    from pipeline.transforms.strategy.tests.test_wc_selected_amount import assign

    slot = library_slot(top=1)
    slot['eligible']['destination'] = 'hand'
    players = named(
        'opponents', count={'kind': 'each'}, eligible={'kind': 'player', 'player': 'opponent', 'guards': []}
    )
    reveal = dict(RESULT, event='card-revealed', subject=ref('selected'), from_top=True, optional=False)
    move = dict(RESULT, event='card-put-into-hand', subject=ref('selected'), optional=False)
    lose = dict(
        RESULT,
        event='life-loss-drain',
        subject=ref('opponents'),
        optional=False,
        quantity={'from': 'selected', 'property': 'mana_value'},
    )
    draw = dict(
        TRIGGER,
        moves_library=True,
        targets=[slot, players],
        triggers=[trigger('combat-damage-dealt', subject='player', actor='either')],
        effects=[reveal, move, lose],
    )
    line = 'Whenever this artifact deals damage to a player, that player gets that many energy counters.'
    heard = dict(trigger('damage-dealt', subject='self', guards=[RECIPIENT], amount=None), role='source')
    energy = dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        quantity=HIT,
        counter_kind='energy',
        placer=None,
    )
    listener = dict(TRIGGER, triggers=[heard], effects=[energy])
    graph = deck(
        (card('Supplier', 'Creature', reveal_text), packet(upgrade(draw))),
        (dict(card('Top', 'Land'), cmc=0), packet()),
        (card('Meter', 'Artifact', line), packet(upgrade(listener))),
    )
    assert not graph.gaps
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    top = row('top', 1, owner='me', position=1)
    assert assign(graph, loss, top).quantity == 0
    assert assign(graph, loss, replace(top, position=None)).quantity is None
    assert assign(graph, loss, top, use='other').possible is False
    (edge,) = graph.select(Selector(2, 'counter-placed'))
    hit = bound(edge, amount=2)
    proposed = outcome(edge, hit, object='first', counter_kind='energy')
    assert graph.trigger_quantity(edge, hit, proposed).amount == 2
    assert graph.trigger_quantity(edge, replace(hit), proposed).possible is False
    assert graph.trigger_quantity(edge, hit, replace(proposed, trigger=None)).possible is None
    assert graph.trigger_quantity(edge, hit, proposed).amount == 2


def test_reordering_and_sign_change_preserve_independent_owners():
    original = activation()
    original['effects'][-1]['provision']['power'] = 1
    original['effects'][-1]['provision']['clause'] = 'Target creature gets +X/-X until end of turn.'
    original['effects'][0]['conditions'] = [original['effects'][-1]['provision']['clause']]
    action = upgrade(original)
    clone = dict(action, line=2)
    source = card(
        'Two activations',
        'Creature',
        ('{B}, Sacrifice X Treasures: Target creature gets +X/-X until end of turn.\n' * 2).strip(),
    )
    for first, second in [(action, clone), (clone, action)]:
        graph = deck((source, packet(first, second)))
        assert not graph.gaps and len(graph.provisions) == 4
        price, stat = (b for b in graph.provisions if b.line == 1)
        use = action_values(graph, price.edge, actor='you', identity='first', chosen_x=3)
        context = values.ValueContext(use.source, action=use, resolves=True, sacrificed=3)
        result = values.evaluate(stat, context)
        assert (result.power, result.toughness) == (3, -3)
        other = next(b for b in graph.provisions if b.line == 2)
        with pytest.raises(ValueError):
            values.evaluate(stat, replace(context, action=replace(use, edge=other.edge)))
        assert values.project_values(stat.declaration) is stat.declaration


def test_sacrifice_and_stat_require_their_own_evidence():
    wrong_price = activation()
    wrong_price['cost']['events'][0]['quantity'] = 1
    missing = activation()
    del missing['effects'][1]
    bad_sign = activation()
    bad_sign['effects'][-1]['provision']['power'] = True
    for broken in (wrong_price, missing, bad_sign):
        with pytest.raises(ValueError):
            upgrade(broken)
    wire = upgrade(activation())
    (paid,) = wire['cost']['events']
    with pytest.raises(ValidationError):
        packet(dict(wire, cost=dict(wire['cost'], events=[dict(paid, quantity=EFFECTIVE)])))
    with pytest.raises(ValidationError):
        packet(dict(wire, payments=[{'id': 'other', 'line': 1, 'optional': True, 'cost': wire['cost']}]))


def test_migration_preserves_a_reference_without_resolving_its_role():
    old = activation()
    old['effects'][0]['subject'] = ref('victim', 'subject', 'enchanted')
    (migrated,) = upgrade(old)['effects']
    assert migrated['subject'] == ref('victim', 'subject', 'enchanted')


def test_rejected_stat_result_cannot_supply_a_signed_value_to_the_surviving_payment():
    action = upgrade(activation())
    action['effects'][0]['requires'] = [{'succeeded': 'absent'}]
    source = card('Grim Hireling', 'Creature — Tiefling Rogue', f'{{B}}, {PRICE}: {CHANGE}')
    graph = deck((source, packet(action)), (card('Grizzly Bears', 'Creature — Bear'), packet()))
    assert graph.gaps and not graph.select(Selector(0, 'power-toughness-changed'))
    (price,) = graph.provisions
    use = action_values(graph, price.edge, actor='you', identity='activation', chosen_x=3)
    ctx = values.ValueContext(price.edge.source_id, action=use, sacrificed=3, resolves=True)
    proof = values.propose(
        graph, price.edge, ctx, {'victim': (Member('one', 'object', position=1, zone='battlefield'),)}
    )
    assert proof.possible is None
    assert len(proof.values) == 1 and proof.values[0].possible is True and proof.values[0].power is None


def test_investigate_quantity_requires_the_original_creation_and_recovers_on_restoration():
    graph, _, clue = inquiry()
    (value,) = graph.provisions
    others = tuple(e for e in graph.abilities if e is not clue)
    for evidence in [(), (replace(clue),), (clue, clue)]:
        reduced = replace(graph, abilities=(*others, *evidence))
        assert not reduced.provisions
    assert graph.dependency_roles(value.edge)['quantity'] == (clue,)
    assert replace(graph, abilities=(*others, clue)).provisions == (value,)


@pytest.mark.parametrize('explicit', [False, True])
def test_exile_observations_cannot_change_the_selected_cards(explicit):
    """Move the existing X selection to a graveyard. Only the two chosen creatures can move."""
    action = upgrade(spell())
    action['participants'][0]['eligible'].update(zone='graveyard', token=False, controller='either')
    if explicit:
        action['effects'][0].update(event='recursion-from-graveyard', destination='exile', tapped=None)
    source = card(
        'Inquiry',
        'Instant',
        'Exile X target creature cards from graveyards, then investigate X times.',
        mana_cost='{X}{W}{U}',
    )
    graph = deck((source, packet(action)), (card('Target', 'Creature'), packet()))
    assert not graph.gaps
    (move,) = graph.select(Selector(0, 'card-exiled'))
    use = action_values(graph, move, identity='first', actor='you', chosen_x=2)
    members = tuple(Member(k, 'object', 1, zone='graveyard', token=False, owner='you') for k in ('a', 'b'))
    context = values.ValueContext(move.source_id, action=use, resolves=True)
    proof = values.propose(graph, move, context, {'victims': members})
    assert proof.possible and proof.selection.evidence
    objects: dict[str, dict] = dict.fromkeys(('a', 'b', 'other'), graph.cards[1])
    facts = {
        'actor': 'you',
        'cast_id': 'first',
        'object': 'a',
        'origin': 'graveyard',
        'destination': 'exile',
        'token': False,
    }
    pending = Observation(
        'recursion-from-graveyard',
        facts,
        objects,
        resolution=objects,
        announcement=use,
        participants=proof.selection.evidence,
    )
    for proposal, allowed in [
        (pending, True),
        (replace(pending, facts=facts | {'object': 'other'}), False),
        (replace(pending, participants=None), None),
        (replace(pending, announcement=None), None),
        (replace(pending, resolution={'a': {'type_line': 'Land'}}), False),
        (replace(pending, facts=facts | {'object': 'b'}), True),
    ]:
        for event in ('recursion-from-graveyard', 'card-exiled'):
            outcome = graph.replace_pending(move, replace(proposal, event=event), ())
            assert outcome.permitted is allowed
            assert (outcome.observed is not None) is (allowed is True)


def test_missing_investigate_x_does_not_hide_a_wrong_clue_controller():
    graph, _, clue = inquiry()
    for actor, expected in [('you', None), ('opponent', False)]:
        pending = Observation(
            'token-created',
            {'object': 'token', 'actor': actor, 'token': True},
            {'token': {'type_line': 'Artifact — Clue'}},
        )
        assert graph.bind_pending(clue, pending)[0] is expected
        assert graph.replace_pending(clue, pending, []).permitted is expected
