"""A proposed payment belongs to one action even when another action could pay the same way."""

import os
import subprocess
import sys
from dataclasses import replace
from typing import Any

import pytest

from pipeline.transforms.strategy.conditional_edges import CompiledGraph, Gap
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_additional_costs import HARROW
from pipeline.transforms.strategy.tests.test_cost_events import BASE as COST
from pipeline.transforms.strategy.tests.test_cost_events import PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_components import GREEN, PRICE, UNTAP
from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, BATCH, MINUS, OBJECTS, PLAYERS, VIZIER
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check, offer
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate, sacrifice
from tools.whole_card_price import check_activation_price, check_tap_price

type Row = dict[str, Any]


def druid() -> CompiledGraph:
    """Use the two printed prices on one holder, plus a replacement and an independent ban."""

    def rule(clause: str, match: Row, disposition: Row, line: int = 1) -> Row:
        pending = {'kind': 'pending', 'clause': clause, 'match': match, 'disposition': disposition}
        return dict(STATIC, line=line, effects=[effect(replace=pending)])

    source = card('Devoted Druid', 'Creature — Elf Druid', f'{{T}}: Add {{G}}.\n{PRICE}: Untap this creature.')
    mana = activate(dict(COST, events=[TAP]), effect(GREEN))
    untap = dict(activate(dict(COST, events=[PUT]), effect(UNTAP)), line=2)
    player = trigger('counter-placed', actor='either', subject='player')
    body = trigger('counter-placed', actor='either', fragment='(t:artifact or t:creature or t:enchantment or t:land)')
    return deck(
        (source, packet(mana, untap)),
        (card('Vizier of Remedies', 'Creature — Human Cleric', VIZIER), packet(rule(VIZIER, BATCH, MINUS))),
        (
            card('Solemnity', 'Enchantment', PLAYERS + '\n' + OBJECTS),
            packet(rule(PLAYERS, player['match'], BAN), rule(OBJECTS, body['match'], BAN, 2)),
        ),
    )


def check_price_views() -> None:
    """A missing or substituted port must invalidate only the dependent action."""
    graph = druid()
    assert not graph.gaps
    check_activation_price(graph, source=0, reduction=1, prohibition=2)
    # Missing information about another ability is outside this payment claim.
    partial = replace(graph, gaps=(Gap(1, 'token'),))
    check_activation_price(partial, source=0, reduction=1, prohibition=2)
    tap, counter = graph.payment_components
    (untap,) = graph.select(Selector(0, 'untap'))
    subtract, _, ban = graph.modifiers
    facts = {'object': counter.object_id, 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    price = Observation('counter-placed', facts, {counter.object_id: graph.cards[0]}, producer_key=counter.key)
    move = Observation('untap', facts, price.objects)
    # An absent price component is missing evidence. It cannot turn a
    # prohibited payment into a successful gratuitous untap.
    missing = replace(graph, payments=(tap,))
    for view in (missing, replace(missing, abilities=tuple(e for e in graph.abilities if e.key != counter.key))):
        with pytest.raises(AssertionError, match='counter-placed'):
            check_activation_price(view, source=0, reduction=1, prohibition=2)
        check_tap_price(view, source=0, modifiers=[subtract, ban])
        incomplete = view.replace_pending(untap, move, [ban])
        assert incomplete.permitted is None and incomplete.status == 'unknown' and incomplete.observed is None
    # A sibling cannot impersonate the withdrawn component even with its
    # price ID and ordinal. A view must retain the actual admitted port.
    impostor = replace(tap, payment_id=counter.payment_id, payment_component=counter.payment_component)
    swapped = replace(graph, payments=(tap, impostor))
    altered = replace(graph, payments=(tap, replace(counter, output=tap.output)))
    for partial in (swapped, altered):
        unproven = partial.replace_pending(untap, move, [ban])
        assert unproven.permitted is not True and unproven.observed is None
    # Even a value-equal copy no longer links the two views of the same price.
    detached = replace(graph, abilities=tuple(replace(e) if e is counter else e for e in graph.abilities))
    for rules in ([subtract], [ban]):
        unbound = detached.replace_pending(untap, move, rules, payments=[price])
        assert unbound.permitted is None and unbound.observed is None
    intact = graph.replace_pending(untap, move, [ban])
    assert intact.permitted is False and intact.status == 'prohibited' and intact.observed is None
    for bad in (
        replace(price, producer_key=tap.key),
        replace(price, producer_key=None),
        replace(price, facts=dict(facts, object='other'), objects={'other': graph.cards[0]}),
    ):
        rejected = graph.replace_pending(untap, move, [subtract], payments=[bad])
        assert rejected.permitted is False and rejected.status == 'rejected' and rejected.observed is None
    # Keep the proposal and producer key fixed while changing only the price owner.
    wrong = replace(graph, payments=(tap, replace(counter, payment_id=tap.payment_id)))
    with pytest.raises(AssertionError, match='Expected one counter-placed, found 0'):
        check_activation_price(wrong, source=0, reduction=1, prohibition=2)
    refused = wrong.replace_pending(untap, move, [subtract], payments=[price])
    assert refused.permitted is False and refused.observed is None
    hidden = replace(price, facts={k: v for k, v in facts.items() if k != 'object'})
    unknown = graph.replace_pending(untap, move, [subtract], payments=[hidden])
    assert unknown.permitted is None and unknown.observed is None

    # Change only the reduction, keeping its position and both prices intact.
    changed = replace(subtract, replacement=ban.replacement)
    substituted = replace(graph, abilities=tuple(changed if e is subtract else e for e in graph.abilities))
    removed = replace(graph, abilities=tuple(e for e in graph.abilities if e is not subtract))
    for view in (substituted, removed):
        with pytest.raises(AssertionError, match='reduction'):
            check_activation_price(view, source=0, reduction=1, prohibition=2)
        check_tap_price(view, source=0, modifiers=view.modifiers)
    check_activation_price(graph, source=0, reduction=1, prohibition=2)


def spells() -> CompiledGraph:
    """The second spell can use Convoke. Its chosen-type restriction applies only to its sacrifice."""

    def spell(component: Row, *results: Row) -> Row:
        additional = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(COST, events=[component])}
        return dict(ACTION, kind='spell', participants=[], line=2, additional=additional, effects=list(results))

    search = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        found=dict(OBJ, zone='library', destination='battlefield', fragment='t:basic t:land'),
        result_id='search',
    )
    entry = effect(event='land-enters-battlefield', subject=ref('search', 'found'), tapped=None)
    harrow = spell(sacrifice(fragment='t:land'), search, entry, effect(event='library-shuffled', subject=ref('you')))
    text = 'As an additional cost to cast this spell, sacrifice a creature of the chosen type.\nDraw a card.\nConvoke'
    chosen = {'slot': 'object', 'snapshot': 'objects', 'fragment': '', 'condition': 'event.chosen_type'}
    draw = spell(sacrifice(chosen), effect(DRAW))
    keyword = dict(BASE, line=3, keyword={'name': 'convoke', 'clause': 'Convoke'})
    return deck(
        (card('Harrow', 'Instant', HARROW, mana_cost='{2}{G}'), packet(harrow)),
        (card('Offering', 'Instant', text, mana_cost='{G}'), packet(draw, keywords=[keyword])),
    )


def check_cast_validation() -> None:
    """Harrow has three results, one cast and one unchanged land price."""
    from unittest.mock import patch

    from pipeline.transforms.strategy import contingent_payments
    from pipeline.transforms.strategy.casting_costs import casting_scope

    with patch.object(contingent_payments, 'verify_payment', wraps=contingent_payments.verify_payment) as verify:
        graph = spells()
        assert not graph.gaps
        land = next(p for p in graph.payment_components if p.position == 0)
        assert land.casting and land.output and land.output.fragment == 't:land'
        assert [call.args[0] for call in verify.call_args_list].count('Sacrifice a land') == 1

    # A separate source check must still corroborate the cost against its own header.
    lines: list[str] = graph.cards[0]['oracle_text'].splitlines()
    with pytest.raises(ValueError):
        land.casting.validate_source([lines[0].replace('a land', 'a creature'), lines[1]], casting_scope(lines))
    proof = land.casting.validate_source(lines, casting_scope(lines))
    assert proof and proof.cost == land.cost


def check_symbolic_target() -> None:
    """Immoral Bargain targets the exact group it can destroy, on the same printed line."""
    from pipeline.transforms.strategy.tests.test_payment_expressions import COUNT, SACRIFICE
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(COST, additional=COUNT)}
    count = {'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}}
    eligible = dict(OBJ, fragment='-t:land', zone='battlefield', controller='either')
    slot = named(targeting=True, eligible=eligible, count=count)
    destroy = effect(event='permanent-destroyed', subject=ref('chosen'), line=2)

    def build(participant: Row, *results: Row) -> CompiledGraph:
        spell = dict(ACTION, kind='spell', participants=[participant], line=2, additional=fee, effects=list(results))
        return deck((SACRIFICE, packet(spell)))

    def admitted(graph: CompiledGraph) -> None:
        assert not graph.gaps and not graph.incomplete
        (price,) = graph.payment_components
        (target,) = graph.select(Selector(0, 'became-target'))
        (result,) = graph.select(Selector(0, 'permanent-destroyed'))
        assert price.output and price.output.event == 'permanent-sacrificed' and price.output.fragment == 't:creature'
        assert target.selection_id == 'chosen' and result.from_results == (target.branch,)
        assert result.output and result.output.fragment == '-t:land'
        assert price.action_id == target.action_id == result.action_id
        assert price.payment_id and price.payment_id == target.payment_id == result.payment_id

    admitted(build(slot, destroy))
    for invalid in (
        build(dict(slot, targeting=False), destroy),
        build(dict(slot, count=dict(count, amount=1)), destroy),
        build(slot, dict(destroy, subject=eligible)),
        build(slot, destroy, destroy),
    ):
        assert invalid.gaps and not invalid.payment_components
        assert not invalid.select(Selector(0, 'permanent-destroyed'))
    admitted(build(slot, destroy))


def check_cast_prices() -> None:
    graph = spells()
    assert not graph.gaps
    land, creature = (p for p in graph.payment_components if p.casting)
    assert land.payment_id and creature.payment_id and land.payment_id != creature.payment_id
    assert land.output and land.output.fragment == 't:land' and not land.output.guards
    assert creature.output and creature.output.fragment == 't:creature'
    assert [(g.slot, g.snapshot, g.fragment, g.condition) for g in creature.output.guards] == [
        ('object', 'objects', '', 'event.chosen_type')
    ]
    for event in ('search-library', 'land-enters-battlefield', 'library-shuffled'):
        (result,) = graph.select(Selector(0, event))
        assert result.payment_id == land.payment_id
    facts = {
        'object': 'field',
        'actor': 'you',
        'object_controller': 'you',
        'origin': 'battlefield',
        'cast_id': 'first',
        'caster': 'a',
    }
    # The same permanent qualifies for both spells. Only the component key distinguishes their receipts.
    objects = {'field': {'type_line': 'Land Creature'}}
    payment = Observation('permanent-sacrificed', facts, objects, producer_key=land.key)

    def pay(*extras: Observation, view: CompiledGraph = graph) -> bool | None:
        verdict = check(view, 'G', 'G', 'G', spent=3, origin='hand', extras=extras)
        assert verdict.route is True
        return verdict.permitted

    assert pay(payment) is True
    assert pay() is False and pay(payment, payment) is False
    assert pay(replace(payment, producer_key=creature.key)) is False
    assert pay(replace(payment, facts=dict(facts, cast_id='other'))) is False
    assert pay(replace(payment, facts=dict(facts, object_controller='opponent'))) is False
    assert pay(replace(payment, facts=dict(facts, object_controller=None))) is None
    assert pay(replace(payment, objects={'field': {'type_line': 'Creature'}})) is False
    assert pay(replace(payment, objects={})) is None
    incomplete = replace(graph, payments=tuple(p for p in graph.payments if p is not land))
    assert pay(view=incomplete) is None
    # Hiding the component and even the last effect citing its price cannot
    # convert the ordinary cast into a mana-only route.
    for retained in (
        tuple(e for e in graph.abilities if e is not land),
        tuple(e for e in graph.abilities if e.payment_id != land.payment_id),
    ):
        withdrawn = replace(incomplete, abilities=retained)
        assert pay(view=withdrawn) is None
        assert pay(payment, view=withdrawn) is False
    assert pay(payment) is True

    def substitute(original: Ability, other: Ability) -> CompiledGraph:
        return replace(
            graph,
            payments=tuple(other if p is original else p for p in graph.payments),
            abilities=tuple(other if p is original else p for p in graph.abilities),
        )

    # A sibling output still names the same event, price and ordinal. It cannot
    # make a creature-only proposal satisfy a land sacrifice.
    body = replace(payment, facts=dict(facts, chosen_type=True), objects={'field': {'type_line': 'Creature'}})
    swapped = replace(land, output=creature.output)
    altered = substitute(land, swapped)
    assert pay(body, view=altered) is None
    pending = altered.replace_pending(swapped, body, [])
    assert pending.permitted is None and pending.observed is None
    assert pay(body) is False and pay(payment) is True

    tap = offer(graph, 'helper', ['G'], position=1)
    fee = replace(payment, producer_key=creature.key, facts=dict(facts, chosen_type=True))

    def check_method(unit: str | Observation, spent: int) -> None:
        def cast(*extras: Observation) -> bool | None:
            return check(graph, unit, spent=spent, subject='1', origin='hand', extras=extras).permitted

        assert cast(fee) is True
        assert cast() is False
        assert cast(replace(fee, producer_key=land.key)) is False
        assert cast(replace(fee, facts=dict(facts, chosen_type=False))) is False
        assert cast(replace(fee, facts=facts)) is None
        assert cast(fee) is True

    check_method('G', 1)
    check_method(tap, 0)

    stripped = replace(creature, output=creature.output.model_copy(update={'guards': ()}))
    changed = substitute(creature, stripped)
    for view, port in (
        (changed, stripped),
        (replace(graph, payments=changed.payments), creature),
        (replace(graph, abilities=changed.abilities), stripped),
        (graph, creature),
    ):
        for chosen in (True, False, None):
            proposal = replace(fee, facts=dict(facts, chosen_type=chosen))
            expected = chosen if view is graph else None
            pending = view.replace_pending(port, proposal, [])
            assert pending.permitted is expected and (pending.observed is not None) is (expected is True)
            verdict = check(view, 'G', spent=1, subject='1', origin='hand', extras=[proposal])
            assert verdict.route is True and verdict.permitted is expected
        assert pay(payment, view=view) is True


def check_linked_price() -> None:
    """A newly attached face can pay its own tap without an external receipt."""
    from pipeline.transforms.strategy import meld_rules as meld
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_meld import catalog, instruction
    from pipeline.transforms.strategy.tests.test_trigger_links import record
    from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

    first, second, face = catalog()
    graph = deck((first, declaration(instruction())), (second, packet()))
    (bound,) = graph.provisions
    left, right = graph.select(Selector(0, 'card-exiled'))

    def member(i: int) -> Member:
        return Member(
            str(i), 'object', i, controller='a', owner='a', zone='battlefield', token=False, resolution=graph.cards[i]
        )

    def exile(edge: Ability, obj: Member) -> meld.Exile:
        moved = replace(obj, identity=f'exiled-{obj.position}', zone='exile', controller=None, resolution=None)
        return meld.Exile(edge, 'action', obj.identity, moved, True)

    pair = meld.Pair(member(0), member(1))
    facts = meld.MeldFacts(
        'a', 'action', 'end-step', 'a', pair, pair, exile(left, pair.source), exile(right, pair.partner)
    )
    # Give the fixture's linked face a single paid activation.
    face = dict(face, oracle_text='{T}: Add {G}.')
    doc = packet(activate(dict(COST, events=[TAP]), effect(GREEN)))
    result = meld.resolve_meld(
        graph, bound, facts, catalog=(first, second, face), records={face['oracle_id']: record(face, doc)}
    )
    view = result.graph
    assert result.entry and not view.gaps
    (tap,) = view.payment_components
    (mana,) = view.select(Selector(0, 'mana-produced'))
    assert tap.holder == mana.holder == result.entry.key
    data = {
        'object': tap.object_id,
        'actor': 'you',
        'object_controller': 'you',
        'origin': 'battlefield',
        'tapped': False,
    }
    price = Observation('became-tapped', data, {tap.object_id: face}, producer_key=tap.key)
    add = Observation('mana-produced', {'object': tap.object_id, 'actor': 'you'}, price.objects)
    assert view.replace_pending(tap, price, []).permitted is True
    assert view.replace_pending(mana, add, []).permitted is True
    assert view.replace_pending(mana, add, [], payments=[price]).permitted is True
    # Even a projection that loses every tap port still owes the activation price.
    withdrawn = replace(
        view,
        abilities=tuple(e for e in view.abilities if e is not tap),
        payments=(),
        _ordinary=tuple((e, port) for e, port in view._ordinary if e is not tap),
    )
    missing = withdrawn.replace_pending(mana, add, [])
    assert missing.permitted is None and missing.observed is None
    assert withdrawn.replace_pending(mana, add, [], payments=[price]).permitted is False
    assert view.replace_pending(mana, add, []).permitted is True


def test_price_continuity() -> None:
    """Keep the default reader process intact while testing the opt-in contract."""
    if CANONICAL:
        check_price_views()
        check_cast_validation()
        check_symbolic_target()
        check_cast_prices()
        check_linked_price()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_price_continuity()
