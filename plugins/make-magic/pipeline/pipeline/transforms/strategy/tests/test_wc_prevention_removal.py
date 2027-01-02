"""CR 122.1c and 615.12. A shield counter comes off even when no damage can be prevented."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_damage_rules import damage, proposed, shield
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_wc_damage_counters import removal
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical prevention results')
PREVENT = 'If damage would be dealt to a creature with a shield counter on it, prevent that damage'
CLAUSE = PREVENT + ' and remove a shield counter from it.'
KIND = 'event.counter_kind == "shield"'
PRESENT = KIND + ' && event.counter_count > 0'
REMOVE = effect(
    event='counter-removed', subject=ref('trigger', 'recipient'), counter_kind='shield', quantity=1, optional=False
)


def rule(text, match, change):
    pending = {'kind': 'pending', 'clause': text, 'match': match, 'disposition': change}
    return dict(STATIC, effects=[effect(replace=pending)])


def protection(text=CLAUSE, *, result=REMOVE, condition=PRESENT):
    """An explicit prevention rule lets the test vary its instruction independently of its guard."""
    match = damage(fragment='t:creature', guards=[guard(condition)])
    return card('Protection', 'Enchantment', text), packet(rule(text, match, shield(result)))


def test_removal_follows_the_attempt_while_prevention_still_needs_a_saved_amount():
    ban = "Damage can't be prevented."
    torment = (
        card('Everlasting Torment', 'Enchantment', ban),
        packet(rule(ban, dict(damage(), event='damage-prevented'), {'kind': 'prohibit'})),
    )
    graph = deck(protection(), torment, removal(actor='either', guards=[guard(KIND)]))
    assert not graph.gaps
    protect, forbid = graph.modifiers
    (listen,) = graph.select(Selector(2, 'draw-a-card'))
    other_graph = deck(protection(), torment, removal(actor='either', guards=[guard(KIND)]))
    (foreign,) = other_graph.select(Selector(2, 'draw-a-card'))
    hit = proposed(counter_kind='shield', counter_count=2, dealer='dealer')
    for rules, saved in (([protect], 3), ([forbid, protect], 0), ([protect], 3)):
        result = graph.external_damage(hit, rules)
        assert result.applied.count(protect.key) == 1 and result.prevented == saved
        assert result.status == ('prevented' if saved else 'modified')
        if saved:
            assert result.observed is None
        else:
            assert result.observed and result.observed.facts['amount'] == 3
        assert [c.facts['amount'] for c in result.consequences if c.event == 'damage-prevented'] == (
            [saved] if saved else []
        )
        (taken,) = (c for c in result.consequences if c.event == 'counter-removed')
        assert taken.completed and taken.trigger is result.proposed
        assert taken.cause == protect.source_id and taken.producer_key == protect.key
        assert taken.facts['source'] == protect.object_id and taken.facts['object'] == 'body'
        assert taken.facts['amount'] == 1 and taken.facts['counter_kind'] == 'shield'
        assert graph.matches_outcome(listen, result) is True
        assert other_graph.matches_outcome(foreign, result) is False
        other = graph.external_damage(hit, rules)
        assert graph.matches_outcome(listen, replace(other, consequences=result.consequences)) is False
        for changed in (replace(taken, producer_key=forbid.key), replace(taken, facts=taken.facts | {'object': '0'})):
            assert graph.matches_outcome(listen, replace(result, consequences=(changed,))) is False
        assert graph.matches_outcome(listen, result) is True


def test_current_stock_and_the_instruction_are_both_required():
    graph = deck(protection(), removal())
    (listen,) = graph.select(Selector(1, 'draw-a-card'))
    for kind, n, heard in [
        ('shield', 1, True),
        ('charge', 1, False),
        ('shield', 0, False),
        ('shield', None, None),
        ('shield', 1, True),
    ]:
        hit = proposed(counter_kind=kind, counter_count=n, preventable=False)
        result = graph.external_damage(hit, graph.modifiers)
        assert graph.matches_outcome(listen, result) is heard
        assert len(result.consequences) == (1 if heard else 0)
    assert graph.external_damage(hit, graph.modifiers * 2).status == 'rejected'
    plain = deck(protection(PREVENT + '.', result=None))
    saved = plain.external_damage(proposed(counter_kind='shield', counter_count=1), plain.modifiers)
    assert saved.prevented == 3 and [c.event for c in saved.consequences] == ['damage-prevented']


def test_guard_does_not_authorize_an_uncited_or_unbound_removal():
    for fixture in (
        protection(PREVENT + '.'),
        protection(CLAUSE.replace('from it', 'from another permanent')),
        protection(condition=KIND),
        protection(condition=PRESENT.replace('&&', '||')),
        protection(condition=PRESENT.replace('shield', 'charge')),
    ):
        graph = deck(fixture)
        assert graph.gaps and not graph.modifiers
    claim = {'kind': 'pending', 'clause': CLAUSE, 'match': damage(), 'disposition': shield(REMOVE)}
    with pytest.raises(ValidationError):
        ev.PendingReplacement.model_validate(claim | {'match': damage(subject='player')})
    for change in ({'quantity': 2}, {'quantity': True}, {'subject': ref('self')}, {'optional': True}):
        with pytest.raises(ValidationError):
            ev.PendingReplacement.model_validate(claim | {'disposition': shield(REMOVE | change)})


def test_conflicting_stock_cannot_qualify_a_compiled_hit():
    damage_result = effect(
        event='damage-dealt',
        source=ref('self'),
        recipient=dict(OBJ, zone='battlefield', fragment='t:creature', controller='either'),
        amount=2,
    )
    source = card('Pyroclasm', 'Sorcery', 'Pyroclasm deals 2 damage to each creature.')
    graph = deck((source, packet(spell([], damage_result))), protection(), removal())
    (producer,) = graph.select(Selector(0, 'damage-dealt'))
    (listen,) = graph.select(Selector(2, 'draw-a-card'))
    (protect,) = graph.modifiers
    for count, expected in [(1, True), (0, None), (True, None), (1, True)]:
        hit = proposed(amount=2, counter_kind='shield', counter_count=1, preventable=False)
        hit.objects['body'].update(counter_kind='shield', counter_count=count)
        assert graph.matches_replacement(protect, producer, hit) is expected
        result = graph.replace_pending(producer, hit, graph.modifiers)
        assert graph.matches_outcome(listen, result) is expected
        if expected:
            (taken,) = result.consequences
            assert taken.trigger is result.proposed and result.proposed.producer_key == producer.key
            assert taken.producer_key == protect.key
        else:
            assert not result.consequences
