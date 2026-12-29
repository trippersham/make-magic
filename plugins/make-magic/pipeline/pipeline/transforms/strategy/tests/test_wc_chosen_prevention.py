"""An identified choice supplies the source for one pending hit, without targeting."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_damage_rules import damage, shield
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import modifier
from pipeline.transforms.strategy.tests.test_trigger_quantities import outcome
from pipeline.transforms.strategy.tests.test_wc_prevention_receipt import incoming, mirror, scope

TEXT = 'The next time a source of your choice would deal damage to you this turn, prevent that damage.'
SLOT = {
    'id': 'chosen',
    'eligible': OBJ,
    'count': {'kind': 'exact', 'amount': 1},
    'targeting': False,
    'mode': None,
    'distinct_from': [],
    'group_by': None,
}
CHANGE = {'kind': 'prevent-next', 'chosen': ref('chosen'), 'duration': 'this-turn'}
MATCH = damage('you', 'player')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def build(*, slot=SLOT, change=CHANGE, clause=TEXT, **fields):
    declaration = {'kind': 'pending', 'match': MATCH, 'clause': clause, 'disposition': change}
    action = dict(SPELL, targets=[slot], effects=[dict(RESULT, replace=declaration)]) | fields
    return deck((card('Shield', 'Instant', TEXT), packet(action)))


def test_a_resolution_choice_is_neither_targeted_nor_turn_wide():
    graph = build()
    assert not graph.gaps
    (rule,) = graph.modifiers
    assert not rule.trigger and not rule.output and rule.kind == 'spell'
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_participants as p

    assert rule.replacement
    declaration = rule.replacement.declaration.replace
    assert isinstance(declaration, ev.PendingReplacement)
    assert isinstance(rule.declaration, ac.SpellAbility)
    assert isinstance(rule.declaration.targets[0], p.NamedParticipant)
    assert declaration.disposition.model_dump(by_alias=True) == CHANGE
    assert not rule.declaration.targets[0].targeting


@pytest.mark.parametrize(
    'fields',
    [
        {'targets': []},
        {'change': dict(CHANGE, chosen=ref('absent'))},
        {'slot': dict(SLOT, targeting=True)},
        {'slot': dict(SLOT, count={'kind': 'exact', 'amount': 2})},
        {'slot': dict(SLOT, count={'kind': 'up-to', 'amount': 1})},
        {'slot': dict(SLOT, eligible=dict(OBJ, fragment='t:creature'))},
        {'clause': 'An uncited source.'},
        {'conditions': ['if you are the monarch']},
    ],
)
def test_missing_or_unimplemented_scope_never_installs_a_global_modifier(fields):
    graph = build(**fields)
    assert graph.gaps and not graph.modifiers


@pytest.mark.parametrize(
    'delta',
    [
        {'duration': 'forever'},
        {'chosen': ref('chosen', 'recipient')},
        {'chosen': ref('chosen', via='controller')},
        {'amount': 1},
    ],
)
def test_malformed_scopes_fail_on_the_wire(delta):
    with pytest.raises(ValidationError):
        ev.PendingReplacement.model_validate(
            {'kind': 'pending', 'match': MATCH, 'clause': TEXT, 'disposition': CHANGE | delta}
        )


def test_cel_uses_the_dealers_player_identity_on_the_incoming_hit_only():
    from pipeline.transforms.strategy.tests.test_cel_fields import ACTION, read
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    name = 'event.trigger_dealer_controller'
    hit = PredicateContext(
        {'dealer': 'spark', 'dealer_controller_id': 'seat-2'}, {}, action=ACTION, event='damage-prevented'
    )
    result = PredicateContext({'trigger_dealer_controller': 'seat-1'}, {}, action=ACTION, trigger=hit)
    assert read(result, name) == {name: 'seat-2'}
    assert not read(replace(result, trigger=None), name)
    assert not read(replace(result, trigger=replace(hit, event='spell-cast')), name)
    assert not read(replace(result, trigger=replace(hit, facts={'dealer_controller': 'opponent'})), name)
    assert not read(replace(result, action=ACTION._replace(occurrence=7)), name)


@pytest.mark.parametrize('name', ['Mirror', 'Other'])
def test_equal_local_keys_cannot_import_another_graphs_prevention(name):
    graph = deck(mirror())
    other = deck(mirror(name))
    (rule,) = graph.modifiers
    (foreign,) = other.modifiers
    assert rule.key == foreign.key and rule is not foreign
    local = graph.external_damage(incoming(), [rule], preventions=[scope(rule)])
    remote = other.external_damage(incoming(), [foreign], preventions=[scope(foreign)])
    for event in ('damage-dealt', 'draw-a-card'):
        (edge,) = graph.select(Selector(0, event))
        for result, expected in ((local, True), (remote, False), (local, True)):
            (receipt,) = result.consequences
            assert graph.damage_listener(edge, receipt) is expected
            assert graph.matches_outcome(edge, result) is expected


def test_each_prevented_portion_must_belong_to_this_hit_and_applied_rule():
    one = modifier('First', 'Prevent the next 1 damage that would be dealt to you.', MATCH, shield(amount=1))
    graph = deck(one, mirror())
    first, rest = graph.modifiers
    (draw,) = graph.select(Selector(1, 'draw-a-card'))

    def save():
        return graph.external_damage(incoming(), [first, rest], preventions=[scope(rest)])

    saved = save()
    small, large = saved.consequences
    assert saved.prevented == 3 and graph.matches_outcome(draw, saved) is True
    assert graph.trigger_quantity(draw, large, outcome(draw, large, object='me', actor='you')).amount == 2
    miss = graph.external_damage(incoming(dealer='other'), [])
    for broken in (
        replace(miss, observed=large),
        replace(miss, consequences=(large,)),
        replace(saved, applied=(first.key,)),
        replace(saved, prevented=2),
        replace(saved, consequences=(small, save().consequences[1])),
        replace(saved, consequences=(large, large)),
    ):
        assert graph.matches_outcome(draw, broken) is False
    assert graph.matches_outcome(draw, saved) is True


@pytest.mark.parametrize(
    'chosen, expected',
    [
        (Member('bolt', 'spell', zone='stack'), 'prevented'),
        (Member('bolt', 'spell', zone='hand'), 'unchanged'),
        (Member('bolt', 'object', zone='battlefield'), 'prevented'),
        (Member('bolt', 'object', zone='stack'), 'prevented'),
        (Member('bolt', 'object', zone='hand'), 'unknown'),
        (Member('bolt', 'object', zone='library'), 'unknown'),
        (Member('bolt', 'object', zone='graveyard'), 'unknown'),
        (Member('bolt', 'object', zone='command'), 'unknown'),
        (Member('bolt', 'object', zone='command', facts={'face_down': False}), 'prevented'),
    ],
)
def test_source_choice_requires_a_supported_zone_or_reference(chosen, expected):
    graph = deck(mirror())
    (rule,) = graph.modifiers
    choice = replace(scope(rule), chosen=chosen)
    result = graph.external_damage(incoming(), [rule], preventions=[choice])
    assert result.status == expected
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.matches_outcome(draw, result) is (None if expected == 'unknown' else expected == 'prevented')


def test_controller_at_the_hit_stays_on_the_receipt_when_the_same_permanent_changes_control():
    graph = deck(mirror())
    (rule,) = graph.modifiers
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    choice = replace(scope(rule), chosen=Member('bolt', 'object', zone='battlefield', controller='prior'))
    (receipt,) = graph.external_damage(incoming(), [rule], preventions=[choice]).consequences

    def check(target, resolution=None, actor='opponent'):
        result = outcome(edge, receipt, dealer=rule.object_id, object=target, actor=actor, victim_type='player')
        return graph.trigger_quantity(edge, receipt, replace(result, resolution=resolution)).possible

    assert check('rival') is True
    assert check('next', {'other': {'controller': 'next'}}) is False
    changed = {'bolt': {'controller': 'next', 'type_line': 'Creature'}}
    assert check('next', changed) is True
    assert check('rival', changed) is False
    rebound = outcome(
        edge, receipt, dealer=rule.object_id, dealer_controller='you', combat=False, object='next', victim_type='player'
    )
    resolved = graph.replace_pending(edge, replace(rebound, resolution=changed), [])
    assert resolved.observed and resolved.observed.facts['amount'] == 3
    assert resolved.observed.trigger is receipt
    assert check('rival', {'bolt': {'controller': None}}) is None
    assert check('me', {'bolt': {'controller': 'me'}}, 'you') is True
    assert check('rival', {'bolt': {'controller': 'next', 'zone': 'graveyard'}}) is True
    assert receipt.facts['dealer_controller_id'] == 'rival'
    assert check('rival') is True
