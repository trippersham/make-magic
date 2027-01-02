"""Check restrictions on the paid action and the exact surviving result."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_migration import cost_declaration
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    HASTE,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    archived_packet,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_price import CAST, PAID, PRICE, STATIC, TEXT
from pipeline.transforms.strategy.token_rules import Cost

TIMING = 'Activate only as a sorcery.'
LIMIT = {
    'kind': 'sorcery-timing',
    'clause': TIMING,
    'condition': 'event.priority && event.own_main_phase && event.empty_stack',
}
LOSSES = 'if three or more players have lost the game'
MANA = 'as long as you have four or more unspent mana'
END = {'kind': 'duration', 'clause': 'until end of turn', 'until': 'end-of-turn'}
REMAINS = 'As long as this artifact remains on the battlefield'
STAY = {'kind': 'duration', 'clause': REMAINS, 'until': 'while-source-on-battlefield'}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def activation(*guards, text=TIMING, effect=DRAW):
    source = card('Clock', 'Artifact', '{T}: Draw a card. ' + text)
    ability = dict(
        ACT,
        cost=cost_declaration(Cost(tap=True).model_dump()),
        moves_library=True,
        conditions=[TIMING],
        requires=list(guards),
        effects=[effect],
    )
    return deck((source, archived_packet(ability)), watcher('draw-a-card', subject='player'))


def facts(edge, **changes):
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts

    return replace(RestrictionFacts(edge.source_id, edge.object_id, controller='p'), **changes)


def test_prose_cannot_authorize_activation_or_payment_if_the_timing_is_removed():
    graph = activation()
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
    assert not graph.payments and not any(p.source.position == 0 for p in graph.traverse().paths)


def test_sorcery_timing_follows_action_payment_and_walk_without_imposing_a_limit():
    graph = activation(LIMIT)
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (paid,) = graph.payments
    (path,) = [p for p in graph.traverse().paths if p.source.position == 0]
    assert path.source.restrictions == paid.restrictions == draw.restrictions
    assert [rule.kind for rule in draw.restrictions] == ['sorcery-timing']
    evidence = facts(draw, priority='p', main_phase=True, turn_player='p', empty_stack=True)
    for edge in paid, draw:
        assert graph.check_restrictions(edge, evidence).possible is True
        for key, value in [('priority', 'q'), ('main_phase', False), ('turn_player', 'q'), ('empty_stack', False)]:
            assert graph.check_restrictions(edge, replace(evidence, **{key: value})).possible is False
            assert graph.check_restrictions(edge, replace(evidence, **{key: None})).possible is None
    with pytest.raises(ValueError):
        graph.check_restrictions(replace(draw, restrictions=()), evidence)
    with pytest.raises(ValueError):
        graph.check_restrictions(draw, replace(evidence, source=draw.source_id._replace(line=2)))


def test_timing_substitutions_and_moved_guard_leave_a_gap():
    for graph in (
        activation(LIMIT, text='Activate only once.'),
        activation(dict(LIMIT, clause='Draw a card.')),
        activation(LIMIT, LIMIT),
        activation(effect=dict(DRAW, requires=[LIMIT])),
    ):
        assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def test_intervening_if_is_checked_at_both_boundaries():
    source = card('Clock', 'Artifact', f'At the beginning of your end step, {LOSSES}, draw a card.')
    guard = {'kind': 'players-lost', 'condition': 'event.players_lost >= 3', 'clause': LOSSES}
    ability = dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], conditions=[LOSSES], effects=[DRAW])
    for required in ([], [dict(guard, clause='if two or more players have lost the game')], [guard]):
        graph = deck((source, packet(dict(ability, requires=required))))
        if required != [guard]:
            assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
            continue
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        for first, second, trigger, result in [
            (2, 3, False, False),
            (3, 2, True, False),
            (3, 3, True, True),
            (None, 3, None, None),
            (3, None, True, None),
        ]:
            check = graph.check_restrictions(draw, facts(draw, lost_at_trigger=first, lost_at_resolution=second))
            assert check.at_trigger is trigger and check.possible is result


@pytest.mark.parametrize('number', ['0', 'unknown'])
def test_missing_printed_count_cannot_supply_a_window(number):
    clause = f'if {number} or more players have lost the game'
    source = card('Clock', 'Artifact', f'At the beginning of your end step, {clause}, draw a card.')
    guard = {'kind': 'players-lost', 'condition': 'event.players_lost > 1', 'clause': clause}
    ability = dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], requires=[guard], effects=[DRAW])
    graph = deck((source, packet(ability)))
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def test_offline_migration_still_supplies_a_missing_intervening_condition():
    from pipeline.transforms.strategy.ability_migration import migrate_restrictions

    text = f'At the beginning of your end step, {LOSSES}, draw a card.'
    action = dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], conditions=[LOSSES], effects=[DRAW])
    original = packet(action)
    migrated = migrate_restrictions(original, [text])
    assert not original.abilities[0].restrictions
    graph = deck((card('Clock', 'Artifact', text), migrated))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    for count, expected in [(2, False), (3, True), (None, None)]:
        evidence = facts(draw, lost_at_trigger=count, lost_at_resolution=3)
        assert graph.check_restrictions(draw, evidence).possible is expected
    with pytest.raises(ValueError, match='authored restriction'):
        migrate_restrictions(migrated, [text])


@pytest.mark.parametrize('condition', ['event.unspent_mana >= 4', '4 <= event.unspent_mana'])
def test_unspent_pool_is_shared_across_grants_and_belongs_to_the_controller(condition):
    source = card('Flier', 'Creature', f'Flier has flying and vigilance {MANA}.')
    rule = {'kind': 'unspent-mana', 'condition': condition, 'clause': MANA}
    grants = [
        dict(HASTE, subject=ref('self'), granted_keyword=k, until='while-source-applies', conditions=[MANA])
        for k in ('flying', 'vigilance')
    ]
    ability = dict(STATIC, effects=grants)
    graph = deck((source, packet(dict(ability, requires=[rule]))))
    a, b = graph.select(Selector(0, 'ability-granted'))
    assert a.restrictions[0] is b.restrictions[0]
    for grant in a, b:
        pool = facts(grant, pool_owner='p', unspent=('R', 'C', 'U', 'B'))
        assert graph.check_restrictions(grant, pool).possible is True
        for change, want in [
            ({'unspent': ('R', 'W', 'G')}, False),
            ({'unspent': None}, None),
            ({'holder': '1'}, False),
            ({'pool_owner': 'q'}, False),
        ]:
            assert graph.check_restrictions(grant, replace(pool, **change)).possible is want
    assert not deck((source, packet(ability))).select(Selector(0, 'ability-granted'))


@pytest.mark.parametrize('condition', ['event.charge_counters >= 5', 'event.charge_counters > 4'])
def test_counter_band_and_use_limit_qualify_both_cast_and_payment(condition):
    from pipeline.transforms.strategy.ability_restrictions import TurnUses

    text = 'Station\n2+ | Flying\n5+ | Vigilance\n' + TEXT
    source = card('Vessel', 'Artifact — Spacecraft', text)
    guard = {'kind': 'charge-counters', 'condition': condition, 'clause': '5+'}

    def build(*guards):
        ability = dict(
            PAID, line=4, payments=[dict(PRICE, line=4)], effects=[dict(CAST, line=4)], requires=list(guards)
        )
        return deck((source, packet(ability, ignored=[1, 2, 3])))

    graph = build(guard)
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    (paid,) = graph.payments
    use = TurnUses(cast.source_id, 'turn-a', 0)
    evidence = facts(cast, charge_counters=5, turn='turn-a', turn_player='p', uses=use)
    for edge in paid, cast:
        assert {r.kind for r in edge.restrictions} == {'once-own-turn', 'charge-counters'}
        assert graph.check_restrictions(edge, evidence).possible is True
        for change, want in [
            ({'charge_counters': 4}, False),
            ({'charge_counters': None}, None),
            ({'holder': '1'}, False),
            ({'turn_player': 'q'}, False),
            ({'uses': None}, None),
            ({'uses': replace(use, count=1)}, False),
            ({'uses': replace(use, source=cast.source_id._replace(occurrence=True))}, False),
            ({'uses': replace(use, turn='turn-b')}, False),
            ({'uses': replace(use, source=cast.source_id._replace(line=3))}, False),
        ]:
            assert graph.check_restrictions(edge, replace(evidence, **change)).possible is want
    for broken in (build(), build(dict(guard, condition='event.charge_counters >= 2', clause='2+'))):
        assert broken.gaps and not broken.select(Selector(0, 'spell-cast')) and not broken.payments


@pytest.mark.parametrize('goad', [True, False])
def test_expiry_only_applies_to_its_own_operation(goad):
    if goad:
        text = f'Suspect a creature. {REMAINS}, that creature is goaded.'
        subject = dict(OBJ, fragment='t:creature', zone='battlefield', controller='either')
        guard = STAY
        effect = dict(RESULT, event='creature-goaded', subject=subject)
        sibling = dict(RESULT, event='creature-suspected', subject=subject)
        active, expired = {'source_remained': True}, {'source_remained': False}
    else:
        text = 'Lands you control become creatures until end of turn. Draw a card.'
        guard = END
        effect = dict(
            RESULT,
            event='type-granted',
            granted_type='creature',
            subject=dict(OBJ, fragment='t:land', controller='you', zone='battlefield'),
        )
        sibling = DRAW
        active, expired = {'cleanup_reached': False}, {'cleanup_reached': True}
    source = card('Change', 'Sorcery', text)

    def build(*guards):
        guarded = dict(effect, conditions=[guard['clause']], requires=list(guards))
        return deck((source, packet(dict(SPELL, effects=[sibling, guarded]))))

    graph = build(guard)
    affected = Selector(0, 'creature-goaded' if goad else 'type-granted')
    other = Selector(0, 'creature-suspected' if goad else 'draw-a-card')
    (dependent,) = graph.select(affected)
    (independent,) = graph.select(other)
    assert graph.check_restrictions(dependent, facts(dependent, **active)).possible is True
    assert graph.check_restrictions(dependent, facts(dependent, **expired)).possible is False
    assert graph.check_restrictions(dependent, facts(dependent)).possible is None
    assert graph.check_restrictions(independent, facts(independent, **expired)).possible is True
    for broken in build(), build(END if goad else STAY):
        assert broken.gaps and not broken.select(affected)
        assert broken.select(other)


def test_historical_empty_requirements_match_but_a_removed_guard_changes_the_walk_proof():
    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot

    walk = activation(LIMIT).traverse()
    old = snapshot(walk)
    for row in old['refs']:
        if not row['restrictions']:
            del row['restrictions']
    assert not compare_graphs(old, walk).abilities.lost
    for row in old['refs']:
        row.pop('restrictions', None)
    assert compare_graphs(old, walk).changed_evidence


def test_only_actual_player_bindings_can_prove_own_sorcery_timing():
    graph = activation(LIMIT)
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    evidence = facts(
        edge, priority='either', controller='either', turn_player='either', main_phase=True, empty_stack=True
    )
    assert graph.check_restrictions(edge, evidence).possible is None
    assert graph.check_restrictions(edge, replace(evidence, empty_stack=False)).possible is False


def test_another_printed_limit_cannot_hide_the_timing_restriction():
    graph = activation(text=TIMING + ' Activate only once each turn.')
    assert graph.gaps and not graph.payments


def test_the_archive_reader_cannot_publish_a_guarded_action_as_free(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    graph = activation(LIMIT)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def test_provider_and_intake_agree_on_the_closed_prerequisite_shape():
    from jsonschema import Draft202012Validator
    from pydantic import ValidationError

    from pipeline.transforms.strategy.ability_events import Evidence

    validator = Draft202012Validator(Evidence.model_json_schema())
    for rule, valid in [
        (LIMIT, True),
        (END, True),
        (dict(LIMIT, expression='false'), False),
        ({'kind': 'players-lost', 'condition': 'event.players_lost >= 3', 'clause': LOSSES}, True),
        ({'kind': 'players-lost', 'minimum': True, 'clause': LOSSES}, False),
        ({'kind': 'unspent-mana', 'minimum': 'six', 'clause': MANA}, False),
    ]:
        item = {'conditions': [], 'requires': [rule]}
        assert validator.is_valid(item) == valid
        if valid:
            assert Evidence.model_validate(item).model_dump() == item
        else:
            with pytest.raises(ValidationError):
                Evidence.model_validate(item)


def test_a_combined_prior_event_keeps_its_own_evidence_and_timing():
    from pipeline.transforms.strategy.tests.test_prior_selection import requirement

    clause = 'if a permanent left the battlefield this turn'
    prior = requirement(clause, 'permanent-leaves-battlefield', '', 'battlefield')
    line = f'{{T}}: Draw a card {clause}. {TIMING}'
    ability = dict(ACT, cost=Cost(tap=True).model_dump(), moves_library=True, requires=[LIMIT, prior], effects=[DRAW])
    graph = deck((card('Clock', 'Artifact', line), packet(ability)))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert [r.kind for r in draw.restrictions] == ['sorcery-timing']
    assert [r.endpoint.event for r in draw.requires] == ['permanent-leaves-battlefield']
    assert draw.conditions == (TIMING, clause)


def test_unspent_threshold_does_not_authorize_a_grant_of_the_wrong_duration():
    source = card('Watch', 'Creature', f'Watch has vigilance {MANA}.')
    rule = {'kind': 'unspent-mana', 'condition': 'event.unspent_mana >= 4', 'clause': MANA}
    grant = dict(HASTE, subject=ref('self'), granted_keyword='vigilance', until='end-of-turn', conditions=[MANA])
    graph = deck((source, packet(dict(STATIC, effects=[grant], requires=[rule]))))
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))


def test_offline_restriction_migration_uses_printed_source_and_never_the_supplied_prose():
    from pipeline.transforms.strategy.ability_migration import migrate_restrictions

    action = dict(ACT, cost=Cost(tap=True).model_dump(), moves_library=True, conditions=[TIMING], effects=[DRAW])
    original = packet(action)
    line = '{T}: Draw a card.'
    assert migrate_restrictions(original, [line]) == original
    text = f'{line} {TIMING}'
    migrated = migrate_restrictions(original, [text])
    assert not original.abilities[0].restrictions
    assert [g.kind for g in migrated.abilities[0].restrictions] == ['sorcery-timing']
    graph = deck((card('Clock', 'Artifact', text), migrated))
    assert not graph.gaps and graph.payments[0].restrictions
    with pytest.raises(ValueError):
        migrate_restrictions(migrated, [line])


def pump(*restrictions, fragment='t:creature', text='until end of turn', amount=2):
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE

    line = f'{{T}}: Target creature gets +2/+1 {text}. {TIMING}'
    effect = dict(
        RESULT,
        event='power-toughness-changed',
        subject=ref('body'),
        delta={'power': amount, 'toughness': 1, 'per': None},
        requires=list(restrictions),
    )
    ability = dict(
        ACT,
        cost=Cost(tap=True).model_dump(),
        targets=[dict(CREATURE, fragment=fragment)],
        requires=[LIMIT],
        effects=[effect],
    )
    return deck((card('Bell', 'Artifact', line), packet(ability)))


def test_resolving_bonus_keeps_target_duration_and_activation_limit_separate():
    graph = pump(END)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'power-toughness-changed'))
    (paid,) = graph.payments
    assert [r.kind for r in paid.restrictions] == ['sorcery-timing']
    assert [r.kind for r in edge.restrictions] == ['sorcery-timing', 'duration']
    proof = graph.population_value(edge)
    assert (proof.power, proof.toughness) == (2, 1)
    ctx = facts(edge, priority='p', main_phase=True, turn_player='p', empty_stack=True, cleanup_reached=False)
    assert graph.check_restrictions(edge, ctx).possible is True
    assert graph.check_restrictions(edge, replace(ctx, cleanup_reached=True)).possible is False
    assert graph.check_restrictions(edge, replace(ctx, cleanup_reached=None)).possible is None


def test_temporary_bonus_requires_corroboration():
    for graph in [pump(fragment='t:artifact'), pump(STAY), pump(END, text='this turn'), pump(END, amount=8)]:
        assert graph.gaps and not graph.select(Selector(0, 'power-toughness-changed'))


@pytest.mark.parametrize(
    'clause, expected', [(MANA + '.', True), (MANA, True), (MANA + '..', False), (MANA[:-6], False)]
)
def test_exact_source_citation_may_include_its_sentence_stop(clause, expected):
    source = card('Flier', 'Creature', f'Flier has haste {MANA}.')
    rule = {'kind': 'unspent-mana', 'condition': 'event.unspent_mana >= 4', 'clause': clause}
    grant = dict(HASTE, subject=ref('self'), until='while-source-applies')
    graph = deck((source, packet(dict(STATIC, effects=[grant], requires=[rule]))))
    assert bool(graph.select(Selector(0, 'ability-granted'))) is expected


def test_printed_duration_uses_the_signed_pair_without_a_prose_hint():
    graph = pump()
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'power-toughness-changed'))
    assert [r.kind for r in edge.restrictions] == ['sorcery-timing', 'duration']
