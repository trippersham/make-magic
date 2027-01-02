"""Source, creature and spell occurrences stay distinct across Aura changes."""

from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy import provision_auras as aura
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_events import SourcePresence
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, EMPTY, RESULT, TRIGGER, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_auras import transition_fixture

PRESENT = "if it's on the battlefield"
canonical = pytest.mark.skipif(not CANONICAL, reason='Canonical author only')
PRESENCE = {'kind': 'source-presence', 'clause': PRESENT, 'condition': 'source_zone == "battlefield"'}
CAST = "If you cast it any time a sorcery couldn't have been cast"
FLASH = 'You may cast this spell as though it had flash.'
SACRIFICE = 'the controller of the permanent it becomes sacrifices it at the beginning of the next cleanup step.'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def entry(starts_as_aura):
    """Use each card's printed entry and departure with the shared transition fixture."""
    text, raw = transition_fixture(starts_as_aura=starts_as_aura)
    action, departure = raw['abilities']
    text = text.replace('if it is on the battlefield', PRESENT)
    if starts_as_aura:
        source = card('Animate Dead', 'Enchantment — Aura', text.replace('this enchantment', 'this Aura'))
        departure['source_clause'] = "When this Aura leaves the battlefield, that creature's controller sacrifices it."
        enchant = 'enchant creature put onto the battlefield with this Aura.'
    else:
        source = card('Necromancy', 'Enchantment', text.replace('with this enchantment.', 'with Necromancy.'))
        enchant = 'enchant creature put onto the battlefield with Necromancy.'
    action['conditions'] = [PRESENT]
    effects = action['effects']
    effects[1]['conditions'] = [enchant]
    effects[2]['entry_controller'] = 'you'
    effects[-2]['provision']['clause'] = PRESENT
    effects[-1]['provision']['clause'] = enchant
    return source, raw


def cleanup():
    clause = f'{CAST}, {SACRIFICE}'
    permission = dict(
        ACTION,
        kind='static',
        id='permission',
        modifies=None,
        effects=[
            dict(
                RESULT,
                provision={
                    'kind': 'casting-as-flash',
                    'clause': FLASH,
                    'scope': 'self',
                    'until': 'while-source-applies',
                },
            )
        ],
    )
    rule = {
        'kind': 'aura-off-timing-cleanup',
        'clause': CAST,
        'sacrifice': ref('sacrifice', 'action'),
        'baseline': 'sorcery',
        'schedule': 'next-cleanup',
        'identifies': 'permanent-that-spell-became',
    }
    delay = dict(
        TRIGGER,
        triggers=[{'step': 'cleanup', 'player': 'either'}],
        source_clause=clause,
        occurrence=2,
        conditions=[CAST],
        effects=[
            dict(
                RESULT, event='permanent-sacrificed', result_id='sacrifice', subject=ref('self'), conditions=[SACRIFICE]
            ),
            dict(RESULT, provision=rule),
        ],
    )
    return card('Necromancy', 'Enchantment', f'{FLASH} {clause}'), dict(EMPTY, abilities=[permission, delay])


def issue(raw):
    if not CANONICAL:
        return raw
    archived = migration.migrate_operations(migration.migrate_requirements(raw))
    return migration.migrate_evidence(archived)[0]


def build(source, raw):
    doc = Extraction.model_validate(issue(raw))
    return deck((source, Extraction.model_validate_json(doc.model_dump_json(by_alias=True))))


def bound(graph, kind):
    (owner,) = [b for b in graph.provisions if isinstance(b.rule, kind)]
    assert owner.belongs_to(graph) and owner.edge.output is None
    return owner


@canonical
@pytest.mark.parametrize(
    ('case', 'action', 'index', 'key'),
    [
        ('animate', 0, 0, 'lose_enchant'),
        ('animate', 0, -1, 'link_enchant'),
        ('necro', 0, 4, 'set_enchantment_subtypes'),
        ('cast', 1, 1, 'off_timing_cleanup'),
    ],
)
def test_one_spelling_preserves_the_cited_rule(case, action, index, key):
    _, raw = cleanup() if case == 'cast' else entry(case == 'animate')
    saved = deepcopy(raw)
    wire = issue(raw)
    assert raw == saved and migration.migrate_evidence(wire) == (wire, ())
    row = wire['abilities'][action]['effects'][index]
    assert key in row and row[key] == raw['abilities'][action]['effects'][index]['provision']
    assert 'provision' not in row
    row['provision'] = row[key]
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)
    with pytest.raises(ValueError, match=f'/abilities/{action}/effects/'):
        migration.migrate_evidence(wire)
    del row[key]
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)


@pytest.mark.parametrize('starts_as_aura', [True, False], ids=['Animate Dead', 'Necromancy'])
def test_entry_owns_recheck_and_only_its_return_can_enchant(starts_as_aura):
    source, raw = entry(starts_as_aura)
    graph = build(source, raw)
    assert not graph.gaps
    link = bound(graph, aura.AuraLinkedEnchant)
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (returned,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (attachment,) = graph.select(Selector(0, 'permanent-attached'))
    (departure,) = graph.select(Selector(0, 'permanent-sacrificed'))
    assert grant.result_index == 1 and returned.result_index == 2 and attachment.result_index == 3
    assert attachment.from_results == departure.after == (returned.branch,)
    assert departure.trigger and departure.trigger.event == 'permanent-leaves-battlefield'
    assert departure.trigger.actor == 'either' and returned.output and returned.output.actor == 'you'
    assert departure.from_results == (returned.branch,)
    assert returned.targets is (not starts_as_aura)
    for edge in (grant, returned, attachment):
        assert edge.action_id == link.edge.action_id and edge.declaration is link.declaration
        assert edge.trigger == link.edge.trigger and PRESENT in edge.conditions
    if not CANONICAL:
        assert bound(graph, aura.AuraSourceRecheck).declaration is link.declaration

    witness = aura.AuraReturnWitness(
        'a',
        'a',
        'entry',
        'returned',
        'c',
        'c',
        True,
        source_position=0,
        candidate_type_line='Creature',
        candidate_zone='battlefield',
        at_trigger=True,
        at_resolution=True,
    )
    for evidence, expected in [(True, True), (False, False), (None, None)]:
        result = aura.evaluate(link, replace(witness, return_succeeded=evidence), result_eligible=True)
        assert result.possible is expected
    assert aura.evaluate(link, witness).possible is None
    for field in ('returning_source', 'returning_ability', 'return_result', 'candidate'):
        assert aura.evaluate(link, replace(witness, **{field: 'other'}), result_eligible=True).possible is False

    if starts_as_aura:
        loss = bound(graph, aura.AuraEnchantLoss)
        assert loss.declaration is link.declaration and not loss.edge.after
        assert isinstance(loss.rule, aura.AuraEnchantLoss)
        old = loss.rule.removed
        other = old.model_copy(update={'zone': 'battlefield'})
        failed = replace(witness, return_succeeded=False)
        assert aura.evaluate(link, failed, result_eligible=True).possible is False
        assert aura.remaining_enchants(loss, (old, other)) == (other,)
    else:
        setting = bound(graph, aura.AuraSubtypeSetting)
        assert setting.declaration is link.declaration
        types = ('Enchantment', 'Creature')
        assert aura.set_subtypes(setting, types, ('Curse', 'Wizard'), enchantment_subtypes=('Curse',)) == (
            types,
            ('Wizard', 'Aura'),
        )
        raw['abilities'][0]['effects'].pop(4)
        additive = build(source, raw)
        assert additive.select(Selector(0, 'type-granted'))
        assert not any(isinstance(b.rule, aura.AuraSubtypeSetting) for b in additive.provisions)


def test_necromancy_cleanup_depends_on_actual_cast_and_its_permanent():
    source, raw = cleanup()
    graph = build(source, raw)
    assert not graph.gaps
    delay = bound(graph, aura.AuraOffTimingCleanup)
    (sacrifice,) = graph.select(Selector(0, 'permanent-sacrificed'))
    assert delay.declaration is sacrifice.declaration and not sacrifice.after
    assert delay.declaration.source_clause == f'{CAST}, {SACRIFICE}'
    assert not graph.select(Selector(0, 'spell-cast'))
    cast = aura.AuraCastWitness('s', 's', 'p', 'p', True, True, True, False, True, source_position=0, cast_by_you=True)
    decision = aura.evaluate(delay, cast, result_eligible=True)
    assert decision.possible is True and 'next-cleanup' in decision.dependencies
    for field, wrong in [
        ('observed_spell', 'other'),
        ('source_permanent', 'other'),
        ('was_cast', False),
        ('cast_by_you', False),
        ('present', False),
        ('own_main_phase', True),
    ]:
        for value, expected in [(wrong, False), (None, None)]:
            assert aura.evaluate(delay, replace(cast, **{field: value}), result_eligible=True).possible is expected
    raw['abilities'][1]['created_by'] = ref('permission', 'action')
    invalid = build(source, raw)
    assert invalid.gaps and not invalid.select(Selector(0, 'permanent-sacrificed'))


@canonical
@pytest.mark.parametrize('starts_as_aura', [True, False], ids=['Animate Dead', 'Necromancy'])
def test_one_intervening_requirement_reaches_every_entry_edge(starts_as_aura):
    source, raw = entry(starts_as_aura)
    wire = issue(raw)
    action, departure = wire['abilities']
    assert action['requires'] == [PRESENCE] and departure['requires'] == []
    assert action['triggers'] == raw['abilities'][0]['triggers']
    assert departure['created_by'] == ref('entry', 'action')
    assert len(action['effects']) == len(raw['abilities'][0]['effects']) - 1
    assert 'AuraSourceRecheck' not in Extraction.model_json_schema()['$defs']
    assert migration.migrate_evidence(wire) == (wire, ())
    graph = build(source, raw)
    assert not graph.gaps and not any(isinstance(b.rule, aura.AuraSourceRecheck) for b in graph.provisions)
    link = bound(graph, aura.AuraLinkedEnchant)
    facts = RestrictionFacts(
        link.edge.source_id,
        link.edge.object_id,
        zone_at_trigger='battlefield',
        zone_at_resolution='battlefield',
        source_remained=True,
    )
    (leave,) = graph.select(Selector(0, 'permanent-sacrificed'))
    assert not leave.restrictions and leave.source_id != link.edge.source_id
    with pytest.raises(ValueError, match='another ability'):
        graph.check_restrictions(link.edge, replace(facts, source=leave.source_id))
    siblings = [edge for edge in graph.abilities if edge.declaration is link.declaration]
    assert len(siblings) == len(action['effects'])
    for edge in siblings:
        assert edge.restrictions == (SourcePresence.model_validate(PRESENCE),)
        for change, triggered, eligible in [
            ({'zone_at_trigger': 'graveyard'}, False, False),
            ({'zone_at_trigger': None}, None, None),
            ({'zone_at_resolution': 'graveyard'}, True, False),
            ({'zone_at_resolution': None}, True, None),
            ({'source_remained': False}, True, False),
            ({'source_remained': None}, True, None),
            ({'holder': 'another'}, False, False),
            ({'holder': None}, None, None),
            ({}, True, True),
        ]:
            verdict = graph.check_restrictions(edge, replace(facts, **change))
            assert verdict.at_trigger is triggered and verdict.possible is eligible


@canonical
@pytest.mark.parametrize('key', ['provision', 'recheck_source'])
def test_source_presence_has_no_result_alias(key):
    _, raw = entry(True)
    wire = issue(raw)
    check = migration.migrate_requirements(raw)['abilities'][0]['effects'][-2]
    check[key] = check.pop('provision')
    wire['abilities'][0]['effects'].append(check)
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)


@canonical
@pytest.mark.parametrize('problem', ['source', 'boundaries', 'payment', 'after', 'result_id', 'duplicate', 'trigger'])
def test_migration_never_widens_an_unproven_source_recheck(problem):
    _, raw = entry(True)
    action = raw['abilities'][0]
    check = action['effects'][-2]
    if problem == 'source':
        check['provision']['source'] = ref('other')
    elif problem == 'boundaries':
        check['provision']['boundaries'].pop()
    elif problem == 'duplicate':
        action['requires'] = [PRESENCE]
    elif problem == 'trigger':
        action['triggers'][0]['match']['subject'] = 'other'
    else:
        check[problem] = [ref('returned', 'action')] if problem == 'after' else 'local'
    with pytest.raises(ValueError, match='/abilities/0/effects/4'):
        issue(raw)


@canonical
@pytest.mark.parametrize('problem', ['missing', 'local', 'wrong-citation', 'wrong-zone', 'foreign-trigger'])
def test_link_needs_its_own_battlefield_requirement(problem):
    source, raw = entry(True)
    wire = issue(raw)
    action = wire['abilities'][0]
    if problem == 'missing':
        action['requires'].clear()
    elif problem == 'local':
        action['effects'][2]['requires'] = action.pop('requires')
        action['requires'] = []
    elif problem == 'wrong-citation':
        action['requires'][0]['clause'] = 'under your control'
    elif problem == 'wrong-zone':
        action['requires'][0]['condition'] = 'source_zone in ["battlefield", "command"]'
    else:
        action['triggers'][0]['match']['subject'] = 'other'
    graph = deck((source, Extraction.model_validate(wire)))
    assert graph.gaps and not graph.select(Selector(0, 'recursion-from-graveyard'))
    assert not any(isinstance(b.rule, aura.AuraLinkedEnchant) for b in graph.provisions)


@canonical
@pytest.mark.parametrize(
    'problem', ['missing-recheck', 'missing-return', 'foreign-grant', 'bad-citation', 'via', 'role']
)
def test_no_enchant_link_from_a_different_or_missing_supplier(problem):
    source, raw = entry(False)
    effects = raw['abilities'][0]['effects']
    if problem == 'missing-recheck':
        effects.pop(-2)
    elif problem == 'missing-return':
        effects.pop(2)
    elif problem == 'foreign-grant':
        effects[-1]['provision']['grant'] = ref('aura_type', 'action')
    elif problem == 'bad-citation':
        effects[-1]['provision']['clause'] = 'foreign clause'
    else:
        effects[3]['recipient'][problem] = 'enchanted' if problem == 'via' else 'action'
    graph = build(source, raw)
    assert graph.gaps
    assert not any(isinstance(b.rule, aura.AuraLinkedEnchant) for b in graph.provisions)


@canonical
@pytest.mark.parametrize(
    ('case', 'index', 'dependent', 'independent'),
    [
        ('animate', 1, aura.AuraLinkedEnchant, aura.AuraEnchantLoss),
        ('animate', 2, aura.AuraLinkedEnchant, aura.AuraEnchantLoss),
        ('necro', 2, aura.AuraLinkedEnchant, aura.AuraSubtypeSetting),
        ('necro', 0, aura.AuraSubtypeSetting, aura.AuraLinkedEnchant),
        ('cast', 0, aura.AuraOffTimingCleanup, None),
    ],
)
def test_missing_payment_withholds_only_the_dependent_aura_rule(case, index, dependent, independent):
    source, raw = cleanup() if case == 'cast' else entry(case == 'animate')
    supplier = raw['abilities'][1 if case == 'cast' else 0]['effects'][index]
    supplier['payment'] = 'missing_price'
    partial = build(source, raw)
    assert partial.gaps
    assert not partial.select(Selector(0, supplier['event']))
    if independent:
        bound(partial, independent)
    else:
        assert len(partial.regulations) == 1
    assert not any(isinstance(b.rule, dependent) for b in partial.provisions)
    supplier['payment'] = None
    restored = build(source, raw)
    assert not restored.gaps
    bound(restored, dependent)


@canonical
def test_renamed_creator_and_return_keep_the_same_links_without_repeating_the_condition():
    source, raw = entry(True)
    action, departure = raw['abilities']
    action['conditions'] = []
    action['id'] = 'creator'
    departure['created_by'] = ref('creator', 'action')
    effects = action['effects']
    effects[2]['result_id'] = 'raised'
    effects[3]['recipient'] = ref('raised', 'subject')
    effects[-1]['provision']['returned'] = ref('raised', 'subject')
    departure['effects'][0]['subject'] = ref('raised', 'subject')
    effects.insert(0, effects.pop(-2))
    wire = issue(raw)
    wire['abilities'][0]['requires'][0]['condition'] = 'source_zone in ["battlefield"]'
    graph = deck((source, Extraction.model_validate(wire)))
    assert not graph.gaps
    link = bound(graph, aura.AuraLinkedEnchant)
    assert link.declaration.id == 'creator' and link.edge.conditions == (PRESENT,)
    (returned,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (leave,) = graph.select(Selector(0, 'permanent-sacrificed'))
    assert leave.after == leave.from_results == (returned.branch,)
    assert returned.source_id == link.edge.source_id
    assert not bound(graph, aura.AuraEnchantLoss).edge.after
