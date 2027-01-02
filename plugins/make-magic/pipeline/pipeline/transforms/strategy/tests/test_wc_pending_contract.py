"""Exercise pending modifiers through the author, direct builder and occurrence consumers."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy import card_extraction, replacement_rules
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_events import ReplacementResult
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    DRAW,
    EMPTY,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    card,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_damage_rules import VIGOR, counters, damage, proposed, shield
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import static
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE, force
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect

TOKENS = (
    'If one or more tokens would be created under your control, twice that many of those tokens are created instead.'
)
DOUBLE = (
    'If a source you control would deal damage to a permanent or player, '
    'it deals double that damage to that permanent or player instead.'
)
TRIPLE = DOUBLE.replace('double', 'triple')
DUO = 'If a source would deal damage to an opponent, it deals double that damage to that player instead.'
TOKEN_MATCH = trigger('token-created', token=True)['match']
SOURCE = guard('event.source_controller == "you"', slot='source')
MULTIPLY = {'kind': 'multiply', 'factor': 2}
SCHEMA = Extraction.model_json_schema()


if not CANONICAL:

    def test_canonical_pending_contract_in_fresh_process():
        env = dict(os.environ, MAKE_MAGIC_GRAPH_BUILDER='direct', MAKE_MAGIC_AUTHOR_CONTRACT='canonical')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run(
            [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', __file__],
            env=env,
            check=True,
            timeout=60,
        )


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def old_static(**effect) -> dict:
    return dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, **effect)])


def token_alias() -> dict:
    return old_static(replace={'kind': 'multiply-tokens', 'match': TOKEN_MATCH, 'factor': 2, 'clause': TOKENS})


def damage_alias(factor, role='source') -> dict:
    action = old_static(property='double-damage' if factor == 2 else 'triple-damage')
    match = damage('you') if role == 'source' else damage('opponent', 'player')
    action['modifies'] = {'match': match, 'role': role, 'same_as': None}
    return action


def document(*actions, tokens=(), lines=()):
    """Use the same verified declaration shapes for both processes."""
    raw = dict(EMPTY, abilities=list(actions), tokens=list(tokens))
    if CANONICAL:
        archive = migration.migrate_operations(migration.migrate_requirements(raw))
        original = deepcopy(archive)
        raw = migration.migrate_replacements(archive, list(lines))
        assert raw == migration.migrate_replacements(raw, list(lines))
        assert original == archive
        raw, _ = migration.migrate_evidence(raw)
    return Extraction.model_validate_json(checked_document(json.dumps(raw).encode(), SCHEMA))


def test_author_has_one_multiplier_and_names_the_displaced_part():
    defs = SCHEMA['$defs']
    prompt = card_extraction.ability_prompt(
        card_extraction.card_input(card('Fiery Emancipation', 'Enchantment', TRIPLE))
    )
    if not CANONICAL:
        assert {'StaticProperty', 'TokenMultiplier', 'ProvisionResult'} <= defs.keys()
        assert 'consequence' in defs['LocalReplacement']['properties']
        assert 'multiply-tokens' in prompt
        return
    assert {'StaticProperty', 'TokenMultiplier'}.isdisjoint(defs)
    for model in ReplacementResult.model_json_schema()['$defs'].values():
        assert {'provision', 'consequence'}.isdisjoint(model.get('properties', {}))
    assert 'displaced' in defs['LocalReplacement']['required']
    for text in (DOUBLE, TRIPLE):
        guidance = card_extraction.ability_prompt(card_extraction.card_input(card('Source', 'Enchantment', text)))
        for alias in ('multiply-tokens', 'double-damage', 'triple-damage'):
            assert alias not in guidance
        section = guidance.split('## Replacement effects')[1].split('##')[0]
        assert '"consequence":' not in section and '"provision":' not in section
        assert 'replace.pending.multiply' in guidance and '"displaced":"counter-graveyard"' in guidance
    for row in (token_alias(), damage_alias(2), damage_alias(3), old_static(replace=force()['effects'][-1]['replace'])):
        wire = migration.migrate_requirements(dict(EMPTY, abilities=[row]))
        del wire['abilities'][0]['moves_library']
        with pytest.raises(ValidationError):
            Extraction.model_validate_json(json.dumps(wire))


@pytest.mark.skipif(not CANONICAL, reason='Candidate adds double and triple citation support')
@pytest.mark.parametrize(
    ('name', 'clause', 'factor'),
    [("Angrath's Marauders", DOUBLE, 2), ('Fiery Emancipation', TRIPLE, 3)],
)
def test_dealer_multiplier_reaches_the_hit_and_its_consequences(name, clause, factor):
    source = card(name, 'Enchantment' if factor == 3 else 'Creature — Human Pirate', clause)
    match = damage(guards=[SOURCE])
    # The alternatives isolate citation spelling while holding the dealer and recipients fixed.
    for wording in (clause, clause.replace('double', 'twice').replace('triple', 'three times')):
        claim = {'kind': 'pending', 'clause': wording, 'match': match, 'disposition': dict(MULTIPLY, factor=factor)}
        typed = dict(STATIC, effects=[effect(replace=claim)])
        wire = json.dumps(dict(EMPTY, abilities=[typed])).encode()
        doc = Extraction.model_validate_json(checked_document(wire, SCHEMA))
        graph = deck((dict(source, oracle_text=wording), doc))
        assert not graph.gaps
        (modifier,) = graph.modifiers
        assert modifier.output is modifier.trigger is None
        assert modifier.replacement
        assert modifier.replacement.declaration.replace.clause == wording
        hit = proposed(player=True, actor='opponent', quantity=3, lifelink=True)
        result = graph.external_damage(hit, [modifier])
        assert result.status == 'modified' and result.applied == (modifier.key,)
        assert result.observed
        assert result.observed.facts['amount'] == result.observed.facts['quantity'] == 3 * factor
        assert [(e.event, e.facts['amount']) for e in result.consequences] == [
            ('life-loss-drain', 3 * factor),
            ('lifegain', 3 * factor),
        ]
        assert hit.facts['amount'] == result.proposed.facts['amount'] == 3
        for side, status in [('opponent', 'unchanged'), (None, 'unknown'), ('you', 'modified')]:
            other = replace(hit, facts=dict(hit.facts, dealer_controller=side, source_controller='you'))
            assert graph.external_damage(other, [modifier]).status == status
        assert graph.external_damage(hit, [modifier, modifier]).status == 'rejected'
        assert graph.external_damage(result.observed, [modifier]).status == 'rejected'
    alternate = document(damage_alias(factor), lines=[clause])
    assert alternate == document(static(clause, match, dict(MULTIPLY, factor=factor)))
    restored = deck((source, alternate))
    (rule,) = restored.modifiers
    combat = replace(proposed(combat=True), event='combat-damage-dealt')
    replay = restored.external_damage(combat, [rule])
    assert replay.observed and replay.observed.facts['marked'] == 3 * factor
    assert rule.replacement and rule.replacement.pending
    assert rule.replacement.pending.guards[0].slot == 'dealer'


def test_token_multiplier_keeps_the_guarded_producers_binding():
    text = 'Whenever this creature attacks, if its power is 3 or greater, create two 1/1 Spirit creature tokens.'
    maker = card('Maker', 'Creature', text)
    result = dict(MAKE, guards=[guard('source.objects.power >= 3')])
    action = dict(TRIGGER, triggers=[trigger('creature-attacks', subject='self')], effects=[result])
    creator = document(action, tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    double = document(static(TOKENS, TOKEN_MATCH, MULTIPLY))
    graph = deck((maker, creator), (card('Double', 'Enchantment', TOKENS), double))
    assert not graph.gaps
    (producer,) = graph.select(Selector(0, 'token-created'))
    (modifier,) = graph.modifiers
    facts = {'actor': 'you', 'object': 'new', 'token': True}
    objects = {'new': SPIRIT, producer.object_id: {'power': '3'}}
    for supplied in (dict(facts, source=producer.object_id), facts):
        pending = Observation('token-created', supplied, objects)
        assert graph.matches_replacement(modifier, producer, pending) is True
        projected = graph.modified_creation(producer, pending, [modifier])
        assert projected and projected.result.quantity == 4
    for holder in ({'power': '2'}, {}):
        pending = Observation('token-created', facts, {**objects, producer.object_id: holder})
        assert graph.modified_creation(producer, pending, [modifier]) is None


def test_two_token_sources_apply_once_each_and_keep_the_creating_ability():
    maker = card('Dragon Fodder', 'Sorcery', 'Create two 1/1 red Goblin creature tokens.')
    goblin = dict(SPIRIT, type_line='Creature — Goblin', colors=['R'])
    creator = document(
        dict(SPELL, effects=[dict(MAKE, definition='goblin')]), tokens=[{'definition': 'goblin', 'token': goblin}]
    )
    current = document(static(TOKENS, TOKEN_MATCH, MULTIPLY))
    old = document(token_alias())
    if CANONICAL:
        assert old == current
    graph = deck(
        (maker, creator),
        (card('Mondrak, Glory Dominus', 'Legendary Creature — Phyrexian Horror', TOKENS), old),
        (card('Adrix and Nev, Twincasters', 'Legendary Creature — Merfolk Wizard', TOKENS), current),
    )
    assert not graph.gaps
    (producer,) = graph.select(Selector(0, 'token-created'))
    a, b = graph.modifiers
    assert a.key != b.key
    pending = Observation('token-created', {'actor': 'you', 'object': 'one', 'token': True}, {'one': goblin})
    for rules, total in [([], 2), ([a], 4), ([b], 4), ([a, b], 8), ([b, a], 8)]:
        changed = graph.replace_pending(producer, pending, rules)
        assert changed.observed and changed.producer is producer
        assert changed.observed.producer_key == producer.key
        assert changed.observed.cause == producer.source_id and changed.observed.facts['amount'] == total
        assert changed.applied == tuple(m.key for m in rules)
        if rules:
            projected = graph.modified_creation(producer, pending, rules)
            assert projected and projected.result.quantity == total and projected.applied == changed.applied
    assert graph.replace_pending(producer, pending, [a, a]).status == 'rejected'
    # A citation alone cannot discharge an unresolved condition.
    uncertain = token_alias()
    uncertain['conditions'] = ['If one or more tokens would be created under your control']
    limited = deck((maker, creator), (card('Mondrak, Glory Dominus', 'Creature', TOKENS), document(uncertain)))
    (make,) = limited.select(Selector(0, 'token-created'))
    assert limited.replace_pending(make, pending, limited.modifiers).status == 'unknown'
    for rule in (a, b):
        for actor, want in [('opponent', False), (None, None), ('you', True)]:
            seen = replace(pending, facts=dict(pending.facts, actor=actor))
            assert graph.matches_replacement(rule, producer, seen) is want
        assert graph.matches_replacement(rule, producer, replace(pending, producer_key=a.key)) is False


def counterspell() -> dict:
    action = force()
    action['targets'] = [
        named(
            'target',
            targeting=True,
            eligible={
                'kind': 'spell',
                'fragment': '-t:creature',
                'guards': [],
                'zone': 'stack',
                'controller': 'either',
            },
        )
    ]
    return action


def test_force_replaces_the_following_move_and_keeps_the_successful_counter():
    source = card('Force of Negation', 'Instant', FORCE)
    for name in ['countered', 'renamed']:
        action = counterspell()
        counter, exile, rule = action['effects']
        counter['result_id'] = name
        exile['subject']['from'] = exile['after'][0]['from'] = rule['replace']['pending']['from'] = name
        doc = document(action)
        graph = deck((source, doc))
        assert not graph.gaps
        (cause,) = graph.select(Selector(0, 'spell-countered'))
        (instead,) = graph.select(Selector(0, 'card-exiled'))
        assert cause.replacement and cause.replacement.pending and instead.replacement
        assert cause.replacement.role == 'cause' and cause.replacement.pending.event == 'card-enters-graveyard'
        assert cause.replacement.group == instead.replacement.group and instead.replacement.source == cause.key
        assert cause.branch in instead.after
        assert graph.select(Selector(0, 'spell-or-ability-countered'))
        assert not graph.select(Selector(0, 'card-enters-graveyard'))
        if CANONICAL:
            assert instead.replacement.declaration.replace.model_dump()['displaced'] == 'counter-graveyard'
    for change in ('absent', 'other', 'citation', 'displaced'):
        action = counterspell()
        _, exile, rule = action['effects']
        if change == 'absent':
            exile['after'] = []
        elif change == 'other':
            exile['subject'] = ref('target')
        elif change == 'citation':
            rule['replace']['clause'] = 'instead of shuffling it'
        elif CANONICAL:
            rule['replace']['consequence'] = 'result'
        else:
            continue
        graph = deck((source, document(action)))
        assert graph.gaps and not graph.select(Selector(0, 'card-exiled'))


def test_multiplier_then_prevention_feeds_only_the_actual_prevention_and_placement():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, OBJECTS

    hit = dict(
        RESULT,
        event='damage-dealt',
        source=ref('self'),
        recipient=dict(OBJ, zone='battlefield', fragment='t:creature', controller='either'),
        amount=2,
    )
    line = DOUBLE if CANONICAL else DOUBLE.replace('double', 'twice')
    prevent = static(VIGOR, damage('you', 'other', fragment='t:creature'), shield(counters('+1/+1')))
    ban = trigger('counter-placed', actor='either', fragment='(t:artifact or t:creature or t:enchantment or t:land)')
    listen = dict(TRIGGER, triggers=[trigger('damage-dealt', amount=None)], effects=[DRAW])
    graph = deck(
        (
            card('Pyroclasm', 'Sorcery', 'Pyroclasm deals 2 damage to each creature.'),
            document(dict(SPELL, effects=[hit])),
        ),
        (
            card("Angrath's Marauders", 'Creature — Human Pirate', line),
            document(static(line, damage(guards=[SOURCE]), MULTIPLY)),
        ),
        (card('Vigor', 'Creature — Elemental Incarnation', VIGOR), document(prevent)),
        (card('Solemnity', 'Enchantment', OBJECTS), document(static(OBJECTS, ban['match'], BAN))),
        (card('Listener', 'Enchantment', 'Whenever damage is dealt, draw a card.'), document(listen)),
    )
    assert not graph.gaps
    (producer,) = graph.select(Selector(0, 'damage-dealt'))
    (watch,) = graph.select(Selector(4, 'draw-a-card'))
    increase, shield_rule, prohibit = graph.modifiers
    pending = proposed(amount=2)
    dealt = graph.replace_pending(producer, pending, [increase])
    assert dealt.observed and dealt.observed.facts['marked'] == 4 and graph.matches_outcome(watch, dealt) is True
    saved = graph.replace_pending(producer, pending, [increase, shield_rule])
    assert saved.observed is None and graph.matches_outcome(watch, saved) is False
    receipt, reward = saved.consequences
    assert receipt.event == 'damage-prevented' and receipt.facts['amount'] == saved.prevented == 4
    assert receipt.trigger
    assert receipt.producer_key == shield_rule.key and receipt.trigger.producer_key == producer.key
    assert reward.trigger is receipt and reward.facts['amount'] == 4 and reward.facts['object'] == 'body'
    denied = graph.replace_pending(producer, pending, [increase, shield_rule, prohibit])
    assert [c.event for c in denied.consequences] == ['damage-prevented'] and denied.observed is None
    assert graph.replace_pending(producer, pending, [shield_rule, increase]).prevented == 2
    assert graph.replace_pending(producer, proposed(amount=2, dealer_controller=None), [increase]).status == 'unknown'


def test_only_the_same_packet_of_unspent_mana_changes_color():
    line = 'If you would lose unspent mana, that mana becomes red instead.'
    rule = old_static(replace={'kind': 'retain-mana', 'actor': 'you', 'color': 'R', 'clause': line})
    graph = deck((card('Ozai, the Phoenix King', 'Legendary Creature', line), document(rule)))
    (modifier,) = graph.modifiers
    packet = replacement_rules.ManaPacket('one', 'you', ('C', 'U', 'G'), 'unspent-mana-loss')
    assert replacement_rules.retain_mana(modifier, packet) == replace(
        packet, operation='retained', units=('R', 'R', 'R')
    )
    assert replacement_rules.retain_mana(modifier, replace(packet, operation='spend')) is None
    assert replacement_rules.retain_mana(modifier, replace(packet, actor='opponent')) is None


@pytest.mark.skipif(not CANONICAL, reason='Offline canonical migration')
def test_recipient_is_independent_of_dealer_and_incomplete_aliases_need_review():
    action = damage_alias(2, 'recipient')
    doc = document(action, lines=[DUO])
    assert doc == document(static(DUO, damage('opponent', 'player'), MULTIPLY))
    graph = deck((card('Fiendish Duo', 'Creature — Devil', DUO), doc))
    for player, side, want in [
        (True, 'opponent', 'modified'),
        (False, 'opponent', 'unchanged'),
        (True, 'you', 'unchanged'),
    ]:
        pending = proposed(player=player, actor=side, object_controller=side, dealer_controller='opponent')
        assert graph.external_damage(pending, graph.modifiers).status == want
    for change in [None, dict(action['modifies'], same_as=ref('self')), trigger('token-created')]:
        with pytest.raises(ValueError, match='/abilities/0/effects/0'):
            document(dict(action, modifies=change), lines=[DUO])
    with pytest.raises(ValueError, match='/abilities/0/effects/0'):
        document(action)
    for action in (token_alias(), counterspell()):
        action['effects'][-1]['replace']['displaced'] = 'result'
        with pytest.raises(ValueError, match='/abilities/0/effects/'):
            document(action)


@pytest.mark.skipif(not CANONICAL, reason='One pending disposition')
def test_wrong_multiplier_or_missing_supplier_never_proves_the_change():
    line = DOUBLE.replace('double', 'twice')
    for match, factor in [(damage(), 2), (damage(guards=[SOURCE]), 3), (TOKEN_MATCH, 2)]:
        action = static(line, match, dict(MULTIPLY, factor=factor))
        graph = deck((card("Angrath's Marauders", 'Creature', line), document(action)))
        assert graph.gaps and not graph.modifiers


@pytest.mark.skipif(not CANONICAL, reason='Canonical multiplier citation')
def test_double_strike_cannot_supply_a_damage_multiplier():
    line = TRIPLE.replace('a source you control', 'a source with double strike')
    source = card('Source', 'Enchantment', line)
    invalid = static(line, damage(), MULTIPLY)
    graph = deck((source, document(invalid)))
    assert graph.gaps and not graph.modifiers


@pytest.mark.skipif(not CANONICAL, reason='Canonical pending damage')
def test_restricted_noncombat_hit_needs_both_sides_and_a_combat_observation():
    text = (
        'If a source you control would deal noncombat damage to an opponent or a permanent an opponent controls, '
        'it deals double that damage to that player or permanent instead.'
    )
    source = card('Solphim, Mayhem Dominus', 'Legendary Creature — Phyrexian Horror', text)
    for guards in ([SOURCE], [guard('!event.combat')]):
        missing = static(text, damage('opponent', guards=guards), MULTIPLY)
        graph = deck((source, document(missing)))
        assert graph.gaps and not graph.modifiers
    match = damage('opponent', guards=[SOURCE, guard('!event.combat')])
    graph = deck((source, document(static(text, match, MULTIPLY))))
    assert not graph.gaps
    for actor, dealer, combat, expected in [
        ('opponent', 'you', False, 'modified'),
        ('you', 'you', False, 'unchanged'),
        ('opponent', 'opponent', False, 'unchanged'),
        ('opponent', 'you', True, 'unchanged'),
        ('opponent', 'you', None, 'unknown'),
        (None, 'you', False, 'unknown'),
    ]:
        for player in (True, False):
            hit = proposed(player=player, actor=actor, object_controller=actor, dealer_controller=dealer, combat=combat)
            assert graph.external_damage(hit, graph.modifiers).status == expected


@pytest.mark.skipif(not CANONICAL, reason='Canonical offline migration')
def test_multiplier_stays_on_its_token_definition_and_uses_its_own_citation():
    token: dict = dict(SPIRIT, lines=[TRIPLE], abilities=[damage_alias(3)])
    source = dict(EMPTY, tokens=[{'definition': 'spirit', 'token': token}])
    migrated = migration.migrate_replacements(source, [DOUBLE])
    nested = migrated['tokens'][0]['token']['abilities'][0]['effects'][0]
    assert nested['replace']['clause'] == TRIPLE
    assert nested['replace']['disposition'] == {'kind': 'multiply', 'factor': 3}
    assert 'property' in token['abilities'][0]['effects'][0]
    token['lines'] = []
    with pytest.raises(ValueError, match='/tokens/0/token/abilities/0/effects/0'):
        migration.migrate_replacements(source, [DOUBLE])


@pytest.mark.skipif(not CANONICAL, reason='Canonical migration entry point')
def test_existing_archive_pipeline_migrates_aliases_before_validating_prices():
    archive = migration.migrate_requirements(dict(EMPTY, abilities=[token_alias()]))
    snapshot = deepcopy(archive)
    wire, _ = migration.migrate_evidence(archive)
    assert archive == snapshot
    assert wire == document(static(TOKENS, TOKEN_MATCH, MULTIPLY)).model_dump(mode='json')
    assert migration.migrate_evidence(wire) == (wire, ())
    old = migration.migrate_requirements(dict(EMPTY, abilities=[damage_alias(3)]))
    with pytest.raises(ValueError, match='/abilities/0/effects/0'):
        migration.migrate_evidence(old)
    direct = static(TRIPLE, damage(guards=[SOURCE]), dict(MULTIPLY, factor=3))
    assert migration.migrate_evidence(old, lines=[TRIPLE])[0] == document(direct).model_dump(mode='json')


@pytest.mark.parametrize(('clause', 'name'), [(DOUBLE, 'double-damage'), (TRIPLE, 'triple-damage')])
def test_a_cited_property_without_a_selector_cannot_supply_a_hit(clause, name):
    old = old_static(property=name, conditions=[clause])
    if CANONICAL:
        with pytest.raises(ValueError, match='/abilities/0/effects/0'):
            document(old, lines=[clause])
        return
    source = (
        card('Fiery Emancipation', 'Enchantment', clause)
        if clause == TRIPLE
        else card("Angrath's Marauders", 'Creature — Human Pirate', clause)
    )
    graph = deck((source, document(old)))
    assert not graph.gaps and not graph.modifiers
    (edge,) = graph.abilities
    assert edge.property_name == name and edge.conditions == (clause,)
    assert graph.external_damage(proposed(), graph.modifiers).status == 'unchanged'
