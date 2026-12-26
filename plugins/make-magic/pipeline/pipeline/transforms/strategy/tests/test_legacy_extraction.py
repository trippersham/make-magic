"""Replay incompatible declarations against both strict intake and the production graph."""

import json

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.benchmark_contract import project
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.legacy_extraction import migrate_legacy_extraction
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    BASE,
    CREATURE,
    DRAW,
    EMPTY,
    HASTE,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, ROUTES, STONE, leveler
from pipeline.transforms.strategy.tests.test_trigger_links import record

SHIFT = card(
    'Reality Shift', 'Instant', 'Exile target creature. Its controller manifests the top card of their library.'
)
SCHEMA = ac.Extraction.model_json_schema()


def keyword(line, name, clause):
    rule = {'name': name, 'clause': clause, 'value': None, 'mana': None, 'land_type': None}
    return dict(BASE, line=line, keyword=rule)


def old_leveler():
    doc = leveler(CREATOR)
    action = doc['abilities'][0]
    action['conditions'] = ['up to one target nonland permanent']
    action['effects'][1]['subject'] = CREATOR.copy()
    return dict(doc, keywords=[keyword(3, 'unearth', 'Unearth {8}')], unsupported=[])


def old_shift():
    exile = dict(RESULT, line=1, event='card-exiled', subject=ref('body'), result_id='exiled')
    manifest = dict(
        RESULT,
        line=1,
        event='card-manifested',
        conditions=['Its controller manifests the top card of their library.'],
        subject=dict(OBJ, zone='library', destination='battlefield', controller='either'),
        after=[ref('exiled', via='controller-before-move')],
    )
    action = dict(SPELL, moves_library=True, targets=[dict(CREATURE, destination='exile')], effects=[exile, manifest])
    return dict(EMPTY, abilities=[action])


def replay(source, doc, version):
    raw = json.dumps(doc).encode()
    with pytest.raises(GenerationError):
        checked_document(raw, SCHEMA)
    with pytest.raises(ValidationError):
        ac.Extraction.model_validate_json(raw)
    packet = migrate_legacy_extraction(raw, source_version=version, lines=source['oracle_text'].splitlines())
    from pipeline.transforms.strategy.tests.test_ability_compiler import live_reply

    wire = checked_document(live_reply(packet).encode(), SCHEMA)
    migrated = ac.Extraction.model_validate_json(wire)
    assert live_reply(migrated) == live_reply(packet)
    graph = inspect_card(source, record(source, packet), set(load_assets().events))
    assert graph.gaps
    return packet, graph


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize(
    'name,event,role',
    [
        ('Gisela, Blade of Goldnight', 'extra-turn', 'recipient'),
        ('Curse of Opulence', 'search-library', 'destination'),
        ('Curse of Verbosity', 'creature-attacks', 'recipient'),
        ('Kediss, Emberclaw Familiar', 'scry', 'source'),
        ('Calculating Lich', 'life-loss-drain', 'destination'),
    ],
)
def test_v17_incompatible_observation_never_becomes_an_unrestricted_action(name, event, role):
    port = dict(trigger(event, subject='player', actor='opponent'), role=role)
    action = dict(TRIGGER, line=2, triggers=[port], moves_library=False)
    doc = dict(EMPTY, abilities=[action], ignored=[1])
    expected = set()
    if event == 'extra-turn':
        source = card(
            name,
            'Creature',
            'Flying, first strike\nIf a source would deal damage, double it.\nPrevent half the damage.',
        )
        damage = dict(trigger('damage-dealt', amount=None), role='recipient')
        action = dict(ACTION, kind='static', line=2, modifies=port, effects=[dict(RESULT, property='double-damage')])
        sibling = dict(action, line=3, modifies=damage, effects=[dict(RESULT, unavailable='Partial prevention')])
        doc['abilities'] = [action, sibling]
    elif event in ('search-library', 'creature-attacks'):
        gold = event == 'search-library'
        text = 'create a Gold token' if gold else 'you draw a card'
        source = card(
            name, 'Enchantment — Aura Curse', f'Enchant player\nWhenever enchanted player is attacked, {text}.'
        )
        match = trigger(event, actor='either', **({'destination': None} if gold else {'fragment': 't:creature'}))
        port.update(match=match['match'], same_as=ref('self', via='enchanted'))
        action['effects'] = [dict(STONE, rule='gold', tapped=None)] if gold else [DRAW]
        doc.update(keywords=[keyword(1, 'enchant', 'Enchant player')], ignored=[])
        if not gold:
            doc['unsupported'] = [{'line': 2, 'reason': 'Attack grouping'}]
        expected = {(1, 'out', 'property:enchant|-|-')}
    elif event == 'scry':
        source = card(name, 'Creature', 'Whenever a commander deals combat damage, it deals that much damage.\nPartner')
        hit = dict(RESULT, event='damage-dealt', source=ref('trigger', role), recipient=ref('you'), amount=None)
        port['match']['actor'] = 'you'
        action.update(line=1, effects=[hit])
        doc.update(keywords=[keyword(2, 'partner', 'Partner')], ignored=[])
        expected = {(2, 'out', 'property:partner|-|-')}
    else:
        source = card(
            name, 'Creature', 'Menace\nWhenever a creature attacks one of your opponents, that player loses 1 life.'
        )
        action['effects'] = [dict(RESULT, event=event, subject=ref('trigger', role), quantity=1)]

    packet, graph = replay(source, doc, 17)
    assert packet.model_dump()['abilities'] == doc['abilities'][1:]
    assert packet.model_dump()['unsupported'][:-1] == doc['unsupported']
    gap = packet.unsupported[-1]
    assert gap.line == action['line'] and event in gap.reason and role in gap.reason
    assert project(graph).linked == expected


def test_leveler_keeps_both_filtered_destruction_routes_and_unearth():
    doc = old_leveler()
    packet, graph = replay(LEVELER, doc, 18)
    assert [gap.line for gap in packet.unsupported] == [2]
    assert isinstance(packet.abilities[0].effects[1], ev.MissingResult)
    assert not graph.tokens and not graph.select(Selector(0, 'token-created'))
    for event in ROUTES:
        (destroy,) = graph.select(Selector(0, 'permanent-destroyed', trigger=event))
        (target,) = graph.dependencies(destroy)
        assert target and target.output and target.output.fragment == '-t:land'
        assert destroy.declaration and destroy.declaration.conditions == ['up to one target nonland permanent']
    (unearth,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    assert unearth.cost and unearth.cost.mana == '{8}'
    linked = {(2, 'in', f'{event}.y.s') for event in ROUTES}
    for event in ROUTES:
        for result in ('permanent-destroyed', 'permanent-dies', 'permanent-leaves-battlefield'):
            linked.add((2, 'out', f'{result}.a.d|{event}.y.s|-'))
        linked.add((2, 'out', f'became-target.y.d|{event}.y.s|-'))
    assert project(graph).linked == linked | {
        (3, 'pay', 'm'),
        (3, 'out', 'ability-granted.y.s|-|m'),
        (3, 'out', 'card-exiled.y.s|-|m'),
        (3, 'out', 'recursion-from-graveyard.y.s|-|m'),
    }


@pytest.mark.parametrize('dependent', [False, True])
def test_shift_keeps_exile_and_cannot_export_manifest_to_a_dependent_result(dependent):
    doc = old_shift()
    effects = doc['abilities'][0]['effects']
    if dependent:
        effects[1]['result_id'] = 'manifest'
        effects.append(dict(DRAW, after=[ref('manifest')]))
    packet, graph = replay(SHIFT, doc, 18)
    assert [gap.line for gap in packet.unsupported] == [1]
    assert 'after' in packet.unsupported[0].reason
    assert isinstance(packet.abilities[0].effects[1], ev.MissingResult)
    assert packet.model_dump()['abilities'][0]['effects'][2:] == effects[2:]
    assert project(graph).linked == {(1, 'out', 'card-exiled.a.d|-|-'), (1, 'out', 'became-target.y.d|-|-')}
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (target,) = graph.dependencies(exile)
    assert target and target.output and target.output.fragment == 't:creature'


def test_compatible_player_links_and_ordered_success_round_trip_without_new_gaps():
    doc = leveler(CREATOR)
    doc['abilities'][0]['effects'][0]['result_id'] = 'destroyed'
    doc['abilities'][0]['effects'][1]['after'] = [ref('destroyed')]
    packet = migrate_legacy_extraction(json.dumps(doc), source_version=17, lines=LEVELER['oracle_text'].splitlines())
    assert packet.model_dump() == doc


def test_shared_action_retains_an_independent_trigger_and_its_selection():
    doc = leveler(CREATOR)
    action = doc['abilities'][0]
    action['triggers'][1]['role'] = 'recipient'
    packet, graph = replay(LEVELER, doc, 17)
    assert packet.model_dump()['abilities'] == [dict(action, triggers=action['triggers'][:1])]
    assert {gap.line for gap in packet.unsupported} == {2, 3}
    assert graph.select(Selector(0, 'permanent-destroyed', trigger='spell-cast'))
    assert not graph.select(Selector(0, trigger='creature-attacks'))


@pytest.mark.parametrize('version', [16, 18, 19, 20, 17.0, '17', None])
def test_only_v17_can_have_an_incompatible_observation_role(version):
    doc = leveler(CREATOR)
    doc['abilities'][0]['triggers'][1]['role'] = 'recipient'
    with pytest.raises(ValueError):
        migrate_legacy_extraction(json.dumps(doc), source_version=version, lines=LEVELER['oracle_text'].splitlines())


@pytest.mark.parametrize(
    'defect', ['unknown', 'payment', 'match', 'role', 'hidden', 'collision', 'grant', 'schedule', 'duplicate']
)
def test_invalid_observation_cannot_hide_an_invalid_action_or_make_an_ambiguous_action_unique(defect):
    bad: dict = dict(trigger('scry', subject='player'), role='source')
    action: dict = dict(TRIGGER, triggers=[bad], effects=[DRAW.copy()])
    doc = dict(EMPTY, abilities=[action])
    if defect == 'unknown':
        action['unexpected'] = True
    elif defect == 'payment':
        action['payments'] = [{'id': 'fee', 'line': 1, 'optional': True, 'sacrifice_guards': [], 'cost': {}}]
    elif defect == 'match':
        bad['match']['event'] = 'unlisted'
    elif defect == 'role':
        bad['role'] = 'unlisted'
    elif defect == 'hidden':
        action['effects'][0]['quantity'] = 0
    elif defect == 'grant':
        action['effects'] = [dict(HASTE, granted_ability='draw', granted_keyword=None)]
        doc['abilities'].append(dict(SPELL, id='draw', line=2, effects=[DRAW]))
    elif defect == 'schedule':
        action['triggers'].insert(0, {'step': 'draw-step', 'player': 'you'})
    elif defect == 'collision':
        doc['abilities'].append(dict(action, triggers=[trigger('creature-attacks')]))
    else:
        action['effects'][0]['result_id'] = 'drawn'
        doc['abilities'].append(dict(SPELL, line=2, effects=[dict(DRAW, result_id='drawn')]))
    with pytest.raises(ValueError):
        migrate_legacy_extraction(json.dumps(doc), source_version=17, lines=['Whenever you scry, draw.', 'Draw.'])


@pytest.mark.parametrize('defect', ['extra', 'via', 'after', 'role', 'target', 'ignored', 'line', 'sibling', 'missing'])
def test_rejects_unrelated_errors_even_inside_a_quarantined_result(defect):
    doc = old_shift()
    action = doc['abilities'][0]
    exile, manifest = action['effects']
    if defect == 'extra':
        manifest['invented'] = True
    elif defect == 'via':
        manifest['after'][0]['via'] = 'sideways'
    elif defect == 'after':
        manifest['after'].append(ref('another'))
    elif defect == 'role':
        manifest['after'][0]['role'] = 'unknown'
    elif defect == 'target':
        action['targets'][0]['controller'] = ref('body', via='equipped')
    elif defect == 'ignored':
        doc['ignored'] = [1]
    elif defect == 'line':
        manifest['line'] = 2
    elif defect == 'sibling':
        exile['event'] = 'unknown'
    else:
        del manifest['after'][0]['from']
    with pytest.raises(ValueError):
        migrate_legacy_extraction(json.dumps(doc), source_version=18, lines=[SHIFT['oracle_text']])


def test_duplicate_wire_keys_do_not_select_a_preferred_participant():
    raw = json.dumps(old_shift()).replace(
        '"via": "controller-before-move"', '"via": null, "via": "controller-before-move"'
    )
    with pytest.raises(GenerationError, match='Duplicate'):
        migrate_legacy_extraction(raw, source_version=18, lines=[SHIFT['oracle_text']])


def test_lost_trigger_accounts_for_its_other_result_lines_without_hiding_bad_citations():
    port = dict(trigger('scry', subject='player'), role='source')
    doc = dict(EMPTY, abilities=[dict(TRIGGER, triggers=[port], effects=[dict(DRAW, line=2)])])
    lines = ['Whenever you scry, choose one —', '• Draw a card.']
    raw = json.dumps(doc)
    packet = migrate_legacy_extraction(raw, source_version=17, lines=lines)
    assert {gap.line for gap in packet.unsupported} == {1, 2}
    with pytest.raises(ValueError):
        migrate_legacy_extraction(raw, source_version=17, lines=lines[:1])
    with pytest.raises(ValueError):
        migrate_legacy_extraction(json.dumps(dict(doc, ignored=[2])), source_version=17, lines=lines)


@pytest.mark.parametrize('version', [16, 19, 20, 17.0, '18', None])
def test_no_implicit_upgrade_from_arbitrary_contracts(version):
    with pytest.raises(ValueError):
        migrate_legacy_extraction(json.dumps(old_shift()), source_version=version, lines=[SHIFT['oracle_text']])
