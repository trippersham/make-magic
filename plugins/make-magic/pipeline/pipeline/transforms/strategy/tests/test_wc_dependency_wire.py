"""Replay authentic old shapes offline. A live reply has exactly one contract."""

import json
import os
import subprocess
import sys
from copy import deepcopy

import pytest

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.tests import test_ability_author as sample


def test_never_repair_an_ambiguous_or_participant_dependency():
    payload = deepcopy(sample.REPLY)
    action = payload['abilities'][0]
    result = action['effects'][0]
    for role, via in [('source', None), ('action', 'owner')]:
        result['after'] = [{'from': 'selected', 'role': role, 'via': via}]
        with pytest.raises(ValueError, match='success'):
            migration.migrate_requirements(payload)
    result['after'] = []
    action['participants'] = []
    with pytest.raises(ValueError, match='participants'):
        migration.migrate_requirements(payload)
    del action['participants']
    del result['check']
    with pytest.raises(ValueError, match='incomplete'):
        migration.migrate_requirements(payload)


def test_substitution_and_quoted_abilities_keep_their_own_requirements():
    # Visit nested results but never another rule's own "targets" field.
    nested = dict(sample.EFFECT, after=[{'from': 'earlier', 'role': None, 'via': None}])
    outer = dict(sample.EFFECT, replace={'kind': 'pending', 'disposition': {'kind': 'substitute', 'result': nested}})
    copy = dict(sample.EFFECT, provision={'kind': 'copy-targets', 'targets': 'inherited'})
    saved = dict(sample.REPLY, abilities=[dict(sample.SPELL, effects=[outer, copy])])
    migrated = migration.migrate_requirements(saved)['abilities'][0]['effects']
    result = migrated[0]['replace']['disposition']['result']
    assert result['requires'] == [{'succeeded': 'earlier'}] and 'after' not in result
    assert migrated[1]['provision'] == copy['provision']
    assert migrated[1]['requires'] == [] and migrated[0]['requires'] == []
    assert nested['requires'] == []


def _archives():
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.tests import test_wc_diagnostic_integrity as group
    from pipeline.transforms.strategy.tests import test_wc_movement_diagnostics as search

    data = card_input(
        dict(
            sample.SOURCE,
            oracle_text='\n'.join(['Draw a card.', group.HEADER, 'Draw a card, then draw a card.', 'Draw a card.']),
        )
    )
    pair = [dict(group.DRAW, result_id='local'), group.after('local')]
    source = group.packet(
        dict(group.SPELL, effects=[dict(group.DRAW, result_id='outside')]),
        dict(group.SPELL, line=3, effects=pair),
        dict(group.SPELL, line=4, effects=[group.after('local')], additional=dict(group.PRICE, line=2)),
    )
    yield data, source
    card, wire = search.draft(search.HAND)
    yield card_input(card), Extraction.model_validate(wire)
    record, maker = group.holder(*pair)
    yield {**maker, 'oracle_id': 'maker', 'keywords': [], 'otags': []}, record


def test_migrate_issued_shapes_only_before_offline_replay():
    rows = []
    for data, document in _archives():
        old = migration.migrate_targets(document.model_dump(mode='json', by_alias=True))
        snapshot = deepcopy(old)
        updated = migration.migrate_requirements(old)
        assert snapshot == old and migration.migrate_requirements(updated) == updated
        rows.append((data, old, migration.migrate_operations(updated)))
    result = subprocess.run(
        [sys.executable, '-B', '-m', __name__],
        input=json.dumps(rows),
        text=True,
        capture_output=True,
        env=dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct'),
    )
    assert not result.returncode, result.stderr


def _derived_permissions():
    from pipeline.transforms.strategy.provision_regulation import ActivationRule, CastRule
    from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    for name, clause, operations in [
        ('flash', 'Flash', ['cast']),
        ('assist', 'Assist', ['cast']),
        ('split-second', 'Split second', ['activate', 'cast']),
    ]:
        origin = card('Example', 'Enchantment', clause, keywords=[clause])
        citation = dict(BASE, keyword={'name': name, 'clause': clause})
        graph = deck((origin, packet(keywords=[citation])))
        assert not graph.gaps, (name, graph.gaps)
        supplied = []
        for rule in graph.regulations:
            assert isinstance(rule.rule, CastRule | ActivationRule)
            supplied.append(rule.rule.operation)
        assert sorted(supplied) == operations
        assert all(rule.edge.keyword_rule == name for rule in graph.regulations)


def _check_submitted_position():
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.ability_participants import ObjectSelection
    from pipeline.transforms.strategy.direct_graph import compile_card
    from pipeline.transforms.strategy.participant_assignments import named_participant
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE, ref

    # A test folded into a local guard still occupies its submitted slot.
    subject = ref('body')
    selection = named_participant(ObjectSelection.model_validate(CREATURE)).model_dump(mode='json', by_alias=True)
    guard = {'slot': 'object', 'fragment': 't:artifact', 'snapshot': 'resolution', 'condition': None}
    target = {'participant': subject, 'guard': guard}
    for i in (0, 1):
        tests: list[dict] = [target]
        tests.insert(i, {'succeeded': 'outside'})
        effect = dict(sample.EFFECT, event='permanent-destroyed', subject=subject, requires=tests)
        del effect['quantity']
        first = dict(sample.SPELL, effects=[dict(sample.EFFECT, quantity=1, result_id='outside')])
        other = dict(sample.SPELL, line=2, targets=[selection], effects=[effect])
        wire = migration.migrate_requirements(dict(sample.REPLY, abilities=[first, other]))
        migrated, _ = migration.migrate_evidence(migration.migrate_operations(wire))
        doc = Extraction.model_validate(migrated)
        lines = ['Draw a card.', "Destroy target creature if it's an artifact."]
        r = compile_card(doc, lines, {'name': 'Study', 'type_line': 'Sorcery', 'lines': lines}, 0)
        assert [(x.code, x.pointer) for x in r.diagnostics] == [
            ('after-scope', f'/abilities/1/effects/0/requires/{i}/succeeded')
        ]


def _verify():
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
    from pipeline.transforms.strategy.direct_graph import compile_card
    from pipeline.transforms.strategy.extraction_repair import review_evidence
    from pipeline.transforms.strategy.structured_author import GenerationError, checked_document

    _derived_permissions()
    _check_submitted_position()
    schema = Extraction.model_json_schema()
    prompt = ability_prompt(card_input(sample.SOURCE))
    assert 'requires[].succeeded' in prompt and 'participants' in prompt
    assert all(k not in prompt for k in ('use after', 'in after.', '"after":', '"check":', 'use check on'))
    for index, (data, old, wire) in enumerate(json.load(sys.stdin)):
        with pytest.raises(GenerationError):
            checked_document(json.dumps(old).encode(), schema)
        if index == 2:
            # This historical holder fixture declares a draw on two tap
            # abilities, yet marks both as never moving a library card.
            # Test each contradiction before replaying the corrected copy.
            wire = deepcopy(wire)
            declared = wire['tokens'][1]['token']['abilities']
            assert len(declared) == 2
            for i, act in enumerate(declared):
                assert act['moves_library'] is False
                assert all(e['event'] == 'draw-a-card' for e in act['effects'])
                with pytest.raises(ValueError, match=rf'/tokens/1/token/abilities/{i}/moves_library'):
                    migration.migrate_evidence(wire)
                act['moves_library'] = True
        wire, _ = migration.migrate_evidence(wire)
        packet = Extraction.model_validate_json(checked_document(json.dumps(wire).encode(), schema))
        built = compile_card(packet, data['lines'], data, 0)
        assert built.abilities and not built.gaps and not built.diagnostics
        assert not review_evidence(data, packet, packet).review_required
        if index == 0:
            for k in (1, 2):
                wire['abilities'][k]['effects'][-1]['requires'][0]['succeeded'] = 'outside'
            bad = compile_card(Extraction.model_validate(wire), data['lines'], data, 0)
            assert [d.pointer for d in bad.diagnostics] == [
                '/abilities/1/effects/1/requires/0/succeeded',
                '/abilities/2/effects/0/requires/0/succeeded',
            ]


if __name__ == '__main__':
    _verify()
