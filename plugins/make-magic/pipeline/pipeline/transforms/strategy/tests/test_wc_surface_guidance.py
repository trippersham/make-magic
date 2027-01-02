"""Examples in the provider contract must also reach the consumers they describe."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from unittest.mock import patch

import pytest

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_costs as costs
from pipeline.transforms.strategy import card_extraction
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, EMPTY, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_response_shapes import responding
from tools.whole_card_contract import _validate


def check_keyword_guidance(definitions):
    prompt = card_extraction.ability_prompt(card_extraction.card_input(SOURCE))
    rows = []
    for arm in definitions['KeywordUse']['anyOf']:
        variant = definitions[arm['$ref'].split('/')[-1]]
        name = variant['properties']['name']
        if 'const' in name:
            group = name['const']
        elif 'enum' in name:
            group = ', '.join(name['enum'])
        else:
            group = 'other keywords'
        rows.append(f'  * {group} → {", ".join(variant["required"])}')
    assert [line for line in prompt.splitlines() if line.startswith('  * ') and ' → ' in line] == rows
    # An inline curated list can get out of sync with the specialty declarations.
    numbered = definitions['NumberedKeyword']['properties']['name']['enum']
    assert sum(all(name in line.casefold() for name in numbered) for line in prompt.splitlines()) == 1


def check_rule_guidance(schema):
    prompt = card_extraction.ability_prompt(card_extraction.card_input(SOURCE))
    assert 'modifies null' not in prompt and 'The provision' not in prompt
    # Paying for a permission and following a result are separate from
    # changing the price and merely requiring that a movement succeeded.
    for name, keys in [('CastRule', ('allow-origin', 'payment')), ('AllowImmediate', ('fallback', 'subject.from'))]:
        words = schema['$defs'][name]['description']
        assert all(key in words for key in keys) and ' '.join(words.split()) in ' '.join(prompt.split())
    assert 'effects[].change' in prompt and 'effects[].operation' in prompt
    for retired in ('provision', 'consequence', 'modifies', 'after', 'check', 'moves_library', 'sacrifice_guards'):
        bad = deepcopy(schema)
        nested = bad['$defs']['TokenDefinition']
        nested['properties'][retired] = {'type': 'string'}
        nested['required'].append(retired)
        with pytest.raises(ValueError, match=f'TokenDefinition.*{retired}'):
            _validate(bad)


def check_guidance():
    schema = ac.Extraction.model_json_schema()
    definitions = schema['$defs']
    check_keyword_guidance(definitions)
    check_rule_guidance(schema)
    for name in (
        'ChangeTargets',
        'ProtectPermanent',
        'RedirectTargets',
        'ProtectPlayer',
        'Cycling',
        'NumberedKeyword',
        'Populate',
        'Keyword',
        'TokenCreation',
        'Capture',
        'KeywordEffect',
        'InheritedGrant',
        'VariableLife',
        'VariableSacrifice',
        'RepeatedExile',
        'ExileLimit',
        'StatChange',
    ):
        assert definitions[name].get('description'), name
    for family in ('_NamedTrigger_', 'EventMatch_', 'FlexibleMatch_'):
        assert all(o.get('description') for k, o in definitions.items() if k.startswith(family))
    responses = definitions['ResponseOnly']['properties']['response']
    words = set()
    for item in responses['examples']:
        action = responding(item)
        sentence = item['clause']
        if action['kind'] == 'activated':
            sentence = '{U/P}: ' + sentence
        source = card('Example', 'Artifact Creature' if action['kind'] == 'activated' else 'Instant', sentence)
        data = dict(EMPTY, abilities=[action])
        packet = ac.Extraction.model_validate_json(checked_document(json.dumps(data).encode(), schema))
        report = compile_card(packet, [sentence], source, 0)
        assert not report.gaps and not report.diagnostics, report.diagnostics
        assert any(edge.response for edge in deck((source, packet)).abilities)
        words.add((item['operation'], 'controlled' in item))
    assert words == {('change', False), ('redirect', False), ('counter', True), ('counter', False)}
    for kind in ('Cycling', 'NumberedKeyword', 'Populate'):
        for item in definitions[kind]['examples']:
            packet = dict(EMPTY, keywords=[dict(BASE, keyword=item)])
            validated = ac.Extraction.model_validate_json(checked_document(json.dumps(packet).encode(), schema))
            assert validated.keywords[0].declaration().name == item['name']
    for name, key in [('ProtectPlayer', 'description'), ('Cycling', 'examples')]:
        damaged = deepcopy(schema)
        del damaged['$defs'][name][key]
        with pytest.raises(ValueError, match=name):
            _validate(damaged)
    # The schema still admits the example if the consumer silently loses the tap arm.
    with patch.object(costs, 'TapSymbol', costs.PayLife), pytest.raises(ValueError, match=r'Cost.*0'):
        _validate(schema)
    _validate(schema)


def test_surface_guidance():
    if CANONICAL:
        check_guidance()
    else:
        subprocess.run(
            [sys.executable, '-B', '-m', __name__],
            check=True,
            timeout=70,
            env=dict(os.environ, MAKE_MAGIC_GRAPH_BUILDER='direct', MAKE_MAGIC_AUTHOR_CONTRACT='canonical'),
        )


if __name__ == '__main__':
    assert CANONICAL
    check_guidance()
