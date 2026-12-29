"""Exercise the offline gate against the complete production author request."""

import json
from hashlib import sha256

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
from tools import whole_card_contract as gate


def test_report_covers_the_real_ordered_contract_and_rendered_prompt():
    report = gate.check_contract(wheel=False)
    prompt = ability_prompt(card_input(SOURCE)).encode()
    assert report['wheel'] is False
    assert report['contract'] == machine_vocab.author_contract()
    assert report['prompt_sha256'] == sha256(prompt).hexdigest()
    assert report['prompt_bytes'] == len(prompt)
    assert report['extraction'] == machine_vocab.EXTRACTION_VERSION
    assert report['derivation'] == machine_vocab.DERIVATION_VERSION

    # Count annotations directly in the emitted document, independent of reference traversal.
    def example_count(value):
        if isinstance(value, dict):
            return len(value.get('examples', [])) + sum(example_count(v) for k, v in value.items() if k != 'examples')
        if isinstance(value, list):
            return sum(map(example_count, value))
        return 0

    schema = Extraction.model_json_schema()
    assert report['examples'] == example_count(schema) > 0
    assert report['definitions'] == len(schema['$defs'])


@pytest.mark.parametrize(
    'shape', ['TokenDefinition', 'Capture', 'StaticSelection', 'DamageMatch', 'Cost', 'SpellAbility']
)
def test_rejects_broken_nested_declarations_and_examples(shape):
    schema = Extraction.model_json_schema()
    node = schema['$defs'][shape]
    fields = node['properties']
    if shape == 'TokenDefinition':
        node['additionalProperties'] = True
    elif shape == 'Capture':
        node['required'].pop()
    elif shape in ('StaticSelection', 'DamageMatch'):
        first = next(iter(fields))
        fields[first] = fields.pop(first)
        node['required'] = list(fields)
    elif shape == 'Cost':
        node['examples'][-1]['extra'] = True
    else:
        fields['targets']['examples'][0][-1]['extra'] = True
    with pytest.raises(ValueError, match=shape):
        gate._validate(schema)


def test_parity_includes_order_prompt_and_both_versions():
    schema = Extraction.model_json_schema()
    source = {
        'schema': json.dumps(schema),
        'prompt': ability_prompt(card_input(SOURCE)),
        'extraction': 1,
        'derivation': 2,
    }
    fields = schema['$defs']['Capture']['properties']
    fields['id'] = fields.pop('id')
    assert json.loads(source['schema']) == schema
    for key, change in [
        ('schema', json.dumps(schema)),
        ('prompt', source['prompt'] + ' '),
        ('extraction', 2),
        ('derivation', 3),
    ]:
        with pytest.raises(ValueError, match=key):
            gate._compare(source, {**source, key: change})


def test_empty_install_cannot_fall_back_to_editable_checkout(monkeypatch):
    monkeypatch.setenv('PYTHONPATH', str(gate.ROOT))
    # Stand in for a wheel that omitted the package. Keep both interpreter probes real.
    monkeypatch.setattr(gate, '_install', lambda work: work)
    with pytest.raises(ValueError, match='pipeline'):
        gate.check_contract(wheel=True)


def test_shared_event_fields_keep_relative_order_even_when_required_matches():
    schema = Extraction.model_json_schema()
    shape = schema['$defs']['DamageMatch']
    fields = shape['properties']
    fields['actor'] = fields.pop('actor')
    shape['required'] = list(fields)
    with pytest.raises(ValueError, match='shared'):
        gate._validate(schema)


def test_unused_branch_cannot_contain_a_broken_reference():
    schema = Extraction.model_json_schema()
    schema['$defs']['Capture']['properties']['binding'] = {'$ref': '#/$defs/Unknown'}
    with pytest.raises(ValueError, match=r'Capture\.binding'):
        gate._validate(schema)


def test_an_arm_cannot_silently_drop_its_guidance():
    schema = Extraction.model_json_schema()
    del schema['$defs']['Cost']['examples']
    with pytest.raises(ValueError, match='Cost'):
        gate._validate(schema)


@pytest.mark.parametrize(
    'shape, field',
    [
        ('SpellAbility', 'targets'),
        ('JointParticipant', 'joint_condition'),
        ('TriggeredAbility', 'triggers'),
        ('PendingReplacement', 'disposition'),
        ('multiply-x', None),
        ('source-presence', None),
    ],
)
def test_author_contract_rejects_missing_guidance(shape, field):
    schema = Extraction.model_json_schema()
    if field:
        node = schema['$defs'][shape]['properties'][field]
    else:
        node = next(
            node
            for node in schema['$defs'].values()
            if node.get('properties', {}).get('kind', {}).get('const') == shape
        )
    del node['examples']
    with pytest.raises(ValueError, match='guidance'):
        gate._validate(schema)
