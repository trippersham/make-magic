"""Exercise the offline gate against the complete production author request."""

import json
import subprocess
import sys
from hashlib import sha256

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
from tools import whole_card_contract as gate

SELECTION = 'participants' if CANONICAL else 'targets'


def test_isolated_probe_preserves_the_canonical_author() -> None:
    """Exercise the candidate from the default suite, including the second, isolated interpreter."""
    script = (
        'import json\n'
        'from tools.whole_card_contract import check_contract\n'
        'print(json.dumps(check_contract(wheel=False)))'
    )
    raw = subprocess.check_output(
        [sys.executable, '-B', '-c', script],
        cwd=gate.ROOT,
        env={'MAKE_MAGIC_AUTHOR_CONTRACT': 'canonical', 'MAKE_MAGIC_GRAPH_BUILDER': 'direct'},
        timeout=60,
    )
    report = json.loads(raw)
    assert (report['extraction'], report['derivation']) == (43, 69)


def test_probe_rejects_an_author_switch_after_import(monkeypatch: pytest.MonkeyPatch) -> None:
    if CANONICAL:
        monkeypatch.delenv('MAKE_MAGIC_AUTHOR_CONTRACT')
    else:
        monkeypatch.setenv('MAKE_MAGIC_AUTHOR_CONTRACT', 'canonical')
    with pytest.raises(ValueError, match='MAKE_MAGIC_AUTHOR_CONTRACT'):
        gate._probe(gate.ROOT)


@pytest.mark.parametrize('shape', ['SpellAbility', 'TriggeredAbility', 'ActivatedAbility'])
def test_selection_guidance_must_demonstrate_a_selection(shape: str) -> None:
    """A legal empty collection alone teaches the author nothing about a selection."""
    schema = Extraction.model_json_schema()
    field = schema['$defs'][shape]['properties'][SELECTION]
    original = field['examples']
    field['examples'] = [[]]
    with pytest.raises(ValueError, match=rf'{shape}\.{SELECTION}.*guidance'):
        gate._validate(schema)
    field['examples'] = original
    assert gate._validate(schema)['examples'] > 0


def test_an_unconstrained_selection_cannot_validate_its_own_examples() -> None:
    schema = Extraction.model_json_schema()
    field = schema['$defs']['SpellAbility']['properties'][SELECTION]
    field['items'] = {}
    field['examples'][0][-1]['extra'] = True
    with pytest.raises(ValueError, match=rf'SpellAbility\.{SELECTION}'):
        gate._validate(schema)


def test_blank_joint_condition_is_not_guidance() -> None:
    schema = Extraction.model_json_schema()
    schema['$defs']['JointParticipant']['properties']['joint_condition']['examples'] = ['  ']
    with pytest.raises(ValueError, match=r'JointParticipant\.joint_condition'):
        gate._validate(schema)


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
        fields[SELECTION]['examples'][0][-1]['extra'] = True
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
        ('SpellAbility', SELECTION),
        ('TriggeredAbility', SELECTION),
        ('ActivatedAbility', SELECTION),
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


@pytest.mark.skipif(not CANONICAL, reason='Canonical author guidance')
@pytest.mark.parametrize('shape', ['CastRule', 'ActivationRule'])
def test_regulation_selects_the_operation_before_its_terms(shape):
    schema = Extraction.model_json_schema()
    rule = schema['$defs'][shape]
    assert next(iter(rule['properties'])) == 'operation'
    fields = rule['properties']
    fields['operation'] = fields.pop('operation')
    rule['required'] = list(fields)
    with pytest.raises(ValueError, match='discriminator'):
        gate._validate(schema)


@pytest.mark.skipif(not CANONICAL, reason='Canonical author guidance')
def test_examples_show_the_same_order_as_the_issued_fields():
    schema = Extraction.model_json_schema()
    guard = schema['$defs']['Test']['properties']['guard']['examples'][0]
    assert list(guard) == list(schema['$defs']['Guard']['properties'])
    guard['fragment'] = guard.pop('fragment')
    with pytest.raises(ValueError, match='examples'):
        gate._validate(schema)


@pytest.mark.skipif(not CANONICAL, reason='Canonical author guidance')
def test_binding_and_scope_guidance_reaches_the_author():
    from inspect import getdoc

    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy import provision_regulation as rules
    from pipeline.transforms.strategy.ability_participants import BoundedCount

    prompt = ability_prompt(card_input(SOURCE))
    for model, topic in [
        (BoundedCount, 'keyword'),
        (ac.Payment, 'decline'),
        (ac.Choices, 'conditional'),
        (rules.CastRule, 'limit.scope'),
        (ev.PendingReplacement, 'card-enters-graveyard'),
    ]:
        guidance = getdoc(model)
        assert guidance and topic in guidance and guidance in prompt
    assert '{{' not in prompt


def test_mutating_a_provider_example_does_not_change_later_requests():
    schema = Extraction.model_json_schema()
    examples = schema['$defs']['Cost']['examples']
    before = json.dumps(examples)
    examples[-1]['extra'] = True
    assert json.dumps(Extraction.model_json_schema()['$defs']['Cost']['examples']) == before


@pytest.mark.skipif(not CANONICAL, reason='Canonical author guidance')
def test_embedded_object_examples_follow_the_issued_schema():
    prompt = ability_prompt(card_input(SOURCE))
    definitions = Extraction.model_json_schema()['$defs']
    decoder = json.JSONDecoder()
    seen = set()
    marker = '{"kind":"object",'
    for chunk in prompt.split(marker)[1:]:
        obj, _ = decoder.raw_decode(marker + chunk)
        shape = 'LibraryCard' if obj['zone'] == 'library' else 'Object'
        seen.add(shape)
        assert list(obj) == list(definitions[shape]['properties'])
    assert seen == {'Object', 'LibraryCard'}
