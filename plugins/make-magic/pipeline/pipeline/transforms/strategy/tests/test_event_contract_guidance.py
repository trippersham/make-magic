"""The prompt and live schema must teach the same operations."""

import json

from jsonschema import Draft202012Validator

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE


def test_price_and_replacement_examples_have_one_source():
    prompt = author.ability_prompt(author.card_input(SOURCE))
    schema = ac.Extraction.model_json_schema()
    definitions = schema['$defs']
    price = next(json.loads(row) for row in prompt.splitlines() if row.startswith('{"mana":'))
    assert price == definitions['Cost']['examples'][0]
    assert price['events'][0]['symbol'] == '{T}'
    check = Draft202012Validator(schema)
    for example in definitions['Cost']['examples']:
        check.evolve(schema=definitions['Cost']).validate(example)
        ac.Cost.model_validate(example)
    field = definitions['PendingReplacement']['properties']['disposition']
    # Schema generators can sort example keys. Prompt discriminators come first.
    line = next(line.strip() for line in prompt.splitlines() if line.strip().startswith('{"kind":"adjust"'))
    examples = [json.loads(value) for value in line.split(' ')]
    assert examples == field['examples']
    for example in examples:
        assert next(iter(example)) == 'kind'
        check.evolve(schema=field).validate(example)
    assert 'Costs have false' not in prompt
    assert 'counter-modified as the result' not in prompt
    assert '{{' not in prompt


def test_live_author_schema_never_emits_a_reference_with_siblings():
    def check(value):
        if isinstance(value, list):
            for member in value:
                check(member)
        elif isinstance(value, dict):
            if '$ref' in value:
                assert set(value) == {'$ref'}, value
            for child in value.values():
                check(child)

    check(ac.Extraction.model_json_schema())


def test_linked_placement_must_be_an_unconditional_receipt_on_the_live_wire():
    from pipeline.transforms.strategy.tests.test_pending_replacement import linked_counters

    schema = ac.Extraction.model_json_schema()
    check = Draft202012Validator(schema)
    linked = linked_counters('+1/+1')
    for arm in ('Prevent', 'Substitute'):
        sub = check.evolve(schema=schema['$defs'][arm]['properties']['result'])
        sub.validate(linked)
        for diff in (
            {'placer': None},
            {'conditions': ['per damage prevented']},
            {'counter_kind': None},
            {'quantity': 1},
            {'event': 'counter-removed'},
            {'subject': {'from': 'self', 'role': None, 'via': None}},
        ):
            assert not sub.is_valid({**linked, **diff}), (arm, diff)


def test_source_and_binding_help_is_identical_in_live_prompt_and_models():
    schema = ac.Extraction.model_json_schema()
    prompt = author.ability_prompt(author.card_input(SOURCE))
    for name in ('PendingReplacement', 'Meld', 'ReplacementPlacement'):
        guidance = schema['$defs'][name]['description']
        assert ' '.join(guidance.split()) in ' '.join(prompt.split())


def test_prompt_teaches_zone_owner_and_entry_controller_as_separate_bindings():
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy import ability_participants as participants

    prompt = ' '.join(author.ability_prompt(author.card_input(SOURCE)).split())
    for model, role in ((participants.Object, 'object_owner'), (ev.ControlledReturnToPlay, 'entry_controller')):
        guidance = model.model_json_schema()['description']
        assert role in guidance and ' '.join(guidance.split()) in prompt
