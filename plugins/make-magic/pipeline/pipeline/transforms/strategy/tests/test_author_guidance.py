"""Check the guidance reaching a structured author against the executable contract."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.ability_participants import Guard
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, packet, ref
from pipeline.transforms.strategy.typed_guards import PredicateContext


def test_provider_contract_documents_sources_roles_and_dependencies():
    definitions = ac.Extraction.model_json_schema()['$defs']
    for name in ('SpellAbility', 'ActivatedAbility', 'TriggeredAbility', 'StaticAbility', 'StaticSelection'):
        shape = definitions[name]
        assert shape.get('description'), name
        for field in ('source_clause', 'occurrence', 'id', 'payments', 'moves_library'):
            assert shape['properties'][field].get('description'), (name, field)
    payment = definitions['Payment']
    assert payment.get('description')
    for key in ('id', 'line', 'sacrifice_guards', 'optional'):
        assert payment['properties'][key].get('description'), key
    for name in ('NamedParticipant', 'Guard', 'RequiredEvent', 'Characteristic', 'SubjectTrigger'):
        shape = definitions[name]
        assert shape.get('description'), name
        for field, spec in shape['properties'].items():
            assert spec.get('description'), (name, field)
    for choice in definitions['EventResult']['anyOf']:
        name = choice['$ref'].split('/')[-1]
        shape = definitions[name]
        assert shape.get('description'), name
        for field in ('payment', 'after', 'optional', 'result_id', 'check'):
            assert shape['properties'][field].get('description'), (name, field)


def test_author_receives_model_examples_that_round_trip_under_the_provider_schema():
    class Capture:
        def generate(self, prompt, *, schema):
            self.prompt = prompt
            self.schema = schema
            return json.dumps(REPLY)

    backend = Capture()
    author.author_card(author.card_input(SOURCE), backend)
    check = Draft202012Validator(backend.schema)
    lines = backend.prompt.splitlines()
    for model, field in ((ac.SpellAbility, 'targets'), (ev.Test, 'guard')):
        prop = backend.schema['$defs'][model.__name__]['properties'][field]
        info = model.model_fields[field]
        assert info.description and info.description == prop['description']
        assert info.description in backend.prompt
        assert info.examples and info.examples == prop['examples']
        # Pydantic sorts example keys in JSON Schema. The prompt preserves declaration order.
        for example in info.examples:
            check.evolve(schema=prop).validate(example)
            for item in example if isinstance(example, list) else [example]:
                assert lines.count(json.dumps(item, separators=(',', ':'))) == 1
    (links,) = [json.loads(line) for line in lines if line.startswith('{"created_by":')]
    for field in ('created_by', 'triggers'):
        prop = backend.schema['$defs']['TriggeredAbility']['properties'][field]
        assert prop.get('examples') == [links[field]]
        check.evolve(schema=prop).validate(links[field])
    assert links['created_by']['from'] != links['triggers'][0]['same_as']['from']


def test_provider_selection_examples_keep_targeting_separate_from_choice():
    (targets,) = ac.SpellAbility.model_fields['targets'].examples or []
    cases = (
        ('Untap target creature.', 't:creature', ['became-target', 'untap']),
        ('Choose any number of artifacts you control. Untap them.', 't:artifact', ['untap']),
    )
    for selection, (line, fragment, events) in zip(targets, cases, strict=True):
        effect = dict(RESULT, event='untap', subject=ref(selection['id']))
        doc = packet(dict(SPELL, targets=[selection], effects=[effect]))
        assert doc.model_dump(mode='json', by_alias=True)['abilities'][0]['targets'] == [selection]
        compiled = compile_abilities(doc, [line], source_name='Choice')
        assert not compiled.diagnostics
        outputs = [branch.output for branch in compiled.compile().branches if branch.output]
        assert [(port.event, port.fragment) for port in outputs] == [(event, fragment) for event in events]


def test_provider_guard_example_requires_the_correct_trigger_snapshot():
    (example,) = ev.Test.model_fields['guard'].examples or []
    guard = Guard.model_validate(example)
    assert guard.model_dump(mode='json', by_alias=True) == example
    rule = guard.as_guard()
    incoming = PredicateContext({'object': 'hit'}, {}, {'hit': {'cmc': 2}})
    for value, trigger, expected in ((2, incoming, True), (3, incoming, False), (1, None, None)):
        context = PredicateContext({'object': 'card'}, {}, {'card': {'cmc': value}}, trigger=trigger)
        assert rule.check(context.facts, context.objects, context=context) is expected

    bad = dict(example, expression='true')
    schema = ac.Extraction.model_json_schema()
    check = Draft202012Validator(schema).evolve(schema=schema['$defs']['Test']['properties']['guard'])
    assert not check.is_valid(bad)
    with pytest.raises(ValidationError):
        Guard.model_validate(bad)


def test_damage_guard_guidance_binds_the_controller_of_the_dealing_participant():
    from pipeline.transforms.strategy.ability_resolution import _damage_guard

    info = ev.DamageMatch.model_fields['guards']
    assert info.examples and info.description
    (guards,) = info.examples
    prompt = author.ability_prompt(author.card_input(SOURCE))
    assert info.description in prompt
    assert json.dumps(guards, separators=(',', ':')) in prompt
    (example,) = guards
    rule = _damage_guard(Guard.model_validate(example).as_guard())
    # A different source can instruct the creature to deal damage.
    facts = {'actor': 'you', 'source_controller': 'opponent', 'dealer_controller': 'you', 'dealer': 'a'}
    assert rule.check(facts, {}) is True
    assert rule.check(dict(facts, dealer_controller='opponent'), {}) is False
    del facts['dealer_controller']
    assert rule.check(facts, {}) is None
