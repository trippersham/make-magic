"""Check the guidance reaching a structured author against the executable contract."""

import json
import re

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy import typed_guards
from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.ability_participants import Guard, Object
from pipeline.transforms.strategy.structured_author import GenerationError
from pipeline.transforms.strategy.tests.test_ability_author import EFFECT, REPLY, SOURCE, Author
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, packet, ref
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
    for name in ('NamedParticipant', 'Guard', 'RequiredEvent', 'SubjectTrigger'):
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
    for model, field in ((ac.SpellAbility, 'targets'), (ev.Test, 'guard'), (Object, 'guards')):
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
    assert example['condition'] == 'candidate.resolution.mana_value <= trigger.resolution.mana_value'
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
    assert example['slot'] == 'source' and example['condition']
    rule = _damage_guard(Guard.model_validate(example).as_guard())
    # A different source can instruct the creature to deal damage.
    facts = {'actor': 'you', 'source_controller': 'opponent', 'dealer_controller': 'you', 'dealer': 'a'}
    assert rule.check(facts, {}) is True
    assert rule.check(dict(facts, dealer_controller='opponent'), {}) is False
    del facts['dealer_controller']
    assert rule.check(facts, {}) is None


def test_live_guard_requires_the_complete_closed_shape_even_for_a_filter_alone():
    schema = ac.Extraction.model_json_schema()
    shape = schema['$defs']['Guard']
    assert list(shape['properties']) == shape['required'] == ['fragment', 'slot', 'snapshot', 'condition']
    check = Draft202012Validator(schema).evolve(schema=shape)
    example = {'fragment': 't:creature', 'slot': 'object', 'snapshot': 'objects', 'condition': None}
    check.validate(example)
    rule = Guard.model_validate(example).as_guard()
    assert rule.check({'object': 'a'}, {'a': {'type_line': 'Creature'}}) is True
    assert rule.check({'object': 'a'}, {'a': {'type_line': 'Land'}}) is False
    for bad in (
        *({k: v for k, v in example.items() if k != key} for key in example),
        dict(example, slot='made_up'),
        dict(example, snapshot='printed'),
        dict(example, condition=True),
        dict(example, condition=''),
        dict(example, bind=[]),
        dict(example, predicates=[]),
        dict(example, mv_above=None),
    ):
        assert not check.is_valid(bad), bad
        with pytest.raises(ValidationError):
            Guard.model_validate(bad)


def test_live_author_rejects_old_wire_and_untyped_programs_without_repair():
    data = author.card_input(SOURCE)
    fields = {'fragment': '', 'slot': 'object', 'snapshot': 'objects'}

    def read(guard):
        effect = dict(EFFECT, guards=[guard])
        backend = Author(dict(REPLY, abilities=[dict(SPELL, effects=[effect])]))
        return author.author_card(data, backend)

    with pytest.raises(GenerationError, match='schema'):
        read(dict(fields, bind=[], mv_above=None))
    for invalid in ('event.unknown', 'announcement.X', 'event.cast &&', 'event.object == $source'):
        with pytest.raises(ValidationError):
            read(dict(fields, condition=invalid))
    good = dict(fields, condition='event.object != event.source')
    doc = read(good).model_dump(mode='json', by_alias=True)
    assert doc['abilities'][0]['effects'][0]['guards'] == [good]


def test_prompt_separates_typed_cel_from_printed_evidence():
    prompt = author.ability_prompt(author.card_input(SOURCE))
    for field in Guard.model_fields.values():
        assert field.description and field.description in prompt
    fields = typed_guards.guidance()
    assert fields in prompt and 'CEL' in prompt
    for snapshot in ('objects', 'resolution'):
        for characteristic in ('mana_value', 'power'):
            assert f'.{snapshot}.{characteristic}' in fields
    assert 'Oracle' in prompt and 'Prose cannot establish eligibility' in prompt
    assert 'event.object_owner == event.actor' in prompt
    assert 'event.source_ability != action.source_ability' in prompt
    for retired in ('"bind"', '"predicates"', 'mv_above', '$actor', '$source', 'with ne', 'combat=false'):
        assert retired not in prompt
    expressions = re.findall(r'`(!?event\.[^`]+)`', prompt)
    assert '!event.mana_ability' in expressions
    for expression in expressions:
        Guard(fragment='', slot='object', snapshot='objects', condition=expression)


def test_provider_search_guard_uses_only_x_announced_for_this_cast(monkeypatch):
    from pipeline.transforms.strategy.action_values import action_values
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    ([example],) = Object.model_fields['guards'].examples or []
    assert example['condition'] == 'candidate.resolution.mana_value <= action.effective_x'
    line = 'Search your library for an artifact card with mana value X or less.'
    found = dict(OBJ, zone='library', snapshot='resolution', fragment='t:artifact', guards=[example])
    search = dict(RESULT, event='search-library', subject=ref('you'), library_owner=None, maximum=1, found=found)
    doc = packet(dict(SPELL, effects=[search], moves_library=True))
    compiled = compile_abilities(doc, [line], source_name='Search')
    assert not compiled.diagnostics
    (branch,) = compiled.compile().branches
    port = branch.output
    assert port and port.fragment == 't:artifact' and port.snapshot == 'resolution'
    (rule,) = port.guards
    assert rule == Guard.model_validate(example).as_guard()
    graph = deck((card('Search', 'Sorcery', line, mana_cost='{X}{U}'), doc))
    assert not graph.gaps
    (search_edge,) = graph.select(Selector(0, 'search-library'))
    source = search_edge.source_id
    facts = {'object': 'card', 'cast_id': 'cast', 'actor': 'you', 'announced_x': 99}
    objects = {'card': {'cmc': 1}}
    resolution = {'card': {'cmc': 5}}

    def check(x, *, cast='cast', action=source, snapshot=resolution):
        context = PredicateContext(
            facts,
            objects,
            snapshot,
            action=action,
            announcement=action_values(graph, search_edge, identity=cast, actor='you', chosen_x=x),
        )
        return rule.check(facts, objects, snapshot, context=context)

    assert check(5) is True
    assert check(4) is False
    assert check(None) is None
    assert check(5, cast='other') is None
    assert check(5, action=source._replace(position=1)) is None
    assert check(5, snapshot={}) is None
    assert check(5) is True


def test_trigger_examples_bind_the_source_actor_target_and_owner_independently():
    from pipeline.transforms.strategy.event_evidence import Observation

    prompt = author.ability_prompt(author.card_input(SOURCE))
    schema = ac.Extraction.model_json_schema()
    trigger = schema['$defs']['Trigger']
    examples = trigger['examples']
    for raw in examples:
        Draft202012Validator(schema).evolve(schema=trigger).validate(raw)
        assert ac.Trigger.model_validate(raw).model_dump(mode='json', by_alias=True) == raw
        assert ac.Trigger.model_validate(raw).model_dump_json(by_alias=True) in prompt
    ports = {e['match']['event']: ac.Trigger.model_validate(e).match.as_endpoint() for e in examples}
    target = ports['became-target']
    own_hand = ports['spell-cast']
    own_entry = ports['permanent-enters-battlefield']
    assert own_entry.subject == 'self' and not own_entry.fragment

    def eligible(port, actor, **roles):
        facts = dict(actor=actor, object='item', origin=port.origin, **roles)
        return Observation(port.event, facts, {'item': {'type_line': 'Kindred'}}).check(port, holder='source')

    assert eligible(target, 'opponent', object_controller='you') is True
    assert eligible(target, 'you', object_controller='you') is False
    assert eligible(target, 'opponent', object_controller='opponent') is False
    assert eligible(target, 'opponent') is None
    assert eligible(own_hand, 'opponent', object_owner='opponent') is True
    assert eligible(own_hand, 'opponent', object_owner='you') is False
    assert eligible(own_hand, 'opponent') is None


def test_guidance_does_not_widen_any_target_or_narrow_every_permanent():
    prompt = author.ability_prompt(author.card_input(SOURCE))
    assert 'For any permanent use the complete union' not in prompt
    assert 'For any target use the full permanent filter' not in prompt
    assert 't:creature or t:planeswalker or t:battle' in prompt
    assert 'targeting_kind' in prompt
