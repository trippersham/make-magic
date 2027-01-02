"""The author can use the CEL scopes and selections printed on the provider schema."""

import json
import os
import re
import subprocess
import sys

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import joint_selection, typed_guards
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_participants import Guard, LibraryParticipant
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, EMPTY, card, packet, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE as COST
from pipeline.transforms.strategy.tests.test_cost_events import TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_wc_joint_selection import slots
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate


def check_guard() -> None:
    """Probe even skipped CEL branches against live admission, including replay-only names."""
    spec = Extraction.model_json_schema()['$defs']['Guard']['properties']['condition']
    fields = re.findall(r'^- Guard \(([^)]+)\) — (.+)$', spec['description'], re.M)
    printed = {name: domain for domain, names in fields for name in names.split(', ')}
    admitted = {}
    for name, domain in typed_guards.domains(replay=True).items():
        try:
            Guard(fragment='', slot='object', snapshot='objects', condition=f'false && {name} == {name}')
        except ValidationError:
            assert (
                name.startswith(('history.', 'announcement.'))
                or name == 'event.charge_counters'
                or name in typed_guards.SELECTION_FIELDS
            )
            assert name not in spec['description']
        else:
            admitted[name] = domain
    assert printed == admitted
    assert printed['event.keyword'] == 'activation keyword'
    allowed = typed_guards.activation_keywords()
    assert {'cycling', 'crew', 'equip', 'ninjutsu', 'commander-ninjutsu'} <= set(allowed)
    assert ', '.join(allowed) in spec['description']
    for source in spec['examples']:
        Guard(fragment='', slot='object', snapshot='objects', condition=source)
    for source in ('event.object == event.actor', 'event.destination == "command"', 'left.objects.colors'):
        with pytest.raises(ValidationError):
            Guard(fragment='', slot='object', snapshot='objects', condition=source)


def check_size() -> None:
    """The wire counts characters, but the CEL compiler measures UTF-8 bytes."""
    spec = Extraction.model_json_schema()['$defs']['Guard']['properties']['condition']
    assert '2048 bytes' in spec['description']
    prefix = 'event.choice == "'
    fits = prefix + 'é' * ((2048 - len(prefix) - 1) // 2) + '"'
    guard = Guard(fragment='', slot='object', snapshot='objects', condition=fits)
    with pytest.raises(ValidationError, match='2048 bytes'):
        Guard.model_validate(dict(guard.model_dump(), condition=fits + '  '))


def check_keyword() -> None:
    """Two keyword activations on one holder are distinct. A plain activation supplies neither name."""
    schema = Extraction.model_json_schema()
    examples = schema['$defs']['Guard']['properties']['condition']['examples']
    (cycling,) = [value for value in examples if value == 'event.keyword == "cycling"']
    source = card(
        'Tools', 'Artifact — Equipment', '{T}: Draw a card.\nCycling {2}\nEquip {2}', keywords=['Cycling', 'Equip']
    )
    keywords = [
        dict(BASE, line=2, keyword={'name': 'cycling', 'mana': '{2}', 'land_type': None}),
        dict(BASE, line=3, keyword={'name': 'equip', 'clause': 'Equip {2}'}),
    ]
    producer = source, packet(activate(dict(COST, events=[TAP])), keywords=keywords)
    listener = card('Listener', 'Enchantment', 'Whenever you activate a cycling ability, draw a card.')

    def paths(condition: str | None) -> tuple[list[int], list[int]]:
        guard = Guard(fragment='', slot='object', snapshot='objects', condition=condition)
        incoming = trigger('ability-activated', guards=[guard.model_dump()])
        action = dict(
            ACTION,
            kind='triggered',
            participants=[],
            created_by=None,
            missing_trigger=None,
            triggers=[incoming],
            effects=[effect(DRAW)],
        )
        wire = checked_document(json.dumps(dict(EMPTY, abilities=[action])).encode(), schema)
        graph = deck(producer, (listener, Extraction.model_validate_json(wire)))
        assert not graph.gaps
        result = graph.traverse()
        return sorted(p.source.line for p in result.paths), sorted(p.source.line for p in result.unresolved)

    assert paths(cycling) == ([2], [1])
    assert paths('event.keyword == "equip"') == ([3], [1])
    assert paths(None) == ([1, 2, 3], [])
    assert paths(cycling) == ([2], [1])


def check_joint() -> None:
    """Read only the same characteristic at the same window for two distinct selections."""
    spec = Extraction.model_json_schema()['$defs']['JointParticipant']['properties']['joint_condition']
    assert set(re.findall(r'\b(?:left|right)\.\w+\.\w+', spec['description'])) == {
        f'{side}.{window}.{field}'
        for side in ('left', 'right')
        for window in ('objects', 'resolution')
        for field in ('permanent_types', 'colors', 'land_types')
    }
    assert len(spec['examples']) == 2
    for condition in spec['examples']:
        left, right = slots(condition, '')
        selected = joint_selection.JointParticipant.model_validate(right)
        assert selected.joint_with == left['id']
        _, characteristic = joint_selection.operands(condition)
        yes = {'colors': ['U']} if characteristic == 'colors' else {'type_line': 'Artifact'}
        no = {'colors': []} if characteristic == 'colors' else {'type_line': 'Creature'}
        for card_data, verdict in ((yes, True), (no, False), ({}, None), (yes, True)):
            assert joint_selection.evaluate(condition, yes, card_data) is verdict
        with pytest.raises(ValidationError, match='same snapshot'):
            joint_selection.JointParticipant.model_validate(
                dict(right, joint_condition=condition.replace('right.objects.', 'right.resolution.'))
            )


def check_filter() -> None:
    """An empty fragment imposes no card-type test on a candidate."""
    definitions = Extraction.model_json_schema()['$defs']
    field = definitions['EligibleObject']['properties']['fragment']
    assert 't:permanent' in field['examples']
    for name in ('EligibleSpell', 'EligibleAbility'):
        for example in definitions[name]['properties']['fragment'].get('examples', []):
            compile_fragment(example)
    for fragment, expected in [('', True), ('t:permanent', False)]:
        assert compile_fragment(object_fragment(fragment))({'type_line': 'Sorcery'}) is expected


def check_selections() -> None:
    """Resolve descriptions on the emitted concrete specializations, including named type aliases."""
    definitions = Extraction.model_json_schema()['$defs']
    for prefix in ('Eligible', 'Ref_', 'DirectRole_', 'Operation_', 'ValueRef_', 'Offset_', 'MixedTarget', 'Library'):
        shapes = {
            name: d
            for name, d in definitions.items()
            if name.startswith(prefix) and 'properties' in d and name != 'LibrarySource'
        }
        assert shapes, prefix
        for name, shape in shapes.items():
            assert shape.get('description'), name
            assert shape['additionalProperties'] is False
            assert list(shape['properties']) == shape['required']
            for field, prop in shape['properties'].items():
                assert prop.get('description'), (name, field)
    assert definitions['Eligible'].get('description')
    (stop,) = definitions['LibraryThrough']['properties']['through']['examples']
    raw = library_slot(top={'through': stop})
    assert LibraryParticipant.model_validate(raw).model_dump() == raw
    with pytest.raises(ValidationError):
        LibraryParticipant.model_validate(dict(raw, targeting=True))


def test_operand_guidance() -> None:
    """Select the wire contract before the first model import."""
    if CANONICAL:
        check_guard()
        check_size()
        check_keyword()
        check_joint()
        check_filter()
        check_selections()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_operand_guidance()
