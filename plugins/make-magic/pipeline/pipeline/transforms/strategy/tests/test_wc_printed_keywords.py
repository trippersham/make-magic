"""Reserve structured keywords while retaining standalone receipts and their printed parameters."""

import json
import os
import subprocess
import sys
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter, ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.keyword_names import PlainGrantName, PlainPrintedName
from pipeline.transforms.strategy.keyword_rules import KeywordUse, _numbered_rules
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, EMPTY, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_companion import CLAUSE, EACH, LINE

type Payload = dict[str, Any]

NUMBERED = ('crew', 'fabricate', 'firebending')
RESERVED = (*NUMBERED, 'cycling', 'populate', 'companion')
COMPANION = {'name': 'companion', 'clause': CLAUSE, 'starting_deck': EACH}
CYCLING = {'name': 'cycling', 'mana': '{X}{1}{U}', 'land_type': None}


@pytest.mark.parametrize(('domain', 'reserved'), [(PlainGrantName, NUMBERED), (PlainPrintedName, RESERVED)])
def test_plain_names_exclude_exact_structured_slugs(domain: type[str], reserved: tuple[str, ...]) -> None:
    """Neither an adjacent spelling nor a proper prefix belongs to a reserved word."""
    adapter = TypeAdapter(domain)
    schema = Draft202012Validator(adapter.json_schema())

    def check(name: str | int | list[str] | dict[str, str] | None, valid: bool) -> None:
        assert schema.is_valid(name) is valid, name
        if valid:
            assert adapter.validate_json(json.dumps(name), strict=True) == name
        else:
            with pytest.raises(ValidationError):
                adapter.validate_json(json.dumps(name), strict=True)

    for word in RESERVED:
        check(word, word not in reserved)
        if word in reserved:
            check(word + '\n', False)
        for end in range(1, len(word)):
            check(word[:end], True)
        for slug in (word + '-2', word + 'a', 'pre-' + word, word.ljust(61, '0')):
            check(slug, True)
        check(word.ljust(62, '0'), False)
    for bad in ('', '1a', '-a', 'cRew', 'fire bending', 'crew\nx', 'a_', 'é', 2, True, [], {}, None):
        check(bad, False)


def document(*payloads: Payload) -> Payload:
    return dict(EMPTY, keywords=[dict(BASE, line=i, keyword=use) for i, use in enumerate(payloads, 1)])


def check_wire() -> None:
    """Exercise the whole author envelope, including JSON and Python intake."""
    schema = ac.Extraction.model_json_schema()

    def check(payload: Payload, valid: bool) -> None:
        data = document(payload)
        wire = json.dumps(data)
        if valid:
            doc = ac.Extraction.model_validate_json(checked_document(wire.encode(), schema))
            assert doc == ac.Extraction.model_validate(data)
            assert json.loads(doc.model_dump_json()) == data
            receipt = {k: v for k, v in payload.items() if k != 'starting_deck'}
            assert doc.keywords[0].declaration() == KeywordUse.model_validate(receipt)
        else:
            with pytest.raises(GenerationError):
                checked_document(wire.encode(), schema)
            with pytest.raises(ValidationError):
                ac.Extraction.model_validate_json(wire)
            with pytest.raises(ValidationError):
                ac.Extraction.model_validate(data)

    for name in RESERVED:
        check({'name': name, 'clause': name.title()}, False)
        check({'name': name, 'clause': name.title(), 'mana': None, 'land_type': None, 'value': None}, False)
    for slug in ('c', 'cre', 'crew-2', 'cyclingx', 'commander-ninjutsu', 'companion'.ljust(61, '0')):
        check({'name': slug, 'clause': 'Printed text'}, True)
    for malformed in ('Crew', 'crew\n', 'x' * 62, 2, True, None, {}, []):
        check({'name': malformed, 'clause': 'Printed text'}, False)
    for name in NUMBERED:
        for value in (None, True, 0, -1, '2', 1.5):
            check({'name': name, 'value': value}, False)
    for use in (
        *({'name': name, 'value': 2} for name in NUMBERED),
        CYCLING,
        {'name': 'populate'},
        COMPANION,
        {'name': 'commander-ninjutsu', 'clause': 'Commander ninjutsu {U}{B}'},
        {'name': 'future-mechanic', 'clause': 'Future mechanic 3'},
    ):
        check(use, True)
        for key in use:
            check({k: v for k, v in use.items() if k != key}, False)
        for key in {'value', 'mana', 'land_type', 'clause'} - use.keys():
            check({**use, key: None}, False)
    for land in _numbered_rules()['cycling']['land_types']:
        check(dict(CYCLING, mana='{2}', land_type=land), True)
    for bad in (
        {'name': 'haste', 'clause': 'Haste', 'value': 1},
        {'name': 'haste', 'clause': ''},
        {'name': 'crew', 'clause': 'Crew 3', 'value': 2},
        {'name': 'populate', 'value': 1},
        dict(CYCLING, mana='{T}'),
        dict(CYCLING, mana='2'),
        dict(CYCLING, land_type='wizard'),
        dict(COMPANION, starting_deck=None),
        dict(COMPANION, starting_deck=dict(EACH, condition='')),
    ):
        check(bad, False)


def check_graph() -> None:
    """A conflicting amount must lose the expansion without costing an independent sibling."""
    source = card('Maker', 'Creature', 'Fabricate 2\nFlash')
    for amount in (2, 3, 2):
        packet = document({'name': 'fabricate', 'value': amount}, {'name': 'flash', 'clause': 'Flash'})
        graph = deck((source, ac.Extraction.model_validate_json(json.dumps(packet))))
        assert graph.traverse().with_property('flash')
        edges = [e for e in graph.abilities if e.keyword_rule == 'fabricate']
        if amount == 2:
            assert not graph.gaps
            assert {(e.mode, e.quantity) for e in edges} == {('tokens', 2), ('counters', 2)}
        else:
            assert graph.gaps and not edges

    source = card('Candidate', 'Creature', LINE + '\nFuture mechanic 3')
    packet = document(COMPANION, {'name': 'future-mechanic', 'clause': 'Future mechanic 3'})
    graph = deck((source, ac.Extraction.model_validate_json(json.dumps(packet))))
    (edge,) = graph.traverse().with_property('companion')
    assert edge.starting_deck == ac.StartingDeckCondition.model_validate(EACH)
    assert edge.source_clause == CLAUSE and graph.discover_regulations(source=edge)
    assert [(gap.lines, gap.reason) for gap in graph.gaps] == [((2,), 'unsupported')]
    assert not any(e.keyword_rule == 'future-mechanic' for e in graph.abilities)


def test_printed_keywords() -> None:
    """The ordinary offline suite also exercises the opt-in author in a fresh process."""
    if CANONICAL:
        check_wire()
        check_graph()
    else:
        padded = {'name': 'crew', 'value': 2, 'clause': None, 'mana': None, 'land_type': None}
        assert ac.Extraction.model_validate(document(padded)).model_dump() == document(padded)
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)


if __name__ == '__main__':
    assert CANONICAL
    test_printed_keywords()
