"""An untrusted response must meet the whole contract before source admission."""

import json
from typing import Any

import pytest

from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.structured_author import GenerationError

SOURCE = {'name': 'Study', 'oracle_id': 'fixture', 'type_line': 'Sorcery', 'oracle_text': 'Draw two cards.'}
EFFECT = {
    'conditions': [],
    'requires': [],
    'line': 1,
    'result_id': None,
    'mode': None,
    'payment': None,
    'guards': [],
    'after': [],
    'check': [],
    'event': 'draw-a-card',
    'subject': {'kind': 'player', 'player': 'you', 'guards': []},
    'quantity': 2,
}
SPELL = {
    'conditions': [],
    'requires': [],
    'line': 1,
    'source_clause': None,
    'occurrence': 1,
    'id': None,
    'effects': [EFFECT],
    'payments': [],
    'choices': None,
    'moves_library': None,
    'targets': [],
    'kind': 'spell',
    'additional': None,
}
REPLY = {'abilities': [SPELL], 'keywords': [], 'tokens': [], 'unsupported': [], 'ignored': []}


class Author:
    def __init__(self, result):
        self.calls = 0
        self.result = result

    def generate(self, prompt, *, schema):
        self.calls += 1
        assert schema == Extraction.model_json_schema()
        assert json.loads(prompt.splitlines()[-1]) == author.card_input(SOURCE)
        return json.dumps(self.result)


def test_structured_response_is_required_at_generation_and_intake():
    data = author.card_input(SOURCE)
    with pytest.raises(GenerationError, match='structured'):
        author.author_card(data, object())
    result = author.author_card(data, Author(REPLY))
    assert result.model_dump(mode='json', by_alias=True) == REPLY
    for packet in (
        {'instructions': [], 'unsupported': []},
        {**REPLY, 'rogue': 1},
        {**REPLY, 'abilities': [SPELL, {**SPELL, 'effects': [{**EFFECT, 'amount': 9}]}]},
    ):
        with pytest.raises(GenerationError, match='schema'):
            author.author_card(data, Author(packet))


def test_complete_source_warm_reload_and_failed_correction(tmp_path):
    from pipeline.transforms.strategy.engine_report import identify_engines
    from pipeline.transforms.strategy.machine_vocab import load_store

    backend = Author(REPLY)

    def read(*, force=False):
        return author.materialize_card_edges(
            [SOURCE],
            model_id='test',
            backend=backend,
            store_dir=tmp_path,
            force=force,
        )[SOURCE['oracle_id']]

    first = read()
    assert first == read()
    assert backend.calls == 1
    cached = load_store(tmp_path).cards[SOURCE['oracle_id']]
    assert cached == first and isinstance(cached.packet, Extraction)
    graph = identify_engines({'cards': [SOURCE]}, store_dir=tmp_path).conditional
    assert [a.output.event for a in graph.abilities if a.output] == ['draw-a-card']
    backend.result = {**REPLY, 'abilities': [SPELL, {'invalid': True}]}
    with pytest.raises(GenerationError):
        read(force=True)
    backend.result = {**REPLY, 'abilities': [], 'unsupported': [{'line': 1, 'reason': 'unknown'}]}
    with pytest.raises(ValueError, match='replace'):
        read(force=True)
    assert first == read() and backend.calls == 3


def test_plain_text_author_cannot_author_new_extractions(tmp_path):
    class Legacy:
        def synthesize(self, prompt):
            pytest.fail('must fail before dispatch')

    # Exercise an untyped plugin that bypasses the editor's protocol check.
    backend: Any = Legacy()
    with pytest.raises(GenerationError, match='structured'):
        author.materialize_card_edges([SOURCE], model_id='bad', backend=backend, store_dir=tmp_path)


def test_force_never_replaces_a_structured_record_with_an_archived_reply(tmp_path):
    from pipeline.transforms.strategy.machine_vocab import card_record_path

    class Replay:
        def synthesize(self, prompt):
            pytest.fail('must isolate the historical store before replay')

    author.materialize_card_edges([SOURCE], backend=Author(REPLY), model_id='candidate', store_dir=tmp_path)
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    previous = path.read_bytes()
    for force in (False, True):
        with pytest.raises(ValueError, match='isolated'):
            author.replay_card_edges([SOURCE], backend=Replay(), model_id='archive', store_dir=tmp_path, force=force)
    assert path.read_bytes() == previous


def test_wire_and_store_reject_the_same_ambiguous_document(tmp_path):
    from pipeline.transforms.strategy.machine_vocab import card_record_path, load_store

    backend = Author(REPLY)
    author.materialize_card_edges([SOURCE], model_id='test', backend=backend, store_dir=tmp_path)
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    original = path.read_bytes()
    corrupt = original.replace(b'"quantity":2', b'"quantity":1,"quantity":2')
    assert original != corrupt
    path.write_bytes(corrupt)
    with pytest.raises(ValueError, match='Duplicate'):
        load_store(tmp_path)
    with pytest.raises(ValueError, match='Duplicate'):
        author.materialize_card_edges([SOURCE], model_id='test', backend=backend, store_dir=tmp_path, force=True)
    assert backend.calls == 1 and path.read_bytes() == corrupt


def test_incompatible_contract_requires_explicit_refresh_and_preserves_rollback(tmp_path):
    from pipeline.transforms.strategy.machine_vocab import card_record_path, load_store

    backend = Author(REPLY)

    def read(force=False):
        return author.materialize_card_edges(
            [SOURCE], model_id='test', backend=backend, store_dir=tmp_path, force=force
        )

    current = read()
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    old = json.loads(path.read_bytes())
    old.pop('author_contract', None)
    old['extraction']['abilities'][0]['old_field'] = {}
    saved = json.dumps(old).encode()
    path.write_bytes(saved)
    with pytest.raises(ValueError, match='incompatible'):
        load_store(tmp_path)
    with pytest.raises(ValueError, match='incompatible'):
        read()
    assert backend.calls == 1
    backend.result = {}
    with pytest.raises(GenerationError):
        read(force=True)
    assert path.read_bytes() == saved
    backend.result = REPLY
    assert read(force=True) == current == read()
    assert backend.calls == 3
    assert [p.read_bytes() for p in (path.parent / 'superseded').iterdir()] == [saved]
    assert load_store(tmp_path).cards == current
