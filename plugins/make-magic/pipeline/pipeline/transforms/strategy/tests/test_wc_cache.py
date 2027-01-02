"""Only the exact production prompt and ordered schema can identify a live typed answer."""

import json
from hashlib import sha256

import pytest

from pipeline.transforms.strategy import card_extraction, machine_vocab, typed_guards
from pipeline.transforms.strategy.conditional_edges import Gap, compile_graph
from pipeline.transforms.strategy.extraction_repair import propose_repair, repair_prompt
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.structured_author import GenerationError
from pipeline.transforms.strategy.tests.test_extraction_repair import CARD, CLEAN, DATA, FAILED
from pipeline.transforms.strategy.tests.test_wc_validation import Replies


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def read(store, *answers, force=False):
    return card_extraction.materialize_card_edges(
        [CARD], backend=Replies(*answers), model_id='offline', store_dir=store, force=force
    )[CARD['oracle_id']]


def graph(store):
    return compile_graph([CARD], machine_vocab.load_store(store).cards, {'draw-a-card'})


def test_cache_binds_the_single_request_sent_to_the_provider(tmp_path, monkeypatch):
    prompts = []
    render = card_extraction.ability_prompt

    def capture(data):
        prompts.append(render(data))
        return prompts[-1]

    monkeypatch.setattr(card_extraction, 'ability_prompt', capture)

    class Provider:
        def generate(self, prompt, *, schema):
            assert prompts == [prompt]
            wire = json.dumps(schema, separators=(',', ':')).encode()
            assert machine_vocab.author_contract() == sha256(wire).hexdigest()
            return CLEAN.decode()

    cold = card_extraction.materialize_card_edges([CARD], backend=Provider(), model_id='offline', store_dir=tmp_path)[
        CARD['oracle_id']
    ]
    (sent,) = prompts
    path = machine_vocab.card_record_path(tmp_path, CARD['oracle_id'])
    raw = path.read_bytes()
    assert json.loads(raw).get('author_prompt') == sha256(sent.encode()).hexdigest()
    assert cold == CardRecord.model_validate_json(raw) == machine_vocab.read_card(path) == read(tmp_path)
    assert len(prompts) == 2
    assert [a.line for a in graph(tmp_path).abilities] == [1, 2, 3]
    assert path.read_bytes() == raw


def test_guidance_only_change_rejects_warm_graph_and_repair_and_protects_refresh(tmp_path, monkeypatch):
    original = read(tmp_path, FAILED.decode())
    warm = read(tmp_path)
    assert original == warm and FAILED in repair_prompt(DATA, FAILED, record=warm).encode()
    assert [a.line for a in graph(tmp_path).abilities] == [3]
    path = machine_vocab.card_record_path(tmp_path, CARD['oracle_id'])
    before = path.read_bytes()
    guidance = typed_guards.guidance()
    monkeypatch.setattr(typed_guards, 'guidance', lambda: guidance + '\nAdditional guard guidance.')
    assert machine_vocab.author_contract() == original.author_contract
    assert original.extraction_version == machine_vocab.EXTRACTION_VERSION
    assert graph(tmp_path).gaps == (Gap(0, 'stale'),)
    with pytest.raises(machine_vocab.IncompatibleRecord, match='prompt'):
        read(tmp_path)
    for record in (original, machine_vocab.read_card(path)):
        with pytest.raises(ValueError, match='current'):
            propose_repair(DATA, FAILED, Replies(), record=record)
    with pytest.raises(GenerationError):
        read(tmp_path, '{}', force=True)
    with pytest.raises(ValueError, match='replace'):
        read(tmp_path, FAILED.decode(), force=True)
    assert path.read_bytes() == before
    refreshed = read(tmp_path, CLEAN.decode(), force=True)
    assert refreshed == read(tmp_path)
    assert refreshed.author_prompt != original.author_prompt
    assert [p.read_bytes() for p in (path.parent / 'superseded').iterdir()] == [before]
    assert not graph(tmp_path).gaps


@pytest.mark.parametrize('stamp', [None, '0' * 64])
def test_absent_or_wrong_prompt_is_never_current_or_repaired(tmp_path, stamp):
    read(tmp_path, FAILED.decode())
    path = machine_vocab.card_record_path(tmp_path, CARD['oracle_id'])
    document = json.loads(path.read_bytes())
    if stamp is None:
        document.pop('author_prompt', None)
    else:
        document['author_prompt'] = stamp
    sealed = json.dumps(document).encode()
    path.write_bytes(sealed)
    loaded = machine_vocab.load_store(tmp_path).cards[CARD['oracle_id']]
    assert loaded.direct_evidence()[1] == {1, 2}
    assert not card_extraction.fresh(loaded, DATA)
    with pytest.raises(ValueError, match='current'):
        repair_prompt(DATA, FAILED, record=loaded)
    with pytest.raises(machine_vocab.IncompatibleRecord, match='prompt'):
        read(tmp_path)
    assert path.read_bytes() == sealed
    assert json.loads(loaded.model_dump_json(by_alias=True)) == document


def test_historical_typed_replay_keeps_unstamped_evidence(tmp_path):
    read(tmp_path, CLEAN.decode())
    path = machine_vocab.card_record_path(tmp_path, CARD['oracle_id'])
    old = json.loads(path.read_bytes())
    old.pop('author_prompt', None)
    old['extraction_version'] = 29
    sealed = json.dumps(old).encode()
    path.write_bytes(sealed)
    record = machine_vocab.read_card(path)
    assert [a.line for a in record.direct_evidence()[0]] == [1, 2, 3]
    assert not card_extraction.fresh(record, DATA)
    assert json.loads(record.model_dump_json(by_alias=True)) == old
    with pytest.raises(machine_vocab.IncompatibleRecord, match='prompt'):
        read(tmp_path)
    assert path.read_bytes() == sealed


def test_scoped_grounding_change_rejects_repair_before_dispatch(tmp_path, monkeypatch):
    cold = read(tmp_path, FAILED.decode())
    warm = read(tmp_path)
    monkeypatch.setattr(card_extraction, 'grounding', lambda data: [{'rule': 'extra scoped rule'}])
    for record in (cold, warm):
        with pytest.raises(ValueError, match='current'):
            propose_repair(DATA, FAILED, Replies(CLEAN.decode()), record=record)
