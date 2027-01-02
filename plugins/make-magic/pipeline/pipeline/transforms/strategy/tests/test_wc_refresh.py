"""A new answer cannot silently erase evidence from the same source."""

import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.tests.test_ability_compiler import ref
from pipeline.transforms.strategy.tests.test_wc_validation import SOURCE, read, study


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def _record(store: Path) -> Path:
    return machine_vocab.card_record_path(store, SOURCE['oracle_id'])


def _shorter():
    answer = json.loads(study(ref('you')))
    answer['abilities'][0]['effects'].pop()
    return json.dumps(answer)


@pytest.mark.parametrize('alter', [None, 'author_prompt', 'author_contract', 'extraction_version'])
def test_refresh_cannot_drop_an_independent_draw_even_on_a_complete_line(tmp_path, alter):
    original = read(tmp_path, study(ref('you')))
    path = _record(tmp_path)
    if alter:
        raw = json.loads(path.read_bytes())
        raw[alter] = machine_vocab.EXTRACTION_VERSION - 1 if alter == 'extraction_version' else '0' * 64
        path.write_text(json.dumps(raw))
    before = path.read_bytes()
    assert len(read(tmp_path / 'isolated', _shorter()).direct_evidence()[0]) == 2
    with pytest.raises(ValueError, match=r'review|[Rr]eplace|incompatible'):
        read(tmp_path, _shorter(), force=True)
    assert path.read_bytes() == before
    if alter:
        with pytest.raises(machine_vocab.IncompatibleRecord):
            read(tmp_path)
    else:
        assert read(tmp_path) == original


def test_interrupted_refresh_preserves_the_previous_readable_answer_and_cleans_staging(tmp_path, monkeypatch):
    original = read(tmp_path, study(ref('you')))
    path = _record(tmp_path)
    before = path.read_bytes()
    siblings = set(path.parent.iterdir())
    replace = Path.replace

    def interrupt(staged, destination):
        if destination == path:
            assert staged.parent == path.parent
            raise OSError('failure before commit')
        return replace(staged, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', interrupt)
        with pytest.raises(OSError, match='before commit'):
            read(tmp_path, study(ref('you')), force=True)
    assert path.read_bytes() == before
    assert set(path.parent.iterdir()) == siblings
    assert read(tmp_path) == read(tmp_path, study(ref('you')), force=True) == original


def test_unknown_historical_wire_is_never_refreshed_in_place(tmp_path):
    valid = study(ref('you'))
    read(tmp_path, valid)
    path = _record(tmp_path)
    raw = json.loads(path.read_bytes())
    raw['author_contract'] = '0' * 64
    raw['extraction']['abilities'][0]['unknown_terms'] = []
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    with pytest.raises(machine_vocab.IncompatibleRecord):
        read(tmp_path, valid, force=True)
    assert path.read_bytes() == before
    assert not read(tmp_path / 'isolated', valid).direct_evidence()[1]
