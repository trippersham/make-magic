"""Keep direct author experiments isolated from the default reader and its saved declarations."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline.transforms.strategy import card_extraction, machine_vocab
from pipeline.transforms.strategy.ability_migration import migrate_evidence, migrate_operations, migrate_requirements
from pipeline.transforms.strategy.conditional_edges import Gap, compile_graph
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE
from pipeline.transforms.strategy.tests.test_wc_validation import Replies

NATIVE = {'name': 'Plain', 'oracle_id': 'plain', 'type_line': 'Creature', 'oracle_text': ''}
DRAW = json.dumps(migrate_evidence(migrate_operations(migrate_requirements(REPLY)))[0] if CANONICAL else REPLY)


def materialize(store, card, *replies, force=False):
    return card_extraction.materialize_card_edges(
        [card], model_id='offline', backend=Replies(*replies), store_dir=store, force=force
    )[card['oracle_id']]


def check_graph(store):
    graph = identify_engines({'cards': [SOURCE, NATIVE]}, store_dir=store).conditional
    assert not graph.incomplete
    assert [a.output.event for a in graph.abilities if a.output] == ['draw-a-card']


def publish(store):
    drawn = materialize(store, SOURCE, DRAW)
    native = materialize(store, NATIVE)
    assert native.model_id == 'native' and not native.author_prompt and not native.author_contract
    assert machine_vocab.load_store(store).cards == {SOURCE['oracle_id']: drawn, NATIVE['oracle_id']: native}
    assert materialize(store, SOURCE) == drawn
    assert materialize(store, NATIVE) == native
    check_graph(store)
    return drawn, native


def test_reader_and_direct_replay_the_same_default_declarations(tmp_path, monkeypatch):
    monkeypatch.delenv('MAKE_MAGIC_GRAPH_BUILDER', raising=False)
    drawn, native = publish(tmp_path)
    assert (drawn.extraction_version, native.extraction_version, machine_vocab.DERIVATION_VERSION) == (34, 34, 53)
    with monkeypatch.context() as direct:
        direct.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
        assert materialize(tmp_path, SOURCE) == drawn
        assert materialize(tmp_path, NATIVE) == native
        check_graph(tmp_path)
    check_graph(tmp_path)


def check_misplaced(store, card, foreign):
    """A conflict must stop the read before projection and the write before dispatch."""
    key = card['oracle_id']
    path = machine_vocab.card_record_path(store, key)
    original = path.read_bytes()
    # A warm declaration can bypass the disk decoder. Check version alone with valid stamps.
    version = json.loads(foreign)['extraction_version']
    warm = machine_vocab.read_card(path).model_copy(update={'extraction_version': version})
    graph = compile_graph([card], {key: warm}, {'draw-a-card'})
    assert graph.gaps == (Gap(0, 'stale'),) and not graph.abilities
    path.write_bytes(foreign)
    try:
        with pytest.raises(machine_vocab.IncompatibleRecord, match='version'):
            machine_vocab.load_store(store, card_ids=[key])
        for force in (False, True):
            with pytest.raises(machine_vocab.IncompatibleRecord, match='version'):
                materialize(store, card, force=force)
            assert path.read_bytes() == foreign
    finally:
        path.write_bytes(original)
    check_graph(store)


@pytest.mark.parametrize('case', ['version', 'schema', 'prompt', 'native'])
def test_reader_cannot_downgrade_a_newer_record(tmp_path, case):
    """Only a version change distinguishes the native record and a same-schema declaration."""
    publish(tmp_path)
    card = NATIVE if case == 'native' else SOURCE
    path = machine_vocab.card_record_path(tmp_path, card['oracle_id'])
    foreign = dict(json.loads(path.read_bytes()), extraction_version=35)
    if case == 'schema':
        foreign['author_contract'] = '0' * 64
    if case == 'prompt':
        foreign['author_prompt'] = '0' * 64
    check_misplaced(tmp_path, card, json.dumps(foreign).encode())


@pytest.mark.parametrize('force', [False, True])
def test_direct_regenerates_only_an_older_empty_native_record(tmp_path, monkeypatch, force):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    native = materialize(tmp_path, NATIVE)
    path = machine_vocab.card_record_path(tmp_path, NATIVE['oracle_id'])
    older = dict(json.loads(path.read_bytes()), extraction_version=native.extraction_version - 1)
    path.write_text(json.dumps(older))
    if CANONICAL:
        # A versioned experiment directory cannot accept a misplaced record.
        with pytest.raises(machine_vocab.ForeignRecord):
            materialize(tmp_path, NATIVE, force=force)
        assert path.read_text() == json.dumps(older)
        return
    result = card_extraction.materialize_card_edges(
        [NATIVE, SOURCE], model_id='offline', backend=Replies(DRAW), store_dir=tmp_path, force=force
    )
    assert result[NATIVE['oracle_id']] == machine_vocab.read_card(path) == native
    assert result[SOURCE['oracle_id']].model_id == 'offline'
    check_graph(tmp_path)

    for bad in (dict(older, model_id='offline'), dict(older, extraction=dict(older['extraction'], ignored=[1]))):
        raw = json.dumps(bad).encode()
        path.write_bytes(raw)
        with pytest.raises(machine_vocab.IncompatibleRecord, match='version'):
            materialize(tmp_path, NATIVE, force=force)
        assert path.read_bytes() == raw


def canonical_process(operation, root, *, builder='direct'):
    """Isolate the author and its default home before the first import."""
    env = dict(os.environ, HOME=str(root), MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER=builder)
    env['PYTHONPATH'] = str(Path(machine_vocab.__file__).resolve().parents[3])
    return subprocess.run(
        [sys.executable, '-B', __file__, operation, str(root)], env=env, capture_output=True, text=True, timeout=60
    )


def check_isolation(store, foreign_store, foreign_dir):
    """Both discovery paths ignore the other profile. A misplaced file cannot bypass that boundary."""
    assert not machine_vocab.load_store(foreign_store).cards
    for card in (SOURCE, NATIVE):
        key = card['oracle_id']
        assert not machine_vocab.load_store(foreign_store, card_ids=[key]).cards
        filename = machine_vocab.card_record_path(store, key).name
        check_misplaced(store, card, (foreign_store / foreign_dir / filename).read_bytes())


def test_reader_rollback_leaves_the_direct_experiment_intact(tmp_path):
    control, experiment = tmp_path / 'control', tmp_path / 'experiment'
    drawn, native = publish(control)
    result = canonical_process('isolate', tmp_path)
    assert result.returncode == 0, result.stderr
    check_isolation(control, experiment, 'cards-v45')
    assert materialize(control, SOURCE) == drawn
    assert materialize(control, NATIVE) == native
    check_graph(control)


def test_canonical_reader_cannot_publish(tmp_path):
    result = canonical_process('write', tmp_path, builder='reader')
    assert not list(tmp_path.rglob('*.json'))
    assert result.returncode != 0
    assert 'direct' in result.stderr.splitlines()[-1].lower()


def test_canonical_requires_an_explicit_store(tmp_path):
    result = canonical_process('implicit', tmp_path)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.rglob('*.json'))


if __name__ == '__main__':
    root = Path(sys.argv[2])
    experiment = root / 'experiment'
    if sys.argv[1] == 'implicit':
        for implicit in (None, ''):
            for source in (NATIVE, SOURCE):
                with pytest.raises(ValueError, match='store'):
                    materialize(implicit, source, DRAW)
    elif sys.argv[1] == 'write':
        materialize(experiment, SOURCE, DRAW)
    else:
        typed, plain = publish(experiment)
        check_isolation(experiment, root / 'control', 'cards')
        assert (typed.extraction_version, plain.extraction_version, machine_vocab.DERIVATION_VERSION) == (45, 45, 71)
        with pytest.raises(ValueError, match='direct'):
            _ = typed.extraction
