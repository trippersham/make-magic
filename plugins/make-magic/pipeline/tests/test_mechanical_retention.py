"""Require every established observation, including when the aggregate improves."""

import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy import card_extraction
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE
from tools import mechanical_retention as gate


def sample():
    return gate.Case(
        run='first',
        card=SOURCE,
        fingerprint=card_extraction.fingerprint(card_extraction.card_input(SOURCE)),
        reply=json.dumps(REPLY),
        basic=gate.Checks(required=frozenset({(1, 'out', 'draw-a-card')})),
        linked=gate.Checks(required=frozenset({(1, 'out', 'draw-a-card.y.p|-|-')})),
    )


def test_direct_consumer_detects_right_event_for_wrong_participant(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    case = sample()
    assert not list(gate.inspect(case))
    changed = json.loads(case.reply)
    changed['abilities'][0]['effects'][0]['subject']['player'] = 'opponent'
    errors = list(gate.inspect(case.model_copy(update={'reply': json.dumps(changed)})))
    assert len(errors) == 1 and errors[0].view == 'linked'
    assert errors[0].lost == case.linked.required


@pytest.mark.parametrize(
    'bad', [(0, 'in', 'draw-a-card'), (1, 'other', 'draw-a-card'), (1, 'out', ''), (1, 'pay', ' ')]
)
def test_invalid_archive_claim_cannot_enter_or_pass_retention(bad):
    claims = frozenset({bad})
    with pytest.raises(ValueError, match='Invalid claim'):
        gate.Checks(required=claims)
    with pytest.raises(ValueError, match='Invalid claim'):
        gate.Checks(excluded=claims)
    with pytest.raises(ValueError, match='Invalid claim'):
        gate.Checks().compare(claims, 'basic')


def test_unreviewed_additions_neither_contradict_nor_replace_required_evidence():
    draw = (1, 'out', 'draw-a-card')
    extra = (1, 'out', 'discard')
    missing = (1, 'pay', 'm')
    outside = (2, 'out', 'mana-produced')
    checks = gate.Checks(required=frozenset({draw, missing}), excluded=frozenset({extra}))
    assert checks.compare(checks.required | {outside}, 'basic') is None
    assert checks.compare(frozenset({draw, extra, outside}), 'basic') == gate.Failure(
        view='basic', lost=frozenset({missing}), contradictions=frozenset({extra})
    )
    assert checks.compare(frozenset(), 'basic') == gate.Failure(
        view='basic', lost=checks.required, contradictions=frozenset()
    )


def test_higher_total_and_correct_sibling_cannot_hide_a_loss_or_new_contradiction():
    required = (1, 'out', 'mana-produced')
    prohibited = (1, 'out', 'counter-placed')
    old = gate.Checks(required=frozenset({required}), excluded=frozenset({prohibited}))
    trial = frozenset({(1, 'out', 'draw-a-card'), (1, 'out', 'lifegain'), prohibited})
    failure = old.compare(trial, 'basic')
    assert failure and failure.lost == {required} and failure.contradictions == {prohibited}
    with pytest.raises(ValueError):
        gate.Checks(required=frozenset({required}), excluded=frozenset({required}))


def test_replay_rejects_missing_cases_duplicate_identities_and_tampering(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    root = tmp_path / 'corpus'
    case = sample()
    other = case.model_copy(update={'run': 'second'})
    with pytest.raises(ValueError):
        gate.freeze(root, [])
    with pytest.raises(ValueError):
        gate.freeze(root, [case, case])
    gate.freeze(root, [case, other])
    assert gate.verify(root) == 2
    with pytest.raises(FileExistsError):
        gate.freeze(root, [case])
    data = root / 'cases.jsonl.gz'
    data.write_bytes(data.read_bytes()[:-2])
    with pytest.raises(ValueError, match='digest'):
        gate.verify(root)


def test_a_bad_reply_or_changed_source_cannot_pass_by_becoming_unscorable(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    case = sample()
    with pytest.raises(ValueError):
        gate.freeze(tmp_path / 'changed', [case.model_copy(update={'fingerprint': 'wrong'})])
    gate.freeze(tmp_path / 'broken', [case.model_copy(update={'reply': '{}'})])
    with pytest.raises(ValueError, match=r'first.*Study'):
        gate.verify(tmp_path / 'broken')


def test_installed_extraction_history(monkeypatch):
    """A local history is private. A configured but missing history must fail."""
    import os

    local = Path(__file__).resolve().parents[1] / 'research' / 'retention'
    override = os.environ.get('MAKE_MAGIC_RETENTION')
    pin = local.with_suffix('.lock')
    if override is None and not local.exists() and not local.is_symlink() and not pin.exists():
        pytest.skip('No private history installed')
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    assert gate.verify(Path(override) if override is not None else local, pin=pin) > 0


def test_history_cannot_lose_a_case_or_demote_its_obligations(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    original = sample()
    second = original.model_copy(update={'run': 'second'})
    gate.freeze(tmp_path / 'original', [original, second])
    gate.freeze(tmp_path / 'smaller', [original])
    with pytest.raises(ValueError, match='Missing'):
        gate.verify(tmp_path / 'smaller', previous=tmp_path / 'original')
    gate.freeze(tmp_path / 'weaker', [original, second.model_copy(update={'linked': gate.Checks()})])
    with pytest.raises(ValueError, match='Weaker'):
        gate.verify(tmp_path / 'weaker', previous=tmp_path / 'original')


def test_fresh_reply_must_reproduce_all_prior_obligations(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    case = sample()
    gate.freeze(
        tmp_path / 'original',
        [case.model_copy(update={'linked': gate.Checks()}), case.model_copy(update={'run': 'better'})],
    )
    reply = gate.Fresh(oracle_id=case.card['oracle_id'], fingerprint=case.fingerprint, reply=case.reply)
    assert gate.verify_fresh(tmp_path / 'original', [reply]) == 1
    with pytest.raises(ValueError, match='Missing'):
        gate.verify_fresh(tmp_path / 'original', [])
    with pytest.raises(ValueError, match='linked'):
        gate.verify_fresh(
            tmp_path / 'original', [reply.model_copy(update={'reply': case.reply.replace('"you"', '"opponent"')})]
        )
    with pytest.raises(ValueError, match='Duplicate'):
        gate.verify_fresh(tmp_path / 'original', [reply, reply])
    with pytest.raises(ValueError, match='rejected'):
        gate.verify_fresh(
            tmp_path / 'original',
            [reply.model_copy(update={'reply': case.reply.replace('"quantity": 2', '"quantity": 1,"quantity": 2')})],
        )


def test_dependency_must_survive_even_when_event_and_actor_still_match(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    result = gate.Operation(line=1, event='draw-a-card')
    check = gate.Dependency(result=result, prior=gate.Operation(line=1, event='discard'))
    with pytest.raises(ValueError, match='mismatch'):
        list(gate.inspect(sample().model_copy(update={'dependencies': frozenset([check])})))


def test_independent_pin_rejects_valid_smaller_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    original = sample()
    first, replacement, pin = tmp_path / 'first', tmp_path / 'replacement', tmp_path / 'approved'
    gate.freeze(first, [original, original.model_copy(update={'run': 'also'})])
    gate.freeze(replacement, [original])
    pin.write_text(json.loads((first / 'manifest.json').read_bytes())['digest'])
    assert gate.verify(first, pin=pin) == 2
    with pytest.raises(ValueError, match='digest'):
        gate.verify(replacement, pin=pin)


def test_unresolved_face_cannot_skip_citation_validation(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    original = sample()
    card = dict(SOURCE, type_line='Sorcery // Land')
    case = original.model_copy(
        update={
            'card': card,
            'fingerprint': card_extraction.fingerprint(card_extraction.card_input(card)),
            'basic': gate.Checks(),
            'linked': gate.Checks(),
        }
    )
    with pytest.raises(ValueError, match='Unresolved face'):
        list(gate.inspect(case))
    unscored = case.model_copy(update={'unresolved_face': True})
    gate.freeze(tmp_path / 'unscored', [unscored])
    assert gate.verify(tmp_path / 'unscored') == 0
    invalid = json.loads(case.reply)
    invalid['abilities'][0]['line'] = 100
    with pytest.raises(ValueError, match='source lines'):
        list(gate.inspect(unscored.model_copy(update={'reply': json.dumps(invalid)})))


def test_history_catches_a_bypass_when_both_projections_are_unchanged(monkeypatch):
    from pipeline.transforms.strategy.benchmark_contract import project
    from pipeline.transforms.strategy.tests.test_ability_compiler import ref
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import search

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, intact = search([ref('search', 'action')])
    _, bypass = search([])
    evidence = gate.Dependency(
        result=gate.Operation(line=1, event='library-shuffled'),
        prior=gate.Operation(line=1, event='search-library'),
    )
    original = gate.Case(
        run='history',
        card=source,
        fingerprint=card_extraction.fingerprint(card_extraction.card_input(source)),
        reply=intact.model_dump_json(),
        basic=gate.Checks(),
        linked=gate.Checks(),
        dependencies=frozenset([evidence]),
    )
    changed = original.model_copy(update={'reply': bypass.model_dump_json()})
    assert project(next(gate.graphs(original))) == project(next(gate.graphs(changed)))
    assert not list(gate.inspect(original))
    with pytest.raises(ValueError, match='mismatch'):
        list(gate.inspect(changed))


def test_sealed_rejections_have_no_credit_and_cannot_hide_supported_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    valid = sample()
    with pytest.raises(ValueError, match='Unscored'):
        gate.freeze(tmp_path / 'invalid', [valid.model_copy(update={'rejected': True})])
    rejected = valid.model_copy(
        update={'basic': gate.Checks(), 'linked': gate.Checks(), 'rejected': True, 'reply': '{}'}
    )
    gate.freeze(tmp_path / 'rejected', [rejected])
    assert gate.verify(tmp_path / 'rejected') == 0
    revived = rejected.model_copy(update={'reply': valid.reply})
    gate.freeze(tmp_path / 'revived', [revived])
    with pytest.raises(ValueError, match='Review previously rejected'):
        gate.verify(tmp_path / 'revived')


def test_explicit_archive_migration_cannot_repair_a_missing_live_key(tmp_path, monkeypatch):
    """Identical bytes are admissible only under an earlier sealed contract."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    case = sample()
    data = json.loads(case.reply)
    del data['abilities'][0]['effects'][0]['optional']
    raw = json.dumps(data)
    historical = case.model_copy(update={'reply': raw})
    root = tmp_path / 'history'
    gate.freeze(root, [historical])
    with pytest.raises(ValueError, match='rejected'):
        gate.verify(root)
    # Pre-v25 manifests had only the case count and digest.
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({name: manifest[name] for name in ('cases', 'digest')}))
    assert gate.verify(root) == 1
    assert next(iter(gate.load(root).values())).reply == raw
    fresh = gate.Fresh(oracle_id=SOURCE['oracle_id'], fingerprint=case.fingerprint, reply=raw)
    with pytest.raises(ValueError, match='rejected'):
        gate.verify_fresh(root, [fresh])
    assert gate.verify_fresh(root, [fresh.model_copy(update={'reply': case.reply})]) == 1


@pytest.mark.parametrize('payload', [{}, [], {'abilities': [{}], 'tokens': []}, {'abilities': [], 'tokens': [None]}])
def test_legacy_rejection_survives_malformed_structure(monkeypatch, payload):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    case = sample().model_copy(update={'legacy_version': 'pre-v25', 'reply': json.dumps(payload)})
    with pytest.raises(ValueError):
        list(gate.graphs(case))
    rejected = case.model_copy(update={'rejected': True, 'basic': gate.Checks(), 'linked': gate.Checks()})
    assert not list(gate.graphs(rejected))
