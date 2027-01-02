"""Synthetic independent reviews against a sealed campaign, without a graph or live author."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE, SPELL
from pipeline.transforms.strategy.tests.test_wc_current import store
from pipeline.transforms.strategy.tests.test_wc_inventory import evidence
from tools.whole_card_inventory import inventory, question_index
from tools.whole_card_references import references


def digest(document):
    return sha256(json.dumps(document, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def study(root):
    """Keep the certified documents deliberately opaque. Two holds exercise crossed rulings."""
    sources = {key: card_input(dict(SOURCE, oracle_id=key.upper())) for key in 'bcd'}
    sources['c']['lines'] = ['Study | You draw two cards — both for you.']
    panel = inventory(
        evidence(
            root,
            supplement=sources,
            certified={'b': sources['b']},
            documents={'b': {}},
            decisions={'b': {'status': 'Gold reference'}, 'c': {'status': 'Hold'}, 'd': {'status': 'Hold'}},
            drafts={'c': {}, 'd': {}},
        )
    )
    subjects, citations, questions = {}, {}, []
    for key, card in sources.items():
        held = key in panel.held
        subjects[key] = {
            'oracle_id': card['oracle_id'],
            'fingerprint': fingerprint(card),
            'status': 'held' if held else 'certified',
            'lines': [key],
        }
        citations[key] = {'oracle_id': card['oracle_id'], 'line': 1, 'quote': card['lines'][0]}
        for kind in ('scope_control', 'counterexample', 'held_recheck') if held else ('fact',):
            questions.append(
                {
                    'id': f'{key}-{kind}',
                    'key': key,
                    'kind': kind,
                    'citations': [key],
                    'review': 'pending' if held else 'reviewed',
                    'evidence': 'Draw exactly two cards.',
                }
            )
    spec = {'format': 'whole-card-questions-v2', 'subjects': subjects, 'citations': citations, 'questions': questions}
    pin = store(root, 'questions.json', spec)
    ids = [q['id'] for q in questions]
    store(root, 'campaign.json', {'version': 'campaign-v1', 'inventory': panel.digest, 'questions': pin, 'ids': ids})
    index = question_index(panel, root, pin, tuple(ids))
    documents = {
        'c': dict(REPLY, abilities=[dict(SPELL, source_clause='You draw two cards — both for you.')]),
        'd': deepcopy(REPLY),
    }
    reviews = {}
    for key, doc in documents.items():
        decisions = {
            uid: {
                'disposition': 'supported',
                'paths': [['abilities', 0, 'effects', 0, 'quantity']],
                'proof': 'Line one specifies two draws for you, excluding a single draw for an opponent.',
            }
            for uid, question in index.items()
            if question['key'] == key
        }
        reviews[key] = {'reviewer': 'Independent reader', 'sha256': digest(doc), 'decisions': decisions}
    return (
        panel,
        index,
        {
            'format': 'reviewed-references-v1',
            'inventory': panel.digest,
            'questions': pin['sha256'],
            'documents': documents,
            'reviews': reviews,
        },
    )


def test_full_support_keeps_originals_overlap_and_review_provenance(tmp_path):
    panel, index, ledger = study(tmp_path)
    pin = store(tmp_path, 'review.json', ledger)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = json.loads(json.dumps(references(tmp_path, panel, index, pin)))
    assert report['counts'] == {'subjects': 3, 'original': 1, 'promoted': 2, 'certified': 3, 'held': 0}
    assert report['original'] == report['overlap'] == ['b']
    assert report['oracle_ids'] == {'b': 'B', 'c': 'C', 'd': 'D'}
    assert report['promoted'] == ['c', 'd']
    assert report['certified'] == ['b', 'c', 'd']
    assert report['held'] == []
    assert report['review'] == pin['sha256']
    assert report['inventory'] == panel.digest
    assert report['questions'] == ledger['questions']
    assert report['reviews']['c']['reviewer'] == 'Independent reader'
    assert report['reviews']['c']['sha256'] == ledger['reviews']['c']['sha256']
    assert report['reviews']['c']['decisions']['c-held_recheck'] == 'supported'
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_one_gap_or_dispute_blocks_only_its_subject_even_with_valid_wire_and_paths(tmp_path):
    panel, index, ledger = study(tmp_path)
    row = ledger['reviews']['c']['decisions']['c-counterexample']
    for disposition in ('gap', 'disputed'):
        row.update(disposition=disposition, proof='Source may require an additional draw on a different branch.')
        result = references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))
        assert result['certified'] == ['b', 'd']
        assert result['held'] == ['c']
        assert result['promoted'] == ['d']
        assert result['reviews']['c']['decisions']['c-counterexample'] == disposition
        row['paths'] = []


def test_wire_rejections_distinguish_schema_and_typed_failures(tmp_path):
    panel, index, ledger = study(tmp_path)
    # JSON Schema admits an integral float. The strict production line type rejects it.
    for document, stage in (
        (dict(REPLY, rogue=True), 'schema'),
        (dict(REPLY, abilities=[dict(SPELL, line=1.0)]), 'typed'),
    ):
        ledger['documents']['d'] = document
        ledger['reviews']['d']['sha256'] = digest(document)
        result = references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))
        assert result['held'] == ['d']
        assert result['certified'] == ['b', 'c']
        assert result['reviews']['d']['wire'] == stage


def test_no_partial_or_crossed_ledger_even_when_repinned(tmp_path):
    panel, index, original = study(tmp_path)
    for field in ('documents', 'reviews'):
        for key in ('b', 'c', 'unknown'):
            ledger = deepcopy(original)
            if key == 'c':
                del ledger[field][key]
            else:
                ledger[field][key] = ledger[field]['c']
            with pytest.raises(ValueError):
                references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))

    for uid in ('c-scope_control', 'c-counterexample', 'c-held_recheck', 'b-fact', 'd-scope_control', 'extra'):
        ledger = deepcopy(original)
        decisions = ledger['reviews']['c']['decisions']
        if uid in decisions:
            del decisions[uid]
        else:
            decisions[uid] = decisions['c-counterexample']
        with pytest.raises(ValueError):
            references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))


def test_review_requires_attribution_and_real_nonempty_paths(tmp_path):
    panel, index, original = study(tmp_path)
    for paths in (
        [],
        [[]],
        [['']],
        [['abilities', False]],
        [['abilities', -1]],
        [['abilities', 0.0]],
        [['abilities', 1]],
        [['abilities', '0']],
        [['abilities', 0, 'kind', 0]],
        [['missing']],
        [['abilities', 0], ['missing']],
    ):
        ledger = deepcopy(original)
        ledger['reviews']['c']['decisions']['c-held_recheck']['paths'] = paths
        with pytest.raises(ValueError):
            references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))

    for change in ({'proof': '  '}, {'proof': True}, {'disposition': 'probably'}, {'graph': True}):
        ledger = deepcopy(original)
        ledger['reviews']['d']['decisions']['d-scope_control'].update(change)
        with pytest.raises(ValueError):
            references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))
    for change in ({'reviewer': '\t'}, {'sha256': '0' * 64}, {'supported': True}):
        ledger = deepcopy(original)
        ledger['reviews']['c'].update(change)
        with pytest.raises(ValueError):
            references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))


def test_pins_bind_bytes_and_subjects_even_when_ids_are_unchanged(tmp_path):
    panel, index, ledger = study(tmp_path)
    for field in ('inventory', 'questions', 'format'):
        with pytest.raises(ValueError):
            references(tmp_path, panel, index, store(tmp_path, 'review.json', {**ledger, field: 'stale'}))
    swapped = deepcopy(ledger)
    swapped['documents']['c'] = ledger['documents']['d']
    with pytest.raises(ValueError, match='digest'):
        references(tmp_path, panel, index, store(tmp_path, 'review.json', swapped))
    pin = store(tmp_path, 'review.json', ledger)
    crossed = deepcopy(index)
    crossed['c-counterexample']['key'] = 'd'
    with pytest.raises(ValueError):
        references(tmp_path, panel, crossed, pin)

    for name in ('review.json', 'questions.json', 'documents.json'):
        path = tmp_path / name
        raw = path.read_bytes()
        path.write_bytes(raw + b' ')
        with pytest.raises(ValueError, match='digest'):
            references(tmp_path, panel, index, pin)
        path.write_bytes(raw)

    raw = (tmp_path / 'review.json').read_bytes().replace(b'"proof":', b'"proof":"other","proof":', 1)
    (tmp_path / 'review.json').write_bytes(raw)
    with pytest.raises(ValueError, match='duplicate'):
        references(tmp_path, panel, index, dict(pin, sha256=sha256(raw).hexdigest()))
    campaign = json.loads((tmp_path / 'campaign.json').read_bytes())
    campaign['ids'].pop()
    store(tmp_path, 'campaign.json', campaign)
    with pytest.raises(ValueError):
        references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))


def test_same_size_subject_swap_and_rewritten_question_pin_fail_closed(tmp_path):
    panel, index, ledger = study(tmp_path)
    swapped = deepcopy(ledger)
    left, right = (swapped['reviews'][key]['decisions'] for key in ('c', 'd'))
    left['d-held_recheck'], right['c-held_recheck'] = right.pop('d-held_recheck'), left.pop('c-held_recheck')
    with pytest.raises(ValueError):
        references(tmp_path, panel, index, store(tmp_path, 'review.json', swapped))

    questions = json.loads((tmp_path / 'questions.json').read_bytes())
    questions['questions'][-1]['evidence'] = 'Revised source obligation.'
    campaign = json.loads((tmp_path / 'campaign.json').read_bytes())
    campaign['questions'] = store(tmp_path, 'questions.json', questions)
    store(tmp_path, 'campaign.json', campaign)
    changed = question_index(panel, tmp_path, campaign['questions'], tuple(campaign['ids']))
    with pytest.raises(ValueError):
        references(tmp_path, panel, changed, store(tmp_path, 'review.json', ledger))


def test_references_command_requires_an_independent_pin_and_preserves_holds(tmp_path, monkeypatch):
    from tools.whole_card import main

    panel, index, ledger = study(tmp_path)
    ledger['reviews']['d']['decisions']['d-held_recheck'].update(disposition='gap', paths=[])
    pin = store(tmp_path, 'references.json', ledger)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    args = ['--evidence', str(tmp_path), '--workspace', str(workspace), 'references', '--all']
    monkeypatch.delenv('MAKE_MAGIC_REFERENCES_SHA256', raising=False)
    with pytest.raises(ValueError, match='MAKE_MAGIC_REFERENCES_SHA256'):
        main(args)
    assert not (workspace / 'references.json').exists()
    monkeypatch.setenv('MAKE_MAGIC_REFERENCES_SHA256', pin['sha256'])
    main(args)
    report = json.loads((workspace / 'references.json').read_bytes())
    assert report['certified'] == ['b', 'c'] and report['held'] == ['d']
    assert report == references(tmp_path, panel, index, pin)
    ledger['reviews']['d']['decisions']['d-held_recheck']['disposition'] = 'supported'
    store(tmp_path, 'references.json', ledger)
    with pytest.raises(ValueError, match='stale digest'):
        main(args)
    assert json.loads((workspace / 'references.json').read_bytes()) == report
