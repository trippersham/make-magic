"""A previously promoted subject needs the same review as every other subject."""

import json
from copy import deepcopy

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_author import REPLY as LEGACY
from pipeline.transforms.strategy.tests.test_wc_current import store
from pipeline.transforms.strategy.tests.test_wc_references import digest, study
from tools.whole_card_inventory import inventory
from tools.whole_card_migration import _upgrade
from tools.whole_card_references import references

REPLY = _upgrade(LEGACY, ['Draw two cards.'])[0] if CANONICAL else LEGACY


def complete(root):
    panel, index, old = study(root)
    docs = {k: deepcopy(REPLY) for k in panel.inputs}
    reviews = {}
    for key, card in panel.inputs.items():
        reviews[key] = {
            'source_reviewer': 'original reader',
            'reviewer': 'independent reader',
            'oracle_id': card['oracle_id'],
            'sha256': digest(docs[key]),
            'extras': [],
            'decisions': {
                uid: {'status': 'supported', 'evidence': 'ability 1, effect 1 quantity', 'reason': 'Two draws, not one'}
                for uid, q in index.items()
                if q['key'] == key
            },
        }
    return (
        panel,
        index,
        {
            **old,
            'format': 'reviewed-references-v2',
            'documents': docs,
            'reviews': reviews,
            'linked': {
                'oracle_id': panel.linked,
                'sha256': digest(REPLY),
                'document': deepcopy(REPLY),
                'reviewer': 'linked reviewer',
                'evidence': 'Same two draws',
            },
            'scope': store(root, 'scope.json', {'context': [], 'audit': list(index)}),
        },
    )


def test_no_grandfathering_or_whole_card_credit_from_schema_admission(tmp_path):
    panel, index, ledger = complete(tmp_path)
    ledger['reviews']['b']['decisions']['b-fact']['status'] = 'gap'
    ledger['reviews']['c']['extras'] = ['extra draw']
    actual = references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))
    assert actual['held'] == ['b', 'c']
    assert actual['certified'] == ['d']
    assert actual['reviews']['b']['wire'] == 'valid'
    assert actual['reviews']['c']['extras'] == ['extra draw']
    assert actual['counts']['subjects'] == 3


@pytest.mark.parametrize(
    ('damage', 'reason'),
    [
        (lambda d: d['reviews'].pop('b'), 'every subject'),
        (lambda d: d['reviews']['b'].pop('extras'), 'extras'),
        (lambda d: d['reviews']['c'].update(reviewer='original reader'), 'crossed independent'),
        (lambda d: d['reviews']['c']['decisions'].pop('c-counterexample'), 'crossed independent'),
        (lambda d: d['reviews']['b']['decisions']['b-fact'].update(status='context'), 'reclassify'),
        (lambda d: d['reviews']['b'].update(oracle_id='C'), 'crossed independent'),
        (lambda d: d['documents']['c']['abilities'][0]['effects'][0].update(quantity=1), 'digest mismatch'),
        (lambda d: d['linked'].update(oracle_id='B'), 'linked definition'),
        (lambda d: d['linked']['document'].update(abilities=[]), 'digest mismatch'),
        (lambda d: d.pop('linked'), 'linked'),
        (lambda d: d.pop('scope'), 'scope'),
    ],
)
def test_stale_or_incomplete_recertification_fails_closed(tmp_path, damage, reason):
    panel, index, ledger = complete(tmp_path)
    damage(ledger)
    with pytest.raises(ValueError, match=reason):
        references(tmp_path, panel, index, store(tmp_path, 'review.json', ledger))


def test_every_reviewed_source_replays_including_held_without_credit(tmp_path, monkeypatch):
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
    from tools.whole_card_behavior import replay

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    panel, _index, ledger = complete(tmp_path)
    ledger['reviews']['b']['decisions']['b-fact']['status'] = 'disputed'
    cards = {k: dict(SOURCE, oracle_id=k.upper()) for k in panel.inputs}
    cards['c']['oracle_text'] = 'Study | You draw two cards — both for you.'
    cards['linked'] = dict(SOURCE, oracle_id=panel.linked)

    # Reuse the source fixture with a complete supporting definition.
    manifest = json.loads((tmp_path / 'inventory.json').read_bytes())
    manifest['linked'] = store(tmp_path, 'linked-card.json', card_input(cards['linked']))
    store(tmp_path, 'inventory.json', manifest)
    panel = inventory(tmp_path)
    ledger['inventory'] = panel.digest
    campaign = json.loads((tmp_path / 'campaign.json').read_bytes())
    store(tmp_path, 'campaign.json', dict(campaign, inventory=panel.digest))
    kwargs = {
        'catalogs': [store(tmp_path, 'cards.json', cards)],
        'linked_document': store(tmp_path, 'support.json', REPLY),
        'review': store(tmp_path, 'review.json', ledger),
    }
    result = replay(tmp_path, panel, **kwargs)
    assert set(result.certified) == {'c', 'd'}
    assert result.held == {'b': 'B'}
    assert result.held_frames['b'].record is not None
    assert result.held_frames['b'].faces[0].traversal is not None
    assert result.report()['held_frames']['b']['oracle_id'] == 'B'
    assert result.linked.record is not None
    kwargs['linked_document'] = store(tmp_path, 'other.json', dict(REPLY, abilities=[]))
    with pytest.raises(ValueError, match='linked'):
        replay(tmp_path, panel, **kwargs)
