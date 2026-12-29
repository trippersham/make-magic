"""The approved mutation must change the intended witness, even on an unchanged Event list."""

import json
import os
from copy import deepcopy

import pytest

from pipeline.transforms.strategy.tests.test_wc_current import setup_study, store
from tools.whole_card import main


def prepare(root, monkeypatch, change=None):
    args = setup_study(root, monkeypatch, change)
    folder = root / 'controls'
    manifest = json.loads((folder / (os.environ['MAKE_MAGIC_CONTROLS_SHA256'] + '.json')).read_bytes())
    expected = manifest['challenges']['a/test']
    expected['original'] = {'original': True, 'alternate': False}
    expected['changed'] = {'original': True, 'alternate': True}
    # Bind the expected answers to the question set independently of the supplied observations.
    campaign = json.loads((root / 'campaign.json').read_bytes())
    campaign['contrasts'] = store(root, 'questions-control.json', manifest['challenges'])
    manifest['study'] = store(root, 'campaign.json', campaign)
    del expected['original'], expected['changed']
    pin = store(folder, 'proof-index.json', manifest)
    (folder / pin['path']).rename(folder / (pin['sha256'] + '.json'))
    monkeypatch.setenv('MAKE_MAGIC_CONTROLS_SHA256', pin['sha256'])
    return [*args, '--all']


def test_reviewed_behavior_proves_the_intended_change(tmp_path, monkeypatch, capsys):
    main(prepare(tmp_path, monkeypatch))
    report = json.loads(capsys.readouterr().out)
    assert report['detected'] == report['restored'] == ['a/test']
    assert report['verified_contrasts'] == ['a/test']


@pytest.mark.parametrize(
    'wrong',
    [
        {'original': False, 'alternate': False},  # Lost sibling instead of broadened eligibility
        {'original': True, 'alternate': None},  # Lost the ability to answer
        {'original': True, 'alternate': 1},  # bool and int are distinct evidence
    ],
)
def test_any_difference_is_insufficient(tmp_path, monkeypatch, wrong):
    def broken_consumer(_, row):
        row['changed']['evidence'] = wrong

    with pytest.raises(ValueError, match='contrast'):
        main(prepare(tmp_path, monkeypatch, broken_consumer))


def test_broken_positive_and_its_identical_restoration_are_not_a_control(tmp_path, monkeypatch):
    def broken_consumer(_, row):
        row['original']['evidence']['original'] = None
        row['restored'] = deepcopy(row['original'])

    with pytest.raises(ValueError, match='contrast'):
        main(prepare(tmp_path, monkeypatch, broken_consumer))


def test_missed_question_cannot_silently_revert_to_legacy_calibration(tmp_path, monkeypatch):
    args = prepare(tmp_path, monkeypatch)
    (tmp_path / 'questions-control.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='digest'):
        main(args)
