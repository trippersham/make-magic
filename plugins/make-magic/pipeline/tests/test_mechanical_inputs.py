"""Check that the offline comparison sees exactly the inputs used by the app."""

import gzip
import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from tools.verify_mechanics import audit_inputs


def test_replay_joins_every_position_and_ignores_deck_context(tmp_path: Path):
    spell = {
        'name': 'Fire // Ice',
        'type_line': 'Instant',
        'oracle_id': 'split',
        'card_faces': [
            {'name': 'Fire', 'oracle_text': 'Fire deals 2 damage.'},
            {'name': 'Ice', 'oracle_text': 'Tap target permanent.'},
        ],
    }
    native = {'name': 'Wastes', 'oracle_id': 'empty', 'type_line': 'Land', 'oracle_text': ''}
    sources = {'01': spell, '02': native}
    deck = [dict(spell, role='interaction'), native, spell]
    (tmp_path / 'cards.json').write_text(json.dumps(sources))
    (tmp_path / 'inputs.json').write_text(json.dumps({k: card_input(v) for k, v in sources.items()}))

    def check(cards):
        with gzip.open(tmp_path / 'decks.json.gz', 'wt') as f:
            json.dump({'one': {'cards': cards, 'name': 'private'}}, f)
        return audit_inputs(tmp_path / 'cards.json', tmp_path / 'decks.json.gz', tmp_path / 'inputs.json')

    expected = {'one': [['split', 'interaction', 1], ['empty', None, 1], ['split', None, 1]]}
    (tmp_path / 'inputs.decks.json').write_text(json.dumps(expected))
    result = check(deck)
    with pytest.raises(ValueError, match='membership'):
        check([deck[1], deck[0], deck[2]])
    with pytest.raises(ValueError, match='membership'):
        check([deck[0], deck[1], dict(deck[2], quantity=2)])
    assert result.positions == 3 and result.decks == 1 and result.sources == 2
    assert result.lines == 2 and result.native == ('02',)
    with pytest.raises(ValueError, match='unused'):
        check(deck[:1])
    with pytest.raises(ValueError, match=r'one.*0.*changed'):
        check([dict(spell, card_faces=spell['card_faces'][::-1]), native])
    with pytest.raises(ValueError, match='duplicate'):
        (tmp_path / 'cards.json').write_text(json.dumps({**sources, '03': native}))
        check(deck)
    with pytest.raises(ValueError, match='duplicate'):
        (tmp_path / 'cards.json').write_text('{"01":{}, "01":{}}')
        check(deck)
    with pytest.raises(ValueError, match='expected'):
        (tmp_path / 'cards.json').write_text(json.dumps({'01': spell}))
        check(deck)
