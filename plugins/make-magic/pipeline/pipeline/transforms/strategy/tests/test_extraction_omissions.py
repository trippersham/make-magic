"""A missing line can never count as intentionally ignored or supply a dependency."""

import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy.card_rules import Extraction
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, card, end, hydrate

DRAW = end('draw-a-card', 'player')


def test_saved_tyrant_response_keeps_independent_branches_and_reports_gap(tmp_path: Path):
    """Unedited response omitted the first line. The author is invoked once across two decks."""
    tyrant = card(
        'Vaultborn Tyrant',
        'Creature — Dinosaur',
        'Trample\nWhenever this creature or another creature you control with power 4 or greater enters, '
        'you gain 3 life and draw a card.\n'
        "When this creature dies, if it's not a token, create a token that's a copy of it, "
        "except it's an artifact in addition to its other types.",
        keywords=['Trample'],
    )
    response = Path(__file__).with_name('fixtures').joinpath('vaultborn-tyrant-response.json').read_text()
    original = Extraction.model_validate_json(response)

    class Replay(Recorded):
        def synthesize(self, prompt: str) -> str:
            self.calls.append(json.loads(prompt.splitlines()[-1])['name'])
            return response

    author = Replay()
    cards = [tyrant, card('Forest', 'Basic Land — Forest')]
    records = hydrate(tmp_path, cards, author)
    assert hydrate(tmp_path, cards[::-1], author) == records
    assert author.calls == ['Vaultborn Tyrant']
    result = load_store(tmp_path).cards[tyrant['oracle_id']].extraction
    assert result.branches == original.branches and len(result.branches) == 5
    assert result.unsupported == [1] and result.ignored == []
    report = identify_engines({'cards': cards}, store_dir=tmp_path)
    assert report.dark_cards == ['Vaultborn Tyrant']
    assert report.conditional.incomplete == (0,)
    assert {p.target.branch for p in report.conditional.paths} == {'self-draw', 'self-gain'}
    assert any(a.rule == 'copy' and a.trigger and a.trigger.token is False for a in report.conditional.abilities)

    def death(**facts):
        return identify_engines({'cards': cards, 'death': {'victim': 0, **facts}}, store_dir=tmp_path).conditional

    assert death().tokens[0].original is None
    assert not death(actor='opponent').tokens
    copied = death(actor='you')
    (token,) = copied.tokens
    assert token.original == 0
    assert {
        p.target.output.event
        for p in copied.paths
        if p.source.key == token.maker and p.target.holder == token.maker and p.target.output
    } == {'lifegain', 'draw-a-card'}


@pytest.mark.parametrize(
    'link', [{'mode': 'draw', 'ability_line': 1}, {'mode': 'draw'}, {}, {'mode': 'draw', 'ability_line': 2}]
)
def test_missing_header_cannot_supply_its_modes(tmp_path: Path, link: dict):
    source = card('Modes', 'Creature', '{T}: Choose one —\n• Draw a card.\n• Proliferate.\nDraw a card.')
    author = Recorded(
        Modes=[
            branch('first', None, DRAW, 2, **link),
            branch('second', None, end('proliferate', 'player'), 3, ability_line=1, mode='grow'),
            branch('independent', None, DRAW, 4),
        ]
    )
    record = hydrate(tmp_path, [source], author)['Modes']
    assert record.extraction.unsupported == [1]
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert [a.branch for a in graph.abilities] == ['independent']
    assert graph.incomplete == (0,)


def test_ignored_header_cannot_release_unlinked_modes(tmp_path: Path):
    source = card('Modes', 'Creature', '{T}: Choose one —\n• Draw a card.\n• Proliferate.\nDraw a card.')

    class Ignored(Recorded):
        def synthesize(self, prompt: str) -> str:
            return json.dumps({**json.loads(super().synthesize(prompt)), 'ignored': [1]})

    author = Ignored(
        Modes=[
            branch('first', None, DRAW, 2),
            branch('second', None, end('proliferate', 'player'), 3),
            branch('independent', None, DRAW, 4),
        ]
    )
    hydrate(tmp_path, [source], author)
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert [a.branch for a in graph.abilities] == ['independent']
    assert graph.incomplete == (0,)


def test_empty_answer_is_still_an_error(tmp_path: Path):
    with pytest.raises(ValueError, match='unaccounted'):
        hydrate(tmp_path, [card('Empty', 'Instant', 'Draw a card.')], Recorded(Empty=[]))
    assert load_store(tmp_path).is_empty


def test_forced_omission_cannot_displace_current_evidence(tmp_path: Path):
    source = card('Current', 'Instant', 'Draw a card.\nYou gain 1 life.')
    draw = branch('draw', None, DRAW)
    author = Recorded(Current=[draw, branch('gain', None, end('lifegain', 'player'), 2)])
    before = hydrate(tmp_path, [source], author)
    author.cards['Current'] = [draw]
    with pytest.raises(ValueError, match='unaccounted'):
        hydrate(tmp_path, [source], author, force=True)
    assert load_store(tmp_path).cards == before


def test_missing_line_does_not_mask_a_bad_event(tmp_path: Path):
    source = card('Invalid', 'Instant', 'Draw a card.\nScry 1.')
    with pytest.raises(ValueError, match='Unknown Event'):
        hydrate(tmp_path, [source], Recorded(Invalid=[branch('bad', None, end('fabricated-event', 'player'))]))
    assert load_store(tmp_path).is_empty


def test_explicit_correction_can_clear_a_gap_but_cache_reads_cannot(tmp_path: Path):
    source = card('Sage', 'Creature', 'Flying\nDraw a card.')
    author = Recorded(Sage=[branch('draw', None, DRAW, 2)])
    partial = hydrate(tmp_path, [source], author)['Sage']
    assert partial.extraction.unsupported == [1]

    class Corrected(Recorded):
        def synthesize(self, prompt: str) -> str:
            return json.dumps({**json.loads(super().synthesize(prompt)), 'ignored': [1]})

    corrected = Corrected(**author.cards)
    hydrate(tmp_path, [source], corrected, force=True)
    record = hydrate(tmp_path, [source], corrected)['Sage']
    assert corrected.calls == ['Sage']
    assert record.extraction.ignored == [1] and not record.extraction.unsupported
    assert not identify_engines({'cards': [source]}, store_dir=tmp_path).conditional.incomplete

    # A stored record with missing accounting is corrupt. Recovery only applies
    # to a fresh author's response, never to a read from disk.
    (path,) = (tmp_path / 'cards').glob('*.json')
    data = json.loads(path.read_bytes())
    data['extraction']['ignored'] = []
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='unaccounted'):
        identify_engines({'cards': [source]}, store_dir=tmp_path)
    with pytest.raises(ValueError, match='unaccounted'):
        hydrate(tmp_path, [source], corrected)
    assert corrected.calls == ['Sage']


def test_omitted_mode_does_not_hide_a_supported_sibling(tmp_path: Path):
    source = card('Modes', 'Creature', '{T}: Choose one —\n• Draw a card.\n• Proliferate.')
    author = Recorded(
        Modes=[
            branch('tap', None, end('became-tapped', 'self'), cost={'tap': True}),
            branch('grow', None, end('proliferate', 'player'), 3, mode='grow', ability_line=1, cost={'tap': True}),
        ]
    )
    record = hydrate(tmp_path, [source], author)['Modes']
    assert record.extraction.unsupported == [2]
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert [a.branch for a in graph.abilities] == ['tap', 'grow']
    assert graph.incomplete == (0,)
