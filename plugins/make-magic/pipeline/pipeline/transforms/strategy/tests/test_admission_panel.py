"""Replay frozen public card replies against independent checks for affected lines."""

import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.tests.instruction_replay import verify_instruction_prompt

PANEL = json.loads((Path(__file__).parent / 'fixtures/semantic/admission-v7.json').read_bytes())

# Only the listed source and output are under test. Other abilities can be partial.
MANA = {
    'Cabal Ritual': (1, 'spell', 'B'),
    'Pentad Prism': (2, 'activated', 'any-color'),
    'Coal Stoker': (1, 'triggered', 'R'),
    'Colossal Plow': (1, 'triggered', 'W'),
    'Mana Geyser': (1, 'spell', 'R'),
    'Electro, Assaulting Battery': (3, 'triggered', 'R'),
    'Black Market': (2, 'triggered', 'B'),
    'Rousing Refrain': (1, 'spell', 'R'),
    'Dark Ritual': (1, 'spell', 'B'),
    'Nissa, Resurgent Animist': (1, 'triggered', 'any-color'),
    'Explosive Welcome': (1, 'spell', 'R'),
    'Rite of Flame': (1, 'spell', 'R'),
    'Bone Miser': (2, 'triggered', 'B'),
    'Lotus Cobra': (1, 'triggered', 'any-color'),
    "Jeska's Will": (2, 'spell', 'R'),
    'Chandra, Torch of Defiance': (2, 'loyalty', 'R'),
    'Braid of Fire': (1, 'upkeep-payment', 'R'),
    'Crystalline Crawler': (2, 'activated', 'any-color'),
    'Xenagos, the Reveler': (1, 'loyalty', 'R G'),
    'Mana Drain': (1, 'delayed', 'C'),
    'Relic of Legends': (2, 'activated', 'any-color'),
    'Chandra, Dressed to Kill': (1, 'loyalty', 'R'),
    'Simian Spirit Guide': (1, 'activated', 'R'),
    'Neheb, the Eternal': (2, 'triggered', 'R'),
}
FIREBENDING = {
    'Rough Rhino Cavalry': 2,
    'Ozai, the Phoenix King': 4,
    'Zuko, Exiled Prince': 3,
    'Azula, On the Hunt': 2,
    'Zhao, Ruthless Admiral': 2,
    'Zuko, Seeking Honor': 1,
}


class Provider:
    def __init__(self):
        self.calls = 0

    def synthesize(self, prompt):
        self.calls += 1
        name = json.loads(prompt.splitlines()[-1])['name']
        row = PANEL[name]
        verify_instruction_prompt(prompt, panel_card(name), v7=row['prompt_sha256'])
        return json.dumps(row['reply'])


def panel_card(name: str) -> dict:
    card = dict(PANEL[name]['source'], name=name, selected_face=name.split(' // ')[0])
    card['oracle_text'] = '\n'.join(card.pop('lines'))
    return card


def test_replay_rejects_changed_text_for_the_same_card(tmp_path: Path):
    """A name and Oracle ID alone cannot authorize reuse of an old response."""
    card = panel_card(next(iter(PANEL)))
    card['oracle_text'] += '\nDraw a card.'
    with pytest.raises(AssertionError, match='v7'):
        materialize_card_edges([card], backend=Provider(), model_id='panel', store_dir=tmp_path)


def test_admission_through_graph_and_cache(tmp_path):
    cards = [panel_card(name) for name in PANEL]
    backend = Provider()
    for _ in range(2):
        materialize_card_edges(cards, backend=backend, model_id='panel', store_dir=tmp_path)
    assert backend.calls == len(cards) == 38
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional

    def outputs(name, line):
        return [
            a
            for a in graph.abilities
            if a.card == name and a.line == line and a.holder is None and a.granted_by is None
        ]

    assert len(MANA) + len(FIREBENDING) == 30
    for name, (line, kind, symbols) in MANA.items():
        results = [a for a in outputs(name, line) if a.production]
        assert {a.production.symbol for a in results if a.production} == set(symbols.split()), name
        assert all(a.kind == kind and a.is_mana_ability is (kind == 'activated') for a in results), name
    for name, value in FIREBENDING.items():
        [a] = outputs(name, 1)
        assert a.production and a.production.symbol == 'R' and a.quantity == value
        assert a.keyword_rule == 'firebending' and a.is_mana_ability is False
        assert [p.source.position for p in graph.paths if p.target == a] == [a.position]
    for name in ['Roxanne, Starfall Savant', 'Lavaleaper']:
        [a] = outputs(name, 2)
        assert a.is_mana_ability and a.production and a.production.symbol == 'produced-type'
    assert {p.source.card for p in graph.paths if p.target.card == 'Rings of Brighthearth'} >= {
        'Chandra, Torch of Defiance',
        'Xenagos, the Reveler',
    }
    assert not any(p.source.is_mana_ability for p in graph.paths if p.target.card == 'Rings of Brighthearth')
    # This captured reply models the optional land sacrifice as an effect.
    # CR 118.12a requires a payment. Keep the omission visible until corrected.
    gitrog = 'The Gitrog Monster'
    assert next(i for i, card in enumerate(cards) if card['name'] == gitrog) in graph.incomplete
    assert any(
        a.output and a.output.event == 'permanent-sacrificed' and a.output.fragment == 't:land'
        for a in outputs(gitrog, 2)
    )
    assert any(a.output and a.output.event == 'draw-a-card' for a in outputs('The Gitrog Monster', 4))
    assert any(a.tapped for a in outputs('Evolving Wilds', 1))
    for name, amount in [('Cayth, Famed Mechanist', 1), ('Marionette Master', 3)]:
        assert {(a.mode, a.quantity) for a in outputs(name, 1) if a.keyword_rule == 'fabricate'} == {
            ('counters', amount),
            ('tokens', amount),
        }
    assert any(a.rule == 'populate' for a in outputs('Promise of Aclazotz', 1))
