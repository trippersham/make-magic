"""A typed selection must survive the walk all the way to the right listener."""

from pathlib import Path

import pytest

from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.tests.test_conditional_edges import ENTER, Recorded, branch, card, end, hydrate


@pytest.mark.parametrize('destination', ['hand', None, 'battlefield'])
def test_return_has_one_selected_object_and_preserves_its_origin(tmp_path: Path, destination: str | None):
    cards = [
        card('Source', 'Artifact', '{T}: Return target artifact card from your graveyard.'),
        card('Bot', 'Artifact Creature', 'When this creature enters from a graveyard, you gain 1 life.'),
        card('Cat', 'Creature', 'When this creature enters from a graveyard, you gain 1 life.'),
        card('Listener', 'Creature', 'Whenever an artifact enters from a graveyard, draw a card.'),
    ]
    out = end(
        'recursion-from-graveyard',
        'deck',
        't:artifact',
        origin='graveyard',
    )
    if destination:
        out['destination'] = destination
    entry = branch('gain', end(ENTER, 'self', origin='graveyard'), end('lifegain', 'player'))
    author = Recorded(
        Source=[branch('return', None, out, cost={'tap': True})],
        Bot=[entry],
        Cat=[entry],
        Listener=[branch('listen', end('artifact-enters', 'any', origin='graveyard'), end('draw-a-card', 'player'))],
    )
    hydrate(tmp_path, cards, author)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    actual = {(p.target.card, p.subject) for p in graph.paths if p.source.branch == 'return'}
    assert actual == ({('Bot', 'Bot'), ('Listener', 'Bot')} if destination == 'battlefield' else set())


def test_grant_supplies_only_eligible_entries_and_conditional_alternatives(tmp_path: Path):
    cards = [
        card('Grantor', 'Creature', 'Other nontoken creatures you control have fabricate 2.'),
        card('Host', 'Creature', ''),
        card('Rock', 'Artifact', ''),
        card('Listener', 'Enchantment', 'Whenever an artifact enters, draw a card.'),
    ]
    grant = end(
        'ability-granted',
        'deck',
        't:creature',
        token=False,
        granted_keyword='fabricate',
        grant_amount=2,
        guards=[{'bind': {'object': {'ne': '$source'}}}],
    )
    hydrate(
        tmp_path,
        cards,
        Recorded(
            Grantor=[branch('grant', None, grant)],
            Listener=[branch('listen', end('artifact-enters', 'any'), end('draw-a-card', 'player'))],
        ),
    )
    g = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    entries = [p for p in g.paths if p.target.granted_by]
    assert {(p.subject, p.target.mode) for p in entries} == {('Host', 'tokens'), ('Host', 'counters')}
    assert {p.target.granted_by for p in entries} == {(0, 1, 'grant')}
    assert all(p.conditions for p in entries)
    (servo,) = g.tokens
    assert servo.quantity == 2 and servo.type_line == 'Artifact Creature — Servo' and '702.123a' in servo.rules
    (chosen,) = [p for p in entries if p.target.mode == 'tokens']
    assert [p.target.card for p in g.downstream(chosen)] == ['Listener']
    assert not any(p.target.granted_by and p.producer.subject == 'created' for p in g.paths)
    no_grant = identify_engines({'cards': cards[1:]}, store_dir=tmp_path).conditional
    assert not no_grant.tokens


def test_only_a_supported_grant_supplies_the_known_counter_kind(tmp_path: Path):
    """A restriction on +1/+1 counters is known even if the printed grant omits reminder text."""
    cards = [
        card('Giver', 'Enchantment', 'Nontoken creatures you control have fabricate 1.'),
        card('Host', 'Creature', ''),
        card(
            'Scales',
            'Enchantment',
            'If one or more +1/+1 counters would be put on a creature you control, put twice that many instead.',
        ),
    ]
    grant = end('ability-granted', 'deck', 't:creature', token=False, granted_keyword='fabricate', grant_amount=1)
    author = Recorded(
        Giver=[branch('grant', None, grant)],
        Scales=[
            branch(
                'modify',
                end('counter-placed', 'any', 't:creature'),
                end('counter-modified', 'deck', 't:creature'),
                relation='modify',
            )
        ],
    )
    hydrate(tmp_path, cards, author)
    g = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    assert [p.subject for p in g.paths if p.target.card == 'Scales'] == ['Host']
    partial = identify_engines({'cards': [cards[0], {'type_line': 'Creature'}]}, store_dir=tmp_path).conditional
    assert 1 in partial.incomplete
    assert not partial.tokens
