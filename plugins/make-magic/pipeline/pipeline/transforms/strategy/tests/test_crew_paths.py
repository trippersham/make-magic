"""Check Crew through offline admission and the conditional graph."""

from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def test_crew_supports_only_the_same_vehicles_attack(tmp_path):
    plow = card(
        'Colossal Plow',
        'Artifact — Vehicle',
        'Whenever this Vehicle attacks, add {W}{W}{W} and you gain 3 life. '
        "Until end of turn, you don't lose this mana as steps and phases end.\nCrew 6",
        power='6',
    )
    attack = action(end('mana-produced', 'self'), kind='triggered', trigger=end('creature-attacks', 'self'))
    attack['effects'][0]['symbol'] = 'W'
    attack['effects'].append({'output': end('lifegain', 'player')})
    crew = {'line': 2, 'keyword': {'name': 'crew', 'value': 6}}
    graph = read(tmp_path, [plow, plow], Author(**{'Colossal Plow': [attack, crew]}))
    assert not graph.incomplete
    assert len(graph.paths) == 4
    for pos in (0, 1):
        paths = [p for p in graph.paths if p.source.position == pos]
        assert {p.target.output.event for p in paths if p.target.output} == {'mana-produced', 'lifegain'}
        for path in paths:
            assert path.event == 'creature-attacks' and path.position == path.target.position == pos
            assert path.support and path.support.keyword_rule == 'crew'
            assert path.support.position == pos and path.support.line == 2 and path.support.evidence == 'Crew 6'
            assert path.support.output and path.support.output.granted_type == 'Creature'
            assert path.support.cost and path.support.cost.crew_power == 6
            assert any('Crew 6' in condition for condition in path.conditions)
            assert any('until end of turn' in condition for condition in path.conditions)


def test_crew_changes_only_the_attacking_vehicle(tmp_path):
    cards = [
        card('Cart', 'Artifact — Vehicle', 'Crew 2', power='4'),
        card('Rock', 'Artifact', 'Crew 2', power='4'),
        card(
            'Boat', 'Artifact — Vehicle', '{1}: This Vehicle becomes an artifact creature until end of turn.', power='4'
        ),
        card('Raft', 'Artifact — Vehicle', 'Crew 2', power='*'),
        card(
            'Watcher',
            'Enchantment',
            'Whenever an artifact creature with power 4 or greater you control attacks, draw a card.',
        ),
        card('Entry', 'Artifact', 'Whenever a creature you control enters, draw a card.'),
        card('Elf', 'Artifact', 'Whenever an Elf you control attacks, draw a card.'),
        card('Tap', 'Artifact', 'Whenever an artifact you control becomes tapped, draw a card.'),
    ]
    crew = {'line': 1, 'keyword': {'name': 'crew', 'value': 2}}
    grant = end('type-granted', 'self', granted_type='Creature')
    draw = end('draw-a-card', 'player')
    graph = read(
        tmp_path,
        cards,
        Author(
            Cart=[crew],
            Rock=[crew],
            Raft=[crew],
            Boat=[action(grant, cost={'mana': '{1}'})],
            Watcher=[action(draw, trigger=end('creature-attacks', 'any', 't:artifact t:creature pow>=4'))],
            Entry=[action(draw, trigger=end('creature-enters-battlefield', 'any'))],
            Elf=[action(draw, trigger=end('creature-attacks', 'any', 't:elf'))],
            Tap=[action(draw, trigger=end('became-tapped', 'any', 't:artifact'))],
        ),
    )
    assert not graph.incomplete
    assert [(p.subject, p.event, p.target.card) for p in graph.paths] == [('Cart', 'creature-attacks', 'Watcher')]
    assert [(p.subject, p.target.card) for p in graph.unresolved] == [('Raft', 'Watcher')]
    assert cards[0]['type_line'] == 'Artifact — Vehicle'
