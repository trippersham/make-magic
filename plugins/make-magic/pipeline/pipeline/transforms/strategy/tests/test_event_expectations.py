"""Read independent Event examples through admission, persistence and the conditional graph."""

from pathlib import Path

import pytest

from pipeline.transforms.strategy.tests.event_expectations import (
    CASES,
    OBSERVER,
    SCOUT,
    SOURCE,
    SPELL,
    Case,
    Observation,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def probes(case: Case) -> list[Observation]:
    """Include a conflicting controller unless that controller also has an explicit expectation."""
    result = list(case.observations)
    for observation in case.observations:
        port = observation.port
        if not observation.positions or port['actor'] == 'either':
            continue
        opposite = {**port, 'actor': 'you' if port['actor'] == 'opponent' else 'opponent'}
        if not any(item.port == opposite for item in result):
            result.append(Observation(opposite, ()))
    return result


def deck(case: Case, checks: list[Observation]):
    """Give each synthetic listener its own numbered line and the same unrelated payoff."""
    lines = []
    listeners = []
    for number, check in enumerate(checks, 1):
        port = check.port
        lines.append(f'Whenever {port["event"]} occurs for {port["actor"]} on test {number}, scry 1.')
        listeners.append(action(end('scry', 'player'), line=number, trigger=port, kind='triggered', targets=False))
    cards = [
        card('Source', case.type_line, case.text, power='1', toughness='1'),
        card('Scout', 'Creature — Scout', power='2', toughness='2'),
        card('Grove', 'Basic Land — Forest'),
        card('Tool', 'Artifact — Equipment'),
        card('Spell', 'Instant'),
        card('Observer', 'Creature — Warrior', '\n'.join(lines), power='3', toughness='3'),
    ]
    cards[SCOUT]['cmc'] = 2
    cards[SPELL]['cmc'] = 4
    answers = {'Source': [case.instruction], 'Scout': [], 'Grove': [], 'Tool': [], 'Spell': [], 'Observer': listeners}
    if case.name == 'creature-evolved':
        # Either strict comparison suffices against the 1/1 holder. Equality fails both.
        cards[SCOUT]['toughness'] = '1'
        cards[OBSERVER]['power'] = '1'
        cards.append(card('Equal', 'Creature', power='1', toughness='1'))
        answers['Equal'] = []
    if case.name in ('became-target', 'ability-countered'):
        # Give one possible targeting spell and one possible targeting ability distinct sources.
        cards[SPELL]['oracle_text'] = 'Tap target creature.'
        cards[SCOUT]['oracle_text'] = '{1}: Tap target creature.'
        tap = end('became-tapped', 'deck', 't:creature', 'either')
        answers['Spell'] = [action(tap, kind='spell')]
        answers['Scout'] = [action(tap, kind='activated', cost={'mana': '{1}'}, targets=True, moves_library=False)]
        if case.name == 'became-target':
            for key in ('Spell', 'Scout'):
                answers[key][0]['targets'] = True
                answers[key][0]['effects'].append(
                    {'output': end('became-target', 'deck', 't:creature', 'opponent', origin='battlefield')}
                )
    return cards, Author(**answers)


def matches(endpoint, port: dict) -> bool:
    """Compare supplied fields only. A reader can add facts to an endpoint."""
    if endpoint is None:
        return False
    # A nested guard is a typed model. Compare the saved data on both sides.
    actual = endpoint.model_dump(exclude_defaults=True)
    return all(actual.get(key, getattr(endpoint, key)) == value for key, value in port.items())


def check_source(case: Case, graph):
    """Reject a lost receipt even if native actions or a token could cover the same Event."""
    source = [b for b in graph.abilities if b.position == SOURCE and b.holder is None and b.line == 1]
    assert source, case.text
    assert all(b.action_id is not None for b in source)
    assert len({b.action_id for b in source}) == 1, 'One instruction must keep one action'
    for effect in case.instruction.get('effects', []):
        matches_effect = [b for b in source if matches(b.output, effect['output'])]
        assert matches_effect, effect
        if 'quantity' in effect:
            assert any(b.quantity == effect['quantity'] for b in matches_effect), effect
    if 'cost' in case.instruction:
        assert len({b.payment_id for b in source}) == 1 and source[0].payment_id is not None
        assert all(b.cost is not None for b in source)
        assert any(matches(b.cost, case.instruction['cost']) for b in source)
    if case.incoming:
        received = [
            b for b in source if matches(b.trigger, case.incoming) and b.output and b.output.event == case.result
        ]
        assert received, (case.incoming, case.result)
        # An external input has no supplying action here. For the others compare exact positions.
        assert not any(p.target in received for p in graph.unresolved)
        assert {p.position for p in graph.paths if p.target in received} == set(case.suppliers)
    if case.name in (
        'case-solved',
        'citys-blessing',
        'creature-evolved',
        'creature-exploited',
        'would-draw',
        'became-target',
    ):
        gated = [b for b in source if b.output and b.output.event == (case.result or case.name)]
        assert gated and all(b.conditions or b.cost for b in gated), 'Missing rule prerequisite'


@pytest.mark.parametrize('case', CASES, ids=lambda case: case.name)
def test_event_expectations(tmp_path: Path, case: Case):
    """Assert each listener has exactly the stated witnesses from this instruction."""
    checks = probes(case)
    cards, author = deck(case, checks)
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete, (case.rule, graph.incomplete)
    check_source(case, graph)
    errors = []
    for line, check in enumerate(checks, 1):
        receivers = [
            b for b in graph.abilities if b.position == OBSERVER and b.line == line and matches(b.trigger, check.port)
        ]
        assert len(receivers) == 1, ('Missing or ambiguous listener', line, check.port)
        witnesses = [
            p
            for p in graph.paths
            if p.source.position == SOURCE
            and p.source.holder is None
            and p.source.line == 1
            and p.target.key == receivers[0].key
            and p.event == check.port['event']
        ]
        unknown = [
            p.subject
            for p in graph.unresolved
            if p.source.position == SOURCE and p.source.line == 1 and p.target.key == receivers[0].key
        ]
        actual = [p.position for p in witnesses]
        if set(actual) != set(check.positions) or unknown:
            errors.append((check.port, 'expected', check.positions, 'found', actual, 'unresolved', unknown))
        for path in witnesses:
            assert matches(path.listener, check.port)
            if check.conditional:
                assert set(path.conditions) - set(case.instruction.get('conditions', ())), check.port
            assert set(case.instruction.get('conditions', ())) <= set(path.conditions)
            if case.name == 'became-target':
                # Ward counters only the opponent's targeting action on the unpaid route.
                assert case.incoming and matches(path.source.trigger, case.incoming)
                assert any('{2}' in condition for condition in path.source.conditions)
                if path.event == 'card-enters-graveyard':
                    assert any('spell' in condition.lower() for condition in path.source.conditions)
            if check.prerequisite:
                assert check.prerequisite in path.conditions
    assert not errors, '\n'.join([case.rule, *(str(error) for error in errors)])
