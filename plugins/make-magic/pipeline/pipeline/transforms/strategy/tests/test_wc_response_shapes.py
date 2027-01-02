"""A stack response names the original action. Only a redirect also names the new target."""

import json
import os
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_ability_selection import PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_directed_response import CHANGE as REDIRECT
from pipeline.transforms.strategy.tests.test_response_contract import BOTH, CHANGE, CHOOSE, PROTECT
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, PRICE, effect, spell

type Row = dict[str, Any]

STACK = {'kind': 'spell', 'zone': 'stack', 'fragment': '', 'controller': 'either', 'guards': []}
ABILITY = {'kind': 'ability', 'fragment': '', 'controller': 'either', 'guards': []}
EITHER = {'one_of': [STACK, ABILITY]}
CHANGE_RULE = {
    'operation': 'change',
    'kind': 'either',
    'clause': CHOOSE,
    'action': ref('selected'),
    'single_only': False,
}
DIRECTED = dict(CHANGE_RULE, operation='redirect', clause=REDIRECT, destination=ref('self'))
COUNTER = {
    'operation': 'counter',
    'kind': 'spell',
    'clause': PROTECT,
    'action': ref('selected'),
    'controlled': '',
    'protects_you': False,
}
MIXED = dict(COUNTER, kind='either', clause=BOTH, controlled='t:creature', protects_you=True)
PLAYER_ONLY = {
    'operation': 'counter',
    'kind': 'ability',
    'clause': 'Counter target ability that targets you.',
    'action': ref('selected'),
    'protects_you': True,
}
SOURCE = card('Spellskite', 'Artifact Creature', '{U/P}: ' + REDIRECT)


def responding(rule: Row, *, activated: bool = False, **outer: Any) -> Row:
    """Keep the selection independent of the rule's supplier reference."""
    eligible = {'either': EITHER, 'spell': STACK, 'ability': ABILITY}[rule['kind']]
    slot = named('selected', targeting=True, eligible=eligible)
    result = effect(response=rule, **outer)
    if activated or rule['operation'] == 'redirect':
        return dict(
            ACTION,
            kind='activated',
            cost=dict(PRICE, mana='{U/P}'),
            participants=[slot],
            effects=[result],
        )
    return spell([slot], result)


def check_wire() -> None:
    schema = Extraction.model_json_schema()

    def reject(rule: Row, **outer: Any) -> None:
        data = dict(EMPTY, abilities=[responding(rule, **outer)])
        wire = json.dumps(data)
        with pytest.raises(GenerationError):
            checked_document(wire.encode(), schema)
        with pytest.raises(ValidationError):
            Extraction.model_validate_json(wire)
        with pytest.raises(ValidationError):
            Extraction.model_validate(data)

    for valid in (DIRECTED, CHANGE_RULE, COUNTER, MIXED, PLAYER_ONLY):
        data = dict(EMPTY, abilities=[responding(valid)])
        wire = checked_document(json.dumps(data).encode(), schema)
        doc = Extraction.model_validate_json(wire)
        assert doc == Extraction.model_validate(data)
        assert doc.model_dump(mode='json') == json.loads(doc.model_dump_json()) == data
        reject(valid, action=ref('selected'))
        reject(valid, replacement=None)
        reject(valid, replacement=ref('self'))
        reject(dict(valid, replacement=ref('self')))
        reject({k: v for k, v in valid.items() if k != 'action'})

    reject({k: v for k, v in DIRECTED.items() if k != 'destination'})
    reject(dict(DIRECTED, destination=None))
    reject(dict(DIRECTED, operation='change'))
    reject(dict(DIRECTED, destination=ref('self', via='controller')))
    reject(dict(CHANGE_RULE, destination=None))
    for rule in (CHANGE_RULE, DIRECTED):
        reject(dict(rule, controlled=None))
        reject(dict(rule, protects_you=False))
    for rule in (COUNTER, MIXED, PLAYER_ONLY):
        reject(dict(rule, destination=ref('self')))
        reject(dict(rule, destination=None))
        reject(dict(rule, single_only=False))
        reject(dict(rule, single_only=True))
    reject(dict(PLAYER_ONLY, controlled=None))
    reject(dict(PLAYER_ONLY, protects_you=False))
    reject(dict(PLAYER_ONLY, protects_you=1))
    reject(dict(COUNTER, controlled=None))
    old = dict(COUNTER, single_only=False)
    del old['action']
    reject(old, action=ref('selected'), replacement=ref('self'))
    reject(old, action=ref('selected'), replacement=None)
    old_change = dict(CHANGE_RULE, controlled=None, protects_you=False, clause=REDIRECT)
    del old_change['action']
    reject(old_change, action=ref('selected'), replacement=None)


def check_guidance():
    from pipeline.transforms.strategy.ability_events import GrantResult
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input

    prompt = ability_prompt(card_input(SOURCE))
    assert 'self in\n  replacement' not in prompt
    assert 'response.destination' in prompt and 'response.action' in prompt
    assert 'only supported standalone rules' not in prompt
    examples = GrantResult.model_fields['grant'].examples
    assert examples
    for item in examples:
        assert json.dumps(item, separators=(',', ':')) in prompt


def check_bindings() -> None:
    """A missing supplier or unsupported destination cannot become an open target choice."""
    for rule, code in (
        (dict(DIRECTED, action=ref('absent')), 'reference-unavailable'),
        (dict(DIRECTED, destination=ref('selected')), 'invalid-effect'),
        (dict(DIRECTED, destination=ref('self', 'action')), 'invalid-effect'),
        (dict(CHANGE_RULE, clause=REDIRECT), 'invalid-effect'),
    ):
        doc = packet(responding(rule, activated=True))
        report = compile_card(doc, [SOURCE['oracle_text']], SOURCE, 0)
        assert [d.code for d in report.diagnostics] == [code]
        assert not any(a.response for a in report.abilities)
        (issue,) = report.diagnostics
        if code == 'reference-unavailable':
            assert issue.pointer == '/abilities/0/effects/0/response/action'
        elif rule['operation'] == 'redirect':
            assert issue.pointer == '/abilities/0/effects/0/response/destination'
            assert 'destination' in issue.expected


def check_mixed_targets() -> None:
    """A player projection of a mixed target cannot prove a creature ineligible."""
    hit = named('hit', targeting=True, eligible={'one_of': {'player': PLAYER, 'permanent': PERMANENT}})
    damage = effect(event='damage-dealt', source=ref('self'), recipient=ref('hit'), amount=1)
    draw = dict(
        ACTION,
        kind='activated',
        cost=PRICE,
        participants=[named('reader', targeting=True, eligible=PLAYER)],
        effects=[effect(event='draw-a-card', quantity=1, subject=ref('reader'))],
    )
    graph = deck(
        (SOURCE, packet(responding(DIRECTED))),
        (card('Spark', 'Instant', 'Spark deals 1 damage to any target.'), packet(spell([hit], damage))),
        (card('Study', 'Artifact', '{1}: Target player draws a card.'), packet(draw)),
        (card('Barrier', 'Instant', PLAYER_ONLY['clause']), packet(responding(PLAYER_ONLY))),
    )
    assert not graph.gaps
    (redirect,) = graph.select(Selector(0, 'became-target'))
    (spark,) = graph.select(Selector(1, 'damage-dealt', subject='player'))
    (study,) = graph.select(Selector(2, 'draw-a-card'))
    (counter,) = graph.select(Selector(3, 'ability-countered'))
    view = graph.traverse()
    mixed = view.response(redirect, spark, target='you', replacement=0)
    assert mixed.selected is True and mixed.possible is None
    assert view.response(redirect, study, target='you', replacement=0).possible is False
    assert view.response(counter, study, target='you').possible is True
    assert view.response(counter, study, target='opponent').possible is False
    assert view.response(counter, spark, target='you').possible is False


def check_graph() -> None:
    """Use the same targeted spell to distinguish redirection, free change and restricted protection."""
    body = named('body', targeting=True, eligible=dict(OBJ, zone='battlefield', controller='you'))
    tap = spell([body], effect(event='became-tapped', subject=ref('body')))
    target = named('reader', targeting=True, eligible=PLAYER)
    draw = spell([target], effect(event='draw-a-card', quantity=1, subject=ref('reader')))
    graph = deck(
        (SOURCE, packet(responding(DIRECTED))),
        (card('Choose', 'Instant', CHOOSE), packet(responding(CHANGE_RULE))),
        (card('Shield', 'Instant', BOTH), packet(responding(MIXED))),
        (card('Rebuff the Wicked', 'Instant', PROTECT), packet(responding(COUNTER))),
        (card('Tap', 'Instant', 'Tap target permanent you control.'), packet(tap)),
        (card('Study', 'Instant', 'Target player draws a card.'), packet(draw)),
        (card('First', 'Creature'), packet()),
        (card('Second', 'Artifact'), packet()),
        (card('Deflect', 'Instant', CHANGE), packet(responding(dict(CHANGE_RULE, clause=CHANGE, single_only=True)))),
    )
    assert not graph.gaps, graph.gaps
    (redirect,) = graph.select(Selector(0, 'became-target'))
    (counter,) = graph.select(Selector(2, 'spell-or-ability-countered'))
    (permanent,) = graph.select(Selector(3, 'spell-countered'))
    (aim,) = graph.select(Selector(4, 'became-target'))
    (study,) = graph.select(Selector(5, 'draw-a-card'))
    (change,) = [a for a in graph.abilities if a.position == 1 and a.response]
    (single,) = [a for a in graph.abilities if a.position == 8 and a.response]
    # The redirection destination is on the battlefield, the original
    # activation or trigger must still be on the stack.
    for kind in ('activated', 'triggered'):
        for zone, expected in (('stack', True), ('graveyard', False), (None, None)):
            member = Member('selected', 'ability', 5, 'B', zone=zone, facts={'ability_kind': kind})
            choice = graph.participants(redirect, {'selected': (member,)}, actor='A', stack_identity='acting')
            assert choice.possible is expected
    assert redirect.output and redirect.output.subject == 'self'
    assert redirect.cost and redirect.cost.mana == '{U/P}'
    assert change.output is None and single.response and single.response.single_only
    assert counter.output and counter.output.subject == 'deck' and counter.output.origin == 'stack'
    view = graph.traverse()
    assert view.response(redirect, aim, target=6, replacement=0).possible is True
    assert view.response(redirect, aim, target=6, replacement=7).possible is False
    assert view.response(redirect, aim, target=6).possible is None
    assert view.response(change, aim, target=6, replacement=7).possible is True
    assert view.response(single, aim, target=6, replacement=7).possible is True
    assert view.response(counter, aim, target=6).possible is True
    assert view.response(counter, aim, target=7).possible is False
    assert view.response(permanent, aim, target=7).possible is True
    assert view.response(counter, study, target='you').possible is True
    assert view.response(counter, study, target='opponent').possible is False
    assert view.response(permanent, study, target='you').possible is False
    assert view.response(redirect, study, target='you', replacement=0).possible is False


def check_pending_counters() -> None:
    graph = deck(
        (card('Rebuff the Wicked', 'Instant', PROTECT), packet(responding(COUNTER))),
        (card('Shield', 'Instant', BOTH), packet(responding(MIXED))),
    )
    assert not graph.gaps
    (spell,) = graph.select(Selector(0, 'spell-countered'))
    (either,) = graph.select(Selector(1, 'spell-or-ability-countered'))

    def permitted(edge, kind, **change):
        facts = {'object': 'target', 'actor': 'opponent', 'origin': 'stack', 'kind': kind, 'stack_identity': 'source'}
        proposed = Observation(edge.output.event, facts | change, {'target': graph.cards[1]}, action=edge.source_id)
        return graph.replace_pending(edge, proposed, ()).permitted

    assert permitted(spell, 'spell') is True
    assert permitted(spell, 'ability', ability_kind='activated') is False
    assert permitted(spell, 'spell', counterable=False) is False
    assert permitted(either, 'ability', ability_kind='activated') is True
    assert permitted(either, 'ability', ability_kind='triggered', counterable=False) is False
    assert permitted(spell, 'spell', copy=True) is True
    assert permitted(spell, 'spell') is True


def check_target_continuity() -> None:
    # A second occurrence of the same printing passes the same filters, but
    # it cannot supply a result of this choice.
    creature = named('body', targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:creature'))
    exile = effect(event='card-exiled', subject=ref('body'))
    damage = effect(event='damage-dealt', source=ref('self'), recipient=ref('victim'), amount=1)
    victim = named('victim', targeting=True, eligible=PLAYER)
    graph = deck(
        (card('Rebuff the Wicked', 'Instant', PROTECT), packet(responding(COUNTER))),
        (card('Exile', 'Instant', 'Exile target creature.'), packet(spell([creature], exile))),
        (card('Spark', 'Instant', 'Spark deals 1 damage to target player.'), packet(spell([victim], damage))),
        (card('Bear', 'Creature'), packet()),
    )
    assert not graph.gaps
    for pos, event, slot, chosen, facts in [
        (
            0,
            'spell-countered',
            'selected',
            Member('B', 'spell', 1, 'B', zone='stack'),
            {'kind': 'spell', 'origin': 'stack', 'stack_identity': 'acting'},
        ),
        (
            1,
            'card-exiled',
            'body',
            Member('B', 'object', 3, 'B', zone='battlefield', token=False),
            {'origin': 'battlefield', 'token': False},
        ),
        (
            2,
            'damage-dealt',
            'victim',
            Member('B', 'player'),
            {'dealer': '2', 'dealer_controller': 'you', 'victim_type': 'player', 'amount': 1, 'combat': False},
        ),
    ]:
        (edge,) = graph.select(Selector(pos, event))
        selection = {slot: (chosen,)}
        assert graph.participants(edge, selection, actor='A', stack_identity='acting').possible
        proof = ParticipantEvidence(edge, selection, {}, 'A')
        objects: dict[str, dict] = {}
        if chosen.position is not None:
            objects = {'B': graph.cards[chosen.position], 'C': graph.cards[chosen.position]}
        decisions = []
        for identity in ('B', 'C', 'B'):
            proposed = Observation(
                event,
                dict(facts, object=identity, actor='opponent'),
                objects,
                resolution=objects,
                action=edge.source_id,
                participants=proof,
            )
            decisions.append(graph.replace_pending(edge, proposed, ()).permitted)
        assert decisions == [True, False, True], event


def test_response_shapes() -> None:
    """Exercise the canonical author in a fresh interpreter on the default suite."""
    if CANONICAL:
        check_wire()
        check_bindings()
        check_guidance()
        check_graph()
        check_mixed_targets()
        check_pending_counters()
        check_target_continuity()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_response_shapes()
