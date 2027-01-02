"""Each author has one selection key, including selections on custom tokens."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_events import Outcome
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.joint_selection import SHARED_PERMANENT_TYPE
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_copies import check_retarget
from pipeline.transforms.strategy.tests import test_wc_exchange as trade
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    EMPTY,
    MAKE,
    RESULT,
    SPIRIT,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_library_participants import assign, row
from pipeline.transforms.strategy.tests.test_participant_assignments import A, B, C
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_joint_selection import slots

type Row = dict[str, Any]


ACTION = dict(BASE, payments=[], choices=None)
STATIC = dict(ACTION, kind='static')
PRICE = {
    'mana': '{1}',
    'events': [],
    'loyalty': None,
    **({} if CANONICAL else {'crew_power': None}),
    'additional': None,
}


def effect(template: Row = RESULT, **fields: Any) -> Row:
    """Use an unconditional result in both generations of the requirement contract."""
    data = template | fields
    for key in ('after', 'check'):
        if key not in Outcome.model_fields:
            unused = data.pop(key, [])
            assert unused == []
    return data


def spell(participants: list[Row], result: Row) -> Row:
    return dict(ACTION, kind='spell', additional=None, participants=participants, effects=[result])


def check_wire() -> None:
    """Both packet decoders and the provider must reject every retired key, even beside the new one."""
    schema = ac.Extraction.model_json_schema()
    gate = Draft202012Validator(schema)
    for kind in ('SpellAbility', 'TriggeredAbility', 'ActivatedAbility', 'StaticSelection'):
        node = schema['$defs'][kind]
        assert 'participants' in node['required']
        assert 'targets' not in node['properties']

    def check(action: Row, valid: bool, *, token: bool = False) -> None:
        raw = dict(EMPTY, abilities=[action])
        if token:
            spirit = dict(SPIRIT, lines=['Choose a creature. Untap it.'], abilities=[action])
            raw = dict(EMPTY, tokens=[{'definition': 'spirit', 'token': spirit}])
        assert gate.is_valid(raw) is valid
        wire = json.dumps(raw)
        if valid:
            doc = ac.Extraction.model_validate_json(wire)
            assert doc == ac.Extraction.model_validate(raw)
            assert doc.model_dump(mode='json') == json.loads(doc.model_dump_json()) == raw
        else:
            with pytest.raises(ValidationError):
                ac.Extraction.model_validate_json(wire)
            with pytest.raises(ValidationError):
                ac.Extraction.model_validate(raw)

    untap = effect(event='untap', subject=ref('chosen'))
    base = dict(ACTION, effects=[untap])
    activated = dict(base, kind='activated', cost=PRICE)
    triggered = dict(
        base, kind='triggered', triggers=[trigger('permanent-dies')], created_by=None, missing_trigger=None
    )
    static = dict(base, kind='static')
    for action in (dict(base, kind='spell', additional=None), activated, triggered, static):
        for token in (False,) if action['kind'] == 'spell' else (False, True):
            chosen = dict(action, participants=[named()])
            check(chosen, True, token=token)
            check(dict(action, targets=[named()]), False, token=token)
            check(dict(chosen, targets=[]), False, token=token)
            check(dict(targets=[], **chosen), False, token=token)
            check(dict(action, participants=[]), action is not static, token=token)
            check(action, action is static, token=token)
    check(dict(static, participants=[named(targeting=True)]), False)
    check(spell([library_slot(targeting=True)], untap), False)
    check(spell([library_slot(group_by='owner')], untap), False)


def check_exchange() -> None:
    """Role Reversal needs two distinct targets and one reciprocal exchange at resolution."""
    pair = slots(SHARED_PERMANENT_TYPE, 't:permanent')
    result = effect(trade.exchange(trade.PAIR))
    result['operation'] = result.pop('provision')
    doc = ac.Extraction.model_validate_json(json.dumps(dict(EMPTY, abilities=[spell(pair, result)])))
    source = card('Role Reversal', 'Sorcery', trade.PAIR)
    # The single-target projection must defer the exclusion to the joint assignment.
    report = compile_card(doc, [trade.PAIR], source, 0)
    assert [(d.code, d.pointer) for d in report.diagnostics] == [
        ('joint-assignment-required', '/abilities/0/participants/1')
    ]
    graph = deck(
        (source, doc),
        (card('First', 'Legendary Artifact'), packet()),
        (card('Second', 'Legendary Artifact Creature'), packet()),
    )
    edges = graph.select(Selector(0, 'became-target'))
    assert [edge.selection_id for edge in edges] == ['anchor', 'peer']
    assert trade.run(graph).controllers == (('first', 'C'), ('second', 'B'))
    assert graph.participants(edges[0], trade.choose(trade.A, trade.A)).possible is False
    for snapshot, verdict in [
        ({'type_line': 'Legendary Creature'}, False),
        ({}, None),
        ({'type_line': 'Artifact'}, True),
    ]:
        current = trade.choose(trade.A, replace(trade.B, resolution=snapshot))
        outcome = trade.run(graph, current=current)
        assert outcome.exchanged is verdict
        assert (outcome.controllers is not None) is (verdict is True)


def check_groups() -> None:
    bodies = [(card(name, 'Creature'), packet()) for name in ('First', 'Second', 'Third')]
    for targeting in (False, True):
        slot = named(count={'kind': 'up-to', 'amount': 1}, group_by='controller', targeting=targeting)
        untap = effect(event='untap', subject=ref('chosen'))
        text = (
            'Untap up to one target creature per player.'
            if targeting
            else 'Choose up to one creature per player. Untap them.'
        )
        graph = deck((card('Choice', 'Instant', text), packet(spell([slot], untap))), *bodies)
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'untap'))
        assert edge.targets is targeting
        assert len(graph.select(Selector(0, 'became-target'))) == int(targeting)
        assert graph.participants(edge, {'chosen': (A, C)}).possible is True
        assert graph.participants(edge, {'chosen': (A, B)}).possible is False
        assert graph.participants(edge, {'chosen': (A, replace(C, controller=None))}).possible is None

    slot = named(targeting=True)
    doc = packet(spell([slot], effect(event='untap', subject=ref('chosen'))))
    graph = deck((card('Refresh', 'Instant', 'Untap target creature.'), doc), *bodies)
    (target,) = graph.select(Selector(0, 'became-target'))
    (edge,) = graph.select(Selector(0, 'untap'))
    assert graph.dependency_roles(edge)['subject'] == (target,)

    def change(member: Member) -> bool | None:
        return check_retarget(
            graph,
            edge,
            original_identity='spell',
            stack_identity='copy',
            old={'chosen': (A,)},
            new={'chosen': (member,)},
            actor='p1',
            original_actor='p1',
        )

    gone = replace(A, zone='graveyard')
    assert graph.participants(edge, {'chosen': (gone,)}).possible is False
    assert change(gone) is True
    assert change(replace(gone, identity='another')) is False
    assert change(B) is True


def check_library() -> None:
    move = effect(event='card-exiled', subject=ref('selected'), result_id='moved')
    action = spell([library_slot(top=3)], move)
    graph = deck(
        (card('Three', 'Sorcery', 'Exile the top three cards of your library.'), packet(action)),
        (card('Forest', 'Basic Land — Forest'), packet()),
        (card('Bear', 'Creature — Bear'), packet()),
    )
    assert not graph.gaps and not graph.select(Selector(0, 'became-target'))
    (edge,) = graph.select(Selector(0, 'card-exiled', origin='library'))
    members = (row('one', 1), row('two', 2), row('three', 3))
    assert assign(graph, edge, members).possible is True
    assert assign(graph, edge, (*members[:2], row('three', 4))).possible is False
    assert assign(graph, edge, (*members[:2], row('three', 3, owner='other'))).possible is False
    assert assign(graph, edge, members[:2]).possible is None


def check_token() -> None:
    text = '{1}: Untap target creature.'
    use = dict(
        ACTION,
        kind='activated',
        cost=PRICE,
        participants=[named(targeting=True)],
        effects=[effect(event='untap', subject=ref('chosen'))],
    )
    token = dict(SPIRIT, lines=[text], abilities=[use])
    make = effect(MAKE)
    doc = packet(spell([], make), tokens=[{'definition': 'spirit', 'token': token}])
    source = card('Maker', 'Sorcery', f'Create two Spirit creature tokens with "{text}"')
    graph = deck(
        (source, ac.Extraction.model_validate_json(doc.model_dump_json())), (card('Body', 'Creature'), packet())
    )
    assert not graph.gaps
    (maker,) = graph.select(Selector(0, 'token-created'))
    (target,) = graph.select(Selector(0, 'became-target'))
    (untap,) = graph.select(Selector(0, 'untap'))
    assert maker.targets is False and target.holder == untap.holder == maker.key
    assert graph.participants(untap, {'chosen': (A,)}).possible is True


def test_participant_contract() -> None:
    """Load the candidate before importing its models. Leave the default reader intact."""
    if CANONICAL:
        check_exchange()
        check_wire()
        check_groups()
        check_library()
        check_token()
    else:
        node = ac.Extraction.model_json_schema()['$defs']['SpellAbility']
        assert 'targets' in node['required'] and 'participants' not in node['properties']
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_participant_contract()
