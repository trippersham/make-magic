"""The selected permanent or group owns its payment restrictions."""

import json
import os
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, EMPTY, OBJ, card, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

type Row = dict[str, Any]

SAC = 'permanent-sacrificed'
PAIR = '(t:artifact or t:creature)'
OTHER = {'slot': 'object', 'snapshot': 'objects', 'fragment': '', 'condition': 'event.object != event.source'}
SECOND = dict(OTHER, slot='second', fragment=PAIR, condition='event.second != event.source')
CHOSEN = dict(OTHER, condition='event.chosen_type')
SCHEMA = ac.Extraction.model_json_schema()


def sacrifice(*guards: Row, quantity: int | None = 1, fragment: str = 't:creature') -> Row:
    subject = dict(OBJ, controller='you', zone='battlefield', fragment=fragment, guards=list(guards))
    return {'event': SAC, 'subject': subject, 'quantity': quantity}


def activate(cost: Row, result: Row | None = None) -> Row:
    return dict(ACTION, kind='activated', participants=[], cost=cost, effects=[result or effect(DRAW)])


def accept(action: Row) -> ac.Extraction:
    data = dict(EMPTY, abilities=[action])
    doc = ac.Extraction.model_validate_json(checked_document(json.dumps(data).encode(), SCHEMA))
    assert doc == ac.Extraction.model_validate(data)
    assert doc.model_dump(mode='json') == data
    return doc


def reject(action: Row) -> None:
    data = dict(EMPTY, abilities=[action])
    with pytest.raises(GenerationError):
        checked_document(json.dumps(data).encode(), SCHEMA)
    with pytest.raises(ValidationError):
        ac.Extraction.model_validate_json(json.dumps(data))
    with pytest.raises(ValidationError):
        ac.Extraction.model_validate(data)


def check_activation() -> None:
    """A detached list, even empty, cannot compete with a selection in the new contract."""
    cost = dict(BASE, events=[TAP, sacrifice(OTHER)])
    action = activate(cost)
    for name in ('ActivatedAbility', 'Payment'):
        assert 'sacrifice_guards' not in SCHEMA['$defs'][name]['properties']
    for old in ([], [OTHER]):
        reject(dict(action, sacrifice_guards=old))
        reject(dict(activate(dict(BASE, events=[sacrifice()])), sacrifice_guards=old))
    doc = accept(action)
    activation = doc.abilities[0]
    assert isinstance(activation, ac.ActivatedAbility)
    assert [g.model_dump() for g in activation.sacrifice_guards] == [OTHER]
    assert activation.cost.payment_order() == ('tap', 'sacrifice')


def check_components() -> None:
    selected = sacrifice(OTHER)['subject']
    tap = {'event': 'became-tapped', 'symbol': None, 'subject': selected, 'quantity': 1}
    holder = {'event': SAC, 'subject': ref('self')}
    for cost in (
        dict(BASE, events=[tap]),
        dict(BASE, events=[holder | {'subject': dict(ref('self'), guards=[OTHER])}]),
        dict(BASE, events=[dict(sacrifice(), guards=[OTHER])]),
        dict(BASE, events=[sacrifice(*([OTHER] * 9))]),
        dict(BASE, events=[sacrifice(dict(OTHER, slot='third'))]),
        dict(BASE, events=[sacrifice(OTHER, quantity=False)]),
        dict(BASE, events=[sacrifice(OTHER, quantity=0)]),
        dict(BASE, crew_power=2, guards=[OTHER]),
        dict(BASE, crew_power=2),
    ):
        reject(activate(cost))
    unguarded_tap = dict(tap, subject=dict(selected, guards=[]))
    for cost in (
        dict(BASE, events=[TAP]),
        dict(BASE, events=[unguarded_tap]),
        dict(BASE, events=[holder]),
    ):
        accept(activate(cost))
        reject(dict(activate(cost), sacrifice_guards=[OTHER]))
    accept(activate(dict(BASE, events=[holder, sacrifice(OTHER, quantity=None)])))


def check_payment(*, additional: bool) -> None:
    payment = {'id': 'fee', 'line': 1, 'optional': not additional, 'cost': dict(BASE, events=[sacrifice(OTHER)])}

    def spell(price: Row) -> Row:
        return dict(
            ACTION,
            kind='spell',
            participants=[],
            additional=price if additional else None,
            payments=[] if additional else [price],
            effects=[effect(DRAW, payment=None if additional else 'fee')],
        )

    for old in ([], [OTHER]):
        reject(spell(dict(payment, sacrifice_guards=old)))
        reject(spell(dict(payment, cost=dict(BASE, events=[sacrifice()]), sacrifice_guards=old)))
    row = accept(spell(payment)).abilities[0]
    assert isinstance(row, ac.SpellAbility)
    fee = row.additional if additional else row.payments[0]
    assert fee and fee.optional is not additional
    assert [guard.model_dump() for guard in fee.sacrifice_guards] == [OTHER]


def check_mondrak() -> None:
    """Both selected permanents must qualify and differ from each other and the source."""
    text = '{1}{W/P}{W/P}, Sacrifice two other artifacts and/or creatures: Put an indestructible counter on Mondrak.'
    source = card('Mondrak, Glory Dominus', 'Legendary Creature — Phyrexian Horror', text)
    result = effect(event='counter-placed', subject=ref('self'), counter_kind='indestructible', quantity=1, placer=None)
    price = dict(BASE, mana='{1}{W/P}{W/P}', events=[sacrifice(OTHER, SECOND, quantity=2, fragment=PAIR)])
    doc = accept(activate(price, result))
    action = doc.abilities[0]
    assert isinstance(action, ac.ActivatedAbility)
    assert [g.model_dump() for g in action.sacrifice_guards] == [OTHER, SECOND]
    graph = deck((source, doc))
    assert not graph.gaps
    (paid,) = graph.select(Selector(0, SAC))
    (counter,) = graph.select(Selector(0, 'counter-placed'))
    assert paid.payment_id and paid.payment_id == counter.payment_id and paid.quantity == 2
    assert paid.cost and paid.cost.sacrifice_count == 2 and paid.cost.mana == '{1}{W/P}{W/P}'
    output = paid.output
    assert output
    # The typed payment and independently established exclusion are one
    # condition on each member. Their spelling must not change graph evidence.
    for guards in ([], [OTHER], [dict(SECOND, condition='event.source != event.second'), OTHER]):
        variant = dict(price, events=[sacrifice(*guards, quantity=2, fragment=PAIR)])
        alternate = deck((source, accept(activate(variant, result))))
        assert not alternate.gaps
        (same,) = alternate.select(Selector(0, SAC))
        assert same.output == output
    assert len([g for g in output.guards if g.links('source', 'second', different=True)]) == 1
    objects = {'s': source, 'a': {'type_line': 'Artifact'}, 'b': {'type_line': 'Creature'}, 'l': {'type_line': 'Land'}}

    def eligible(first: str, second: str, controller: str = 'you') -> bool:
        facts = {'source': 's', 'object': first, 'second': second, 'second_controller': controller}
        return compile_fragment(output.fragment)(objects[first]) is True and all(
            guard.check(facts, objects) is True for guard in output.guards
        )

    assert eligible('a', 'b') and eligible('b', 'a')
    assert not eligible('a', 'b', 'opponent')
    for pair in [('s', 'a'), ('b', 's'), ('a', 'a'), ('l', 'a'), ('b', 'l')]:
        assert not eligible(*pair)


def check_chosen_type() -> None:
    """A tap and a selected sacrifice share a price. Only the sacrifice carries the predicate."""
    source = card('Offer', 'Artifact', '{T}, Sacrifice a creature of the chosen type: Draw a card.')

    def read(*guards: Row):
        return deck((source, accept(activate(dict(BASE, events=[TAP, sacrifice(*guards)])))))

    missing = read()
    assert missing.gaps and not missing.select(Selector(0, SAC)) and not missing.select(Selector(0, 'draw-a-card'))
    restored = read(CHOSEN)
    assert not restored.gaps
    tap, paid = restored.payment_components
    assert tap.output and tap.output.event == 'became-tapped' and not tap.output.guards
    assert paid.output and paid.output.event == SAC and paid.payment_component == 2 and paid.quantity == 1
    for facts, expected in [({}, None), ({'chosen_type': True}, True), ({'chosen_type': False}, False)]:
        event = Observation(SAC, {'actor': 'you', 'object': 'body', **facts}, {'body': {'type_line': 'Creature'}})
        assert event.check(paid.output, holder=None, producer=True) is expected


def test_payment_contract() -> None:
    """Exercise the author in a fresh interpreter even when the control runs the suite."""
    if CANONICAL:
        check_activation()
        check_components()
        check_payment(additional=False)
        check_payment(additional=True)
        check_mondrak()
        check_chosen_type()
    else:
        legacy = dict(
            ACTION, kind='activated', moves_library=False, targets=[], effects=[DRAW], sacrifice_guards=[OTHER]
        )
        accept(dict(legacy, cost=dict(BASE, events=[TAP, sacrifice()])))
        reject(dict(legacy, cost=dict(BASE, events=[TAP, sacrifice(OTHER)])))
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_payment_contract()
