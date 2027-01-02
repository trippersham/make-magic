"""A spell's controller can avoid a counter by paying the stated price."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_events import CounterUnlessPaid
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import (
    CandidatePool,
    Member,
    ParticipantEvidence,
    StackPayment,
)
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, RESULT, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_unlinked_counter import TARGET

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical payment references')


def counter(*, draw=False, amount=None, optional=True, link='tax', text=None, duplicate=False, mandatory=False):
    name, fee = ('Runeboggle', '{1}') if draw else ("It'll Quench Ya!", '{2}')
    line = text or f'Counter target spell unless its controller pays {fee}.'
    source = card(name, 'Instant', line + ('\nDraw a card.' if draw else ''))
    cost = {'mana': amount or fee, 'events': [], 'loyalty': None, 'additional': None, 'crew_power': None}
    price = {'id': 'tax', 'line': 1, 'cost': cost, 'optional': optional, 'sacrifice_guards': []}
    effect = dict(RESULT, event='spell-countered', subject=ref('chosen'), unless_controller_pays=link, optional=False)
    spell: dict = dict(
        SPELL, targets=[TARGET], payments=[price], effects=[effect, dict(DRAW, line=2)] if draw else [effect]
    )
    if duplicate:
        spell['effects'].append(effect)
    if mandatory:
        spell['payments'].append(dict(price, id='other', optional=False))
    return deck((source, declaration(spell)))


@pytest.mark.parametrize('draw', [False, True])
def test_unless_uses_the_same_stack_occurrence_and_its_controller(draw):
    graph = counter(draw=draw)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'spell-countered'))
    assert edge.declaration and isinstance(edge.printed_result, CounterUnlessPaid)

    (price,) = edge.declaration.payments
    assert price.id == edge.printed_result.unless_controller_pays and not edge.cost
    assert price.cost.mana == ('{1}' if draw else '{2}')
    declined = StackPayment('cast', 'other', 'tax', 'B', False)

    def attempt(decision, *, controller: str | None = 'B', counterable=True, evidence=True):
        chosen = Member('other', 'spell', zone='stack', controller=controller)
        proof = ParticipantEvidence(edge, {'chosen': (chosen,)}, {}, 'A', stack_payment=decision)
        facts = {
            'source': '0',
            'object': 'other',
            'kind': 'spell',
            'origin': 'stack',
            'actor': 'either',
            'stack_identity': 'cast',
            'counterable': counterable,
            'is_card': True,
        }
        pending = Observation(
            'spell-countered', facts, {'other': {'type_line': 'Sorcery'}}, participants=proof if evidence else None
        )
        return graph.replace_pending(edge, pending, ()).permitted

    assert attempt(declined) is True
    for wrong in (
        {'paid': True},
        {'payer': 'A'},
        {'target': 'different'},
        {'payment': 'fee'},
        {'action': 'later'},
    ):
        assert attempt(replace(declined, **wrong)) is False
    assert attempt(declined, counterable=False) is False
    assert attempt(None) is None
    assert attempt(declined, controller=None) is None
    assert attempt(declined, evidence=False) is None
    if draw:
        (draw_edge,) = graph.select(Selector(0, 'draw-a-card'))
        assert draw_edge.printed_result and not draw_edge.cost and not draw_edge.printed_result.payment


@pytest.mark.parametrize('bad', [{'amount': '{2}'}, {'link': 'other'}])
def test_invalid_offer_cannot_make_a_free_counter_or_destroy_the_draw(bad):
    graph = counter(draw=True, **bad)
    assert graph.gaps
    assert not graph.select(Selector(0, 'spell-countered'))
    assert not graph.select(Selector(0, 'card-enters-graveyard'))
    assert graph.select(Selector(0, 'draw-a-card'))


def test_required_price_cannot_be_offered_to_the_target_controller():
    # An explicit required price applies to the whole action. Neither
    # result is certified until the contradictory declaration is fixed.
    graph = counter(draw=True, optional=False)
    assert graph.gaps
    assert not graph.select(Selector(0, 'spell-countered'))
    assert not graph.select(Selector(0, 'draw-a-card'))


def test_counter_receipt_keeps_the_decision_and_controller_of_the_target():
    graph = counter()
    (edge,) = graph.select(Selector(0, 'spell-countered'))
    target = Member('target', 'spell', controller='B', owner='D', zone='stack')
    declined = StackPayment('reply', 'target', 'tax', 'B', False)
    proof = ParticipantEvidence(edge, {'chosen': (target,)}, {}, 'A', stack_payment=declined)
    facts = {
        'source': '0',
        'object': 'target',
        'kind': 'spell',
        'origin': 'stack',
        'actor': 'either',
        'stack_identity': 'reply',
        'counterable': True,
        'is_card': True,
    }
    proposal = Observation('spell-countered', facts, {'target': {'type_line': 'Sorcery'}}, participants=proof)
    success = graph.replace_pending(edge, proposal, ())
    assert success.observed and success.excludes_resolution('target') is True
    for changed in (
        replace(proposal, facts=facts | {'object_controller': 'C'}),
        replace(proposal, resolution={'target': {'controller': 'C'}}),
        replace(
            proposal,
            participants=replace(
                proof, pools={'chosen': CandidatePool((replace(target, controller='C'),), complete=True)}
            ),
        ),
    ):
        assert graph.replace_pending(edge, changed, ()).permitted is False
    for altered in (None, replace(proof, stack_payment=replace(declined, paid=True))):
        receipt = replace(success.observed, participants=altered)
        assert replace(success, observed=receipt).excludes_resolution('target') is None
        assert (
            replace(
                success, observed=receipt, proposed=replace(success.proposed, participants=altered)
            ).excludes_resolution('target')
            is None
        )


@pytest.mark.parametrize(
    'text,duplicate,mandatory',
    [
        ('Tap target permanent unless its controller pays {2}.', False, False),
        ('You may pay {1}. If you do, counter target spell unless its controller pays {2}.', False, False),
        ('Counter target spell unless its controller pays {2}.', True, False),
        ('Counter target spell unless its controller pays {2}.', False, True),
    ],
)
def test_price_cannot_authorize_a_different_or_ambiguous_command(text, duplicate, mandatory):
    graph = counter(text=text, duplicate=duplicate, mandatory=mandatory)
    assert graph.gaps
    assert not graph.select(Selector(0, 'spell-countered'))
