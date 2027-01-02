"""An offer on a resolving ability is a single opportunity with its own payment terms."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_regulation import CastRule
from pipeline.transforms.strategy.regulations import Cast, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    RESULT,
    TRIGGER,
    archived_packet,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

CLAUSE = 'You may cast your commander from the command zone without paying its mana cost.'
RULE = {
    'kind': 'regulate',
    'operation': 'cast',
    'clause': CLAUSE,
    'duration': 'during-resolution',
    'timing': None,
    'limit': None,
    'eligibility': 'actor == controller && actor == origin_player',
    'consequence': {
        'kind': 'allow-immediate',
        'origin': 'command',
        'mana_cost': 'waived',
        'binding': {'kind': 'commander'},
    },
}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def setup_offer(**changes):
    action = dict(
        TRIGGER,
        triggers=[trigger('creature-enters-battlefield', subject='self')],
        effects=[dict(RESULT, provision=RULE)],
    )
    graph = deck(
        (card('Courier', 'Creature', 'When this creature enters, ' + CLAUSE), archived_packet(action)),
        (dict(card('Leader', 'Legendary Creature', '', mana_cost='{4}{G}'), cmc=5, role='commander'), packet()),
    )
    assert not graph.gaps
    (permission,) = graph.regulations
    proposal = cast(**({'subject': '1', 'origin': 'command', 'mana_value': 5} | changes))
    return graph, permission.bind(graph, proposal, source(permission))


def test_general_permission_lookups_cannot_use_an_unbound_offer():
    graph, decision = setup_offer()
    assert decision.applicable is True and decision.permits() is None
    assert resolve(graph, decision.action, [decision], ordinary=False, timing=False) is False
    assert not any(a.output and a.output.event == 'spell-cast' for a in graph.abilities if a.line)
    assert setup_offer(origin='hand')[1].applicable is False
    assert setup_offer(origin_player='partner')[1].applicable is False
    assert setup_offer(origin=None)[1].applicable is None


@pytest.mark.parametrize(
    'fields',
    [
        {'duration': 'end-of-turn'},
        {'limit': {'maximum': 1, 'scope': 'grant', 'reset': 'turn'}},
        {'consequence': dict(RULE['consequence'], origin='exile')},
        {'consequence': {'kind': 'allow-timing'}},
    ],
)
def test_immediate_cast_cannot_be_an_unrelated_origin_or_stored_permission(fields):
    with pytest.raises(ValidationError):
        CastRule.model_validate(RULE | fields)


def test_resolving_offer_preserves_the_exact_source_tax_and_payment():
    from pipeline.transforms.strategy.immediate_cast import Commander, Opportunity, Payment, evaluate

    graph, d = setup_offer()
    assert isinstance(d.action, Cast)
    owner = d.regulation.edge
    trigger = Observation(
        'creature-enters-battlefield',
        {'actor': 'you', 'object': '0'},
        {'0': {'type_line': 'Creature'}},
        action=owner.source_id,
    )
    window = Opportunity(d, 'offer', True, trigger)
    candidate = Member('1', 'object', position=1, zone='command', token=False, owner='a')
    leader = Commander(candidate, prior_casts=1)
    paid = Payment(d.action, 'offer', CastPaymentTotal('cast', '1', 'a', 2), extras_paid=True)

    def check(
        member=leader,
        price: Payment | None = paid,
        opportunity=window,
        *,
        elected: bool | None = True,
        legal_spell: bool | None = True,
    ):
        return evaluate(graph, opportunity, [d], member, price, elected=elected, legal_spell=legal_spell)

    success = check()
    assert success.possible and success.available and success.mana_cost_waived
    assert success.command_tax == 2 and success.cast is paid.receipt and not success.additional_costs_waived
    assert check(elected=False).cast is None
    assert check(price=None, elected=None).available is True
    assert check(price=None).possible is None
    assert check(price=replace(paid, extras_paid=False)).possible is False
    assert check(price=replace(paid, receipt=replace(paid.receipt, mana_spent=0))).possible is False
    assert check(price=replace(paid, receipt=replace(paid.receipt, caster='other'))).possible is False
    assert check(price=replace(paid, receipt=replace(paid.receipt, spell='partner'))).possible is False
    assert check(price=replace(paid, alternative=True)).possible is False
    assert check(price=replace(paid, selected_x=3)).possible is False
    assert check(price=replace(paid, window='later')).possible is False
    assert check(price=replace(paid, action=d.action.model_copy())).possible is False
    assert check(opportunity=replace(window, active=False)).available is False
    assert check(opportunity=replace(window, trigger=None)).available is None
    assert (
        check(
            opportunity=replace(window, trigger=replace(trigger, facts=dict(trigger.facts, object='other')))
        ).available
        is False
    )
    assert check(member=replace(leader, card=replace(candidate, owner='rival'))).available is False
    assert check(member=replace(leader, card=replace(candidate, zone=None))).available is None
    assert check(member=replace(leader, prior_casts=None)).possible is None
    assert check(legal_spell=False).possible is False
    assert check().possible is True


@pytest.mark.parametrize('previous', [False, True])
def test_only_the_current_linked_price_can_supply_one_resolving_cast(previous):
    from pipeline.transforms.strategy.immediate_cast import Opportunity, Payment, evaluate
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import issuer, proposal

    graph = deck(issuer())
    offered = proposal(graph, previous=previous)
    action = cast(subject=offered.card.identity, origin='exile', actor='b', origin_player=None)
    (grant,) = graph.regulations
    decision = grant.bind(graph, action, source(grant))
    opportunity = Opportunity(decision, 'this', True, offered.payment.pending.trigger)
    payment = Payment(
        action, 'this', CastPaymentTotal('new', action.subject, action.actor, 1), True, additional_mana=2, reduction=1
    )

    def use(choice: bool | None = True, price: Payment | None = payment, member=offered, window=opportunity):
        return evaluate(graph, window, [decision], member, price, elected=choice, legal_spell=True)

    assert use().possible is True and use().mana_cost_waived
    assert use(price=replace(payment, additional_mana=3)).possible is False
    assert use(window=replace(opportunity, trigger=proposal(graph).payment.pending.trigger)).available is False
    assert use(member=replace(offered, occurrence='reentered')).available is False
    assert use(price=replace(payment, extras_paid=None)).possible is None
    for refused in [
        use(choice=False),
        use(choice=None, price=None),
        use(price=replace(payment, extras_paid=False)),
        use(window=replace(opportunity, active=False)),
    ]:
        assert refused.cast is None and not refused.mana_cost_waived
    assert use().cast is payment.receipt
    bound = replace(offered, payment=replace(offered.payment, resolution='this'))
    assert use(member=bound).cast is payment.receipt
    assert (
        use(member=bound, window=replace(opportunity, window='next'), price=replace(payment, window='next')).possible
        is False
    )
    assert use(member=bound).cast is payment.receipt


def test_static_ability_does_not_resolve_to_create_an_immediate_permission():
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer

    graph = deck(issuer('Rule', CLAUSE, RULE))
    assert graph.gaps and not graph.regulations


def test_one_choice_per_resolving_grant():
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph, d = setup_offer()
    rival = replace(d, action=d.action.model_copy(update={'subject': 'partner'}))
    assert compatible_uses(graph, [d, d]) is True
    assert compatible_uses(graph, [d, rival]) is False
    assert compatible_uses(graph, [replace(d, source=source(d.regulation, active=False))]) is False
    first = replace(d, source=source(d.regulation, resolution='first'))
    second = replace(rival, source=source(d.regulation, resolution='next'))
    assert compatible_uses(graph, [first, second]) is True
    assert compatible_uses(graph, [first, replace(second, source=first.source)]) is False
    assert compatible_uses(graph, [first, second]) is True


def test_commander_designation_is_bound_to_the_actual_card():
    from pipeline.transforms.strategy.immediate_cast import Commander, Opportunity, evaluate

    graph, d = setup_offer(subject='0')
    trigger = Observation(
        'creature-enters-battlefield', {'actor': 'you', 'object': '0'}, {'0': {'type_line': 'Creature'}}
    )
    candidate = Commander(Member('0', 'object', position=1, zone='command', token=False, owner='a'), 0)
    window = Opportunity(d, 'now', True, trigger)
    assert evaluate(graph, window, [d], candidate, None, elected=None, legal_spell=True).available is False


def _linked_payment(
    graph, *, target='1', permanent=True, amount=0, reduction=0, extra=0, window='current', payer='b', mv=2
):
    from pipeline.transforms.strategy.immediate_cast import Opportunity, Payment, evaluate
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import payment, proposal

    member = proposal(graph, previous=True)
    deposited = payment(graph, target, 'a')
    member = replace(
        member,
        deposit=deposited,
        card=replace(member.card, position=1, identity=target, resolution=graph._cards[1]),
        occurrence=deposited.occurrence,
    )
    action = cast(
        subject=target, actor='b', origin='exile', origin_player=None, mana_value=mv, permanent_spell=permanent
    )
    ds = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    d = next(d for d in ds if d.regulation.edge.position == 0)
    opportunity = Opportunity(d, 'current', True, member.payment.pending.trigger)
    paid = Payment(
        action, window, CastPaymentTotal('new', target, payer, amount), True, additional_mana=extra, reduction=reduction
    )
    return evaluate(graph, opportunity, ds, member, paid, elected=True, legal_spell=True)


def test_a_card_cannot_escape_its_own_mana_ban_by_changing_its_occurrence_name():
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import issuer
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import spell

    row, doc = spell(mana='{2}', yard=False, methods=())
    graph = deck(issuer(), (dict(row, cmc=2), doc))
    assert not graph.gaps
    for identity in ['1', 'different-occurrence', '1']:
        assert _linked_payment(graph, target=identity, extra=1, amount=1).possible is False
        assert _linked_payment(graph, target=identity).possible is True
    assert _linked_payment(graph, window='later').available is None
    assert _linked_payment(graph, payer='another', extra=1, amount=1).available is None
    assert _linked_payment(graph, mv=1).available is False
    assert _linked_payment(graph, permanent=False).available is False


def test_grant_waives_only_the_base_cost_and_generic_reductions_cannot_remove_color():
    from pipeline.transforms.strategy.ability_costs import Cost
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import issuer

    text = 'As an additional cost to cast this spell, pay {2}{G}.\nDraw a card.'
    extra = {
        'id': 'green',
        'line': 1,
        'optional': False,
        'sacrifice_guards': [],
        'cost': Cost.mana_price('{2}{G}').model_dump(by_alias=True),
    }
    item = dict(card('Additional', 'Sorcery', text, mana_cost='{1}{U}'), cmc=2)
    graph = deck(issuer(), (item, archived_packet(dict(SPELL, line=2, additional=extra, effects=[DRAW]))))
    assert not graph.gaps
    assert _linked_payment(graph, permanent=False, extra=3, amount=3).possible is True
    assert _linked_payment(graph, permanent=False).possible is False
    assert _linked_payment(graph, permanent=False, extra=3, amount=0, reduction=3).possible is False
    assert _linked_payment(graph, permanent=False, extra=3, amount=1, reduction=4).possible is True


def test_the_new_spell_needs_its_own_occurrence_and_its_own_optional_payment():
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_wc_bargain import offer, study
    from pipeline.transforms.strategy.tests.test_wc_immediate_exile import build, route, use

    subject, doc = study()
    graph = build((dict(subject, cmc=2, name='Apprentice', oracle_id='Apprentice'), doc))
    window, member, price = route(graph, 2, False)
    free = replace(price, receipt=replace(price.receipt, mana_spent=0), additional_mana=0)
    assert use(graph, window, member, free).cast is free.receipt
    same = replace(free, receipt=replace(free.receipt, cast_id=member.window))
    assert use(graph, window, member, same).cast is None
    assert use(graph, window, member, same).no_cast is None
    assert use(graph, window, member, same, False).no_cast is True
    (component,) = graph.select(Selector(1, 'permanent-sacrificed'))
    payment = offer(component, token=True, cast_id=price.receipt.cast_id)
    assert use(graph, window, member, replace(free, optional=None)).possible is None
    paid = replace(free, optional=(payment,))
    assert use(graph, window, member, paid).possible is True
    assert use(graph, window, member, replace(free, optional=member.payments)).possible is False
    assert (
        use(
            graph, window, member, replace(paid, optional=(replace(payment, facts=payment.facts | {'token': False}),))
        ).possible
        is False
    )
    assert use(graph, window, member, free).cast is free.receipt


@pytest.mark.parametrize(
    'change,expected',
    [
        ({}, True),
        ({'spell': '1'}, False),
        ({'caster': 'b'}, False),
        ({'cast_id': 'old'}, False),
        ({'mana_spent': 1}, False),
    ],
)
def test_bargain_receipt_belongs_to_the_offered_cast(change, expected):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_wc_bargain import offer, study
    from pipeline.transforms.strategy.tests.test_wc_immediate_exile import build, route, use

    subject, doc = study()
    graph = build((dict(subject, cmc=2, name='Apprentice', oracle_id='Apprentice'), doc))
    window, member, price = route(graph, 2, False)
    (component,) = graph.select(Selector(1, 'permanent-sacrificed'))
    receipt = replace(price.receipt, mana_spent=0)
    sacrifice = offer(component, token=True, cast_id=receipt.cast_id)
    charge = replace(sacrifice, cast_payment=replace(receipt, **change))
    paid = replace(price, receipt=receipt, additional_mana=0, optional=(charge,))
    result = use(graph, window, member, paid)
    assert result.available is True
    assert result.possible is expected
    assert (result.cast is receipt) is expected
