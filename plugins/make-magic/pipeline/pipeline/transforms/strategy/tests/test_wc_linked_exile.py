"""Link an offer to another deposit on the same holder without producing a spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.linked_exile import LibraryDeposit, LinkedProposal, Payment, qualifies
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_participants import row
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

ENTRY = 'When this artifact enters, each player exiles the top three cards of their library.'
PRICE = 'Whenever a player casts a spell from their hand, that player exiles it.'
OFFER = 'they may cast a spell from among other cards exiled with this artifact without paying its mana cost.'
HAND = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.object_owner == event.actor'}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def declarations(*, seed='seed', payment='deposit', fragment='', eligibility='origin == "exile"') -> tuple[dict, dict]:
    slot = named(
        'tops',
        eligible=dict(OBJ, zone='library', token=False, destination='exile'),
        count={'kind': 'library', 'owner': 'each-player', 'top': 3},
    )
    initial = dict(RESULT, event='card-exiled', result_id='initial', optional=False, subject=ref('tops'))
    enter = dict(
        TRIGGER,
        id=seed,
        moves_library=True,
        targets=[slot],
        effects=[initial],
        triggers=[trigger('artifact-enters', subject='self')],
    )
    pay = dict(RESULT, event='card-exiled', result_id=payment, optional=False, subject=ref('trigger'))
    binding = {
        'kind': 'linked-exile',
        'actor': 'trigger-caster',
        'library': {'ability': seed, 'result': 'initial'},
        'payment': payment,
        'exclude': 'current-payment',
        'card_filter': fragment,
    }
    grant = {
        'kind': 'regulate',
        'clause': OFFER,
        'operation': 'cast',
        'duration': 'during-resolution',
        'eligibility': eligibility,
        'timing': None,
        'limit': None,
        'consequence': {'kind': 'allow-immediate', 'origin': 'exile', 'mana_cost': 'waived', 'binding': binding},
    }
    offer = dict(RESULT, conditions=['If the player does', OFFER], payment=payment, provision=grant)
    exchange = dict(
        TRIGGER,
        line=2,
        moves_library=False,
        effects=[pay, offer],
        triggers=[trigger('spell-cast', actor='either', origin='hand', guards=[HAND])],
    )
    return enter, exchange


def issuer(name='Reservoir', **changes):
    from pipeline.transforms.strategy.tests.test_ability_compiler import archived_packet

    return card(name, 'Artifact', f'{ENTRY}\n{PRICE} If the player does, {OFFER}'), archived_packet(
        *declarations(**changes)
    )


def test_triggering_spell_moves_from_stack_without_target_or_counter():
    entry, hand = declarations()
    graph = deck(
        (card('Intercept', 'Artifact', f'{ENTRY}\n{PRICE}'), packet(entry, dict(hand, effects=hand['effects'][:1])))
    )
    assert graph.select(Selector(0, 'card-exiled', origin='library'))
    (price,) = graph.select(Selector(0, 'card-exiled', origin='stack'))
    assert price.trigger and price.trigger.origin == 'hand' and price.relation == 'same'
    assert price.optional is False and not price.targets
    assert not graph.select(Selector(0, 'spell-countered'))
    assert not graph.select(Selector(0, 'became-target'))


def test_payment_and_membership_are_distinct_dependencies():
    graph = deck(issuer())
    assert not graph.gaps, graph.gaps
    (grant,) = graph.regulations_for(cast(origin='exile'))
    assert graph.discover_regulations(source=grant.edge) == (grant,)
    (price,) = graph.select(Selector(0, 'card-exiled', origin='stack'))
    assert graph.dependency_roles(grant.edge) == {'payment': (price,)}
    assert grant.bind(graph, cast(origin='exile'), source(grant)).permits() is None
    assert not grant.edge.after and not grant.edge.output
    assert not any(p.event == 'spell-cast' and p.origin == 'exile' for _, p in graph.supplies)


def payment(graph, identity='w', payer='b', position=0):
    (edge,) = graph.select(Selector(position, 'card-exiled', origin='stack'))
    facts = {'actor': payer, 'object': identity, 'object_owner': payer, 'origin': 'hand', 'caster': payer}
    incoming = Observation('spell-cast', facts, {})
    move = {
        'actor': payer,
        'object': identity,
        'kind': 'spell',
        'origin': 'stack',
        'counterable': False,
        'object_controller': 'c',
    }
    pending = Observation('card-exiled', move, {}, trigger=incoming)
    return Payment(edge, 'first', pending, 'exile', 'exile-' + identity, True)


def library(graph, position=0):
    (edge,) = graph.select(Selector(position, 'card-exiled', origin='library'))
    entry = Observation('artifact-enters', {'actor': 'you', 'object': edge.object_id}, {})
    members = tuple(
        row(owner + str(i), i, owner=owner, position=None, resolution={'type_line': 'Land' if i == 2 else 'Creature'})
        for owner, size in [('a', 3), ('b', 2)]
        for i in range(1, size + 1)
    )
    facts = {'actor': 'a', 'object': 'a1', 'object_owner': 'a', 'origin': 'library', 'token': False, 'library_rank': 1}
    pending = Observation('card-exiled', facts, {}, trigger=entry)
    return LibraryDeposit(
        edge, 'first', pending, 'exile', 'exile-a1', True, members, CandidatePool(members, True, ('a', 'b'))
    )


def proposal(graph, *, previous=False):
    deposit = payment(graph, 'y', 'a') if previous else library(graph)
    identity = 'y' if previous else 'a1'
    card = Member(identity, 'object', owner='a', zone='exile', token=False, resolution={'type_line': 'Creature'})
    return LinkedProposal(payment(graph), deposit, card, 'exile-' + identity)


def check(graph, offered, *, active: bool | None = True, position=0, **changes):
    action = cast(
        **({'subject': offered.card.identity, 'origin': 'exile', 'actor': 'b', 'origin_player': None} | changes)
    )
    (grant,) = [r for r in graph.regulations_for(action) if r.edge.position == position]
    decision = grant.bind(graph, action, source(grant, active=active))
    return qualifies(graph, decision, offered)


@pytest.mark.parametrize('previous', [False, True])
def test_prior_card_survives_redirected_price_but_cannot_cross_exiles(previous):
    graph = deck(issuer(), issuer())
    offer = proposal(graph, previous=previous)
    assert check(graph, offer) is True
    redirect = replace(offer.payment, destination='hand', occurrence=None)
    assert check(graph, replace(offer, payment=redirect)) is True
    assert check(graph, replace(offer, payment=replace(redirect, started=False))) is False
    assert check(graph, replace(offer, payment=replace(redirect, started=None))) is None
    assert check(graph, replace(offer, deposit=replace(offer.deposit, destination='hand'))) is False
    assert check(graph, replace(offer, deposit=replace(offer.deposit, incarnation='second'))) is False
    foreign = payment(graph, 'y', 'a', 1) if previous else library(graph, 1)
    assert check(graph, replace(offer, deposit=foreign)) is False
    assert check(graph, replace(offer, payment=payment(graph, position=1))) is False
    assert check(graph, replace(offer, occurrence='returned')) is False
    assert check(graph, replace(offer, occurrence=None)) is None
    assert check(graph, replace(offer, card=replace(offer.card, zone='hand'))) is False
    assert check(graph, offer, subject='decoy') is False
    assert check(graph, offer, actor='a') is False
    assert check(graph, offer, origin='hand') is False
    assert check(graph, offer, active=False) is False
    assert check(graph, offer, active=None) is None
    assert check(graph, offer) is True


def test_only_this_offer_excludes_the_payment_occurrence():
    graph = deck(issuer())
    original = proposal(graph, previous=True)
    current = replace(
        original, deposit=original.payment, card=replace(original.card, identity='w', owner='b'), occurrence='exile-w'
    )
    assert check(graph, current) is False
    assert check(graph, replace(current, payment=payment(graph, 'another'))) is True
    assert check(graph, replace(original, payment=replace(original.payment, occurrence=original.occurrence))) is False
    assert check(graph, replace(original, deposit=replace(original.deposit, started=False))) is False
    assert check(graph, original) is True


@pytest.mark.parametrize(
    ('trigger_fields', 'price_fields', 'expected'),
    [
        ({'origin': 'exile'}, {}, False),
        ({'object_owner': 'c'}, {}, False),
        ({'object_owner': None}, {}, None),
        ({'caster': 'c'}, {}, False),
        ({'cast': False}, {}, False),
        ({'origin_player': 'c'}, {}, False),
        ({'cast_id': 'other'}, {'cast_id': 'cast'}, False),
        ({}, {'caster': 'c'}, False),
        ({'object': 'different'}, {}, False),
        ({}, {'actor': 'a'}, False),
        ({}, {'origin': 'graveyard'}, False),
        ({}, {'origin': None}, None),
        ({}, {'kind': 'ability'}, False),
        ({}, {'object': None}, None),
    ],
)
def test_only_the_caster_can_pay_with_that_spell(trigger_fields, price_fields, expected):
    graph = deck(issuer())
    offer = proposal(graph)
    move = offer.payment.pending
    assert move.trigger
    incoming = replace(move.trigger, facts=move.trigger.facts | trigger_fields)
    attempt = replace(move, facts=move.facts | price_fields, trigger=incoming)
    assert check(graph, replace(offer, payment=replace(offer.payment, pending=attempt))) is expected
    assert check(graph, offer) is True


def test_entry_and_payment_are_independent_and_library_prefix_includes_lands():
    graph = deck(issuer())
    offer = proposal(graph)
    seed = offer.deposit
    assert isinstance(seed, LibraryDeposit) and seed.pool
    one, two, three, *other = seed.members
    for missing in (
        replace(seed, resolved=False),
        replace(seed, members=(one, three, *other)),
        replace(seed, members=(one, replace(two, owner='b'), three, *other)),
        replace(seed, members=(one, replace(two, facts={'library_rank': 4}), three, *other)),
    ):
        assert check(graph, replace(offer, deposit=missing)) is False
        assert check(graph, proposal(graph, previous=True)) is True
    assert check(graph, replace(offer, deposit=replace(seed, pool=replace(seed.pool, complete=False)))) is None
    assert check(graph, offer) is True


def test_renamed_suppliers_and_spells_still_obey_card_and_cel_filters():
    graph = deck(issuer('Other', seed='start', payment='price', fragment='t:creature', eligibility='mana_value < 3'))
    offer = proposal(graph, previous=True)
    assert check(graph, offer, mana_value=2) is True
    assert check(graph, offer, mana_value=3) is False
    assert check(graph, offer, mana_value=None) is None
    assert check(graph, replace(offer, card=replace(offer.card, resolution={'type_line': 'Instant'}))) is False
    assert check(graph, offer, mana_value=2) is True


def test_unlinked_payment_does_not_admit_a_free_offer():
    entry, hand = declarations()
    pay, offer = hand['effects']
    for bad in (dict(offer, payment=None), dict(offer, payment='other'), dict(offer, after=[ref('deposit', 'action')])):
        graph = deck((issuer()[0], packet(entry, dict(hand, effects=[pay, bad]))))
        assert graph.gaps and not graph.regulations
        assert graph.select(Selector(0, 'card-exiled', origin='library'))


def test_missing_and_foreign_receipts_never_rescue_membership():
    graph = deck(issuer())
    other = deck(issuer())
    offer = proposal(graph)
    assert check(graph, proposal(other)) is False
    assert check(graph, replace(offer, deposit=proposal(other).deposit)) is False
    assert check(graph, replace(offer, deposit=replace(offer.deposit, incarnation=None))) is None
    assert check(graph, replace(offer, payment=replace(offer.payment, occurrence=None))) is None
    assert check(graph, replace(offer, card=replace(offer.card, token=True))) is False
    assert check(graph, replace(offer, card=replace(offer.card, owner='other'))) is False
    move = offer.payment.pending
    assert move.trigger
    for event, answer in ((None, None), (replace(move.trigger, event='spell-copied'), False)):
        attempt = replace(offer.payment, pending=replace(move, trigger=event))
        assert check(graph, replace(offer, payment=attempt)) is answer
    assert check(graph, offer) is True


def test_library_membership_needs_the_selected_card_and_its_own_rank():
    graph = deck(issuer())
    offer = proposal(graph)
    move = offer.deposit.pending
    for fields in ({'library_rank': 2}, {'object': 'decoy'}, {'actor': 'b', 'object_owner': 'b'}):
        wrong = replace(offer.deposit, pending=replace(move, facts=move.facts | fields))
        assert check(graph, replace(offer, deposit=wrong)) is False
    assert check(graph, offer) is True


def test_named_library_producer_cannot_borrow_an_unrelated_selection():
    enter, hand = declarations()
    for mistaken in (dict(enter, id='other'), dict(enter, effects=[dict(enter['effects'][0], result_id='other')])):
        graph = deck((issuer()[0], packet(mistaken, hand)))
        assert graph.gaps
        assert check(graph, proposal(graph)) is False
        assert check(graph, proposal(graph, previous=True)) is True


@pytest.mark.parametrize('location', ['trigger', 'move'])
def test_supplied_cast_payment_must_describe_the_triggering_spell(location):
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    graph = deck(issuer())
    offer = proposal(graph)
    move = offer.payment.pending
    trigger = move.trigger
    assert trigger
    paid = CastPaymentTotal('original', 'w', 'b', 2)

    def with_receipt(receipt):
        incoming = replace(
            trigger,
            facts=trigger.facts | {'cast_id': 'original'},
            cast_payment=receipt if location == 'trigger' else paid,
        )
        observed = replace(move, trigger=incoming, cast_payment=receipt if location == 'move' else None)
        return check(graph, replace(offer, payment=replace(offer.payment, pending=observed)))

    assert with_receipt(paid) is True
    for crossed in [replace(paid, spell='other'), replace(paid, caster='c'), replace(paid, cast_id='later')]:
        assert with_receipt(crossed) is False
    assert with_receipt(paid) is True


def _attempt(
    graph, member, *, resolution: str | None = 'first', tender: str | None = 'new', elected=True, window='first'
):
    from pipeline.transforms.strategy import immediate_cast
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    action = cast(actor='b', subject=member.card.identity, origin='exile', origin_player=None)
    (grant,) = graph.regulations
    decision = grant.bind(graph, action, source(grant, resolution=resolution))
    opportunity = immediate_cast.Opportunity(decision, window, True, member.payment.pending.trigger)
    price = None
    if tender is not None:
        receipt = CastPaymentTotal(tender, action.subject, action.actor, 0)
        price = immediate_cast.Payment(action, window, receipt, True)
    return immediate_cast.evaluate(graph, opportunity, [decision], member, price, elected=elected, legal_spell=True)


@pytest.mark.parametrize('resolution', ['first', None])
def test_omitting_a_resolution_cannot_grant_a_second_choice(resolution):
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph = deck(issuer())
    seed = proposal(graph)
    current = replace(seed.payment, resolution='first')
    one = _attempt(graph, replace(seed, payment=current))
    two = _attempt(
        graph, replace(proposal(graph, previous=True), payment=current), resolution=resolution, tender='next'
    )
    assert one.cast and two.cast
    assert isinstance(one.member, LinkedProposal) and isinstance(two.member, LinkedProposal)
    assert one.member.payment is two.member.payment
    first, second = one.opportunity.decision, two.opportunity.decision
    later = replace(second, source=source(second.regulation, resolution='later'))
    assert compatible_uses(graph, [first, later]) is True
    assert compatible_uses(graph, [first, second]) is False
    assert compatible_uses(graph, [second, first]) is False
    assert compatible_uses(graph, [second, second]) is True
    assert compatible_uses(graph, [later, first]) is True


def test_an_unidentified_resolution_can_use_an_independent_grant_without_displacing_named_uses():
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph = deck(issuer(), issuer())
    a, b = graph.regulations
    x, y, z = (cast(subject=name, origin='exile') for name in ('x', 'y', 'z'))
    first = a.bind(graph, x, source(a, resolution='first'))
    second = a.bind(graph, y, source(a, resolution='second'))
    unknown = a.bind(graph, z, source(a))
    other = b.bind(graph, z, source(b))
    for group in ([unknown, first, second], [second, first, unknown]):
        assert compatible_uses(graph, [*group, other]) is True
        assert compatible_uses(graph, group) is False
        assert compatible_uses(graph, [*group, replace(other, source=source(b, active=None))]) is None
        assert compatible_uses(graph, [other, *group]) is True


def _identified(price, identity, location='both'):
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    move = price.pending
    trigger = move.trigger
    assert trigger
    receipt = CastPaymentTotal(identity, trigger.facts['object'], trigger.facts['actor'], 1)
    if location in ('both', 'fact'):
        trigger = replace(trigger, facts=trigger.facts | {'cast_id': identity})
    if location in ('both', 'trigger'):
        trigger = replace(trigger, cast_payment=receipt)
    if location == 'move':
        move = replace(move, cast_payment=receipt)
    return replace(price, pending=replace(move, trigger=trigger))


@pytest.mark.parametrize('location', ['both', 'fact', 'trigger', 'move'])
def test_triggering_cast_id_cannot_pay_for_the_selected_spell(location):
    graph = deck(issuer())
    seed = proposal(graph)
    member = replace(seed, payment=_identified(seed.payment, 'old', location))
    assert _attempt(graph, member).possible is True
    crossed = _attempt(graph, member, tender='old')
    assert crossed.available is True and crossed.possible is False
    assert crossed.cast is None and not crossed.mana_cost_waived and crossed.no_cast is None
    assert _attempt(graph, member, tender='old', elected=False).no_cast is True
    assert _attempt(graph, member, tender=None).possible is None
    assert _attempt(graph, seed, tender='old').possible is True
    restored = _attempt(graph, member)
    assert restored.cast and restored.cast.cast_id == 'new' and restored.mana_cost_waived


@pytest.mark.parametrize('payment_id, source_id', [('first', None), (None, 'first'), ('first', 'first'), (None, None)])
def test_prior_hand_payment_cannot_belong_to_this_resolution(payment_id, source_id):
    graph = deck(issuer())
    previous = proposal(graph, previous=True)
    assert isinstance(previous.deposit, Payment)
    current = replace(previous.payment, resolution=payment_id)
    prior = replace(previous.deposit, resolution='earlier')
    valid = replace(previous, payment=current, deposit=prior)
    same = replace(valid, deposit=replace(prior, resolution='first'))
    assert _attempt(graph, valid, resolution=source_id).possible is True
    if payment_id:
        assert check(graph, same) is False
    assert _attempt(graph, same, resolution=source_id).available is False
    assert _attempt(graph, replace(same, deposit=previous.deposit), resolution=source_id).possible is True
    assert _attempt(graph, replace(proposal(graph), payment=current), resolution=source_id).possible is True
    assert _attempt(graph, valid, resolution=source_id).possible is True


def test_prior_hand_cast_cannot_also_be_the_current_or_new_cast():
    graph = deck(issuer())
    member = proposal(graph, previous=True)
    assert isinstance(member.deposit, Payment)
    prior = _identified(member.deposit, 'older', 'move')
    original = replace(member, payment=_identified(member.payment, 'old'), deposit=prior)
    assert _attempt(graph, original).possible is True
    assert check(graph, replace(original, payment=_identified(member.payment, 'older'))) is False
    crossed = _attempt(graph, original, tender='older')
    assert crossed.available is True and crossed.possible is False and crossed.no_cast is None
    assert _attempt(graph, original).possible is True


def test_payment_and_source_cannot_disagree_about_the_resolving_grant():
    graph = deck(issuer())
    seed = proposal(graph)
    offer = replace(seed, payment=replace(seed.payment, resolution='first'))
    (grant,) = graph.regulations
    action = cast(actor='b', subject='a1', origin='exile', origin_player=None)
    for resolution, expected in [('first', True), ('other', False), (None, True), ('first', True)]:
        decision = grant.bind(graph, action, source(grant, resolution=resolution))
        assert qualifies(graph, decision, offer) is expected


def test_only_a_move_id_leaves_the_trigger_unverified_and_cannot_fund_a_new_cast():
    graph = deck(issuer())
    seed = proposal(graph)
    move = seed.payment.pending
    pending = replace(move, facts=move.facts | {'cast_id': 'hand'})
    offered = replace(seed, payment=replace(seed.payment, pending=pending))
    assert _attempt(graph, offered).possible is None
    assert _attempt(graph, offered, tender='hand').possible is False
    assert _attempt(graph, seed).possible is True


def test_distinct_windows_cannot_multiply_one_linked_payment():
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph = deck(issuer())
    seed = proposal(graph)
    current = _identified(seed.payment, 'hand')
    first = _attempt(graph, replace(seed, payment=current))
    previous = proposal(graph, previous=True)

    def later(price):
        return _attempt(graph, replace(previous, payment=price), resolution='next', window='next', tender='second')

    independent = _identified(payment(graph, 'other'), 'unrelated')
    assert first.cast and later(independent).cast
    assert compatible_uses(graph, [first, later(independent)]) is True
    for reused in (current, replace(current, resolution='next'), _identified(payment(graph, 'other'), 'hand')):
        second = later(reused)
        assert second.cast
        # The unbound proposals describe two windows but omit the common hand spell.
        assert compatible_uses(graph, [first.opportunity.decision, second.opportunity.decision]) is True
        assert compatible_uses(graph, [first, second]) is False
        assert compatible_uses(graph, [second, first]) is False
    assert compatible_uses(graph, [first, first]) is True
    assert compatible_uses(graph, [first, later(independent)]) is True


def test_joint_cast_evidence_keeps_unknowns_and_does_not_duplicate_a_proof():
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph = deck(issuer())
    seed = proposal(graph)
    one = _attempt(graph, seed)
    previous = replace(proposal(graph, previous=True), payment=_identified(payment(graph, 'other'), 'hand'))

    def later(tender):
        return _attempt(graph, previous, resolution='second', window='second', tender=tender)

    assert compatible_uses(graph, [one, later('another')]) is True
    assert compatible_uses(graph, [one, later(None)]) is None
    assert compatible_uses(graph, [one, later('new')]) is False
    assert compatible_uses(graph, [one, later('hand')]) is False
    assert compatible_uses(graph, [_attempt(graph, seed, tender='hand'), later('another')]) is False
    assert compatible_uses(graph, [one, replace(one)]) is True
    assert compatible_uses(graph, [one, later('another')]) is True
    with pytest.raises(ValueError):
        compatible_uses(graph, [one, later('another').opportunity.decision])


def test_a_blank_resolution_is_not_an_independent_offer():
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph = deck(issuer())
    (grant,) = graph.regulations
    first = grant.bind(graph, cast(origin='exile'), source(grant, resolution='first'))
    for resolution, expected in [('later', True), (' ', False), (None, False), ('later', True)]:
        second = grant.bind(graph, cast(origin='exile'), source(grant, resolution=resolution))
        assert compatible_uses(graph, [first, second]) is expected


def test_the_current_payment_cannot_change_the_triggering_card_owner():
    graph = deck(issuer())
    member = proposal(graph)
    payment = member.payment
    pending = payment.pending
    assert check(graph, member) is True
    conflict = replace(pending, facts=pending.facts | {'object_owner': 'a'})
    assert check(graph, replace(member, payment=replace(payment, pending=conflict))) is False
    missing = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge is not payment.edge))
    assert check(missing, member) is None
    assert check(graph, member) is True


@pytest.mark.parametrize('position,expected', [(2, False), (None, None)])
def test_a_known_deposit_cannot_borrow_another_cards_casting_face(position, expected):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card as face

    graph = deck(
        issuer(),
        (dict(face('First', 'Artifact', mana_cost='{3}'), cmc=3), packet()),
        (dict(face('Second', 'Artifact', mana_cost='{3}'), cmc=3), packet()),
    )
    member = proposal(graph)
    deposit = member.deposit
    assert isinstance(deposit, LibraryDeposit) and deposit.pool
    first, *others = deposit.members
    members = (replace(first, position=1, resolution={'type_line': 'Artifact'}), *others)
    deposit = replace(deposit, members=members, pool=replace(deposit.pool, members=members))
    card = replace(member.card, position=1, resolution=None)
    selected = replace(member, deposit=deposit, card=card)
    assert check(graph, selected, mana_value=3) is True
    changed = replace(selected, card=replace(card, position=position))
    assert check(graph, changed, mana_value=3) is expected
    assert check(graph, selected, mana_value=3) is True


@pytest.mark.parametrize('previous', [False, True])
def test_distinct_hand_casts_cannot_spend_the_same_exiled_card_twice(previous):
    from pipeline.transforms.strategy.regulations import compatible_uses

    graph = deck(issuer())
    seed = proposal(graph, previous=previous)
    first = _attempt(graph, replace(seed, payment=_identified(seed.payment, 'hand')))
    other = _identified(payment(graph, 'other'), 'next-hand')

    def later(member):
        return _attempt(graph, replace(member, payment=other), resolution='next', window='next', tender='second')

    second = later(seed)
    assert first.cast and second.cast
    assert compatible_uses(graph, [first, replace(first)]) is True
    assert compatible_uses(graph, [first, later(proposal(graph, previous=not previous))]) is True
    returned = replace(seed, deposit=replace(seed.deposit, occurrence='again'), occurrence='again')
    assert compatible_uses(graph, [first, later(returned)]) is True
    assert compatible_uses(graph, [first, later(replace(seed, occurrence=None))]) is None
    assert compatible_uses(graph, [first, second]) is False
    assert compatible_uses(graph, [second, first]) is False
