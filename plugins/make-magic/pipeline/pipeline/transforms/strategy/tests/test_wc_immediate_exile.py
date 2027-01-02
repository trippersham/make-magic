"""A private search offers only the card actually moved by this resolution."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import immediate_exile as private
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.immediate_cast import Opportunity, Payment, evaluate
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_bargain import BARGAIN, KEYWORD, offer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

CLAUSE = (
    'If this spell was bargained, you may cast the exiled card without paying its mana cost '
    'if its mana value is 3 or less.'
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def search_action():
    text = (
        f'{BARGAIN}\nSearch your library for a card, exile it face down, then shuffle. {CLAUSE} '
        'Put the exiled card into your hand if it was not cast this way.'
    )
    search = dict(
        RESULT,
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=1,
        optional=False,
        result_id='find',
        found=dict(OBJ, zone='library', destination='exile', token=False),
    )
    exile = dict(
        RESULT,
        event='card-exiled',
        subject=ref('find', 'found'),
        after=[ref('find', 'action')],
        result_id='away',
        optional=False,
    )
    shuffle = dict(RESULT, event='library-shuffled', subject=ref('you'), optional=False)
    binding = {'kind': 'exiled-card', 'exiled': 'away', 'face_down': True, 'payment': 'bargain', 'fallback': 'return'}
    rule = {
        'kind': 'regulate',
        'operation': 'cast',
        'clause': CLAUSE,
        'duration': 'during-resolution',
        'timing': None,
        'limit': None,
        'eligibility': 'actor == controller && mana_value <= 3',
        'consequence': {'kind': 'allow-immediate', 'origin': 'exile', 'mana_cost': 'waived', 'binding': binding},
    }
    grant = dict(RESULT, provision=rule, after=[ref('away', 'action')])
    hand = dict(
        RESULT,
        event='card-moved-from-exile',
        subject=ref('away'),
        after=[ref('away', 'action')],
        optional=False,
        result_id='return',
    )
    action = dict(SPELL, line=2, moves_library=True, effects=[search, exile, shuffle, grant, hand])
    return card('Study', 'Sorcery', text, mana_cost='{2}{U}'), action


def issuer():
    source, action = search_action()
    return source, archived_packet(action, keywords=[KEYWORD])


def test_search_supplies_the_exact_exile_and_only_a_conditional_hand_move():
    graph = deck(issuer())
    assert not graph.gaps
    (grant,) = graph.regulations
    search, exile, shuffle, hand = [
        graph.select(Selector(0, event))[0]
        for event in ('search-library', 'card-exiled', 'library-shuffled', 'card-moved-from-exile')
    ]
    assert exile.output and hand.output
    assert exile.output.origin == 'library' and exile.from_results == (search.branch,)
    assert hand.output.origin == 'exile' and hand.output.destination == 'hand'
    assert hand.from_results == grant.edge.after == (exile.branch,)
    assert not graph.dependencies(shuffle)
    assert grant.verb == 'regulate' and not grant.edge.output
    assert not [a for a in graph.abilities if a.line == 2 and a.output and a.output.event == 'spell-cast']


def build(subject=None, *extras):
    from pipeline.transforms.strategy.tests.test_wc_entry_projection import listener

    subject = subject or (dict(card('Candidate', 'Creature', mana_cost='{3}'), cmc=3), packet())
    return deck(
        issuer(),
        subject,
        listener('card-exiled', origin='library'),
        listener('card-moved-from-exile', origin='exile', destination='hand'),
        *extras,
    )


def route(graph, value=3, permanent=True, /, **changes):
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
    from pipeline.transforms.strategy.immediate_exile import ExiledProposal, exile
    from pipeline.transforms.strategy.participant_assignments import Member

    (grant,) = [r for r in graph.regulations if r.edge.position == 0]
    action = cast(
        **(
            {
                'subject': 'k',
                'origin': 'exile',
                'origin_player': None,
                'mana_value': value,
                'permanent_spell': permanent,
            }
            | changes
        )
    )
    d = grant.bind(graph, action, source(grant))
    (price,) = graph.select(Selector(0, 'permanent-sacrificed'))
    found = Member('k', 'object', position=1, owner='a', zone='library', token=False)
    receipt = exile(graph, d, found, nonempty=True, window='first', occurrence='private')
    spell = Observation('spell-cast', {'object': '0', 'actor': 'you', 'caster': 'a', 'cast_id': 'first'}, {})
    proposal = ExiledProposal(
        'first',
        found,
        True,
        receipt,
        replace(found, zone='exile'),
        'private',
        'a',
        spell,
        True,
        (offer(price, token=True),),
    )
    payment = Payment(action, 'first', CastPaymentTotal('new', action.subject, 'a', 1), True, additional_mana=1)
    return Opportunity(d, 'first', True), proposal, payment


def use(graph, window, member, price, elected: bool | None = True, legal: bool | None = True):
    action = window.decision.action
    decisions = [
        window.decision,
        *(r.bind(graph, action, source(r)) for r in graph.regulations_for(action) if r.edge.position != 0),
    ]
    return evaluate(graph, window, decisions, member, price, elected=elected, legal_spell=legal)


def test_exile_and_fallback_require_distinct_proof_and_share_one_participant():
    graph = build()
    assert not graph.gaps
    window, member, price = route(graph)
    decision = window.decision
    assert (
        member.exiled
        and member.exiled.observed
        and member.exiled.observed.completed
        and member.exiled.observed.facts['face_down'] is True
    )
    assert not member.exiled.observed.objects
    assert decision.permits() is None
    result = use(graph, window, member, price)
    assert result.possible is True and result.cast is price.receipt
    assert private.fallback(graph, decision, member, result) is None
    declined = use(graph, window, member, None, False)
    receipt = private.fallback(graph, decision, member, declined)
    assert receipt and receipt.completed and receipt.facts['object'] == 'k'
    assert receipt.facts['destination'] == 'hand' and receipt.facts['origin'] == 'exile'
    assert receipt.facts['actor'] == 'you' and not receipt.objects
    hand = Selector(0, 'card-moved-from-exile')
    exile = Selector(0, 'card-exiled')

    def heard(view, move, position, participant=1):
        return observe(view, move, Selector(position, 'draw-a-card'), participant=participant).status

    assert heard(graph, hand, 3) == 'unknown'
    assert heard(graph, exile, 2) == 'unknown'
    expected = private.project(graph, decision, member, declined)
    assert heard(expected, hand, 3) == 'supported'
    assert heard(expected, hand, 3, 2) != 'supported'
    assert heard(expected, exile, 2) == 'supported'
    assert heard(private.project(graph, decision, member, result), hand, 3) == 'incompatible'
    assert heard(graph, hand, 3) == 'unknown'


def test_search_empty_unknown_and_illegal_no_find_do_not_remove_shuffle():
    graph = build()
    window, m, price = route(graph)
    d = window.decision
    assert m.found
    for nonempty, valid, empty in [(True, True, False), (False, False, True), (None, None, None)]:
        assert private.search(graph, d, m.found, nonempty=nonempty) is valid
        assert private.search(graph, d, None, nonempty=nonempty) is empty
        absent = replace(m, found=None, nonempty=nonempty, card=None, exiled=None)
        result = use(graph, window, absent, price)
        assert result.cast is None and private.fallback(graph, d, absent, result) is None
        (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
        assert not graph.dependencies(shuffle)
    for change in [{'zone': 'hand'}, {'owner': 'other'}, {'token': True}, {'position': 0}, {'kind': 'spell'}]:
        assert private.search(graph, d, replace(m.found, **change), nonempty=True) is False


def test_payment_access_choice_and_costs_are_independent_of_the_two_movements():
    graph = build()
    w, m, p = route(graph)
    (cost,) = graph.select(Selector(0, 'permanent-sacrificed'))

    def check(member=m, price: Payment | None = p, elected: bool | None = True, legal: bool | None = True):
        r = use(graph, w, member, price, elected, legal)
        return r.possible, r.cast is not None, private.fallback(graph, w.decision, member, r) is not None

    cast_only = (True, True, False)
    hand_only = (False, False, True)
    unknown = (None, False, False)
    assert check() == cast_only
    assert check(replace(m, payments=(offer(cost, 'Artifact', token=False),))) == cast_only
    assert check(replace(m, payments=(offer(cost, 'Enchantment', object_owner='opponent'),))) == cast_only
    for payment in [
        offer(cost, token=False),
        offer(cost, 'Artifact', object_controller='opponent'),
        offer(cost, token=True, cast_id='other'),
        offer(cost, token=True, amount=2),
    ]:
        assert check(replace(m, payments=(payment,))) == hand_only
    assert check(replace(m, bargained=False, payments=())) == hand_only
    assert check(replace(m, viewer='other')) == hand_only
    assert check(replace(m, viewer=None)) == unknown
    assert check(replace(m, bargained=None)) == unknown
    assert check(replace(m, payments=())) == unknown
    assert check(replace(m, payments=(offer(cost),))) == unknown
    assert check(price=replace(p, alternative=True)) == hand_only
    assert check(price=replace(p, selected_x=1)) == hand_only
    assert check(price=replace(p, extras_paid=False)) == hand_only
    assert check(price=replace(p, additional_mana=2)) == hand_only
    assert check(price=replace(p, additional_mana=2, reduction=1)) == cast_only
    assert check(price=None) == unknown
    assert check(elected=None) == unknown
    assert check(legal=None) == unknown
    assert check(elected=False) == hand_only
    assert check(legal=False) == hand_only
    assert check() == cast_only


def test_receipts_cannot_cross_cards_occurrences_abilities_or_choices():
    graph = build()
    w, m, p = route(graph)
    d = w.decision
    foreign = route(build())[1]
    assert m.found and m.card and m.exiled and m.exiled.observed
    exiled = m.exiled
    seen = m.exiled.observed

    def changed(**facts):
        return replace(exiled, observed=replace(seen, facts=seen.facts | facts))

    for member in [
        replace(m, exiled=None),
        replace(m, occurrence='later'),
        replace(m, occurrence=None),
        replace(m, card=replace(m.card, zone='graveyard')),
        replace(m, card=replace(m.card, identity='j')),
        replace(m, found=replace(m.found, identity='j')),
        replace(m, card=replace(m.card, position=2)),
        replace(m, exiled=foreign.exiled),
        replace(m, exiled=changed(face_down=False)),
        replace(m, exiled=changed(face_down=1)),
        replace(m, exiled=changed(destination='hand')),
        replace(m, exiled=changed(cast_id='other')),
        replace(m, exiled=replace(m.exiled, observed=None)),
        replace(m, nonempty=None),
    ]:
        result = use(graph, w, member, p)
        assert not result.cast and not private.fallback(graph, d, member, result)
    declined = use(graph, w, m, None, False)
    assert private.fallback(graph, d, replace(m), declined) is None
    assert private.fallback(graph, d, m, use(graph, replace(w, active=False), m, p)) is None
    assert private.fallback(graph, d, m, use(graph, replace(w, window='later'), m, p)) is None
    for changes in [{'subject': 'j'}, {'origin': 'hand'}, {'actor': 'other'}]:
        other, candidate, price = route(graph, **changes)
        result = use(graph, other, candidate, price)
        assert result.possible is False
        assert private.fallback(graph, other.decision, candidate, result) is None
    assert private.fallback(graph, d, m, declined)


def test_declined_card_does_not_authorize_an_unrelated_pending_return():
    graph = build()
    w, m, p = route(graph)
    r = use(graph, w, m, p, False)
    scoped = private.project(graph, w.decision, m, r)
    receipt = private.fallback(graph, w.decision, m, r)
    (edge,) = graph.select(Selector(0, 'card-moved-from-exile'))
    assert receipt
    pending = replace(receipt, completed=False)
    assert graph.bind_pending(edge, pending)[0] is None
    assert scoped.bind_pending(edge, pending)[0] is True
    for key, value in [
        ('object', 'other'),
        ('cast_id', 'foreign'),
        ('occurrence', 'reentered'),
        ('object_owner', 'opponent'),
    ]:
        assert scoped.bind_pending(edge, replace(pending, facts=pending.facts | {key: value}))[0] is False


@pytest.mark.parametrize(
    'face,value,expected', [('Left', 3, True), ('Right', 5, False), ('Right', 3, False), (None, 3, None)]
)
def test_cast_uses_the_selected_half_and_never_borrows_a_mana_value(face, value, expected):
    from pipeline.transforms.strategy.tests.test_wc_fuse import source as split

    graph = build(split(face, costs=('{2}{W}', '{4}{U}')))
    w, m, p = route(graph, value, False)
    result = use(graph, w, m, p)
    assert result.possible is expected
    assert (private.fallback(graph, w.decision, m, result) is not None) == (expected is False)


def test_a_land_can_be_found_and_returned_but_never_cast():
    graph = build((card('Island', 'Basic Land — Island'), packet()))
    w, m, p = route(graph, 0)
    result = use(graph, w, m, p)
    assert result.possible is False and private.fallback(graph, w.decision, m, result)


@pytest.mark.parametrize(
    'index,fields',
    [
        (0, {'maximum': 2}),
        (0, {'optional': True}),
        (0, {'library_owner': ref('opponent')}),
        (1, {'after': []}),
        (1, {'subject': ref('find', 'subject')}),
        (3, {'after': [ref('find', 'action')]}),
        (4, {'after': []}),
        (4, {'subject': ref('find', 'found')}),
        (4, {'optional': True}),
    ],
)
def test_misbound_or_optional_movements_do_not_supply_the_grant(index, fields):
    from pipeline.transforms.strategy.ability_contract import Extraction

    owner, doc = issuer()
    draft = doc.model_dump(mode='json', by_alias=True)
    draft['abilities'][0]['effects'][index].update(fields)
    graph = deck((owner, Extraction.model_validate(draft)))
    assert graph.gaps and not graph.regulations
    assert not deck(issuer()).gaps


def test_deleting_the_supplier_does_not_borrow_another_ability_or_grant():
    graph = build()
    w, m, p = route(graph)
    for event in ['search-library', 'card-exiled', 'spell-cast']:
        (edge,) = graph.select(Selector(0, event))
        missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not edge))
        assert use(missing, w, m, p).possible is None
        assert private.fallback(missing, w.decision, m, use(missing, w, m, p)) is None
        assert use(graph, w, m, p).possible is True
    (hand,) = graph.select(Selector(0, 'card-moved-from-exile'))
    missing = replace(graph, abilities=tuple(e for e in graph.abilities if e is not hand))
    assert private.fallback(missing, w.decision, m, use(missing, w, m, p, False)) is None
    assert use(missing, w, m, p).possible is True


def test_spending_ban_survives_waiver_and_does_not_block_free_cast():
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import spell

    subject, doc = spell(mana='{3}', yard=False, methods=())
    graph = build((dict(subject, cmc=3), doc))
    assert not graph.gaps
    w, m, p = route(graph, subject='1')
    assert m.found and m.card
    found = replace(m.found, identity='1')
    receipt = private.exile(graph, w.decision, found, nonempty=True, window='first', occurrence='private')
    m = replace(m, found=found, card=replace(m.card, identity='1'), exiled=receipt)
    result = use(graph, w, m, p)
    assert result.possible is False and private.fallback(graph, w.decision, m, result)
    free = replace(p, receipt=replace(p.receipt, mana_spent=0), reduction=1)
    assert use(graph, w, m, free).cast is free.receipt


def test_hidden_characteristics_never_supply_a_public_type_listener():
    from pipeline.transforms.strategy.tests.test_wc_entry_projection import listener

    graph = deck(
        issuer(),
        (dict(card('Body', 'Creature'), cmc=3), packet()),
        listener('card-exiled', origin='library', fragment='t:creature'),
    )
    w, m, p = route(graph)
    projected = private.project(graph, w.decision, m, use(graph, w, m, p))
    assert observe(projected, Selector(0, 'card-exiled'), Selector(2, 'draw-a-card'), participant=1).status == 'unknown'


def test_single_search_cannot_supply_two_distinct_immediate_offers_with_the_same_fallback():
    from pipeline.transforms.strategy.ability_contract import Extraction

    owner, doc = issuer()
    draft = doc.model_dump(mode='json', by_alias=True)
    effects = draft['abilities'][0]['effects']
    effects.insert(3, effects[3])
    graph = deck((owner, Extraction.model_validate(draft)))
    assert graph.gaps and not graph.regulations


def test_bargain_uses_the_bound_cast_identity_even_when_only_the_receipt_supplies_it():
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    graph = build()
    w, m, p = route(graph)
    assert m.spell
    total = CastPaymentTotal('first', '0', 'a', 3)
    pending = replace(m.spell, facts={'object': '0', 'actor': 'you'}, cast_payment=total)
    payment = replace(
        m.payments[0], facts={k: v for k, v in m.payments[0].facts.items() if k != 'cast_id'}, cast_payment=total
    )

    def check(spell, charge=m.payments[0]):
        proposal = replace(m, spell=spell, payments=(charge,))
        result = use(graph, w, proposal, p)
        assert private.qualifies(graph, w.decision, proposal) is result.possible
        return result.possible

    assert check(pending) is True
    assert check(pending, payment) is True
    assert check(replace(pending, cast_payment=None)) is None
    for field, value in [('caster', 'other'), ('cast_id', 'other')]:
        assert check(replace(pending, facts=pending.facts | {field: value})) is False
        other = replace(total, **{field: value})
        assert check(replace(pending, cast_payment=other), replace(payment, cast_payment=other)) is False
    assert check(replace(pending, cast_payment=replace(total, spell='other'))) is False
    assert check(pending, replace(payment, cast_payment=replace(total, mana_spent=2))) is False
    assert check(pending) is True
    assert pending.facts == {'object': '0', 'actor': 'you'}


def test_a_caster_cannot_rename_the_subject_to_evade_its_own_prohibition():
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import spell

    subject, doc = spell(mana='{3}', yard=False, methods=())
    graph = build((dict(subject, cmc=3), doc))
    window, member, price = route(graph)
    assert use(graph, window, member, price).possible is False
    free = replace(price, receipt=replace(price.receipt, mana_spent=0), additional_mana=0)
    assert use(graph, window, member, free).possible is True
    assert use(graph, window, member, price).possible is False


def test_an_alternative_list_cannot_establish_the_unique_found_card():
    from pipeline.transforms.strategy.ability_contract import Extraction

    owner, doc = issuer()
    draft = doc.model_dump(mode='json', by_alias=True)
    draft['abilities'][0]['effects'][1]['subject'] = ref(['find', 'another'], 'found')
    graph = deck((owner, Extraction.model_validate(draft)))
    assert graph.gaps and not graph.regulations


def test_the_declaration_controls_access_filter_and_payment_on_another_search():
    from pipeline.transforms.strategy.ability_contract import Extraction

    owner, doc = issuer()
    draft = doc.model_dump(mode='json', by_alias=True)
    effects = draft['abilities'][0]['effects']
    effects[0]['found']['fragment'] = 't:creature'
    clause = 'You may cast the exiled card without paying its mana cost.'
    provision = effects[3]['provision']
    provision.update(clause=clause, eligibility='actor == controller')
    provision['consequence']['binding'].update(payment=None, face_down=False)
    text = (
        owner['oracle_text']
        .replace(CLAUSE, clause)
        .replace('for a card, exile it face down', 'for a creature card, exile it')
    )
    graph = deck(
        (dict(owner, oracle_text=text), Extraction.model_validate(draft)),
        (dict(card('Body', 'Creature'), cmc=7), packet()),
        (card('Other', 'Instant'), packet()),
    )
    assert not graph.gaps
    w, m, p = route(graph, 7)
    assert m.found and m.exiled and m.exiled.observed
    assert m.exiled.observed.facts['face_down'] is False
    candidate = replace(m, viewer=None, bargained=None, spell=None, payments=())
    assert use(graph, w, candidate, p).cast is p.receipt
    assert private.search(graph, w.decision, None, nonempty=True) is True
    assert private.search(graph, w.decision, replace(m.found, position=2), nonempty=True) is False


def test_changing_the_searcher_cannot_reuse_the_first_players_exile():
    graph = build()
    w, m, _ = route(graph)
    assert m.found and m.card
    grant = w.decision.regulation
    other = grant.bind(
        graph,
        cast(subject='k', origin='exile', actor='b', origin_player=None, mana_value=3),
        source(grant, controller='b'),
    )
    foreign = replace(
        m, found=replace(m.found, owner='b'), card=replace(m.card, owner='b'), bargained=False, viewer='b'
    )
    result = use(graph, replace(w, decision=other), foreign, None, False)
    assert not private.fallback(graph, other, foreign, result)


def hand_evidence(graph, window, member, result):
    decision = window.decision
    receipt = private.fallback(graph, decision, member, result)
    view = private.project(graph, decision, member, result)
    exile = observe(view, Selector(0, 'card-exiled'), Selector(2, 'draw-a-card'), participant=1)
    assert exile.status == 'supported' and len(exile.witnesses) == 1
    hand = observe(view, Selector(0, 'card-moved-from-exile'), Selector(3, 'draw-a-card'), participant=1)
    if receipt:
        assert receipt.completed and receipt.facts['object'] == 'k' and receipt.facts['destination'] == 'hand'
    return receipt is not None, hand.status, [w.participant for w in hand.witnesses]


def test_only_a_surviving_return_can_supply_the_hand_listener():
    from pipeline.transforms.strategy.tests.test_ability_compiler import trigger
    from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, modifier

    def prohibition(subject, **changes):
        match = trigger('card-moved-from-exile', actor='either', origin='exile', destination='hand', **changes)
        return modifier(subject, f"{subject} can't move from exile to hand.", match['match'], BAN)

    graph = build(None, prohibition('Cards'), prohibition('Creature cards', fragment='t:creature'))
    assert not graph.gaps
    ban, hidden = graph.modifiers
    window, member, _ = route(graph)

    def decline(*modifiers):
        offered = replace(member, modifiers=modifiers)
        result = use(graph, window, offered, None, False)
        return hand_evidence(graph, window, offered, result)

    returned = (True, 'supported', [('printed', 1)])
    assert decline() == returned
    assert decline(ban) == (False, 'incompatible', [])
    assert decline(hidden) == (False, 'unknown', [])
    assert decline(hidden, ban) == (False, 'incompatible', [])
    assert decline() == returned


def test_a_foreign_resolution_cannot_consume_the_exile_even_on_decline():
    graph = build()
    window, member, price = route(graph)
    grant = window.decision.regulation
    for resolution, same in [('first', True), ('different', False), ('first', True)]:
        decision = grant.bind(graph, window.decision.action, source(grant, resolution=resolution))
        offer_window = replace(window, decision=decision)
        assert (use(graph, offer_window, member, price).cast is not None) is same
        declined = use(graph, offer_window, member, None, False)
        expected = (True, 'supported', [('printed', 1)]) if same else (False, 'incompatible', [])
        assert hand_evidence(graph, offer_window, member, declined) == expected
        assert private.qualifies(graph, decision, member) is same


def test_a_foreign_tender_cannot_substitute_for_declining_the_offer():
    graph = build()
    window, member, price = route(graph)
    for tender in (
        replace(price, window='later'),
        replace(price, receipt=replace(price.receipt, caster='other')),
        replace(price, receipt=replace(price.receipt, cast_id=member.window)),
        replace(price, receipt=replace(price.receipt, spell='different')),
    ):
        attempted = use(graph, window, member, tender)
        assert attempted.available is True and attempted.possible is False and attempted.cast is None
        assert hand_evidence(graph, window, member, attempted) == (False, 'unknown', [])
        declined = use(graph, window, member, tender, False)
        assert hand_evidence(graph, window, member, declined) == (True, 'supported', [('printed', 1)])
    uncertain = use(graph, window, member, replace(price, extras_paid=None))
    assert uncertain.possible is None and uncertain.cast is None
    assert hand_evidence(graph, window, member, uncertain) == (False, 'unknown', [])
    paid = use(graph, window, member, price)
    assert paid.cast is price.receipt
    assert hand_evidence(graph, window, member, paid) == (False, 'incompatible', [])


def test_announcing_an_ordinary_spell_reveals_the_private_face_before_payment():
    graph = build()
    window, card, price = route(graph)
    for election, cost, expected in (
        (True, price, True),
        (False, None, False),
        (None, None, None),
        (True, None, True),
        (True, price, True),
    ):
        answer = use(graph, window, card, cost, elected=election)
        assert answer.reveals_face is expected
        if cost is None:
            assert answer.cast is None
    assert use(graph, window, replace(card, exiled=None), price).reveals_face is not True
    assert use(graph, window, replace(card, viewer='wrong'), price).reveals_face is False
    assert use(graph, replace(window, active=False), card, price).reveals_face is False
