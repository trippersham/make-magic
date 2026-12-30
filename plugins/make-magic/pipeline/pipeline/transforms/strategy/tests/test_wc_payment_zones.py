"""A paid card must qualify on its own and share one origin across the entire price."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE as HEADER
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, MAKE, OBJ, SPIRIT, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_cost_events import TAP as SELF_TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_discard_price import discard_spell
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate, sacrifice
from pipeline.transforms.strategy.tests.test_wc_payment_surface import _UNITS
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
TAP, SAC, DISCARD = (_UNITS[i][1] for i in (1, 9, 10))
CAST = {'actor': 'you', 'cast_id': 'first', 'caster': 'a'}
FIELD = {'origin': 'battlefield', 'object_controller': 'you'}
HELD = Member('held', 'object', zone='hand', owner='you', token=False)
OTHER = replace(HELD, identity='other')
CARDS = {key: {'type_line': 'Creature'} for key in ('held', 'other', 'field')}


@pytest.fixture(scope='module')
def reunion():
    source, row = discard_spell(2)
    graph = deck((source, packet(row)))
    assert not graph.gaps and not graph.incomplete
    return graph


def _spell(price, *events, method=None, conditions=(), others=()):
    """Adapter fixture for guards and shared attributes on arbitrary payment slots."""
    text = f'As an additional cost to cast this spell, {price}.\nDraw a card.'
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, events=list(events))}
    row = dict(
        ACTION,
        kind='spell',
        participants=[],
        line=2,
        conditions=list(conditions),
        additional=fee,
        effects=[effect(DRAW)],
    )
    keywords = []
    if method:
        text += f'\n{method}'
        keywords.append(dict(HEADER, line=3, keyword={'name': method.lower(), 'clause': method}))
    graph = deck((card('Offering', 'Instant', text, mana_cost='{1}'), packet(row, keywords=keywords)), *others)
    assert not graph.gaps and not graph.incomplete
    return graph


def _fee(edge, *members, **facts):
    proof = ParticipantEvidence(edge, {'object': members}, {}, 'you') if members else None
    return Observation(edge.output.event, CAST | facts, CARDS, producer_key=edge.key, participants=proof)


def _price(graph, payments, expected, units=('G',)):
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    move = Observation('draw-a-card', dict(CAST, object='you'), CARDS)
    outcome = graph.replace_pending(draw, move, [], payments=payments)
    cast = check(graph, *units, spent=len(units), origin='hand', extras=payments)
    assert cast.route is True
    assert (outcome.permitted, cast.paid, cast.permitted) == (expected,) * 3
    assert bool(outcome.observed and outcome.observed.completed) is (expected is True)


def _discard(graph, edge, fee, expected):
    outcome = graph.replace_pending(edge, fee, [])
    assert graph.bind_pending(edge, fee)[0] is outcome.permitted is expected
    assert bool(outcome.observed and outcome.observed.completed) is (expected is True)
    _price(graph, [fee], expected, ('C', 'R'))


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'identity': 'held'}, False),
        ({'identity': '0'}, False),
        ({'owner': 'opponent'}, False),
        ({'owner': 'b'}, False),
        ({'facts': {'origin_player': 'b'}}, False),
        ({'facts': {'owner': 'b'}}, False),
        ({'facts': {'object_owner': 'a'}}, True),
        ({'facts': {'object_owner': 'b'}}, False),
        ({'token': True}, False),
        ({'zone': 'battlefield'}, False),
        ({'kind': 'player'}, False),
        ({'identity': None}, None),
        ({'owner': None}, None),
    ],
)
def test_each_assigned_discard_must_qualify(reunion, change, expected):
    (edge,) = reunion.payment_components
    for second, want in ((OTHER, True), (replace(OTHER, **change), expected), (OTHER, True)):
        fee = _fee(edge, HELD, second, object='held', origin='hand', object_owner='you', quantity=2)
        _discard(reunion, edge, fee, want)


def test_assignment_binds_the_paid_group_without_requiring_an_inventory(reunion):
    (edge,) = reunion.payment_components
    receipt = _fee(edge, object='held', quantity=2)
    for payment, expected in (
        (receipt, True),
        (_fee(edge, HELD, object='held', quantity=2), None),
        (_fee(edge, HELD, OTHER, replace(HELD, identity='extra'), object='held'), False),
        (_fee(edge, HELD, OTHER, object='other'), False),
        (_fee(edge, HELD, OTHER, second='held'), False),
        (_fee(edge, HELD, OTHER, second_token=True), False),
        (_fee(edge, HELD, replace(OTHER, owner='a')), True),
        (receipt, True),
    ):
        _discard(reunion, edge, payment, expected)


def test_explicit_second_discard_uses_the_same_selection_as_an_assignment(reunion):
    (edge,) = reunion.payment_components
    for second, expected in (('other', True), ('held', False), (None, None), ('0', False), ('other', True)):
        fee = _fee(edge, object='held', object_owner='you', second=second, second_owner='you')
        _discard(reunion, edge, fee, expected)


def test_artist_needs_distinct_occurrences_even_for_the_same_forest():
    text = (
        '{2}{U}, {T}, Discard a card, Sacrifice a land: Search your library for up to two basic land cards, '
        'put them onto the battlefield, then shuffle.'
    )
    source = card('Dreamscape Artist', 'Creature — Human Spellshaper', text)
    search = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        found=dict(OBJ, zone='library', destination='battlefield', fragment='t:basic t:land'),
        result_id='search',
    )
    entry = effect(event='land-enters-battlefield', subject=ref('search', 'found'), tapped=None)
    cost = dict(BASE, mana='{2}{U}', events=[SELF_TAP, DISCARD, sacrifice(fragment='t:land')])
    row = dict(activate(cost), effects=[search, entry, effect(event='library-shuffled', subject=ref('you'))])
    graph = deck((source, packet(row)))
    assert not graph.gaps and not graph.incomplete
    tap, discard, land = graph.payment_components
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    forest = card('Forest', 'Basic Land — Forest')
    objects = {'0': source, 'one': forest, 'two': forest}

    def observe(edge, **facts):
        return Observation(
            edge.output.event, {'actor': 'you', 'activation_id': 'first'} | facts, objects, producer_key=edge.key
        )

    tapped = observe(tap, object='0', tapped=False, **FIELD)
    move = observe(shuffle, object='you')
    assert graph.replace_pending(shuffle, move, []).permitted is True
    for identity, use, expected in [
        ('two', 'first', True),
        ('one', 'first', False),
        ('two', 'other', False),
        (None, 'first', None),
        ('two', 'first', True),
    ]:
        held = observe(discard, object='one', object_owner='you', origin='hand', activation_id=use)
        paid = observe(land, object=identity, **FIELD)
        assert graph.replace_pending(discard, held, []).permitted is True
        assert graph.replace_pending(land, paid, []).permitted is (None if identity is None else True)
        for fees in ((tapped, held, paid), (paid, held, tapped)):
            outcome = graph.replace_pending(shuffle, move, [], payments=fees)
            assert outcome.permitted is expected
            assert bool(outcome.observed and outcome.observed.completed) is (expected is True)
    assert graph.replace_pending(shuffle, move, []).permitted is True


@pytest.fixture(scope='module')
def brooch():
    source = card('Null Brooch', 'Artifact', '{2}, {T}, Discard your hand: Counter target noncreature spell.')
    spell = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': '-t:creature', 'guards': []}
    target = named('target', targeting=True, eligible=spell)
    counter = effect(event='spell-countered', subject=ref('target'), unrestricted=True)
    cost = dict(BASE, mana='{2}', events=[SELF_TAP, dict(DISCARD, quantity=None)])
    row = dict(activate(cost, counter), participants=[target], conditions=['Discard your hand'])
    graph = deck((source, packet(row)))
    assert not graph.gaps and not graph.incomplete
    return graph


def _whole_hand(graph, expected, *members, **facts):
    tap, discard = graph.payment_components
    (counter,) = graph.select(Selector(0, 'spell-countered'))
    use = {'actor': 'you', 'activation_id': 'first'}
    objects = CARDS | {'0': graph.cards[0], 'target': {'type_line': 'Instant'}}
    proof = ParticipantEvidence(discard, {'object': members}, {}, 'you') if members else None
    fee = Observation('discard', use | facts, objects, producer_key=discard.key, participants=proof)
    tapped = Observation('became-tapped', dict(use, object='0', tapped=False, **FIELD), objects, producer_key=tap.key)
    move = Observation(
        'spell-countered', dict(use, object='target', origin='stack', object_controller='opponent'), objects
    )
    assert graph.bind_pending(discard, fee)[0] is expected
    for outcome in (
        graph.replace_pending(discard, fee, []),
        graph.replace_pending(counter, move, [], payments=[tapped, fee]),
    ):
        assert outcome.permitted is expected
        assert bool(outcome.observed and outcome.observed.completed) is (expected is True)


@pytest.mark.parametrize('assigned', [False, True])
def test_whole_hand_requires_both_the_guard_and_eligible_members(brooch, assigned):
    for second, hand, expected in [
        (OTHER, True, True),
        (OTHER, None, None),
        (OTHER, False, False),
        (HELD, True, False),
        (replace(OTHER, identity=None), True, None),
        (replace(OTHER, owner='opponent'), True, False),
        (OTHER, True, True),
    ]:
        members = (HELD, second) if assigned else ()
        pair = {} if assigned else {'second': second.identity, 'second_owner': second.owner}
        _whole_hand(
            brooch, expected, *members, object='held', origin='hand', object_owner='you', discard_hand=hand, **pair
        )


@pytest.mark.parametrize('owner', [{'owner': 'you'}, {'origin_player': 'a'}])
def test_first_discard_can_use_its_own_receipt_evidence(reunion, owner):
    (edge,) = reunion.payment_components
    for member, expected in ((OTHER, True), (replace(OTHER, owner=None), None), (OTHER, True)):
        fee = _fee(edge, replace(HELD, owner=None), member, object='held', **owner)
        _discard(reunion, edge, fee, expected)


def test_the_assignment_must_belong_to_the_payment_and_its_actor():
    source, row = discard_spell(1)
    graph = deck((source, packet(row)))
    (edge,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    receipt = _fee(edge, object='held')
    for source, actor, expected in (
        (edge, 'you', True),
        (draw, 'you', False),
        (edge, 'opponent', False),
        (edge, 'you', True),
    ):
        group = ParticipantEvidence(source, {'object': (HELD,)}, {}, actor)
        _discard(graph, edge, replace(receipt, participants=group), expected)


def test_discard_members_beyond_the_named_pair_use_their_own_evidence(brooch):
    third = replace(HELD, identity='third')
    for member, expected in (
        (third, True),
        (replace(third, owner='Ben'), None),
        (HELD, False),
        (replace(third, owner='opponent'), False),
        (replace(third, facts={'owner': 'you'}), True),
        (replace(third, facts={'owner': 'opponent'}), False),
        (replace(third, facts={'object_owner': 'you'}), True),
        (replace(third, facts={'object_owner': 'opponent'}), False),
        (replace(third, identity=None), None),
        (third, True),
    ):
        _whole_hand(brooch, expected, HELD, OTHER, member, object='held', discard_hand=True, quantity=3)


@pytest.mark.parametrize('assigned', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_material_status_is_shared_within_one_payment(assigned, reverse):
    sacrifice = dict(SAC, subject=dict(SAC['subject'], token=False))
    costs = [('tap an untapped creature you control', TAP), ('sacrifice a nontoken creature', sacrifice)]
    if reverse:
        costs.reverse()
    graph = _spell(' and '.join(text for text, _ in costs), *(part for _, part in costs))
    tap, move = graph.payment_components[::-1] if reverse else graph.payment_components

    def offered(edge, identity, token, **extra):
        if assigned:
            member = Member(identity, 'object', controller='you', zone='battlefield', token=token, facts=extra)
            return _fee(edge, member)
        return _fee(edge, object=identity, token=token, **FIELD, **extra)

    for selected, left, right, expected in (
        ('field', False, False, True),
        ('field', True, False, False),
        ('other', True, False, True),
        ('field', True, None, False),
        ('field', False, None, True),
        ('other', False, None, None),
        ('field', None, None, None),
        ('field', None, False, True),
        ('field', False, False, True),
    ):
        a = offered(tap, selected, left, tapped=False)
        b = offered(move, 'field', right)
        assert graph.bind_pending(tap, a)[0] is True
        assert graph.bind_pending(move, b)[0] is (None if right is None else not right)
        for fees in ((a, b), (b, a)):
            _price(graph, fees, expected)
        assert graph.bind_pending(move, b)[0] is (None if right is None else not right)


def test_altar_uses_the_life_payer_for_the_discard_on_this_activation():
    # The payment and token clause are independent of the sorcery timing restriction.
    text = '{T}, Pay 2 life, Discard a card, Sacrifice a creature: Create a 5/5 black Demon creature token with flying.'
    source = card('Bloodsoaked Altar', 'Artifact', text)
    life = {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 2}
    token = dict(SPIRIT, type_line='Creature — Demon', power=5, toughness=5, colors=['B'], keywords=['flying'])
    row = activate(dict(BASE, events=[SELF_TAP, life, DISCARD, SAC]), effect(MAKE, definition='demon', quantity=1))
    graph = deck((source, packet(row, tokens=[{'definition': 'demon', 'token': token}])))
    assert not graph.gaps and not graph.incomplete
    tap, loss, discard, body = graph.payment_components
    (create,) = graph.select(Selector(0, 'token-created'))

    def obs(edge, **facts):
        return Observation(
            edge.output.event,
            {'actor': 'you', 'activation_id': 'use'} | facts,
            CARDS | {'0': source},
            producer_key=edge.key,
        )

    tapped = obs(tap, object='0', tapped=False, **FIELD)
    sacrificed = obs(body, object='field', **FIELD)
    move = obs(create, object='demon', token=True, object_controller='you')
    held = obs(discard, object='held', object_owner='Ada', origin='hand')
    assert graph.bind_pending(discard, held)[0] is None
    for payer, use, expected in [
        ('Ada', 'use', True),
        ('Ben', 'use', False),
        ('you', 'use', None),
        ('Ada', 'other', False),
        ('Ada', 'use', True),
    ]:
        paid = obs(loss, object=payer, amount=2, activation_id=use)
        for fees in ((tapped, paid, held, sacrificed), (sacrificed, held, paid, tapped)):
            outcome = graph.replace_pending(create, move, [], payments=fees)
            assert outcome.permitted is expected
            assert bool(outcome.observed and outcome.observed.completed) is (expected is True)
        assert graph.bind_pending(discard, held)[0] is None
        assert 'caster' not in held.facts


@pytest.mark.parametrize('assigned', [False, True])
@pytest.mark.parametrize(
    'first,second,expected',
    [
        ('you', 'you', True),
        ('you', 'opponent', False),
        ('opponent', 'opponent', True),
        ('Alice', 'Alice', True),
        ('Alice', 'Bob', False),
        ('Alice', None, True),
        (None, 'opponent', True),
    ],
)
def test_paid_permanent_has_one_owner_independent_of_controller(assigned, first, second, expected):
    graph = _spell('tap an untapped creature you control and sacrifice a creature', TAP, SAC)
    tap, move = graph.payment_components

    def offered(edge, name, owner, **facts):
        if assigned:
            member = Member(name, 'object', controller='you', owner=owner, zone='battlefield', facts=facts)
            return _fee(edge, member)
        return _fee(edge, object=name, object_owner=owner, **FIELD, **facts)

    paid = offered(tap, 'field', first, tapped=False)
    for name, possible in [('other', True), ('field', expected), ('other', True)]:
        cost = offered(move, name, second)
        assert graph.bind_pending(tap, paid)[0] is True
        assert graph.bind_pending(move, cost)[0] is True
        for pair in ((paid, cost), (cost, paid)):
            _price(graph, pair, possible)


@pytest.mark.parametrize('index', [0, 1, 2])
def test_shared_payment_attributes_follow_the_member_not_the_slot(index):
    triple = dict(SAC, quantity=3, subject=dict(SAC['subject'], token=False))
    graph = _spell('tap an untapped creature you control and sacrifice three nontoken creatures', TAP, triple)
    tap, move = graph.payment_components
    group = tuple(Member(k, 'object', controller='you', zone='battlefield', token=False) for k in CARDS)
    selected = group[index]
    proposed = tuple(replace(m, token=None) if i == index else m for i, m in enumerate(group))
    fee = _fee(move, *proposed)
    for token, expected in ((False, True), (True, False), (None, None), (False, True)):
        tapped = _fee(tap, replace(selected, token=token, facts={'tapped': False}))
        for order in ((fee, tapped), (tapped, fee)):
            _price(graph, order, expected)
        assert graph.bind_pending(move, fee)[0] is None
        assert proposed[index].token is None


def _owner_ban(*, own=False, actor='actor.identity'):
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import OTHER

    line = "You can't sacrifice creatures you own." if own else "You can't sacrifice creatures you don't own."
    op = '==' if own else '!='
    return _sacrifice_ban(line, 't:creature', [dict(OTHER, condition=f'candidate.owner {op} {actor}')])


def _sacrifice_ban(line, fragment, guards):
    from pipeline.transforms.strategy.tests.test_ability_compiler import trigger
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC

    rule = {
        'kind': 'pending',
        'clause': line,
        'match': trigger('permanent-sacrificed', actor='you', fragment=fragment, guards=guards)['match'],
        'disposition': {'kind': 'prohibit'},
    }
    return card('Rule', 'Enchantment', line), packet(dict(STATIC, effects=[effect(replace=rule)]))


@pytest.mark.parametrize('ban_own', [True, False])
@pytest.mark.parametrize('assigned', [False, True])
@pytest.mark.parametrize('actor', ['actor.identity', 'event.caster'])
def test_owner_prohibition_uses_the_bound_payer_on_every_path(ban_own, assigned, actor):
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    graph = _spell('sacrifice a creature', SAC, others=(_owner_ban(own=ban_own, actor=actor),))
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (ban,) = graph.modifiers
    move = Observation('draw-a-card', dict(CAST, object='you'), CARDS)
    for owner, own in [('you', True), ('opponent', False), ('a', True), ('b', False), (None, None), ('a', True)]:
        if assigned:
            price_offer = _fee(price, Member('field', 'object', owner=owner, controller='you', zone='battlefield'))
        else:
            price_offer = _fee(price, object='field', object_owner=owner, **FIELD)
        expected = None if own is None else own != ban_own
        for proposed in (
            price_offer,
            replace(
                price_offer,
                facts={k: v for k, v in price_offer.facts.items() if k != 'caster'},
                cast_payment=CastPaymentTotal('first', '0', 'a', 1),
            ),
        ):
            assert graph.matches_replacement(ban, price, proposed) is (None if own is None else own == ban_own)
            unregulated = graph.replace_pending(price, proposed, [])
            assert unregulated.observed is not None
            assert unregulated.observed.facts.get('object_owner') == owner
            assert graph.replace_pending(price, proposed, [ban]).permitted is expected
            assessed = check(graph, 'G', spent=1, origin='hand', extras=[proposed], modifiers=[ban])
            assert assessed.paid is assessed.permitted is expected
            result = graph.replace_pending(draw, move, [ban], payments=[proposed])
            assert result.permitted is expected
            assert bool(result.observed and result.observed.completed) is (expected is True)


def test_named_owner_does_not_imply_which_side_paid():
    graph = _spell('sacrifice a creature', SAC, others=(_owner_ban(),))
    (price,) = graph.payment_components
    fee = _fee(price, object='field', object_owner='a', **FIELD)
    unnamed = replace(fee, facts={k: v for k, v in fee.facts.items() if k != 'caster'})
    assert graph.replace_pending(price, unnamed, graph.modifiers).permitted is None
    assert check(graph, 'G', spent=1, origin='hand', extras=[unnamed], modifiers=graph.modifiers).paid is True
    for payer, expected in [('a', True), ('b', False), ('a', True)]:
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        move = Observation('draw-a-card', dict(CAST, object='you', caster=payer), CARDS)
        assert graph.replace_pending(draw, move, graph.modifiers, payments=[unnamed]).permitted is expected


def test_owner_reaches_a_prohibition_only_for_the_same_object():
    graph = _spell('tap an untapped creature you control and sacrifice a creature', TAP, SAC, others=(_owner_ban(),))
    tap, move = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    result = Observation('draw-a-card', dict(CAST, object='you'), CARDS)
    cost = _fee(move, object='field', **FIELD)
    for identity, owner, expected in [
        ('field', 'you', True),
        ('field', 'opponent', False),
        ('field', 'a', True),
        ('field', 'b', False),
        ('other', 'opponent', None),
        ('field', None, None),
        ('field', 'you', True),
    ]:
        tapped = _fee(tap, object=identity, object_owner=owner, tapped=False, **FIELD)
        pair = [tapped, cost]
        assert graph.replace_pending(move, cost, graph.modifiers).permitted is None
        assert graph.replace_pending(draw, result, graph.modifiers, payments=pair).permitted is expected
        assert check(graph, 'G', spent=1, origin='hand', extras=pair, modifiers=graph.modifiers).paid is expected


def test_listener_needs_the_entire_set_of_paid_members():
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener

    price = dict(SAC, quantity=3)
    source = card('Device', 'Artifact', 'Sacrifice three creatures: Draw a card.')
    graph = deck(
        (source, packet(activate(dict(BASE, events=[price])))),
        listener('sacrifice a creature', 'permanent-sacrificed', fragment='t:creature'),
    )
    assert not graph.gaps
    (edge,) = graph.payment_components
    (watcher,) = graph.select(Selector(1, 'draw-a-card'))
    objects = {name: {'type_line': 'Creature'} for name in 'abcd'}

    def paid(names):
        members = tuple(Member(name, 'object', controller='you', zone='battlefield') for name in names)
        proof = ParticipantEvidence(edge, {'object': members}, {}, 'you')
        proposal = Observation(
            'permanent-sacrificed',
            {'actor': 'you', 'activation_id': 'use'},
            objects,
            producer_key=edge.key,
            participants=proof,
        )
        out = graph.replace_pending(edge, proposal, [])
        assert graph.matches_outcome(watcher, out) is True
        return out

    original = paid('abc')
    for identities in ('abc', 'dbc', 'adc', 'abd', 'abc'):
        mixed = replace(original, observed=paid(identities).observed)
        assert graph.matches_outcome(watcher, mixed) is (identities == 'abc')


@pytest.mark.parametrize('index', range(3))
def test_owner_ban_reaches_each_member_and_never_rewrites_the_payment(index):
    graph = _spell('sacrifice three creatures', dict(SAC, quantity=3), others=(_owner_ban(),))
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    move = Observation('draw-a-card', dict(CAST, object='you'), CARDS)
    members = [Member(name, 'object', owner='you', controller='you', zone='battlefield') for name in CARDS]
    for owner, alias, expected in [
        ('a', 'you', True),
        ('b', 'opponent', False),
        ('b', 'you', False),
        (None, None, None),
        ('a', 'you', True),
    ]:
        members[index] = replace(members[index], owner=owner, facts={'object_owner': alias})
        fee = _fee(price, *members)
        assert graph.bind_pending(price, fee)[0] is (not (owner == 'b' and alias == 'you'))
        result = graph.replace_pending(draw, move, graph.modifiers, payments=[fee])
        assert result.permitted is expected
        assert check(graph, 'G', spent=1, origin='hand', extras=[fee], modifiers=graph.modifiers).paid is expected
        assert graph.replace_pending(price, fee, graph.modifiers).permitted is expected
        assert members[index].owner == owner


def test_named_activated_payment_uses_the_payer_not_the_recipient():

    life = next(u[1] for u in _UNITS if u[1]['event'] == 'life-loss-drain')
    source = card('Device', 'Artifact', 'Sacrifice a creature, Pay 1 life: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=[SAC, life])))), _owner_ban())
    assert not graph.gaps
    item, loss = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    common = {'actor': 'you', 'activation_id': 'use'}
    assert item.output is not None
    cost = Observation(
        item.output.event, dict(common, object='field', object_owner='Ada', **FIELD), CARDS, producer_key=item.key
    )
    result = Observation('draw-a-card', dict(common, object='you'), CARDS)
    assert graph.replace_pending(item, cost, graph.modifiers).permitted is None
    for actor, expected in [('Ada', True), ('Ben', False), ('you', None), ('Ada', True)]:
        paid = Observation('life-loss-drain', dict(common, object=actor, amount=1), CARDS, producer_key=loss.key)
        for payments in ([cost, paid], [paid, cost]):
            assert graph.replace_pending(draw, result, graph.modifiers, payments=payments).permitted is expected


@pytest.mark.parametrize('assigned', [True, False])
def test_shared_object_keeps_both_owner_aliases_when_payer_is_unnamed(assigned):
    graph = _spell('tap an untapped creature you control and sacrifice a creature', TAP, SAC, others=(_owner_ban(),))
    tap, move = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    common = {'actor': 'you', 'cast_id': 'first'}
    result = Observation('draw-a-card', dict(common, object='you'), CARDS)

    def fee(edge, owner, **facts):
        if assigned:
            proposal = _fee(
                edge, Member('field', 'object', owner=owner, controller='you', zone='battlefield', facts=facts)
            )
            return replace(proposal, facts=common)
        return Observation(
            edge.output.event,
            dict(common, object='field', object_owner=owner, **FIELD, **facts),
            CARDS,
            producer_key=edge.key,
        )

    for role, expected in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        for first, second in ((role, 'Ada'), ('Ada', role)):
            paid = fee(tap, first, tapped=False)
            offered = fee(move, second)
            assert graph.replace_pending(draw, result, graph.modifiers, payments=[paid, offered]).permitted is expected


@pytest.mark.parametrize('count,assigned', [(2, False), (2, True), (3, True)])
@pytest.mark.parametrize('scope', ['artifact', 'owned creature', 'owned artifact'])
def test_group_queries_find_any_one_qualifying_member(count, assigned, scope):
    from itertools import permutations

    from pipeline.transforms.strategy.tests.test_wc_payment_contract import OTHER
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener

    typed = 'artifact' in scope
    owned = 'owned' in scope
    fragment = 't:artifact' if typed else 't:creature'
    guards = [dict(OTHER, condition='candidate.owner == actor.identity')] if owned else []
    kind = 'artifact' if typed else 'creature'
    suffix = ' you own' if owned else ''
    watcher = listener(
        f'sacrifice {"an" if typed else "a"} {kind}{suffix}', 'permanent-sacrificed', fragment=fragment, guards=guards
    )
    rule = _sacrifice_ban(f"You can't sacrifice {kind}s{suffix}.", fragment, guards)
    price_text = 'sacrifice two creatures' if count == 2 else 'sacrifice three creatures'
    graph = _spell(price_text, dict(SAC, quantity=count), others=(rule, watcher))
    (price,) = graph.payment_components
    (ban,) = graph.modifiers
    (watch,) = graph.select(Selector(2, 'draw-a-card'))
    for expected in (True, False, None, True) if owned else (True, False, True):
        # When both conditions apply, an owned creature and someone else's
        # artifact cannot jointly satisfy a restriction on one owned artifact.
        artifact = typed and (owned or expected)
        cards = CARDS | {'held': {'type_line': 'Artifact Creature' if artifact else 'Creature'}}
        owner = 'a' if expected else 'b' if expected is False else None
        other = 'a' if typed and owned else 'b'
        group = [
            Member(k, 'object', controller='you', zone='battlefield', owner=owner if k == 'held' else other)
            for k in tuple(cards)[:count]
        ]
        for members in permutations(group):
            if assigned:
                fee = _fee(price, *members)
            else:
                first, partner = members
                fee = _fee(
                    price,
                    **FIELD,
                    object=first.identity,
                    object_owner=first.owner,
                    second=partner.identity,
                    second_controller='you',
                    second_owner=partner.owner,
                )
            fee = replace(fee, objects=cards)
            allowed = graph.replace_pending(price, fee, [])
            assert allowed.permitted is True and allowed.observed and allowed.observed.completed
            blocked = graph.replace_pending(price, fee, [ban])
            assert blocked.permitted is (None if expected is None else not expected)
            assert graph.matches_replacement(ban, price, fee) is expected
            assert graph.matches_outcome(watch, allowed) is expected
            if expected:
                assert graph.matches_outcome(watch, blocked) is False


@pytest.mark.parametrize('assigned', [True, False])
@pytest.mark.parametrize('unit', ['amount', 'quantity'])
@pytest.mark.parametrize('size', [1, 2])
def test_whole_hand_totals_agree_with_the_identified_discards(brooch, assigned, unit, size):
    members = (HELD, OTHER)[:size] if assigned else ()
    pair = {'second': 'other', 'second_owner': 'you'} if size == 2 and not assigned else {}
    for total, expected in ((size, True), (size - 1, False), (0, False), (None, True), (size, True)):
        _whole_hand(
            brooch, expected, *members, object='held', object_owner='you', discard_hand=True, **pair, **{unit: total}
        )


@pytest.mark.parametrize('first_assigned', [True, False])
def test_improvise_deduplicates_the_bound_artifact_in_both_queries(first_assigned):
    keyword = dict(HEADER, line=1, keyword={'name': 'improvise', 'clause': 'Improvise'})
    # Only the keyword contributes to the casting cost.
    source = card('Whir of Invention', 'Instant', 'Improvise', mana_cost='{X}{U}{U}{U}') | {'cmc': 3}
    graph = deck((source, packet(keywords=[keyword])))
    (native,) = (edge for edge, port in graph.native if port.event == 'spell-cast')
    choice = action_values(graph, native, actor='a', identity='first', chosen_x=2)
    action = cast(subject='0', origin='hand', mana_value=3, permanent_spell=False)
    (tap,) = graph.payment_components
    (spell,) = graph.select(Selector(0, 'spell-cast'))
    objects = {name: {'type_line': 'Artifact'} for name in ('ring', 'prism')}
    objects['0'] = graph._cards[0]
    pending = Observation('spell-cast', dict(CAST, object='0', origin='hand'), objects)

    def contribution(name, assigned):
        material = Member(name, 'object', controller='you', zone='battlefield', facts={'tapped': False})
        receipt = _fee(tap, material) if assigned else _fee(tap, object=name, tapped=False, **FIELD)
        return replace(receipt, objects=objects)

    announced = replace(pending, announcement=choice)
    first = contribution('ring', first_assigned)
    for other, expected in (('prism', True), ('ring', False), ('prism', True)):
        second = contribution(other, True)
        for payments in ([first, second], [second, first]):
            price = assess(graph, action, [], announced, [*payments, 'U', 'U', 'U'], timing=True)
            assert price.paid is price.permitted is expected
            assert graph.replace_pending(spell, pending, [], payments=payments).permitted is expected
