"""Typed price proofs must survive both projections and the actual participant join."""

import pytest

from pipeline.transforms.strategy.benchmark_contract import dependency
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_contingent_payments import GAIN, PAID, fee
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True, params=['reader', 'direct'])
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)
    if request.param == 'direct':
        disable_reader(monkeypatch)
    return request.param


SAC = 'permanent-sacrificed'
RETURN = dict(RESULT, event='recursion-from-graveyard', subject=ref('self'), destination='battlefield', tapped=None)
TROLL = card(
    'Feasting Troll King',
    'Creature — Troll Noble',
    'Sacrifice three Foods: Return this card from your graveyard to the battlefield. Activate only during your turn.',
)
FOOD = Cost(sacrifice='t:food', sacrifice_count=3)


def activation(cost, *effects):
    return dict(ACT, cost=cost.model_dump(), effects=list(effects))


def troll(cost):
    return deck(
        (TROLL, packet(dict(activation(cost, RETURN), conditions=['Activate only during your turn.']))),
        watcher(SAC),
        (card('Gingerbrute', 'Artifact Creature — Food Golem'), packet()),
        (card('Plains', 'Basic Land — Plains'), packet()),
    )


def test_troll_requires_food_even_when_no_board_count_is_available():
    view = troll(FOOD)
    (paid,) = view.select(Selector(0, SAC))
    (returned,) = view.select(Selector(0, 'recursion-from-graveyard'))
    assert paid.cost == returned.cost == FOOD and paid.payment_id == returned.payment_id
    assert paid.output and paid.output.fragment == 't:food' and paid.output.token is None
    assert returned.conditions == ('Activate only during your turn.',)
    for position, expected in [(2, 'supported'), (3, 'incompatible')]:
        result = observe(view, Selector(0, SAC), Selector(1, 'draw-a-card'), participant=position)
        assert result.status == expected


@pytest.mark.parametrize(
    'count, fragment',
    [(n, 't:land') for n in (None, 1, 2, 3)] + [(n, 't:food') for n in (None, 1, 2)] + [(3, '')],
)
def test_wrong_selector_or_missing_count_cannot_unlock_the_return(count, fragment):
    view = troll(Cost(sacrifice=fragment, sacrifice_count=count))
    assert view.gaps and not view.select(Selector(0))
    assert not observe(view, Selector(0, SAC), Selector(1, 'draw-a-card'), participant=3).witnesses


@pytest.mark.parametrize(
    'price, cost',
    [
        ('{T}, Sacrifice ten nonland permanents', Cost(tap=True, sacrifice='-t:land', sacrifice_count=10)),
        (
            '{B}{B}, {T}, Sacrifice this artifact and thirteen Blood tokens',
            Cost(
                mana='{B}{B}',
                tap=True,
                sacrifice_self=True,
                sacrifice='t:blood',
                sacrifice_token=True,
                sacrifice_count=13,
            ),
        ),
    ],
)
def test_every_part_of_a_compound_price_owns_every_outcome(price, cost):
    count = cost.sacrifice_count
    source = card('Relic', 'Artifact', f'{price}: Each opponent loses {count} life and you gain {count} life.')
    loss = dict(
        RESULT, event='life-loss-drain', subject={'kind': 'player', 'player': 'opponent', 'guards': []}, quantity=count
    )
    gain = dict(GAIN, quantity=count)

    def read(**changes):
        action = activation(cost.model_copy(update=changes), loss, gain)
        return deck((source, packet(action)))

    view = read()
    (paid,) = view.select(Selector(0, SAC, subject='deck'))
    assert paid.output and paid.output.fragment == cost.sacrifice and paid.output.token == cost.sacrifice_token
    assert len(view.select(Selector(0, SAC, subject='self'))) == int(cost.sacrifice_self)
    assert view.select(Selector(0, 'lifegain')) and view.select(Selector(0, 'life-loss-drain'))
    assert all(e.payment_id == paid.payment_id and e.cost == cost for e in view.abilities)
    for change in [
        {'tap': False},
        {'sacrifice_count': None},
        {'sacrifice': 't:land'},
        {'sacrifice_token': False},
        {'sacrifice_self': not cost.sacrifice_self},
    ]:
        assert not read(**change).abilities


@pytest.mark.parametrize(
    'price, valid, invalid',
    [
        ('Sacrifice a Food', Cost(sacrifice='t:food'), Cost(sacrifice='t:land')),
        (
            'Sacrifice a creature token',
            Cost(sacrifice='t:creature', sacrifice_token=True),
            Cost(sacrifice='t:creature'),
        ),
        (
            'Exile three cards from your graveyard',
            Cost(exile_from_graveyard='', exile_count=3),
            Cost(exile_from_graveyard=''),
        ),
        (
            'Exile a creature card from your graveyard',
            Cost(exile_from_graveyard='t:creature'),
            Cost(exile_from_graveyard='t:land'),
        ),
        ('Tap an untapped creature you control', Cost(tap_permanent='t:creature'), Cost(tap_permanent='t:land')),
        ('Unattach an Equipment you control', Cost(unattach='t:equipment'), Cost(unattach='t:land')),
        ('Discard three cards', Cost(discard=3), Cost(discard=True)),
        ('{T}, Sacrifice Regent', Cost(tap=True, sacrifice_self=True), Cost(tap=True, sacrifice='t:creature')),
    ],
)
def test_selected_resource_is_part_of_the_price(price, valid, invalid):
    source = card('Regent, the Just', 'Creature', price + ': Draw a card.')

    def read(cost):
        return deck((source, packet(activation(cost, DRAW))))

    assert not read(invalid).abilities
    (draw,) = read(valid).select(Selector(0, 'draw-a-card'))
    assert draw.cost == valid and draw.payment_id


def test_then_keeps_the_independent_draw_outside_the_offer():
    text = 'Draw a card. Then you may sacrifice three Foods. If you do, gain 3 life.'
    source = card('Study', 'Sorcery', text)

    def read(payments, result=PAID):
        return deck((source, packet(dict(SPELL, payments=payments, effects=[DRAW, result]))))

    for view in (
        read([], GAIN),
        read([fee(FOOD)], GAIN),
        read([fee(FOOD, optional=False)]),
        read([fee(Cost(sacrifice='t:land', sacrifice_count=3))]),
    ):
        (free,) = view.abilities
        assert view.gaps and free.output and free.output.event == 'draw-a-card' and not free.cost
    complete = read([fee(FOOD)])
    (paid,) = complete.select(Selector(0, SAC))
    (gain,) = complete.select(Selector(0, 'lifegain'))
    assert paid.cost == gain.cost == FOOD and paid.payment_id == gain.payment_id


def test_reflexive_sacrifice_requires_its_own_earlier_result():
    clause = 'When you do, you gain 1 life.'
    source = card('Courtyard', 'Land', f'When this land enters, sacrifice it. {clause}')
    outlet = card('Baloth Prime', 'Creature', '{4}, Sacrifice a land: You gain 2 life.')
    other = activation(Cost(mana='{4}', sacrifice='t:land'), dict(GAIN, quantity=2))

    def read(
        name: str | None = 'paid',
        creator: str | None = 'entry',
        event='land-enters-battlefield',
        same: str | None = 'paid',
    ):
        sacrifice = dict(RESULT, event=SAC, subject=ref('self'), result_id=name)
        first = dict(TRIGGER, id='entry', triggers=[trigger(event, subject='self')], effects=[sacrifice])
        match = dict(trigger(SAC, subject='self'), same_as=ref(same) if same else None)
        second = dict(
            TRIGGER,
            occurrence=2,
            source_clause=clause,
            triggers=[match],
            created_by=ref(creator) if creator else None,
            effects=[dict(GAIN, quantity=1)],
        )
        return deck((source, packet(first, second)), (outlet, packet(other)))

    for bad in (
        read(name=None),
        read(creator='unrelated'),
        read(same=None),
        read(creator=None),
        read(event='library-depleted'),
    ):
        assert bad.gaps and not bad.select(Selector(0, 'lifegain'))
    for name in ('paid', 'renamed'):
        view = read(name=name, same=name)
        (paid,) = view.select(Selector(0, SAC))
        (gain,) = view.select(Selector(0, 'lifegain'))
        assert view.dependency_roles(gain) == {'trigger': (paid,)}
        for position, expected in [(0, 'supported'), (1, 'incompatible')]:
            check = observe(view, Selector(position, SAC), Selector(0, 'lifegain'), participant=0)
            assert check.status == expected


def test_ordered_payment_requires_the_qualified_sacrifice(builder):
    source = card('Offering', 'Sorcery', 'Sacrifice a creature. If you do, draw a card.')

    def read(fragment='t:creature', after: str | None = 'paid'):
        obj = dict(OBJ, fragment=fragment, controller='you', zone='battlefield')
        sacrifice = dict(RESULT, event=SAC, subject=obj, result_id='paid')
        draw = dict(DRAW, after=[ref(after)] if after else [])
        return deck((source, packet(dict(SPELL, effects=[sacrifice, draw]))))

    result, prior = Selector(0, 'draw-a-card'), Selector(0, SAC)
    for bad in (read(after=None), read(after='other'), read('t:land')):
        assert not bad.select(result)
        assert dependency(bad, result, prior) == 'missing'
    view = read()
    (paid,) = view.select(prior)
    if builder == 'direct':
        (draw,) = view.select(result)
        assert view.dependency_roles(draw) == {'after': (paid,)}
        assert dependency(view, result, prior) == 'supported'
    else:
        assert view.gaps and not view.select(Selector(0, 'draw-a-card'))


def test_other_sacrifice_cannot_spend_the_source():
    source = card('Vessel', 'Creature', 'Sacrifice another creature: Draw a card.')
    view = deck(
        (source, packet(activation(Cost(sacrifice='t:creature'), DRAW))),
        watcher(SAC),
        (card('Cat', 'Creature'), packet()),
    )
    for position, status in [(0, 'incompatible'), (2, 'supported')]:
        assert observe(view, Selector(0, SAC), Selector(1, 'draw-a-card'), participant=position).status == status


def test_token_holder_uses_the_same_compound_price():
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT

    price = "{T}, Remove a charge counter from this creature and return it to its owner's hand"
    text = price + ': Draw a card.'
    maker = card('Maker', 'Sorcery', f'Create two Spirit creature tokens with "{text}"')
    cost = Cost(tap=True, remove_counter='charge', return_permanent='t:creature')

    def read(payment):
        token = dict(SPIRIT, lines=[text], abilities=[activation(payment, DRAW)])
        doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
        return deck((maker, doc))

    view = read(cost)
    edges = [a for a in view.abilities if a.holder]
    assert [a.output.event for a in edges if a.output] == [
        'became-tapped',
        'counter-removed',
        'permanent-returned',
        'permanent-leaves-battlefield',
        'draw-a-card',
    ]
    # A token leaving is observable, but only its return is charged.
    tap, remove, returned, departure, _ = edges
    assert view.payments == (tap, remove, returned, departure)
    assert view.payment_components == (tap, remove, returned)
    assert view.derived_from(departure) is returned
    assert departure.payment_component is None
    assert all(a.cost == cost and a.payment_id == (a.holder, 1) for a in edges)
    assert all(a.output and a.output.subject == 'self' for a in edges[:-1])
    assert not read(cost.model_copy(update={'remove_counter': 'gold'})).tokens


def test_alternative_triggers_share_one_checked_offer(builder, monkeypatch):
    from pipeline.transforms.strategy import ability_compiler, direct_graph

    calls = []
    verify = ability_compiler.verify_price

    def checked(*args):
        calls.append(args[1].id)
        return verify(*args)

    monkeypatch.setattr(ability_compiler, 'verify_price', checked)
    line = 'Whenever this creature enters or dies, you may sacrifice a Food. If you do, gain 3 life.'
    entries = [trigger(event, subject='self') for event in ('creature-enters-battlefield', 'permanent-dies')]
    row = dict(TRIGGER, triggers=entries, payments=[fee(Cost(sacrifice='t:food'))], effects=[PAID])
    if builder == 'direct':
        edges, gaps = direct_graph.build_card(packet(row), [line], card('Host', 'Creature', line), 0)
        assert not gaps and len(edges) == 4
    else:
        raw = ability_compiler.compile_abilities(packet(row), [line], source_name='Host')
        assert not raw.diagnostics and len(raw.compile().branches) == 4
    assert calls == ['fee']


def selector_guard(condition):
    return {
        'fragment': '',
        'slot': 'object',
        'snapshot': 'objects',
        'condition': condition,
    }


def test_another_checks_both_arms_and_excludes_the_holder():
    price = 'Sacrifice another creature or artifact'
    source = card('Outlet', 'Creature', price + ': Draw a card.')

    def read(fragment, guards):
        action = dict(activation(Cost(sacrifice=fragment), DRAW), sacrifice_guards=guards)
        return deck(
            (source, packet(action)),
            watcher(SAC),
            (card('Cat', 'Creature'), packet()),
            (card('Rock', 'Artifact'), packet()),
            (card('Field', 'Land'), packet()),
        )

    for fact in ('self', 'is_self'):
        guards = [selector_guard(f'!event.{fact}')]
        for bad in [
            't:creature',
            '(t:land or t:artifact)',
            't:creature t:artifact',
            '(t:artifact or t:creature or t:land)',
        ]:
            assert not read(bad, guards).select(Selector(0))
        fragment = '(t:creature or t:artifact)'
        assert not read(fragment, [selector_guard(f'event.{fact}')]).select(Selector(0))
        view = read(fragment, guards)
        for position, status in enumerate(['incompatible', None, 'supported', 'supported', 'incompatible']):
            if status:
                assert (
                    observe(view, Selector(0, SAC), Selector(1, 'draw-a-card'), participant=position).status == status
                )


@pytest.mark.parametrize('kind', ['land', 'artifact'])
def test_restricted_discard_needs_a_matching_declaration_and_qualified_port(kind):
    price = f'Discard a {kind} card' if kind == 'land' else 'Discard an artifact card'
    source = card('Keeper', 'Creature', '{1}{R}, ' + price + ': Draw a card.')

    def read(conditions, discard: bool | int = True):
        action = dict(activation(Cost(mana='{1}{R}', discard=discard), DRAW), conditions=conditions)
        return deck(
            (source, packet(action)),
            watcher('discard', origin='hand'),
            (card('Field', 'Land'), packet()),
            (card('Cat', 'Creature'), packet()),
            (card('Rock', 'Artifact'), packet()),
        )

    assert not read([]).select(Selector(0))
    assert not read(['Discard a creature card']).select(Selector(0))
    assert not read([price], 2).select(Selector(0))
    view = read([price])
    (paid,) = view.select(Selector(0, 'discard'))
    (draw,) = view.select(Selector(0, 'draw-a-card'))
    assert paid.cost and type(paid.cost.discard) is int and paid.cost.discard == 1
    assert paid.output and paid.output.fragment == 't:' + kind and paid.output.origin == 'hand'
    assert draw.conditions == paid.conditions == (price,) and paid.payment_id == draw.payment_id
    for position in (2, 3, 4):
        check = observe(view, Selector(0, 'discard'), Selector(1, 'draw-a-card'), participant=position)
        assert check.status == ('supported' if position == (2 if kind == 'land' else 4) else 'incompatible')


def test_whole_hand_is_a_cited_variable_payment():
    price = 'Discard your hand'
    source = card('Diamond', 'Artifact', price + ', Sacrifice this artifact: Draw a card.')

    def read(conditions, discard: bool | int = True, own=True):
        action = dict(activation(Cost(discard=discard, sacrifice_self=own), DRAW), conditions=conditions)
        return deck((source, packet(action)), watcher('discard', origin='hand'), (card('Field', 'Land'), packet()))

    for bad in (read([]), read(['Discard a card']), read([price], 1), read([price], 3), read([price], own=False)):
        assert not bad.select(Selector(0))
    view = read([price])
    discard, sacrifice, draw = view.select(Selector(0))
    assert discard.output and discard.output.event == 'discard' and discard.quantity is None
    assert sacrifice.output and sacrifice.output.subject == 'self'
    assert all(e.conditions == (price,) and e.payment_id == draw.payment_id for e in view.select(Selector(0)))
    from pipeline.transforms.strategy.event_evidence import Observation

    assert observe(view, Selector(0, 'discard'), Selector(1, 'draw-a-card'), participant=0).status == 'incompatible'
    # A hand payment can include a different card. It never claims that
    # one arbitrary discard meets the price or that a hand actually exists.
    observed = observe(view, Selector(0, 'discard'), Selector(1, 'draw-a-card'), participant=2)
    observed.verify()
    assert observed.status == 'supported'
    for facts, expected in [({}, None), ({'discard_hand': False}, False), ({'discard_hand': True}, True)]:
        event = Observation('discard', {'actor': 'you', 'object': 'card', 'source': 'diamond', **facts}, {})
        assert event.check(discard.output, holder=None, producer=True) is expected


def test_chosen_type_is_an_unresolved_requirement_until_supplied():
    from pipeline.transforms.strategy.event_evidence import Observation

    price = 'Sacrifice a creature of the chosen type'
    source = card('Anthem', 'Enchantment', price + ': Draw a card.')

    def read(guards, fragment='t:creature'):
        action = dict(activation(Cost(sacrifice=fragment), DRAW), sacrifice_guards=guards)
        return deck((source, packet(action)))

    chosen = [selector_guard('event.chosen_type')]
    assert not read([]).abilities and not read([selector_guard('!event.chosen_type')]).abilities
    assert not read(chosen, 't:land').abilities
    (paid,) = read(chosen).select(Selector(0, SAC))
    assert paid.output
    for facts, expected in [({}, None), ({'chosen_type': True}, True), ({'chosen_type': False}, False)]:
        event = Observation(SAC, {'actor': 'you', 'object': 'a', **facts}, {'a': {'type_line': 'Creature'}})
        assert event.check(paid.output, holder=None, producer=True) is expected


@pytest.mark.parametrize('partial', [True, False])
def test_two_taps_need_distinct_eligible_objects_under_your_control(partial):
    from pipeline.transforms.strategy.event_evidence import Observation

    price = 'Tap two untapped artifacts you control'
    source = card('Shimmer Dragon', 'Creature — Dragon', price + ': Draw a card.')

    def read(conditions, fragment='t:artifact'):
        action = dict(activation(Cost(tap_permanent=fragment), DRAW), conditions=conditions)
        gaps = [{'line': 1, 'reason': 'The cost schema has no tap count field.'}] if partial else []
        return deck((source, packet(action, unsupported=gaps)))

    assert not read([]).abilities and not read(['Tap an untapped artifact you control']).abilities
    assert not read([price], 't:land').abilities
    paid, draw = read([price]).abilities
    assert paid.output and paid.output.event == 'became-tapped' and paid.output.fragment == 't:artifact'
    assert paid.payment_id == draw.payment_id and draw.conditions == paid.conditions == (price,)
    from pipeline.transforms.strategy.card_rules import payment_bindings

    proof = payment_bindings(price, paid.cost, conditions=paid.conditions)
    assert proof and proof.tap_count == 2 and draw.quantity == 1
    (guard,) = paid.output.guards
    assert guard.slot == 'second' and guard.fragment == 't:artifact'
    assert guard.condition == 'event.object != event.second && event.second_controller == "you"'
    for second, controller, kind, expected in [
        ('b', 'you', 'Artifact', True),
        ('a', 'you', 'Artifact', False),
        ('b', 'opponent', 'Artifact', False),
        ('b', 'you', 'Land', False),
        (None, None, 'Artifact', None),
    ]:
        event = Observation(
            'became-tapped',
            {'actor': 'you', 'object': 'a', 'second': second, 'second_controller': controller},
            {'a': {'type_line': 'Artifact'}, 'b': {'type_line': kind}},
        )
        assert event.check(paid.output, holder=None, producer=True) is expected


def test_verified_activation_is_not_parsed_again_for_partial_results(monkeypatch):
    from pipeline.transforms.strategy import card_rules

    price = 'Tap two untapped artifacts you control'
    source = card('Watcher', 'Creature', price + ': Draw a card.')
    action = dict(activation(Cost(tap_permanent='t:artifact'), DRAW), conditions=[price])

    def redundant(*args, **kwargs):
        pytest.fail('The projection attempted to re-interpret a verified activation')

    # The shared admission step has its own reference to payment_bindings.
    monkeypatch.setattr(card_rules, 'payment_bindings', redundant)
    view = deck((source, packet(action, unsupported=[{'line': 1, 'reason': 'unrelated gap'}])))
    paid, draw = view.abilities
    assert paid.payment_id == draw.payment_id and paid.output and paid.output.guards


def test_variable_price_preserves_x_without_choosing_a_count():
    from pipeline.transforms.strategy.event_evidence import Observation

    price = 'Sacrifice X Treasures'
    source = card('Relic', 'Artifact', price + ': Draw a card.')

    def offer(cost, conditions):
        return deck((source, packet(dict(activation(cost, DRAW), conditions=conditions))))

    cost = Cost(sacrifice='t:treasure')
    assert not offer(cost, []).abilities
    assert not offer(Cost(sacrifice='t:land'), [price]).abilities
    assert not offer(Cost(sacrifice='t:treasure', sacrifice_count=1), [price]).abilities
    view = offer(cost, [price])
    selected, draw = view.abilities
    assert selected.output and selected.payment_id == draw.payment_id
    for extra, want in [({}, None), ({'x': 0}, False), ({'x': 3}, True)]:
        obs = Observation(
            SAC, {'actor': 'you', 'object': 'one', **extra}, {'one': {'type_line': 'Artifact — Treasure'}}
        )
        assert obs.check(selected.output, holder=None, producer=True) is want


@pytest.mark.parametrize('spelling', ['of_chosen_type', 'chosen_type', 'has_chosen_type'])
def test_type_eligibility_uses_one_binding_name_and_needs_positive_evidence(spelling):
    from pipeline.transforms.strategy.event_evidence import Observation

    source = card('Offer', 'Enchantment', 'Sacrifice a creature of the chosen type: Draw a card.')

    def read(*guards):
        action = dict(activation(Cost(sacrifice='t:creature'), DRAW), sacrifice_guards=list(guards))
        return deck((source, packet(action)))

    explicit = selector_guard(f'event.{spelling}')
    (paid,) = read(explicit).select(Selector(0, SAC))
    assert paid.output
    for facts, expected in [({}, None), ({'chosen_type': True}, True), ({'chosen_type': False}, False)]:
        event = Observation(SAC, {'actor': 'you', 'object': 'body', **facts}, {'body': {'type_line': 'Creature'}})
        assert event.check(paid.output, holder=None, producer=True) is expected
    assert not read(explicit, selector_guard('!event.chosen_type')).select(Selector(0, SAC))


@pytest.mark.parametrize('article', ['a', 'another'])
def test_an_additional_price_exclusion_never_erases_an_independent_selection(article):
    row = dict(
        activation(Cost(sacrifice='t:creature'), DRAW),
        sacrifice_guards=[selector_guard('candidate.identity == source.identity')],
    )
    view = deck(
        (card('Outlet', 'Creature', f'Sacrifice {article} creature: Draw a card.'), packet(row)),
        watcher(SAC),
        (card('Cat', 'Creature'), packet()),
    )
    assert observe(view, Selector(0, SAC), Selector(1, 'draw-a-card'), participant=2).status == 'incompatible'
