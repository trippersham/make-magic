"""One proposed spell, two compatible payment methods and an independent spending rule."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import casting_payments
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, BASE, RESULT, archived_packet, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_cast_routes import NO_MANA, RULE
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

YARD = 'You may cast this card from your graveyard.'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def spell(mana='{2}{W/U}{R}', *, name='Test spell', ban=True, yard=True, methods=('Convoke', 'Delve')):
    lines, rules, keywords = [], [], []
    for text, enabled, term in (
        (NO_MANA, ban, RULE),
        (
            YARD,
            yard,
            dict(
                RULE,
                eligibility='actor == origin_player && subject == holder',
                consequence={'kind': 'allow-origin', 'origin': 'graveyard'},
            ),
        ),
    ):
        if enabled:
            lines.append(text)
            effect = dict(RESULT, provision=dict(term, kind='regulate', clause=text))
            rules.append(dict(ACTION, line=len(lines), kind='static', modifies=None, effects=[effect]))
    for method in methods:
        lines.append(method)
        use = KeywordUse(name=method.lower(), clause=method)
        keywords.append(dict(BASE, line=len(lines), keyword=use.model_dump()))
    return card(name, 'Creature', '\n'.join(lines), mana_cost=mana), archived_packet(*rules, keywords=keywords)


def offer(graph, obj, colors=None, *, position=0, kind='Creature', **changes):
    method = 'delve' if colors is None else 'convoke'
    (edge,) = [p for p in graph.payment_components if p.position == position and p.keyword_rule == method]
    facts = {'object': obj, 'actor': 'you', 'cast_id': 'first', 'caster': 'a'}
    if colors is None:
        facts.update(origin='graveyard', object_owner='you')
    else:
        facts.update(origin='battlefield', object_controller='you', tapped=False)
    return Observation(
        edge.output.event, facts | changes, {obj: {'type_line': kind, 'colors': colors}}, producer_key=edge.key
    )


def check(
    graph,
    *units,
    spent: int | None = 0,
    origin: str | None = 'graveyard',
    subject='0',
    player='a',
    receipt=None,
    announcement=None,
    **kwargs,
):
    face = graph._cards[int(subject)]
    action = cast(
        subject=subject,
        origin=origin,
        origin_player=player,
        mana_value=face['cmc'],
        permanent_spell=face['type_line'] == 'Creature',
    )
    rules = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    total = receipt or CastPaymentTotal('first', subject, 'a', spent)
    facts = {'object': subject, 'actor': 'you', 'caster': 'a', 'cast_id': 'first', 'origin': origin}
    pending = Observation('spell-cast', facts, {}, cast_payment=total, announcement=announcement)
    return casting_payments.assess(graph, action, rules, pending, units, timing=kwargs.pop('timing', True), **kwargs)


@pytest.mark.parametrize('origin', ['hand', 'graveyard'])
def test_ban_covers_tax_and_color_without_erasing_the_cost(origin):
    graph = deck(spell())
    assert not graph.gaps
    blue = offer(graph, 'b', ['U'])
    red = offer(graph, 'r', ['R', 'W'])
    grave = [offer(graph, str(i)) for i in range(1, 4)]

    def pay(*units, **kwargs):
        return check(graph, *units, origin=origin, increase=1, **kwargs)

    assert pay(*grave, blue, red).permitted is True
    assert pay(*grave, blue, 'R', spent=1).permitted is False
    assert pay(*grave[:2], 'G', blue, red, spent=1).permitted is False
    assert pay(*grave[:2], blue, red).permitted is False
    assert pay(*grave[:2], None, blue, red).permitted is None
    assert pay(*grave, blue, red, spent=None).permitted is None
    assert pay(*grave, blue, red, timing=False).permitted is False
    assert pay(*grave, blue, red).permitted is True


@pytest.mark.parametrize(
    'changes, expected',
    [
        ({'tapped': True}, False),
        ({'tapped': None}, None),
        ({'object_controller': 'opponent'}, False),
        ({'object_controller': None}, None),
        ({'object_owner': 'opponent'}, True),
        ({'kind': 'Artifact'}, False),
        ({'origin': 'hand'}, False),
        ({'actor': 'opponent'}, False),
        ({'amount': 2}, False),
        ({'cast_id': 'other'}, False),
        ({'caster': 'other'}, False),
        ({'cast_id': None}, None),
    ],
)
def test_tap_needs_one_eligible_creature_on_this_cast(changes, expected):
    graph = deck(spell('{G}'))
    proposal = offer(graph, 'body', ['G'], **changes)
    assert check(graph, proposal).permitted is expected
    assert check(graph, offer(graph, 'body', ['G'])).permitted is True


def test_missing_color_affects_only_colored_units_and_taps_cannot_repeat():
    graph = deck(spell('{1}{G}'))
    known = offer(graph, 'new', ['G'])
    dull = offer(graph, 'plain', [])
    hidden = replace(dull, objects={'plain': {'type_line': 'Creature'}})
    assert check(graph, known, dull).permitted is False
    assert check(graph, known, hidden).permitted is None
    assert check(graph, hidden, known).permitted is True
    assert check(graph, known, known).permitted is False
    assert check(graph, offer(graph, 'new', []), known).permitted is False
    assert check(graph, dull, known).permitted is True


def test_exile_needs_another_card_in_the_payers_graveyard():
    graph = deck(spell('{1}{U}'), spell('{1}{U}', name='Other'))
    tap = offer(graph, 'body', ['U'])
    yard = offer(graph, 'fuel')
    assert check(graph, yard, tap).permitted is True
    assert check(graph, tap, yard).permitted is False
    for obj, facts, expected in [
        ('0', {}, False),
        ('other', {'object_owner': 'opponent'}, False),
        ('other', {'object_owner': None}, None),
        ('other', {'origin': 'hand'}, False),
        ('other', {'origin_player': 'b'}, False),
        ('other', {'origin_player': 'a'}, True),
        ('other', {'origin': None}, None),
        ('other', {'token': True}, False),
        ('other', {'position': 1}, False),
        ('other', {'cast_id': 'wrong'}, False),
    ]:
        assert check(graph, offer(graph, obj, **facts), tap).permitted is expected
    assert check(graph, yard, tap, origin=None).paid is True
    assert check(graph, yard, tap, origin=None).permitted is None
    assert check(graph, yard, tap, origin='exile').permitted is False
    assert check(graph, yard, tap, player='b').permitted is False
    assert check(graph, yard, tap).permitted is True


def test_alternative_proofs_stay_on_one_cast_and_cannot_supply_a_sibling():
    graph = deck(spell('{1}'), spell('{1}', name='Other', ban=False, yard=False))
    assert not graph.gaps
    tap = offer(graph, 'body', [])
    yard = offer(graph, 'fuel')
    for payment in (tap, yard):
        assert check(graph, payment).permitted is True
        assert check(graph, payment, subject='1', origin='hand').permitted is False
        assert check(graph, replace(payment, completed=True)).permitted is False
        assert check(graph, replace(payment, producer_key=None)).permitted is False
    assert check(graph, yard, tap).permitted is False
    assert check(graph, yard, yard, increase=1).permitted is False
    assert check(graph, 'B', spent=1, origin='hand', subject='1').permitted is True
    assert check(graph, 'B', spent=1, subject='1').permitted is False
    assert check(graph, 'B', spent=0, origin='hand', subject='1').permitted is False
    assert check(graph, tap).permitted is True


def test_mandatory_extras_remain_bound_to_the_cast_after_reduction():
    from pipeline.transforms.strategy.ability_migration import cost_declaration
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL
    from pipeline.transforms.strategy.token_rules import Cost

    lines = 'As an additional cost to cast this spell, pay 2 life.\nDraw a card.\nConvoke'
    price = {
        'id': 'extra',
        'line': 1,
        'cost': cost_declaration(Cost(life=2).model_dump()),
        'optional': False,
        'sacrifice_guards': [],
    }
    method = dict(BASE, line=3, keyword=KeywordUse(name='convoke', clause='Convoke').model_dump())
    doc = archived_packet(dict(SPELL, line=2, additional=price, effects=[DRAW]), keywords=[method])
    graph = deck((card('Transfer', 'Sorcery', lines, mana_cost='{1}{G}'), doc))
    assert not graph.gaps
    (life,) = [p for p in graph.payment_components if p.casting]
    paid = Observation(
        'life-loss-drain', {'object': 'you', 'actor': 'you', 'cast_id': 'first', 'amount': 2}, {}, producer_key=life.key
    )
    tap = offer(graph, 'body', ['G'])

    def pay(*extras):
        return check(graph, tap, origin='hand', reduction=3, increase=2, extras=extras).permitted

    assert pay(paid) is True
    assert pay() is False
    assert pay(replace(paid, facts=dict(paid.facts, amount=1))) is False
    assert pay(replace(paid, facts=dict(paid.facts, cast_id='other'))) is False
    assert pay(paid, paid) is False
    missing = replace(graph, payments=tuple(p for p in graph.payments if p is not life))
    assert check(missing, tap, origin='hand', reduction=1).permitted is None
    assert pay(paid) is True


def test_locked_price_includes_a_colored_additional_payment_once():
    from pipeline.transforms.strategy.ability_costs import Cost
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer

    clause = 'As an additional cost to cast this spell, pay {G}.'
    text = '\n'.join((clause, 'Draw a card.', 'Convoke'))
    additional = {
        'id': 'green',
        'line': 1,
        'optional': False,
        'sacrifice_guards': [],
        'cost': Cost.mana_price('{G}').model_dump(by_alias=True),
    }
    method = dict(BASE, line=3, keyword=KeywordUse(name='convoke', clause='Convoke').model_dump())
    rule = issuer('Restriction', "Players can't spend mana to cast spells.", dict(RULE, eligibility=None))
    doc = archived_packet(dict(SPELL, line=2, additional=additional, effects=[DRAW]), keywords=[method])
    graph = deck((card('Transfer', 'Sorcery', text, mana_cost='{2}{U}'), doc), rule)
    assert not graph.gaps
    blue = offer(graph, 'blue', ['U'])
    green = offer(graph, 'green', ['G'])

    def pay(*units, spent=0):
        return check(graph, *units, spent=spent, origin='hand', increase=1, reduction=3)

    assert pay(blue, green).permitted is True
    assert pay(blue).permitted is False
    assert pay(green, blue).permitted is False
    assert pay(blue, 'G', spent=1).permitted is False
    assert pay(blue, green).price == '{U}{G}'


def test_cast_and_component_cannot_carry_another_sources_identity():
    graph = deck(spell('{1}'), spell('{1}', name='Other'))
    action = cast(subject='0', mana_value=graph._cards[0]['cmc'])
    decisions = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    native, sibling = [a for a, p in graph.native if p.event == 'spell-cast']
    total = CastPaymentTotal('first', '0', 'a', 0)
    pending = Observation('spell-cast', {'object': '0', 'actor': 'you'}, {}, cast_payment=total)
    unit = offer(graph, 'fuel')

    def pay(spell, payment=unit):
        return casting_payments.assess(graph, action, decisions, spell, (payment,), timing=True).permitted

    assert pay(pending) is True
    assert pay(replace(pending, producer_key=native.key)) is True
    assert pay(replace(pending, producer_key=sibling.key)) is False
    assert pay(replace(pending, facts=dict(pending.facts, source='1'))) is False
    assert pay(replace(pending, action=sibling.source_id)) is False
    assert pay(replace(pending, cast_payment=None)) is None
    assert (
        pay(pending, replace(unit, cast_payment=replace(total, caster='other'), facts=dict(unit.facts, caster=None)))
        is False
    )
    assert pay(pending) is True


def test_an_independent_origin_does_not_remove_the_ban_and_another_rule_cannot_pay():
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer

    grant = issuer(
        'Grant',
        'Cast a spell from exile.',
        dict(RULE, eligibility=None, consequence={'kind': 'allow-origin', 'origin': 'exile'}),
    )
    for ban, expected in ((True, False), (False, True), (True, False)):
        graph = deck(spell('{1}', ban=ban, yard=False), grant)
        assert not graph.gaps
        assert check(graph, 'C', spent=1, origin='exile').permitted is expected
        assert check(graph, offer(graph, 'fuel'), origin='exile').permitted is True
        assert check(graph, origin='exile').permitted is False
        assert check(graph, offer(graph, 'fuel')).permitted is False


def test_crossed_or_invalid_total_cannot_prove_a_no_mana_payment():
    graph = deck(spell('{1}'))
    unit = offer(graph, 'fuel')
    receipt = CastPaymentTotal('first', '0', 'a', 0)
    for change in ({'spell': '1'}, {'cast_id': 'other'}, {'caster': 'b'}, {'mana_spent': False}, {'mana_spent': -1}):
        assert check(graph, unit, receipt=replace(receipt, **change)).permitted is False
        assert check(graph, unit, receipt=receipt).permitted is True


def test_contributions_leave_one_native_cast_for_the_listener():
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    graph = deck(spell(), watcher('spell-cast'))
    assert not graph.gaps
    assert {p.keyword_rule for p in graph.payment_components} == {'convoke', 'delve'}
    (native,) = [a for a, p in graph.supplies if a.position == 0 and p.event == 'spell-cast']
    (path,) = [p for p in graph.traverse().paths if p.source.position == 0 and p.target.position == 1]
    assert native.line == 0 and path.source.key == native.key


def test_trample_needs_the_attacker_and_the_lethal_thresholds_only_for_spillover():
    from pipeline.transforms.strategy.combat_events import trample_assignment

    claim = dict(BASE, keyword=KeywordUse(name='trample', clause='Trample').model_dump())
    graph = deck((card('Attacker', 'Creature', 'Trample'), archived_packet(keywords=[claim])))
    (edge,) = graph.traverse().with_property('trample')
    attack = {'object': '0', 'attacking': True, 'attack_target': 'battle', 'attack_target_kind': 'battle'}

    def legal(assigned, lethal: int | None = 3, **changes):
        proposal = Observation('creature-attacks', attack | changes, {})
        return trample_assignment(graph, edge, proposal, available=4, lethal={'guard': lethal}, assigned=assigned)

    split = {'guard': 3, 'battle': 1}
    assert legal(split) is True
    assert legal(split, 4) is False
    assert legal(split, None) is None
    assert legal({'guard': 4}, None) is True
    assert legal({'guard': 3, 'protector': 1}) is False
    assert legal(split, object='another') is False
    assert legal(split, attacking=False) is False
    assert legal({'guard': 3, 'battle': 2}) is False
    assert legal(split) is True


def test_an_observed_mana_unit_cannot_hide_behind_an_unknown_total():
    graph = deck(spell('{G}'))
    assert check(graph, 'G', spent=None).permitted is False
    assert check(graph, offer(graph, 'green', ['G']), spent=None).permitted is None
    assert check(graph, offer(graph, 'green', ['G'])).permitted is True


def test_generic_convoke_cannot_spend_a_required_tap_a_second_time():
    from pipeline.transforms.strategy.ability_migration import cost_declaration
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL
    from pipeline.transforms.strategy.token_rules import Cost

    text = 'As an additional cost to cast this spell, tap an untapped creature you control.\nDraw a card.\nConvoke'
    price = {
        'id': 'tapper',
        'line': 1,
        'cost': cost_declaration(Cost(tap_permanent='t:creature').model_dump()),
        'optional': False,
        'sacrifice_guards': [],
    }
    method = dict(BASE, line=3, keyword=KeywordUse(name='convoke', clause='Convoke').model_dump())
    doc = archived_packet(dict(SPELL, line=2, additional=price, effects=[DRAW]), keywords=[method])
    graph = deck((card('Transfer', 'Sorcery', text, mana_cost='{1}'), doc))
    assert not graph.gaps
    (extra,) = [p for p in graph.payment_components if p.casting]
    tap = offer(graph, 'first', [])
    paid = replace(tap, producer_key=extra.key)
    assert check(graph, offer(graph, 'other', []), origin='hand', extras=[paid]).permitted is True
    assert check(graph, tap, origin='hand', extras=[paid]).permitted is False
    assert check(graph, offer(graph, 'other', []), origin='hand', extras=[paid]).permitted is True


def test_historical_cast_projection_needs_both_the_actual_cast_and_the_payment_method():
    from pipeline.transforms.strategy.benchmark_contract import project

    graph = deck(spell(), spell(name='Another'))
    required = {(3, 'out', 'spell-cast.y.s|-|p'), (4, 'out', 'spell-cast.y.s|-|e')}
    assert required <= project(graph).linked
    without = replace(
        graph, _ordinary=tuple((a, p) for a, p in graph._ordinary if a.position != 0 or p.event != 'spell-cast')
    )
    assert not (required & project(without).linked)
    assert required <= project(without, position=1).linked
    assert required <= project(graph).linked
    assert not (required & project(deck(spell(methods=()))).linked)
