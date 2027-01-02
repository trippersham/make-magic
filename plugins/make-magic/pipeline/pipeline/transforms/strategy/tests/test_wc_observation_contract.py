"""Ask about offered terms, eligibility and one pending allocation independently."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import casting_payments, regulations
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, card, packet, watcher
from pipeline.transforms.strategy.tests.test_ability_permissions import ALLOW, LINES, SHOW, STATIC, TOP
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_price import PAID, PRICE, TEXT
from pipeline.transforms.strategy.tests.test_station_regulation import RULE, STATION, band, offer
from pipeline.transforms.strategy.tests.test_wc_flash import printed
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, source, split_second
from tools import whole_card_observation as obs


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def vessel(name='Vessel'):
    body = card(name, 'Artifact', f'Station\n5+ | Flying\n{TEXT}')
    paid = dict(
        PAID,
        line=3,
        payments=[dict(PRICE, line=3)],
        effects=[dict(RESULT, provision=RULE, payment='fee')],
        requires=[band(5)],
    )
    return body, packet(paid, ignored=[2], keywords=[STATION])


def test_only_a_discoverable_permission_can_witness_an_offer():
    graph = offer()
    archived_shape = deck((card('Vessel', 'Artifact', TEXT), packet(PAID)))
    assert not graph.gaps and not archived_shape.gaps
    assert not graph.regulations[0].edge.output and not archived_shape.regulations

    def discover(g, line):
        return obs.discover_regulation(g, replace(GRANT, line=line)).status

    assert (discover(graph, 3), discover(archived_shape, 1)) == ('compatible', 'missing')
    assert obs.operation(graph, replace(FEE, event='spell-cast')).status == 'missing'
    assert obs.operation(archived_shape, replace(FEE, line=1, event='spell-cast')).status == 'compatible'


GRANT = obs.RegulationRef('Vessel', 'Vessel', 3, 'cast', 'allow-origin')
FEE = obs.Ref('Vessel', 'Vessel', 3, 'permanent-sacrificed')


@pytest.mark.parametrize('names', [('Vessel', 'Other'), ('Other', 'Vessel')])
def test_the_reviewed_supplier_survives_reordering_but_not_a_sibling_price(names):
    graph = deck(*(vessel(name) for name in names))
    result = obs.discover_regulation(graph, GRANT, price=FEE)
    assert result.status == 'compatible'
    issuer, cost = result.operations
    assert issuer.oracle_id == cost.oracle_id == 'Vessel'
    assert issuer.payment_id and issuer.payment_id == cost.payment_id
    assert any(p is cost for p in graph.payment_components)
    foreign = replace(FEE, oracle_id='Other', face='Other')
    assert obs.discover_regulation(graph, GRANT, price=foreign).status == 'invalid'
    assert obs.discover_regulation(graph, GRANT, price=replace(FEE, line=2)).status == 'missing'
    assert obs.discover_regulation(graph, replace(GRANT, occurrence=2)).status == 'missing'
    assert obs.discover_regulation(graph, replace(GRANT, face='Other')).status == 'missing'
    assert obs.discover_regulation(graph, replace(GRANT, operation='activate')).status == 'invalid'
    assert obs.discover_regulation(graph, replace(GRANT, occurrence=True)).status == 'invalid'
    assert obs.discover_regulation(replace(graph, sources=graph.sources * 2), GRANT).status == 'invalid'
    detached = replace(graph, abilities=tuple(a for a in graph.abilities if a is not issuer))
    assert obs.discover_regulation(detached, GRANT).status == 'missing'
    duplicate = replace(graph, abilities=(*graph.abilities, issuer))
    assert obs.discover_regulation(duplicate, GRANT).status == 'invalid'
    detached_price = replace(graph, payments=tuple(p for p in graph.payments if p is not cost))
    assert obs.discover_regulation(detached_price, GRANT, price=FEE).status == 'missing'
    assert obs.discover_regulation(graph, GRANT, price=FEE) == result


def test_refusal_needs_an_applicable_question_and_an_intact_rule():
    graph = offer()
    (route,) = graph.regulations
    facts = source(route, charge_counters=5)

    proposed = cast()

    def eligible(g=graph, prior: int | None = 0, action=proposed, **changes):
        return obs.regulation_eligibility(
            g, GRANT, action, facts.model_copy(update=changes), prior=prior, price=FEE
        ).status

    assert eligible() == 'conditional'
    assert eligible(charge_counters=4) == eligible(prior=1) == eligible(action=cast(origin='hand')) == 'incompatible'
    assert eligible(prior=None) == eligible(charge_counters=None) == eligible(action=cast(origin=None)) == 'unknown'
    assert eligible(holder='other') == eligible(prior=-1) == 'invalid'
    assert eligible(offer(payments=[]), prior=1) == 'unsupported'
    assert eligible(replace(graph, abilities=()), prior=1) == 'missing'
    assert eligible() == 'conditional'


def test_land_access_and_count_are_discoverable_but_display_is_neither():
    doc = packet(
        dict(STATIC, effects=[ALLOW], conditions=['on each of your turns']),
        dict(STATIC, line=2, effects=[dict(SHOW, line=2)]),
        dict(STATIC, line=3, effects=[dict(TOP, line=3)], moves_library=True),
    )
    graph = deck((card('Guide', 'Creature', '\n'.join(LINES)), doc))
    assert not graph.gaps
    for role, line in [('additional-plays', 1), ('from-top', 3)]:
        ref = obs.RegulationRef('Guide', 'Guide', line, 'play-land', role)
        found = obs.discover_regulation(graph, ref)
        assert found.status == 'compatible' and found.operations[0].permission
        for other in {1, 2, 3} - {line}:
            assert obs.discover_regulation(graph, replace(ref, line=other)).status == 'missing'
    assert not any(port.event == 'card-played' for _, port in graph.supplies)


def test_action_and_consequence_distinguish_siblings_and_timing():
    graph = deck(printed(), split_second())
    timing = obs.RegulationRef('Visitor', 'Visitor', 1, 'cast', 'allow-timing', clause='Flash')
    ban = obs.RegulationRef('Interruption', 'Interruption', 1, 'activate', 'prohibit')
    assert obs.discover_regulation(graph, replace(timing, role='allow-origin')).status == 'missing'
    assert obs.discover_regulation(graph, replace(timing, clause='Other')).status == 'missing'
    action = cast(subject='0', origin='hand')
    flash = next(r for r in graph.regulations if r.printed_flash)
    assert obs.regulation_eligibility(graph, timing, action, source(flash)).status == 'conditional'
    assert obs.regulation_eligibility(graph, timing, cast(subject='1'), source(flash)).status == 'incompatible'
    activate = regulations.Activate(kind='activate', actor='a', subject='0', mana_ability=False)
    (rule,) = graph.regulations_for(activate)
    assert obs.regulation_eligibility(graph, ban, action, source(rule)).status == 'invalid'
    for mana, want in [(False, 'incompatible'), (True, 'conditional'), (None, 'unknown')]:
        test = activate.model_copy(update={'mana_ability': mana})
        assert obs.regulation_eligibility(graph, ban, test, source(rule)).status == want


def proposal(graph, slot, body):
    _, cost = obs.discover_regulation(graph, GRANT, price=FEE).operations
    spell = Observation(
        'spell-cast',
        {'object': slot, 'actor': 'you', 'caster': 'a', 'cast_id': 'use', 'origin': 'graveyard'},
        {slot: body},
        cast_payment=CastPaymentTotal('use', slot, 'a', 1),
    )
    sacrifice = Observation(
        'permanent-sacrificed',
        {
            'source': cost.object_id,
            'object': 'land',
            'actor': 'you',
            'object_controller': 'you',
            'origin': 'battlefield',
            'caster': 'a',
            'cast_id': 'use',
            'token': False,
        },
        {'land': {'type_line': 'Land'}},
        producer_key=cost.key,
        action=cost.source_id,
    )
    return spell, sacrifice


def test_a_pending_cast_needs_its_own_price_even_when_another_grant_works(monkeypatch):
    body = dict(card('Body', 'Creature', mana_cost='{U}'), cmc=1)
    graph = deck(vessel(), (body, packet()), grant('Alternative'), watcher('spell-cast', origin='graveyard'))
    assert not graph.gaps
    action = cast(subject='1', mana_value=1)
    paid = next(r for r in graph.regulations if r.origin_price)
    free = next(r for r in graph.regulations if not r.origin_price)
    other = free.bind(graph, action, source(free))
    spell, sacrifice = proposal(graph, '1', body)

    def check(
        extras=(sacrifice,),
        units=('U',),
        prior: int | None = 0,
        others=((other, 0),),
        timing: bool | None = True,
        g=graph,
        pending=spell,
    ):
        return obs.proposed_cast(
            g,
            GRANT,
            action,
            source(paid, charge_counters=5),
            pending,
            units,
            price=FEE,
            extras=extras,
            timing=timing,
            prior=prior,
            others=others,
        ).status

    assert check() == 'compatible'
    assert check(extras=()) == check(units=()) == check(prior=1) == check(timing=False) == 'incompatible'
    assert check(extras=(replace(sacrifice, facts=sacrifice.facts | {'cast_id': 'other'}),)) == 'incompatible'
    assert check(extras=(replace(sacrifice, objects={'land': {'type_line': 'Creature'}}),)) == 'incompatible'
    assert check(prior=None) == check(timing=None) == 'unknown'
    assert check(others=()) == 'missing'
    detached = replace(graph, abilities=tuple(a for a in graph.abilities if a is not paid.edge))
    assert check(g=detached, extras=()) == 'missing'
    assert check(pending=replace(spell, completed=True)) == 'invalid'
    assert check(pending=replace(spell, event='discard')) == 'invalid'
    assert check(others=((other, -1),)) == 'invalid'
    assert check(extras=(replace(sacrifice, producer_key=None),)) == 'missing'
    dangling = replace(sacrifice, producer_key=(0, 1, 'absent'))
    assert check(extras=(dangling,)) == check(extras=(sacrifice, dangling)) == 'missing'
    assert check(extras=(replace(sacrifice, producer_key=paid.edge.key),)) == 'invalid'
    hidden = {k: v for k, v in sacrifice.facts.items() if k != 'object_controller'}
    assert check(extras=(replace(sacrifice, facts=hidden),)) == 'unknown'
    with monkeypatch.context() as broken:
        broken.setattr(type(graph), 'native', property(lambda _: ()))
        assert check() == 'missing'
        assert check(extras=()) == 'missing'
    assert check() == 'compatible'
    (listener,) = obs.operation(graph, obs.Ref('Listener', 'Listener', 1, 'draw-a-card')).operations
    assert not any(path.target is listener for path in graph.traverse().paths)
    assert listener.trigger is not None
    occurred = replace(spell, completed=True)
    assert occurred.check(listener.trigger, holder=listener.object_id) is True
    wrong = replace(occurred, facts=occurred.facts | {'origin': 'hand'})
    assert wrong.check(listener.trigger, holder=listener.object_id) is False


@pytest.mark.parametrize(
    ('order', 'slot', 'priority', 'expected'),
    [
        (('One', 'Two'), '1', True, 'compatible'),
        (('Two', 'One'), '1', True, 'invalid'),
        (('Two', 'One'), '2', True, 'compatible'),
        (('One', 'Two'), '1', False, 'incompatible'),
        (('One', 'Two'), '1', None, 'unknown'),
    ],
)
def test_paid_origin_requires_the_reviewed_spell_face_and_an_ordinary_priority_window(order, slot, priority, expected):
    def target(name):
        return dict(card(name, 'Creature', mana_cost='{U}'), cmc=1)

    graph = deck(vessel(), *((target(name), packet()) for name in order))
    assert not graph.gaps
    (paid,) = graph.regulations
    action = cast(subject=slot, mana_value=1, priority=priority)
    spell, sacrifice = proposal(graph, slot, target('One'))

    def query(g=graph, pending=spell):
        return obs.proposed_cast(
            g,
            GRANT,
            action,
            source(paid, charge_counters=5),
            pending,
            ('U',),
            price=FEE,
            extras=(sacrifice,),
            timing=True,
            prior=0,
        )

    assert query().status == expected
    if expected == 'compatible':
        assert query().operations[-1].oracle_id == 'One'
        assert query(pending=replace(spell, objects={})).status == 'missing'
        assert query(pending=replace(spell, objects={slot: {'oracle_id': 'One'}})).status == 'missing'
        crossed = dict(target('One'), name='Two')
        assert query(pending=replace(spell, objects={slot: crossed})).status != 'compatible'
        missing = replace(graph, sources=tuple(s for s in graph.sources if s.oracle_id != 'One'))
        assert query(g=missing).status == 'missing'
        assert query().status == 'compatible'


@pytest.mark.parametrize(('priority', 'status'), [(True, 'compatible'), (False, 'incompatible'), (None, 'unknown')])
def test_a_granted_timing_window_does_not_give_priority(priority, status):
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer

    body = dict(card('Body', 'Creature', mana_cost='{U}'), cmc=1)
    timing = issuer(
        'Window',
        'You may cast spells as though they had flash.',
        {
            'operation': 'cast',
            'eligibility': None,
            'timing': None,
            'duration': 'while-source-applies',
            'consequence': {'kind': 'allow-timing'},
            'limit': None,
        },
    )
    graph = deck(vessel(), (body, packet()), timing)
    assert not graph.gaps
    action = cast(subject='1', mana_value=1, priority=priority)
    paid = next(r for r in graph.regulations if r.origin_price)
    window = next(r for r in graph.regulations if not r.origin_price)
    other = window.bind(graph, action, source(window))
    pending, sacrifice = proposal(graph, '1', body)
    result = obs.proposed_cast(
        graph,
        GRANT,
        action,
        source(paid, charge_counters=5),
        pending,
        ('U',),
        price=FEE,
        extras=(sacrifice,),
        timing=False,
        prior=0,
        others=[(other, None)],
    )
    assert result.status == status


@pytest.mark.parametrize('reverse', [False, True])
def test_only_bound_producers_can_support_a_reviewed_exclusion(reverse):
    from pipeline.transforms.strategy.tests.test_wc_judgment import fixture
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import offer as tap_for_convoke
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import spell

    body, record = spell('{U}', ban=False, yard=False, methods=('Convoke',))
    body = dict(body, cmc=1)
    entries = [vessel(), (body, record)]
    graph = deck(*reversed(entries)) if reverse else deck(*entries)
    assert not graph.gaps
    slot = '0' if reverse else '1'
    (native,) = [a for a, port in graph.native if a.object_id == slot and port.event == 'spell-cast']
    (issuer,) = graph.regulations
    action = cast(subject=slot, mana_value=1)
    regular, sacrifice = proposal(graph, slot, body)
    pending = replace(regular, producer_key=native.key, cast_payment=CastPaymentTotal('use', slot, 'a', 0))
    tap = tap_for_convoke(graph, 'ally', ['U'], position=int(slot), cast_id='use')
    foreign = issuer.edge.source_id._replace(position=5)
    dangling = (5, 1, 'missing')

    def query(unit: casting_payments.Unit = tap, subject=pending, extra=sacrifice):
        return obs.proposed_cast(
            graph,
            GRANT,
            action,
            source(issuer, charge_counters=5),
            subject,
            (unit,),
            price=FEE,
            extras=(extra,),
            timing=True,
            prior=0,
        ).status

    def from_source(observation, source):
        return replace(observation, facts=observation.facts | {'source': source})

    assert query() == query('U', regular) == 'compatible'
    assert query(from_source(tap, slot), from_source(pending, slot)) == 'compatible'
    for outcome, wanted in [
        (query(subject=from_source(pending, '5')), 'blocked'),
        (query('U', from_source(regular, '5')), 'blocked'),
        (query(from_source(tap, '5')), 'blocked'),
        (query(extra=from_source(sacrifice, '5')), 'blocked'),
        (query(subject=replace(pending, producer_key=dangling)), 'blocked'),
        (query('U', replace(regular, producer_key=dangling)), 'blocked'),
        (query(extra=replace(sacrifice, producer_key=dangling)), 'blocked'),
        (query(replace(tap, producer_key=dangling)), 'blocked'),
        (query(replace(tap, producer_key=None)), 'blocked'),
        (query(subject=replace(pending, action=foreign)), 'blocked'),
        (query(subject=replace(pending, cause=foreign)), 'blocked'),
        (query(extra=replace(sacrifice, action=foreign)), 'blocked'),
        (query(replace(tap, cause=foreign)), 'blocked'),
        (query(None), 'unresolved'),
        (query(replace(tap, facts=tap.facts | {'tapped': True})), 'proved'),
    ]:
        judge, book, _, receipts, data = fixture()
        positive, exclusion, _ = data['observations']['observations']
        positive['status'] = query()
        exclusion['status'] = outcome
        report = judge.score(book, 'graph', ['one'], receipts, data)
        assert report['scorecard']['cards']['one']['exclusions']['n'] == wanted
        assert ('one' in report['complete']) == (wanted == 'proved')
    assert query() == 'compatible'
