"""Exercise charge bands through permissions, intrinsic properties and a paid proposal."""

import pytest

from pipeline.transforms.strategy import regulations
from pipeline.transforms.strategy.ability_events import PlayResult
from pipeline.transforms.strategy.ability_restrictions import DerivedRestriction
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.provision_regulation import Origin
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, HASTE, OBJ, RESULT, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_price import PAID, PLAY, PRICE, STATIC, TEXT
from pipeline.transforms.strategy.tests.test_restrictions import facts

STATION = dict(BASE, keyword={'name': 'station', 'clause': 'Station', 'value': None, 'mana': None, 'land_type': None})
LAND = 'You may play an additional land on each of your turns.'
RULE = {
    'kind': 'regulate',
    'operation': 'cast',
    'clause': TEXT,
    'consequence': {'kind': 'allow-origin', 'origin': 'graveyard'},
    'duration': 'while-source-applies',
    'timing': 'actor == turn_player',
    'eligibility': 'permanent_spell && actor == origin_player && controller == actor',
    'limit': {'scope': 'grant', 'maximum': 1, 'reset': 'turn'},
}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def band(n):
    return {'kind': 'charge-counters', 'clause': f'{n}+', 'condition': f'event.charge_counters > {n - 1}'}


def threshold(graph, edge, n):
    for count, want in ((None, None), (n - 1, False), (n, True), (n + 1, True)):
        assert graph.check_restrictions(edge, facts(edge, charge_counters=count)).possible is want
    assert graph.check_restrictions(edge, facts(edge, holder='other', charge_counters=n)).possible is False


@pytest.mark.parametrize('controller', ['you', 'either', None])
@pytest.mark.parametrize('as_property', [True, False])
def test_overlapping_bands_are_evaluated_on_their_own_edges(controller, as_property):
    source = card('Carrier', 'Artifact — Spacecraft', f'Station\n2+ | {LAND}\n6+ | Vigilance')
    play = dict(PLAY, subject=dict(OBJ, fragment='t:land', controller=controller), optional=True, conditions=[LAND])
    actions: list[dict] = [dict(STATIC, line=2, conditions=['2+'], requires=[band(2)], effects=[play])]
    common = {'line': 3, 'conditions': ['6+'], 'requires': [band(6)]}
    keywords: list[dict] = [STATION]
    if as_property:
        keywords.append(
            BASE
            | common
            | {'keyword': {'name': 'vigilance', 'clause': 'Vigilance', 'value': None, 'mana': None, 'land_type': None}}
        )
    else:
        grant = dict(
            HASTE,
            event='ability-granted',
            subject=ref('self'),
            granted_keyword='vigilance',
            until='while-source-applies',
        )
        actions.append(STATIC | common | {'effects': [grant]})
    graph = deck((source, packet(*actions, keywords=keywords)))
    assert not graph.gaps
    (land,) = graph.select(Selector(0, source_line=2))
    (prop,) = graph.select(Selector(0, source_line=3))
    assert isinstance(land.permission, PlayResult) and land.permission.actor == 'you' and not land.output
    assert prop.property_name is None and prop.output and prop.output.event == 'ability-granted'
    assert prop.output.granted_keyword == 'vigilance' and prop.output.subject == 'self'
    if as_property:
        assert prop.keyword_rule == 'vigilance'
    threshold(graph, land, 2)
    threshold(graph, prop, 6)
    for edge in (land, prop):
        assert not isinstance(edge.restrictions[0], DerivedRestriction)


def offer(**changes):
    source = card('Vessel', 'Artifact — Spacecraft', f'Station\n5+ | Flying\n{TEXT}')
    effect = dict(RESULT, provision=RULE, payment='fee')
    a = dict(PAID, line=3, payments=[dict(PRICE, line=3)], effects=[effect], requires=[band(5)])
    return deck((source, packet(a | changes, ignored=[2], keywords=[STATION])))


@pytest.mark.parametrize('optional', [False, True])
@pytest.mark.parametrize('timing', [RULE['timing'], '!(turn_player != controller)'])
def test_paid_regulation_is_a_conditional_grant_and_never_a_free_cast(optional, timing):
    graph = offer(
        payments=[dict(PRICE, line=3, optional=optional)],
        effects=[dict(RESULT, provision=dict(RULE, timing=timing), payment='fee')],
    )
    assert not graph.gaps
    (route,) = graph.regulations
    (cost,) = [e for e in graph.payments if e.line == 3]
    assert not graph.select(Selector(0, 'spell-cast'))
    assert cost.payment_id and cost.payment_id == route.edge.payment_id == route.origin_price
    assert route.edge.declaration and route.edge.declaration.payments[0].optional is optional
    assert cost.output and cost.output.event == 'permanent-sacrificed' and cost.output.fragment == 't:land'
    assert graph.regulations_on(cost) == (route,)
    for e in cost, route.edge:
        threshold(graph, e, 5)

    def allows(**changes):
        count = changes.pop('count', 5)
        prices = changes.pop('prices', None)
        turn = changes.pop('turn', 'p')
        uses = changes.pop('uses', 0)
        fields = {
            'kind': 'cast',
            'actor': 'p',
            'subject': 'a',
            'origin': 'graveyard',
            'origin_player': 'p',
            'permanent_spell': True,
            'mana_value': None,
        }
        proposal = regulations.Cast.model_validate(fields | changes)
        source = regulations.Source(
            holder=cost.object_id, controller='p', active=True, turn_player=turn, charge_counters=count
        )
        decision = route.bind(graph, proposal, source)
        return regulations.resolve(
            graph, proposal, [decision], ordinary=False, prior=[(decision, uses)], origin_prices=prices
        )

    assert allows() is True
    assert allows(prices=frozenset()) is False
    assert allows(prices=frozenset({cost.payment_id})) is True
    for changes in (
        {'count': None},
        {'uses': None},
        {'turn': None},
        {'origin_player': None},
        {'permanent_spell': None},
    ):
        assert allows(**changes) is None
    for changes in (
        {'count': 4},
        {'turn': 'q'},
        {'uses': 1},
        {'origin': 'exile'},
        {'origin_player': 'q'},
        {'actor': 'q'},
        {'permanent_spell': False},
    ):
        assert allows(**changes) is False


def test_rejected_payment_or_missing_qualifier_cannot_leave_an_independent_grant():
    for alterations in (
        {'payments': []},
        {'payments': [dict(PRICE, line=2, optional=False)]},
        {'requires': [band(2)]},
        {'requires': []},
        {'effects': [dict(RESULT, provision=RULE, payment='other')]},
        *(
            {'effects': [dict(RESULT, provision=RULE | patch, payment='fee')]}
            for patch in (
                {'clause': 'you may cast'},
                {'limit': None},
                {'eligibility': None},
                {'timing': None},
                {'timing': 'actor == controller'},
                {'timing': 'turn_player == turn_player'},
                {'timing': 'actor == controller || actor == turn_player'},
                {'consequence': {'kind': 'allow-origin', 'origin': 'exile'}},
            )
        ),
    ):
        g = offer(**alterations)
        assert g.gaps and not g.regulations and not [e for e in g.payments if e.line == 3], alterations


def test_station_symbol_alone_scopes_the_grant_and_never_supplies_unconditional_protection():
    source = card('Relay', 'Artifact — Spacecraft', 'Station\n4+ | Hexproof')
    keyword = dict(BASE, line=2, keyword={**STATION['keyword'], 'name': 'hexproof', 'clause': 'Hexproof'})

    def build(**changes):
        return deck((source, packet(keywords=[STATION, keyword | changes])))

    g = build()
    assert not g.gaps
    (edge,) = g.select(Selector(0, 'ability-granted'))
    assert not edge.property_name and edge.output and edge.output.granted_keyword == 'hexproof'
    threshold(g, edge, 4)
    assert isinstance(edge.restrictions[0], DerivedRestriction)
    authored = build(requires=[dict(band(4), condition='event.charge_counters >= 4')])
    assert not authored.gaps
    before, after = snapshot(authored.traverse()), snapshot(g.traverse())
    (entry,) = [r for r in after['refs'] if r['line'] == 2]
    assert entry['restrictions'][0]['provenance'] == 'shared-rule'
    difference = compare_graphs(before, after)
    assert difference.changed_evidence or difference.abilities.lost
    for changes in (
        {'conditions': ['7+']},
        {'requires': [band(3)]},
        {'requires': [dict(band(4), condition='event.unspent_mana >= 4')]},
    ):
        invalid = build(**changes)
        assert invalid.gaps and not invalid.select(Selector(0, source_line=2))


def test_additional_play_cannot_repurpose_a_controller_for_a_zone_or_an_opponent():
    from pipeline.transforms.strategy.tests.test_ability_permissions import LINES, TOP

    for selector, ability, line in [('opponent', PLAY, 0), ('you', TOP, 2)]:
        src = card('Explorer', 'Artifact', LINES[line])
        effect = dict(
            ability, subject=dict(OBJ, fragment='t:land', zone='library' if line == 2 else None, controller=selector)
        )
        graph = deck((src, packet(dict(STATIC, effects=[effect], moves_library=line == 2))))
        assert graph.gaps and not graph.abilities


def test_cast_payment_must_cover_the_selected_grant_on_the_same_action():
    from dataclasses import replace

    from pipeline.transforms.strategy import casting_payments
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import spell

    def assess(
        *,
        origin: Origin = 'graveyard',
        free=False,
        price='land',
        count: int | None = 5,
        printed_price=None,
        pair=False,
        reverse=False,
        **data,
    ):
        text = TEXT.replace('a land', 'two lands') if pair else TEXT
        src = card('Vessel', 'Artifact', f'Station\n5+ | Flying\n{text}')
        cost_fields = dict(PRICE['cost'], sacrifice_count=2 if pair else 1)
        paid = dict(
            PAID,
            line=3,
            payments=[dict(PRICE, line=3, cost=cost_fields)],
            effects=[dict(RESULT, provision=dict(RULE, clause=text), payment='fee')],
            requires=[band(5)],
        )
        body, doc = spell('{U}', ban=False, yard=free, methods=())
        if printed_price:
            from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL
            from pipeline.transforms.strategy.tests.test_additional_costs import SACRIFICE

            body = card('Body', 'Creature', SACRIFICE + '\nDraw a card.', mana_cost='{U}')
            doc = packet(
                dict(SPELL, line=2, additional=dict(PRICE, optional=False), effects=[dict(DRAW, payment=PRICE['id'])])
            )
        g = deck((src, packet(paid, ignored=[2], keywords=[STATION])), (dict(body, cmc=1), doc))
        assert not g.gaps
        a = regulations.Cast(
            kind='cast', actor='a', subject='1', origin=origin, origin_player='a', mana_value=1, permanent_spell=True
        )
        decisions = [
            r.bind(
                g,
                a,
                regulations.Source(
                    holder=r.edge.object_id, controller='a', turn_player='a', active=True, charge_counters=count
                ),
            )
            for r in g.regulations_for(a)
        ]
        (grant,) = [d for d in decisions if d.regulation.edge.position == 0]
        pending = Observation(
            'spell-cast',
            {'object': '1', 'actor': 'you', 'caster': 'a', 'cast_id': 'first', 'origin': origin},
            {},
            cast_payment=CastPaymentTotal('first', '1', 'a', 1),
        )
        (p,) = [e for e in g.payment_components if e.line == 3]
        facts = {
            'source': p.object_id,
            'object': 'land',
            'actor': 'you',
            'object_controller': 'you',
            'origin': 'battlefield',
            'caster': 'a',
            'cast_id': 'first',
            'token': False,
        }
        objects = {'land': {'type_line': 'Land'}}
        if pair:
            facts.update(quantity=2, second_controller='you')
            if second := data.get('second'):
                objects[second] = {'type_line': 'Land'}
        cost = Observation(
            'permanent-sacrificed',
            facts | data,
            objects,
            producer_key=p.key,
            action=p.source_id,
        )
        if price == 'unknown':
            cost = replace(cost, facts={k: v for k, v in cost.facts.items() if k != 'object_controller'})
        extras: dict[str, tuple[Observation, ...]] = {
            'unknown': (cost,),
            'none': (),
            'land': (cost,),
            'twice': (cost, cost),
            'creature': (replace(cost, objects={'land': {'type_line': 'Creature'}}),),
        }
        payments = extras[price]
        if printed_price:
            (other,) = [e for e in g.payment_components if e.casting]
            cost2 = replace(
                cost,
                action=other.source_id,
                producer_key=other.key,
                facts={**facts, 'source': other.object_id, 'object': printed_price, 'quantity': 1},
                objects={printed_price: {'type_line': 'Land'}},
            )
            payments = (cost2, *payments) if reverse else (*payments, cost2)
        return casting_payments.assess(
            g, a, decisions, pending, ['U'], timing=True, prior=[(grant, 0)], extras=payments
        ).permitted

    assert assess(price='none') is False
    assert assess() is True
    assert assess(price='twice') is False
    assert assess(price='creature') is False
    assert assess(cast_id='other') is False
    assert assess(caster='other') is False
    assert assess(object_controller='opponent') is False
    assert assess(count=4) is False
    assert assess(count=None) is None
    assert assess(price='unknown') is None
    assert assess(object='1') is False
    assert assess(printed_price='land') is False
    assert assess(printed_price='second') is True
    assert assess(printed_price='second', price='none') is False
    for reverse in (True, False):
        for second, want in (('third', True), ('other', False), ('1', False), ('land', False), (None, None)):
            assert assess(pair=True, reverse=reverse, printed_price='other', second=second) is want
    assert assess(printed_price='other', second='other') is True
    assert assess(origin='hand', price='none') is True
    assert assess(origin='hand') is False
    assert assess(free=True, price='none') is True
    assert assess(free=True, count=4) is False


@pytest.mark.parametrize('sequence', ['mana', 'both', 'reversed'])
def test_station_and_a_second_static_condition_are_conjunctive(sequence):
    from pipeline.transforms.strategy.tests.test_restrictions import MANA

    mana = {'kind': 'unspent-mana', 'condition': 'event.unspent_mana >= 4', 'clause': MANA}
    src = card('Scout', 'Artifact — Spacecraft', f'Station\n5+ | Scout has flying {MANA}.')
    grant = dict(HASTE, subject=ref('self'), granted_keyword='flying', until='while-source-applies', conditions=[MANA])
    restrictions = {'mana': [mana], 'both': [mana, band(5)], 'reversed': [band(5), mana]}
    act = dict(STATIC, line=2, conditions=['5+'], requires=restrictions[sequence], effects=[grant])
    g = deck((src, packet(act, keywords=[STATION])))
    assert not g.gaps
    (edge,) = g.select(Selector(0, 'ability-granted'))
    for count, available, want in [(None, 4, None), (0, 4, False), (5, 3, False), (5, 4, True)]:
        snapshot = facts(edge, charge_counters=count, pool_owner='p', unspent=('U',) * available)
        assert g.check_restrictions(edge, snapshot).possible is want


def test_declared_station_requirement_must_belong_to_this_band():
    card_row = card('Carrier', 'Artifact — Spacecraft', f'Station\n4+ | {LAND}')

    def build(conditions, requires):
        play = dict(STATIC, line=2, conditions=conditions, requires=requires, effects=[PLAY])
        return deck((card_row, packet(play, keywords=[STATION])))

    for qualifiers in (['8+'], ['8+', '4+']):
        g = build(qualifiers, [])
        assert g.gaps and not g.select(Selector(0, source_line=2))
    g = build(['4+'], [dict(band(4), condition='event.charge_counters >= 9')])
    (edge,) = g.select(Selector(0, source_line=2))
    threshold(g, edge, 9)


@pytest.mark.parametrize('sep', [' ', '  ', '\u00a0'])
def test_price_evidence_does_not_depend_on_print_spacing(sep):
    text = TEXT.replace(' ', sep, 1)
    src = card('Guide', 'Enchantment', text)
    for patch in ({}, {'timing': None}, {'limit': None}):
        effect = dict(RESULT, provision=dict(RULE | patch, clause=text), payment='fee')
        declaration = dict(PAID, effects=[effect], conditions=[text.partition(',')[0]])
        graph = deck((src, packet(declaration)))
        assert bool(graph.gaps) == bool(patch)
        assert len(graph.regulations) == len(graph.payments) == int(not patch)
