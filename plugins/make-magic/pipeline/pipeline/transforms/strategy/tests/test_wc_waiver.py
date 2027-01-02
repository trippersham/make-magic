"""A static waiver can replace the starting price of this spell on one proposed cast."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Cost, Extraction
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.casting_payments import assess, stack_exit
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.provision_prices import PriceAction, quote
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import sacrifice
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast
from pipeline.transforms.strategy.tests.test_wc_response_shapes import CHANGE_RULE, STACK, responding
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import without

CLAUSE = 'If you control a commander, you may cast this spell without paying its mana cost.'
RULE = {'kind': 'mana-cost-waiver', 'clause': CLAUSE, 'eligibility': 'controls_commander'}
LEADER = Member('commander', 'object', position=1, controller='a', owner='b', zone='battlefield', token=False)
POOL = CandidatePool((LEADER,))
canonical = pytest.mark.skipif(not CANONICAL, reason='Canonical static cast prices')


def waiver(**changes) -> dict:
    terms = {'operation': 'cast', 'disposition': RULE | changes}
    return dict(STATIC, effects=[effect(regulate=terms)])


def board(name='Deflecting Swat', **changes):
    if name == 'Deflecting Swat':
        text, mana = CHANGE_RULE['clause'], '{2}{R}'
        response = responding(CHANGE_RULE)
    else:
        text, mana = 'Counter target noncreature spell.', '{2}{U}'
        target = named('selected', targeting=True, eligible=dict(STACK, fragment='-t:creature'))
        response = spell([target], effect(event='spell-countered', subject=ref('selected'), unrestricted=True))
    source = card(name, 'Instant', CLAUSE + '\n' + text, mana_cost=mana) | {'cmc': 3}
    doc = packet(waiver(**changes), dict(response, line=2))
    return compile_board(source, doc)


def compile_board(source, doc):
    leader = card('Isamaru, Hound of Konda', 'Legendary Creature — Dog', role='commander')
    other = card('Grizzly Bears', 'Creature — Bear', role='main', mana_cost='{1}{G}')
    graph = deck((source, Extraction.model_validate_json(doc.model_dump_json())), (leader, packet()), (other, packet()))
    assert not graph.gaps and not graph.incomplete
    (rule,) = graph.provisions
    use = PriceAction(rule.edge.source_id, 'first', 'a', 'a', 'alternative')
    return graph, (rule, use)


def pay(
    graph,
    via,
    pool: CandidatePool | None = POOL,
    units=(),
    *,
    subject='0',
    actor='a',
    zone='hand',
    timing=True,
    snapshot=None,
    **kw,
):
    action = cast(subject=subject, actor=actor, origin_player=actor, origin=zone, mana_value=3, permanent_spell=False)
    total = CastPaymentTotal('first', subject, actor, len(units))
    facts = {'object': subject, 'actor': 'you', 'caster': actor, 'cast_id': 'first'}
    event = Observation(
        'spell-cast', facts, {subject: graph.cards[int(subject)] if snapshot is None else snapshot}, cast_payment=total
    )
    return assess(graph, action, (), event, units, via=via, timing=timing, battlefield=pool, **kw)


@canonical
@pytest.mark.parametrize('name,color', [('Deflecting Swat', 'R'), ('Fierce Guardianship', 'U')])
def test_static_option_and_ordinary_price(name, color):
    graph, via = board(name)
    bound, use = via
    action = cast(subject='0', origin='hand', mana_value=3, permanent_spell=False)
    (route,) = graph.discover_regulations(action)
    assert isinstance(route, ProvisionRegulation)
    assert (route.role, route.operation, route.edge) == ('mana-cost-waiver', 'cast', bound.edge)
    assert graph.discover_regulations(source=bound.edge) == (route,)
    assert not graph.discover_regulations(cast(subject='2'))
    assert bound.line == 1 and bound.declaration.kind == 'static'
    assert any(a.line == 2 and a.declaration and a.declaration.kind == 'spell' for a in graph.abilities)
    facts = RestrictionFacts(bound.edge.source_id, action.subject, zone_at_resolution='stack')
    assert graph.check_restrictions(bound.edge, facts).possible is True
    assert graph.check_restrictions(bound.edge, replace(facts, zone_at_resolution='battlefield')).possible is False
    assert graph.check_restrictions(bound.edge, replace(facts, holder='2')).possible is False
    assert not graph.payment_components
    offer = quote(bound, use, graph=graph, pool=POOL)
    assert offer.possible is True and offer.cost and offer.cost.mana == '{0}'
    elected = pay(graph, via)
    assert elected.permitted is True and elected.price == '{0}'
    printed = ('C', 'C', color)
    assert pay(graph, None, units=printed).permitted is True
    assert pay(graph, None, None, printed).permitted is True
    assert pay(graph, None).paid is False
    assert pay(graph, via, units=printed).paid is False
    assert pay(graph, via, zone='graveyard').route is False
    assert pay(graph, via, timing=False).route is False
    assert pay(graph, via, increase=2, reduction=1).paid is False
    taxed = pay(graph, via, units=('C',), increase=2, reduction=1)
    assert taxed.permitted is True and taxed.price == '{1}'


@canonical
def test_paid_waiver_keeps_the_native_cast_for_its_stack_exit():
    graph, via = board()
    result = pay(graph, via)
    assert stack_exit(graph, result, identity='first', spell='0', caster='a') == (True, None)
    assert stack_exit(graph, result, identity='second', spell='0', caster='a') == (False, None)
    assert stack_exit(graph, result, identity='first', spell='0', caster='b') == (False, None)


@canonical
def test_control_at_casting_requires_a_designated_permanent():
    graph, via = board()
    owned = replace(LEADER, owner='a', controller='b')
    for pool, expected in (
        (None, None),
        (CandidatePool(()), None),
        (CandidatePool((), True), False),
        (CandidatePool((owned,), True), False),
        (CandidatePool((owned,)), None),
        (CandidatePool((LEADER, owned), True), False),
        (CandidatePool((LEADER, replace(LEADER, identity='other', position=2))), True),
        (CandidatePool((replace(LEADER, owner=None),)), True),
        (POOL, True),
    ):
        assert pay(graph, via, pool).permitted is expected
    for field, value, want in (
        ('position', None, None),
        ('position', 2, False),
        ('position', 0, False),
        ('position', -1, False),
        ('controller', None, None),
        ('controller', 'either', None),
        ('controller', 'b', False),
        ('zone', None, None),
        ('zone', 'command', False),
        ('kind', 'spell', False),
        ('identity', None, None),
        ('identity', '0', False),
        ('facts', {'commander': False}, False),
        ('token', True, False),
        ('token', None, None),
    ):
        pool = CandidatePool((replace(LEADER, **{field: value}),), True)
        assert pay(graph, via, pool).permitted is want, field


@canonical
def test_election_cannot_move_to_another_actor_cast_or_source():
    graph, (rule, use) = board()
    for field, value in (
        ('identity', 'second'),
        ('source', use.source._replace(position=1)),
        ('actor', 'b'),
        ('controller', 'b'),
        ('route', 'mana'),
        ('card', graph.cards[2]),
    ):
        assert pay(graph, (rule, replace(use, **{field: value}))).permitted is False
    for field in ('controller', 'actor', 'identity'):
        assert pay(graph, (rule, replace(use, **{field: None}))).permitted is None
    assert pay(graph, (rule, use), actor='b').permitted is False
    assert pay(graph, (rule, use), subject='2').paid is False
    assert pay(graph, (rule, use), snapshot=graph.cards[2]).paid is False
    assert pay(without(graph, rule.edge), (rule, use)).permitted is False
    assert pay(board()[0], (rule, use)).permitted is False
    unbound = replace(use, additional=(Cost.mana_price('{1}'),))
    assert quote(rule, unbound, graph=graph, pool=POOL).mandatory == unbound.additional
    assert pay(graph, (rule, unbound)).paid is None
    competing = replace(use, route='other-alternative')
    for other, expected in ((competing, False), (replace(competing, identity='second'), True)):
        assert quote(rule, use, graph=graph, pool=POOL, other_elections=(other,)).possible is expected


@canonical
def test_only_the_authored_predicate_governs_the_offer():
    # A deliberately different predicate tests CEL binding independently of the citation.
    graph, (rule, use) = board(eligibility='!controls_commander && actor != turn_player')
    away = replace(use, turn_player='b')
    empty = CandidatePool((), True)
    assert pay(graph, (rule, away), empty).permitted is True
    assert pay(graph, (rule, use), empty).permitted is None
    assert pay(graph, (rule, away), None).permitted is None
    assert pay(graph, (rule, away)).permitted is False
    conflict = CandidatePool((LEADER, replace(LEADER, controller='b')), True)
    assert pay(graph, (rule, away), conflict).permitted is False


@canonical
def test_additional_material_still_belongs_to_this_cast():
    # Combine the waiver with a printed cost to isolate the payment obligation.
    text = CLAUSE + '\nAs an additional cost to cast this spell, sacrifice a land.\nDraw a card.'
    face = card('Combined', 'Instant', text, mana_cost='{2}{G}') | {'cmc': 3}
    cost = dict(BASE, events=[sacrifice(fragment='t:land')])
    fee = {'id': 'fee', 'line': 2, 'cost': cost, 'optional': False}
    action = dict(spell([], effect(DRAW, payment='fee')), line=3, additional=fee)
    graph, via = compile_board(face, packet(waiver(), action))
    (component,) = graph.payment_components
    facts = {
        'actor': 'you',
        'object': 'land',
        'object_controller': 'you',
        'origin': 'battlefield',
        'cast_id': 'first',
        'caster': 'a',
    }
    material = Observation('permanent-sacrificed', facts, {'land': {'type_line': 'Land'}}, producer_key=component.key)
    missing = pay(graph, via)
    assert missing.route is True and missing.paid is False
    assert pay(graph, via, extras=(replace(material, facts=facts | {'cast_id': 'second'}),)).paid is False
    assert pay(graph, via, extras=(material,)).permitted is True


def test_author_scope():
    schema = Extraction.model_json_schema()['$defs']
    assert ('ManaCostWaiver' in schema) is CANONICAL
    if CANONICAL:
        assert schema['ManaCostWaiver']['examples'] == [RULE]
        with pytest.raises(ValidationError):
            packet(waiver(eligibility='owner == actor'))
        with pytest.raises(ValidationError):
            packet(spell([], waiver()['effects'][0]))
