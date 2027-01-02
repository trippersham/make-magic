"""Bargain links one optional payment to the spell and keyword that own it."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.bargain_rules import paid
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, SPELL, archived_packet, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

BARGAIN = 'Bargain (You may sacrifice an artifact, enchantment, or token as you cast this spell.)'
KEYWORD = dict(BASE, keyword=KeywordUse(name='bargain', clause='Bargain').model_dump())
SACRIFICE = 'permanent-sacrificed'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def study(text=BARGAIN, citation=KEYWORD):
    source = card('Study', 'Sorcery', text + '\nDraw a card.', mana_cost='{1}{B}')
    return source, archived_packet(dict(SPELL, line=2, effects=[DRAW]), keywords=[citation])


def test_decline_preserves_the_keyword_ordinary_cast_and_independent_draw():
    graph = deck(study())
    assert not graph.gaps
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    (sacrifice,) = graph.select(Selector(0, SACRIFICE))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert cast.casting and cast.casting.select(cast.base_mana, pay_optional=False).additional == ()
    assert cast.casting.select(cast.base_mana, pay_optional=True).additional == (sacrifice.cost,)
    assert cast.casting.select(cast.base_mana, pay_optional=False).total_mana == 2
    assert cast.keyword_rule == sacrifice.keyword_rule == 'bargain'
    assert cast.source_id == sacrifice.source_id and cast.source_clause == 'Bargain'
    assert cast.payment_id == sacrifice.payment_id and sacrifice.payment_id
    assert not draw.payment_id and not graph.dependencies(draw)
    assert any(port.event == 'spell-cast' and not edge.payment_id for edge, port in graph.native)
    assert not graph.select(Selector(0, 'ability-activated'))


@pytest.fixture
def route():
    graph = deck(study(), study())
    assert not graph.gaps
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    (cost,) = graph.select(Selector(0, SACRIFICE))
    facts = {'object': cast.object_id, 'actor': 'you', 'cast_id': 'first', 'caster': 'ada'}
    return graph, cast, Observation('spell-cast', facts, {}), cost


def offer(cost, kind='Creature', **changes):
    facts = {'object': 'soldier', 'actor': 'you', 'object_controller': 'you', 'cast_id': 'first'}
    return Observation(SACRIFICE, facts | changes, {'soldier': {'type_line': kind}}, producer_key=cost.key)


@pytest.mark.parametrize(
    'kind, facts, expected',
    [
        ('Creature', {'token': True}, True),
        ('Artifact Creature', {'token': False}, True),
        ('Enchantment', {'object_owner': 'opponent'}, True),
        ('Creature', {'token': False}, False),
        ('Creature', {}, None),
        ('Artifact', {'object_controller': 'opponent'}, False),
        ('Artifact', {'object_controller': None}, None),
        ('Artifact', {'origin': 'hand'}, False),
        ('Artifact', {'amount': 2}, False),
        ('Artifact', {'actor': 'opponent'}, False),
        ('Instant', {'token': True}, False),
    ],
)
def test_one_eligible_permanent_under_the_casters_control(route, kind, facts, expected):
    graph, cast, spell, cost = route
    payment = offer(cost, kind, **facts)
    assert graph.bind_pending(cost, payment)[0] is expected
    assert graph.replace_pending(cast, spell, (), payments=[payment]).permitted is expected


def test_one_payment_cannot_cross_the_holder_or_cast(route):
    graph, cast, spell, cost = route
    (other,) = graph.select(Selector(1, SACRIFICE))
    first = offer(cost, token=True)

    def permits(*payments):
        return graph.replace_pending(cast, spell, (), payments=payments).permitted

    assert permits(first) is True
    assert permits(first, offer(cost, 'Artifact')) is False
    assert permits(offer(other, token=True)) is False
    assert permits(offer(cost, token=True, cast_id='second')) is False
    assert permits(offer(cost, token=True, caster='ben')) is False
    assert permits(offer(cost, token=True, controller='opponent')) is False
    assert permits(offer(cost, token=True, cast_id='')) is False
    assert permits(offer(cost, token=True, source='1')) is False
    assert permits(replace(first, completed=True)) is False
    assert permits(first) is True


def test_linked_result_needs_both_an_election_and_the_exact_price(route):
    graph, cast, spell, cost = route
    first = offer(cost, token=True)

    def proof(*payments, elected: bool | None = True, pending=spell):
        return paid(graph, cast, pending, elected=elected, payments=payments)

    assert proof(first) is True
    assert proof(first, elected=False) is False
    assert proof(first, elected=None) is None
    assert proof() is None
    assert proof(elected=False) is False
    assert proof(offer(cost)) is None
    assert proof(offer(cost, token=False)) is False
    assert proof(offer(cost, 'Artifact', cast_id=None)) is None
    assert proof(offer(cost, 'Artifact', cast_id='second')) is False
    assert proof(first, first) is False
    assert proof(replace(first, producer_key=None)) is False
    assert proof(first, pending=replace(spell, facts=dict(spell.facts, object='1'))) is False
    assert proof(first) is True


def test_one_cited_property_precedes_any_payment_witness(route):
    graph, cast, spell, cost = route
    (keyword,) = graph.traverse().with_property('bargain', position=0)
    assert keyword.source_id == cast.source_id == cost.source_id
    assert keyword.keyword_rule == 'bargain' and keyword.source_clause == 'Bargain'
    assert keyword.output is None and keyword.payment_id is None
    assert paid(graph, cast, spell, elected=None, payments=[]) is None
    assert paid(graph, cast, spell, elected=False, payments=[]) is False
    assert graph.traverse().with_property('bargain', position=0) == (keyword,)


def test_static_participant_uses_the_same_sacrifice_selector():
    from pipeline.transforms.strategy.graph_observation import observe
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, watcher

    tokens = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    graph = deck(
        study(),
        watcher(SACRIFICE),
        (card('Stone', 'Artifact'), packet()),
        (card('Elf', 'Creature'), packet()),
        (card('Maker', 'Sorcery', 'Create two 1/1 Spirit creature tokens.'), tokens),
    )
    assert not graph.gaps
    (maker,) = graph.select(Selector(4, 'token-created'))
    price, listener = Selector(0, SACRIFICE), Selector(1, 'draw-a-card')
    assert observe(graph, price, listener, participant=2).status == 'supported'
    assert observe(graph, price, listener, participant=3).status == 'incompatible'
    assert observe(graph, price, listener, participant=('token', maker.key)).status == 'supported'


def test_removing_the_printed_occurrence_blocks_its_own_payment_only(route):
    graph, cast, spell, cost = route
    (keyword,) = graph.traverse().with_property('bargain', position=0)
    missing = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge is not keyword))
    payment = offer(cost, token=True)
    assert paid(graph, cast, spell, elected=True, payments=[payment]) is True
    assert paid(missing, cast, spell, elected=True, payments=[payment]) is None
    assert missing.traverse().with_property('bargain', position=1)
    assert paid(graph, cast, spell, elected=True, payments=[payment]) is True


def test_cast_receipts_cannot_lend_a_different_spell_or_occurrence(route):
    graph, cast, spell, cost = route
    receipt = CastPaymentTotal('first', cast.object_id, 'ada', 3)
    pending = replace(spell, cast_payment=receipt)
    payment = offer(cost, 'Enchantment', cast_id=None)

    def proof(total):
        return paid(graph, cast, pending, elected=True, payments=[replace(payment, cast_payment=total)])

    assert proof(receipt) is True
    assert proof(replace(receipt, spell='1')) is False
    assert proof(replace(receipt, cast_id='second')) is False
    assert proof(replace(receipt, caster='ben')) is False
    assert proof(replace(receipt, mana_spent=2)) is False
    assert proof(replace(receipt, mana_spent=None)) is True
    assert proof(receipt) is True


@pytest.mark.parametrize('text', ['Flying (Bargain)', 'You may pay the bargain cost.', 'Bargain {2}'])
def test_unverified_citation_cannot_supply_a_property_or_payment(text):
    graph = deck(study(text))
    assert graph.gaps
    assert not graph.traverse().with_property('bargain')
    assert not graph.select(Selector(0, SACRIFICE))
    assert graph.select(Selector(0, 'draw-a-card'))


def test_the_named_object_alone_proves_the_payment(route):
    graph, cast, spell, cost = route
    proposal = offer(cost, token=False)
    cards = proposal.objects | {'stone': {'type_line': 'Artifact'}, cast.object_id: {'type_line': 'Enchantment'}}

    def check(identity):
        selected = replace(proposal, facts=dict(proposal.facts, object=identity), objects=cards)
        return paid(graph, cast, spell, elected=True, payments=[selected])

    assert check('stone') is True
    assert check('soldier') is False
    assert check('unknown') is None
    assert check(cast.object_id) is False
    assert check('stone') is True


def test_missing_resolution_evidence_preserves_one_typed_keyword_without_a_decision():
    from pipeline.transforms.strategy.ability_contract import Extraction, PrintedKeyword
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.graph_observation import inspect_card
    from pipeline.transforms.strategy.tests.test_trigger_links import record

    source, _ = study()
    document = packet(keywords=[KEYWORD], unsupported=[{'line': 2, 'reason': 'Missing result evidence.'}])
    saved = record(source, document)
    assert isinstance(saved.packet, Extraction)
    (citation,) = saved.packet.keywords
    assert isinstance(citation.keyword, PrintedKeyword) and citation.keyword.name == 'bargain'
    graph = inspect_card(source, saved, set(load_assets().events))
    assert [gap.lines for gap in graph.gaps] == [(2,)]
    (keyword,) = graph.select(Selector(0, property_name='bargain', line=1))
    assert keyword.source_id.occurrence == citation.occurrence
    assert keyword.source_clause == citation.keyword.clause
    assert not keyword.payment_id and not keyword.output
    assert graph.traverse().with_property('bargain') == (keyword,)
