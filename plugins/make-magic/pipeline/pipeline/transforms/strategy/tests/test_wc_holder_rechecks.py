"""A controller benefit needs the same holder, payment and targeting evidence as its cause."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_copied_traits import copied
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE, STATIC, grant
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def test_transferred_copy_pays_and_produces_mana_on_the_same_side():
    elf = card('Llanowar Elves', 'Creature — Elf Druid', '{T}: Add {G}.')
    action = dict(ACTIVATE, participants=[], effects=[mana('G', 1)])
    graph = deck((card('Issuer', 'Artifact'), packet()), (elf, packet(action)))
    (original,) = graph.payment_components
    (green,) = graph.select(Selector(1, 'mana-produced'))
    token, actions = copied(elf, original, green)
    tap, result = [a for a in actions if a.holder == token.maker]
    graph = replace(
        graph,
        abilities=(*graph.abilities, tap, result),
        tokens=(token,),
        payments=(*graph.payments, tap),
        _admitted_payments=(*graph._admitted_payments, tap),
        _subjects={token.maker: token.subject()},
    )
    objects = {tap.object_id: token.subject()}
    state = {
        'actor': 'opponent',
        'object': tap.object_id,
        'source_controller': 'opponent',
        'object_controller': 'opponent',
        'object_owner': 'you',
        'token': True,
        'activation_id': 'once',
    }
    price = Observation('became-tapped', dict(state, origin='battlefield', tapped=False), objects, producer_key=tap.key)

    def use(side='opponent', payment=price, **changes):
        facts = dict(state, actor=side, source_controller=side, object_controller=side, mana_symbol='G', amount=1)
        proposal = Observation('mana-produced', facts | changes, objects)
        return graph.replace_pending(result, proposal, (), payments=[payment]).permitted

    assert graph.replace_pending(tap, price, ()).permitted is True
    assert use() is True
    assert use('you') is False
    assert use(source_controller='you') is False
    assert use(object_controller='you') is False
    assert use(token=False) is False
    assert use(payment=replace(price, facts=dict(price.facts, token=False))) is False
    assert use(activation_id='other') is False
    assert use(activation_id=None) is None
    assert use(payment=replace(price, producer_key=original.key)) is False
    assert use(payment=replace(price, facts=dict(price.facts, object_controller=None))) is None
    assert use() is True


@pytest.fixture
def wards():
    holder = dict(OBJ, zone='battlefield', controller='you', fragment='t:spider')
    issue = grant({'keyword': 'ward', 'amount': 1}, subject=holder)
    guide = card('Guide', 'Enchantment', 'Spiders you control have ward {1}.')
    graph = deck(
        (guide, packet(dict(STATIC, effects=[issue]))),
        property_card('Warder', 'Ward {2}', 'Creature — Spider'),
        (card('Web', 'Kindred Artifact — Spider'), packet()),
        (card('Rock', 'Artifact'), packet()),
    )
    cards = {str(i): dict(c, zone='battlefield', controller='you') for i, c in enumerate(graph.cards)}
    target = Observation(
        'became-target',
        {
            'object': '1',
            'actor': 'opponent',
            'origin': 'battlefield',
            'object_controller': 'you',
            'stack_identity': 'hit',
            'counterable': True,
            'targeting_kind': 'ability',
        },
        cards,
        completed=True,
    )
    facts = {
        'object': 'hit',
        'actor': 'opponent',
        'origin': 'stack',
        'kind': 'ability',
        'ability_kind': 'triggered',
        'mana_ability': False,
        'stack_identity': 'ward',
        'counterable': True,
        'paid': False,
    }
    return graph, Observation('ability-countered', facts, cards, trigger=target)


def test_grant_uses_the_authored_selector_on_noncreatures(wards):
    graph, proposal = wards
    assert not graph.select(Selector(3, 'ability-countered'))
    (edge,) = graph.select(Selector(2, 'ability-countered'))
    target = replace(proposal.trigger, facts=dict(proposal.trigger.facts, object='2'))
    assert graph.replace_pending(edge, replace(proposal, trigger=target), ()).permitted is True


@pytest.mark.parametrize('granted', [False, True])
def test_ward_needs_the_completed_counterable_action_and_declined_cost(wards, granted):
    graph, proposal = wards
    edge = next(a for a in graph.select(Selector(1, 'ability-countered')) if bool(a.granted_by) == granted)
    target = proposal.trigger

    def check(trigger=target, **changes):
        current = replace(proposal, trigger=trigger, facts=proposal.facts | changes)
        return graph.replace_pending(edge, current, ()).permitted

    assert check() is True
    assert check(None) is None
    assert check(None, object='other') is None
    assert check(replace(target, completed=False)) is False
    assert check(replace(target, facts=dict(target.facts, counterable=False))) is False
    assert check(replace(target, facts=dict(target.facts, targeting_kind='spell'))) is False
    assert check(object='other') is False
    assert check(counterable=False) is False
    uncited = replace(target, facts={k: v for k, v in target.facts.items() if k != 'counterable'})
    sparse = {k: v for k, v in proposal.facts.items() if k != 'counterable'}
    assert graph.replace_pending(edge, replace(proposal, trigger=uncited, facts=sparse), ()).permitted is None
    assert check(paid=True) is False
    missing = {k: v for k, v in proposal.facts.items() if k != 'paid'}
    assert graph.replace_pending(edge, replace(proposal, facts=missing), ()).permitted is None
    assert check() is True


def test_ward_grant_is_checked_at_targeting_only(wards):
    graph, proposal = wards
    edges = graph.select(Selector(1, 'ability-countered'))
    native, extra = sorted(edges, key=lambda a: bool(a.granted_by))
    for key, change, expected in [
        ('0', {'zone': 'graveyard'}, False),
        ('0', {'controller': 'opponent'}, False),
        ('0', {'zone': None}, None),
        ('0', {'controller': None}, None),
        ('1', {'type_line': 'Creature — Demon'}, False),
        ('1', {'controller': 'opponent'}, False),
        ('1', {'zone': 'exile'}, False),
        ('1', {}, True),
    ]:
        cards = dict(proposal.objects)
        cards[key] = cards[key] | change
        target = replace(proposal.trigger, objects=cards)
        early = replace(proposal, trigger=target)
        assert graph.replace_pending(extra, early, ()).permitted is expected
        if key == '0' or 'type_line' in change:
            assert graph.replace_pending(native, early, ()).permitted is True
        assert graph.replace_pending(extra, replace(proposal, objects=cards), ()).permitted is True


def test_granted_and_printed_ward_send_only_an_opposing_spell_to_the_graveyard():
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.graph_observation import compile_graph
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
    from pipeline.transforms.strategy.tests.test_trigger_links import record
    from pipeline.transforms.strategy.tests.test_wc_target_eligibility import selection

    issue = grant(
        {'keyword': 'ward', 'amount': 2}, subject=dict(OBJ, zone='battlefield', controller='you', fragment='t:spider')
    )
    guide = card('Guide', 'Enchantment', 'Spiders you control have ward {2}.')
    pairs = [
        (guide, packet(dict(STATIC, effects=[issue]))),
        property_card('Warder', 'Ward {2}', 'Creature — Spider'),
        (card('Weaver', 'Creature — Spider'), packet()),
        (card('Bystander', 'Creature — Elf'), packet()),
        selection(),
        watcher('card-enters-graveyard', actor='opponent', origin='stack', fragment='t:instant'),
    ]
    cards = [c for c, _ in pairs]
    records = {c['oracle_id']: record(c, doc) for c, doc in pairs}

    def arrivals(opposing):
        graph = compile_graph(cards, records, set(load_assets().events), opposing_targeters=opposing)
        assert not graph.gaps
        (grantor,) = graph.select(Selector(0, 'ability-granted'))
        (aim,) = graph.select(Selector(4, 'became-target'))
        paths = [p for p in graph.traverse().paths if p.target.position == 5 and p.event == 'card-enters-graveyard']
        for path in paths:
            cause = graph.derived_from(path.source)
            assert cause and cause.result_port('spell-countered') and cause.action_id == path.source.action_id
            assert path.position == 4 and path.targeting_action == aim.key and path.source.mode == 'spell'
            assert path.source.granted_by in (None, grantor.key)
        return {(p.source.position, bool(p.source.granted_by)) for p in paths}

    assert not arrivals(frozenset())
    assert arrivals(frozenset({4})) == {(1, False), (1, True), (2, True)}
