"""Delayed triggers need a particular activation in the proposed spell payment."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.casting_payments import Assessment, assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.provision_copies import CopyTargets
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_commander_selectors import ADD, OTHER, TYMNA
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_produced_mana_allocation import production
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical cast allocation')

SHARED = 'When that mana is spent to cast a creature spell that shares a creature type with your commander'
PAID = 'When that mana is spent to cast an instant or sorcery spell'
TARGETS = 'you may choose new targets for the copy.'
IMPULSE = dict(card('Impulse', 'Instant', mana_cost='{1}{U}'), cmc=2)


def land(copy=False, *, explicit_total=True, creator='add', quantity=1):
    if copy:
        clause = f'{PAID}, copy that spell and {TARGETS}'
        source = card('Primal Wellspring', 'Land', f'{{T}}: Add one mana of any color. {clause}')
        result = effect(
            event='spell-copied',
            result_id='duplicate',
            original=ref('trigger'),
            copy={'kind': 'spell', 'fragment': '', 'guards': [], 'zone': 'stack', 'controller': 'you'},
        )
        choice = effect(
            requires=[{'succeeded': 'duplicate'}],
            copy_targets={
                'kind': 'copy-targets',
                'clause': TARGETS,
                'copied': ref('duplicate', 'copy'),
                'targets': 'inherited',
                'optional': True,
            },
        )
        results = [result, choice]
        entry = trigger(
            'spell-cast',
            actor='either',
            fragment='(t:instant or t:sorcery)',
            guards=[guard('event.mana_spent > 0')] if explicit_total else [],
        )
    else:
        clause = f'{SHARED}, scry 1.'
        source = card('Path of Ancestry', 'Land', f'{ADD} {clause}')
        results = [effect(event='scry', subject=ref('you'), quantity=1)]
        entry = trigger(
            'spell-cast',
            fragment='t:creature',
            guards=[
                guard(
                    ('event.mana_spent > 0 && ' if explicit_total else '')
                    + 'event.shares_creature_type_with == "commander"'
                )
            ],
        )
    add = dict(
        ACTIVATE, id='add', participants=[], effects=[mana('any-color' if copy else 'commander-color', quantity)]
    )
    delayed = dict(
        ACTION,
        kind='triggered',
        participants=[],
        triggers=[entry],
        missing_trigger=None,
        created_by=ref(creator, 'action'),
        occurrence=2,
        source_clause=clause,
        conditions=[PAID if copy else SHARED],
        effects=results,
    )
    return source, packet(add, delayed)


def proposal(graph, face, units, total):
    facts = {'object': '1', 'actor': 'you', 'caster': 'a', 'cast_id': total.cast_id}
    spell = Observation('spell-cast', facts, {'1': face}, cast_payment=total)
    action = cast(subject='1', origin='hand', mana_value=face['cmc'], permanent_spell='Creature' in face['type_line'])
    return assess(graph, action, (), spell, units, timing=True)


@pytest.mark.parametrize('copy, face, rest', [(True, IMPULSE, ('U',)), (False, OTHER, ('G', 'G', 'W'))])
@pytest.mark.parametrize('explicit_total', [True, False])
def test_only_the_allocated_activation_supplies_the_delayed_result(copy, face, rest, explicit_total):
    graph = deck(land(copy, explicit_total=explicit_total), (face, packet()), (TYMNA, packet()))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'spell-copied' if copy else 'scry'))
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    assert edge.output and edge.kind == 'delayed' and edge.created_by == producer.key
    assert not any(edge in (path.source, path.target) for path in graph.traverse().paths)
    assert graph.dependencies(edge) == (producer,)
    total = CastPaymentTotal('cast', '1', 'a', face['cmc'])
    unit = production(graph, total, line=1, symbol='W')
    paid = proposal(graph, face, (unit, *rest), total)
    assert paid.permitted is True
    facts = {'actor': 'you', 'object': 'you', 'source': '0', 'activation_id': 'tap'}
    if copy:
        facts.update(object='copy', original='cast', origin='stack', stack_identity='delayed')
        (choice,) = graph.provisions
        assert isinstance(choice.rule, CopyTargets) and choice.rule.targets == 'inherited'
        assert choice.rule.optional and graph.dependencies(choice.edge) == (edge,)
    pending = Observation(edge.output.event, facts, {'copy': face, 'cast': face}, trigger=paid.spell)

    def check(result=pending, allocation: Assessment | None = paid):
        return graph.replace_pending(edge, result, (), cast=allocation).permitted

    assert check() is True
    assert check(allocation=None) is None
    assert check(replace(pending, trigger=None)) is None
    assert check(replace(pending, facts=facts | {'activation_id': 'other'})) is False
    assert check(replace(pending, facts=facts | {'activation_id': None})) is None
    assert check(replace(pending, facts=facts | {'cast_id': 'recast'})) is False
    assert check(replace(pending, facts=facts | {'caster': 'other'})) is False
    if copy:
        assert check(replace(pending, objects={'copy': dict(face, name='Opt')})) is False
        assert check(replace(pending, facts=facts | {'original': 'other'})) is False
    else:
        assert check(replace(pending, facts=facts | {'amount': 2})) is False
    ordinary = proposal(graph, face, ('W', *rest), total)
    assert ordinary.permitted is True
    assert check(replace(pending, trigger=ordinary.spell), ordinary) is None
    assert check(allocation=replace(paid)) is None
    reduced = replace(graph, abilities=tuple(e for e in graph.abilities if e is not producer))
    assert reduced.replace_pending(edge, pending, (), cast=paid).permitted is None
    assert check() is True


@pytest.mark.parametrize('changes', [{'creator': 'unrelated'}, {'quantity': 2}, {'quantity': None}])
def test_a_missing_or_ambiguous_producer_cannot_install_the_trigger(changes):
    graph = deck(land(**changes), (TYMNA, packet()))
    assert graph.gaps and not graph.select(Selector(0, 'scry'))


@pytest.mark.parametrize(
    'face, color, shared',
    [(OTHER, 'W', True), (dict(card('Hill Giant', 'Creature — Giant', mana_cost='{3}{R}'), cmc=4), 'R', False)],
)
def test_two_sources_can_pay_for_the_same_spell_but_only_one_can_supply_scry(face, color, shared):
    tower = card('Command Tower', 'Land', ADD)
    add = dict(ACTIVATE, participants=[], effects=[mana('commander-color', 1)])
    graph = deck(land(), (face, packet()), (TYMNA, packet()), (tower, packet(add)))
    (edge,) = graph.select(Selector(0, 'scry'))
    assert graph.propose_counts((edge, True, 1)).possible is True
    total = CastPaymentTotal('cast', '1', 'a', 4)
    path = production(graph, total, line=1, symbol='W')
    other = production(graph, total, line=1, symbol='W', position=3)
    facts = {'actor': 'you', 'object': 'you', 'source': '0', 'activation_id': 'tap'}

    def check(units, expected):
        paid = proposal(graph, face, units, total)
        assert paid.permitted is True
        pending = Observation('scry', facts, {}, trigger=paid.spell)
        assert graph.replace_pending(edge, pending, (), cast=paid).permitted is expected

    check((other, path, 'G', color), shared)
    check((other, 'W', 'G', color), False)


def test_an_ordinary_cast_listener_cannot_accept_a_total_or_an_asserted_commander_match():
    graph = deck(land(), (OTHER, packet()), (TYMNA, packet()))
    (edge,) = graph.select(Selector(0, 'scry'))
    assert edge.trigger
    total = CastPaymentTotal('cast', '1', 'a', 4)
    claims = {'object': '1', 'actor': 'you', 'mana_spent': 4, 'shares_creature_type_with': 'commander'}
    incoming = Observation('spell-cast', claims, {'1': OTHER}, cast_payment=total)
    assert incoming.check(edge.trigger, holder='0') is None
    scry = Observation('scry', {'object': 'you', 'actor': 'you', 'activation_id': 'tap'}, {}, trigger=incoming)
    assert graph.bind_pending(edge, scry)[0] is None
    without_leader = deck(land(), (OTHER, packet()))
    (unknown,) = without_leader.select(Selector(0, 'scry'))
    assert without_leader.replace_pending(unknown, scry, ()).permitted is None
    assert not any(port.event == 'mana-produced' for _, port in without_leader.supplies)


def test_unknown_commander_characteristics_cannot_supply_a_match():
    graph = deck(land(), (OTHER, packet()), (dict(TYMNA, type_line=None), packet()))
    (edge,) = graph.select(Selector(0, 'scry'))
    total = CastPaymentTotal('cast', '1', 'a', 4)
    unit = production(graph, total, line=1, symbol='W')
    paid = proposal(graph, OTHER, (unit, 'G', 'G', 'W'), total)
    assert paid.permitted is True
    pending = Observation('scry', {'object': 'you', 'actor': 'you', 'activation_id': 'tap'}, {}, trigger=paid.spell)
    assert graph.replace_pending(edge, pending, (), cast=paid).permitted is None


@pytest.mark.parametrize('copy,remaining', [(False, {2, 3}), (True, {1})])
def test_static_traversal_rejects_ineligible_spells_before_requesting_payment_evidence(copy, remaining):
    giant = card('Hill Giant', 'Creature — Giant', mana_cost='{3}{R}')
    graph = deck(land(copy), (IMPULSE, packet()), (OTHER, packet()), (TYMNA, packet()), (giant, packet()))
    view = graph.traverse()
    assert not any(path.target.requires_spent_mana for path in view.paths)
    assert {path.position for path in view.unresolved if path.target.requires_spent_mana} == remaining
