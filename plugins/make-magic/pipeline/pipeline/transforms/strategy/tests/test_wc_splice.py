"""One caster reveals guests together. Only the host can resolve the added instructions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import splice_rules
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    DRAW,
    RESULT,
    SPELL,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast
from pipeline.transforms.strategy.token_rules import Cost

CLAUSE = 'Splice onto Arcane {1}{R}'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def guest(clause=CLAUSE, *, printed=CLAUSE):
    source = card('Ritual', 'Instant — Arcane', 'Add {R}{R}{R}.\n' + printed, mana_cost='{1}{R}')
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='R', spell_filter=None, quantity=3)
    keyword = dict(BASE, line=2, keyword=KeywordUse(name='splice', clause=clause).model_dump())
    return source, packet(dict(SPELL, moves_library=False, effects=[mana]), keywords=[keyword])


def host(kind='Sorcery — Arcane'):
    source = card('Study', kind, 'Draw a card.', mana_cost='{U}')
    return source, packet(dict(SPELL, effects=[DRAW]))


def proposal(subject='0', mana_value=1):
    return cast(subject=subject, origin='hand', mana_value=mana_value, permanent_spell=False)


def test_only_a_receipted_keyword_offers_the_price_on_another_arcane_spell():
    graph = deck(host(), guest(), (card('Other', 'Instant'), packet()))
    assert not graph.gaps
    (keyword,) = graph.traverse().with_property('splice')
    (reveal,) = graph.select(Selector(1, 'card-revealed', line=2, origin='hand'))
    (mana,) = graph.select(Selector(1, 'mana-produced', line=1))
    assert reveal.source_id == keyword.source_id and reveal.keyword_rule == 'splice'
    assert reveal.source_clause == CLAUSE and reveal.payment_id and reveal.output and not reveal.output.destination
    assert not mana.keyword_rule and mana.is_mana_ability is False and not mana.payment_id
    assert not graph.select(Selector(1, 'spell-cast')) and not graph.select(Selector(1, 'ability-activated'))
    (route,) = graph.discover_regulations(source=keyword)
    assert isinstance(route, splice_rules.Splice)
    assert route.edge is reveal and route.verb == 'regulate'
    assert route.price.select('{U}', pay_optional=True).additional == (Cost(mana='{1}{R}'),)
    assert route.price.select('{U}', pay_optional=False).additional == ()
    assert graph.discover_regulations(proposal()) == (route,)
    assert graph.discover_regulations(proposal('1')) == graph.discover_regulations(proposal('2')) == ()


@pytest.mark.parametrize('clause', ['Splice onto Arcane {R}', 'Splice onto creature {1}{R}', 'Splice'])
def test_wrong_receipt_cannot_consume_the_sibling_spell(clause):
    graph = deck(guest(clause))
    assert graph.gaps and graph.gaps[0].lines == (2,)
    assert not graph.discover_regulations() and not graph.select(Selector(0, 'card-revealed'))
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    assert mana.quantity == 3 and mana.production and mana.production.symbol == 'R'


def test_ordinary_observers_see_the_reveal_and_only_one_native_cast():
    for event, line in [('card-revealed', 2), ('spell-cast', 0), ('mana-produced', 1)]:
        graph = deck(guest(), watcher(event))
        assert not graph.gaps
        (path,) = [p for p in graph.traverse().paths if p.source.position == 0]
        assert path.source.line == line


def reveal(graph, position=1, /, **changes):
    (edge,) = graph.select(Selector(position, 'card-revealed'))
    facts = {'object': edge.object_id, 'actor': 'you', 'origin': 'hand', 'origin_player': 'a', 'cast_id': 'use'}
    return Observation('card-revealed', facts | changes, {}, cause=edge.source_id, producer_key=edge.key)


def use(graph, *guests, spent: int | None = 3, action=None, **changes):
    paid = {}
    for observation in guests:
        for edge in graph.abilities:
            if edge.key == observation.producer_key:
                paid[edge.payment_id] = Cost(mana='{1}{R}')
    terms = {
        'cast_id': 'use',
        'payment': CastPaymentTotal('use', '0', 'a', spent),
        'reveals': guests,
        'paid': paid,
        'controller': 'b',
        'resolves': True,
        'ordinary': True,
        'timing': True,
    }
    return splice_rules.evidence(graph, action or proposal(), **(terms | changes))


def test_host_resolves_its_own_text_first_and_receives_only_the_guests_rules_text():
    graph = deck(guest(), guest())
    assert not graph.gaps
    first = reveal(graph)
    action = proposal(mana_value=2)
    proof = use(graph, first, spent=4, action=action)
    assert proof.paid is True and proof.price.total_mana == 4
    assert proof.price.base_mana == '{1}{R}' and proof.price.additional == (Cost(mana='{1}{R}'),)
    (shown,) = proof.revealed
    assert shown.facts['object'] == '1' and shown.facts['origin'] == 'hand'
    assert not shown.facts.get('destination') and shown.cause == first.cause
    assert shown.producer_key == first.producer_key
    assert [edge.position for edge in proof.instructions] == [0, 1]
    assert [edge.production and edge.production.symbol for edge in proof.instructions] == ['R', 'R']
    assert [event.facts['amount'] for event in proof.mana] == [3, 3]
    original, appended = proof.mana
    assert original.cause != appended.cause and original.action == appended.action
    assert all(event.facts['source'] == '0' and event.facts['controller'] == 'b' for event in proof.mana)
    assert all(event.facts['mana_ability'] is False for event in proof.mana)
    for guests, spent in [((), 2), ((first,), 4)]:
        stopped = use(graph, *guests, spent=spent, action=action, resolves=False)
        assert stopped.paid is True and not stopped.instructions and not stopped.mana
        assert not use(graph, *guests, spent=spent, action=action, resolves=None).mana
    ordinary = use(graph, spent=2, controller='a', action=action)
    assert ordinary.paid is True and ordinary.price.additional == ()
    assert not ordinary.revealed and len(ordinary.mana) == 1
    assert ordinary.mana[0].facts['controller'] == 'a'


def test_two_different_guests_require_two_payments_and_one_ordered_batch():
    graph = deck(host(), guest(), guest())
    first, second = reveal(graph), reveal(graph, 2)
    both = use(graph, second, first, spent=5)
    assert both.paid and [r.facts['object'] for r in both.revealed] == ['2', '1']
    assert [edge.position for edge in both.instructions] == [0, 2, 1]
    assert [edge.output and edge.output.event for edge in both.instructions] == [
        'draw-a-card',
        'mana-produced',
        'mana-produced',
    ]
    assert both.price.base_mana == '{U}' and len(both.price.additional) == len(both.mana) == 2
    assert not use(graph, first, first, spent=5).instructions
    assert use(graph, first, second, spent=3).paid is False
    (other,) = graph.select(Selector(2, 'card-revealed'))
    one = {other.payment_id: Cost(mana='{1}{R}')}
    assert use(graph, first, second, spent=5, paid=one).paid is False
    assert use(graph, first, paid=one).paid is False
    assert use(graph, second, paid=one).paid is True
    assert use(graph, second, paid={other.payment_id: Cost(mana='{1}{U}')}).paid is False
    assert use(graph, second, paid=None).paid is None
    assert len(use(graph, first).mana) == 1


def test_a_reveal_is_neither_a_payment_nor_an_independent_cast_trigger():
    graph = deck(host(), guest(), guest())
    first, other = reveal(graph), reveal(graph, 2)
    for wrong in (
        reveal(graph, origin='graveyard'),
        reveal(graph, origin_player='b'),
        reveal(graph, caster='b'),
        reveal(graph, token=True),
        reveal(graph, object_owner='opponent'),
        reveal(graph, cast_id='later'),
        reveal(graph, object='2'),
        reveal(graph, destination='graveyard'),
        reveal(graph, actor='opponent'),
        replace(first, cause=other.cause),
        replace(first, producer_key=other.producer_key),
    ):
        assert use(graph, wrong).paid is False
    for missing in ('origin', 'origin_player', 'cast_id'):
        assert use(graph, reveal(graph, **{missing: None})).paid is None
    for total in [
        CastPaymentTotal('other', '0', 'a', 3),
        CastPaymentTotal('use', '1', 'a', 3),
        CastPaymentTotal('use', '0', 'b', 3),
    ]:
        assert use(graph, first, payment=total).paid is False
    assert use(graph, first, paid={}).paid is False
    assert use(graph, first, payment=None).paid is None
    assert use(graph, first, spent=None).paid is None
    assert not use(graph, first, controller=None).mana
    wrong_host = deck(host('Instant'), guest())
    assert use(wrong_host, reveal(wrong_host)).paid is False
    assert use(wrong_host, spent=1).paid is True
    assert use(graph, first).paid is True


def test_last_illegal_target_blocks_the_added_text_after_payment():
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    eligible = dict(OBJ, controller='either', fragment='t:creature', zone='battlefield', destination='exile')
    slot = named('body', targeting=True, eligible=eligible)
    effect = dict(RESULT, event='card-exiled', subject=ref('body'))
    source = card('Removal', 'Instant — Arcane', 'Exile target creature.', mana_cost='{W}')
    targeted = source, packet(dict(SPELL, targets=[slot], effects=[effect]))
    graph = deck(targeted, guest(), (card('Bear', 'Creature'), packet()))
    assert not graph.gaps
    selected = Member('bear', 'object', 2, 'b', zone='battlefield')

    def apply(target):
        return use(graph, reveal(graph), targets={'body': (selected,)}, current=target)

    result = apply(selected)
    assert result.paid and [a.output and a.output.event for a in result.instructions] == [
        'card-exiled',
        'mana-produced',
    ]
    assert result.mana[0].facts['controller'] == 'b'
    lost = apply(replace(selected, zone='graveyard'))
    assert lost.paid and not lost.instructions and not lost.mana
    assert not apply(replace(selected, identity='decoy')).mana
    assert not apply(replace(selected, resolution={'type_line': 'Artifact'})).mana
    assert not use(graph, reveal(graph)).mana
    extra = {'body': (selected,), 'other': (selected,)}
    assert use(graph, reveal(graph), targets=extra, current=selected).paid is False
    (announcement,) = graph.select(Selector(0, 'became-target'))
    broken = replace(graph, abilities=tuple(e for e in graph.abilities if e is not announcement))
    missing = use(broken, reveal(graph), targets={'body': (selected,)}, current=selected)
    assert missing.paid is None and not missing.mana
    assert apply(selected).mana == result.mana


def test_a_different_reveal_cannot_supply_a_splice_even_at_the_same_price():
    from pipeline.transforms.strategy.tests.test_wc_keyword_identity import printed

    clause = 'Splice onto Arcane {1}{U}'
    graph = deck(
        host(), guest(clause, printed=clause), printed('ninjutsu', 'Ninjutsu {1}{U}'), watcher('card-revealed')
    )
    assert not graph.gaps
    assert {p.source.keyword_rule for p in graph.traverse().paths} == {'ninjutsu', 'splice'}
    (route,) = graph.discover_regulations(proposal())
    assert isinstance(route, splice_rules.Splice)
    assert route.edge.payment_id
    paid = {route.edge.payment_id: Cost(mana='{1}{U}')}
    assert use(graph, reveal(graph, 2), paid=paid).paid is False
    assert use(graph, reveal(graph)).paid is False
    assert use(graph, reveal(graph), paid=paid).paid is True


def test_mana_observers_check_the_host_characteristics_without_borrowing_the_guest():
    graph = deck(host(), guest(), watcher('mana-produced', fragment='t:sorcery'))
    (listener,) = graph.select(Selector(2, 'draw-a-card'))
    assert listener.trigger
    (added,) = use(graph, reveal(graph)).mana
    assert added.check(listener.trigger, holder=listener.object_id) is True
    instant = listener.trigger.model_copy(update={'fragment': 't:instant'})
    assert added.check(instant, holder=listener.object_id) is False
    assert not graph.traverse().paths
    added.objects['0']['type_line'] = 'Instant'
    assert graph.cards[0]['type_line'] == 'Sorcery — Arcane'


def test_splice_cannot_supply_permission_or_overcome_a_prohibition():
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import source, split_second

    graph = deck(host(), guest(), split_second())
    action = proposal()
    (ban,) = graph.regulations_for(action)

    def attempt(active=True, **facts):
        decision = ban.bind(graph, action, source(ban, active=active))
        return use(graph, reveal(graph), action=action, decisions=[decision], **facts)

    assert attempt().paid is False
    assert attempt(False, ordinary=False).paid is False
    assert attempt(False, timing=None).paid is None
    assert attempt(False).paid is True


def test_missing_or_conditional_instruction_cannot_become_unconditional_mana():
    graph = deck(host(), guest(), guest())
    first = reveal(graph)
    (supplier,) = graph.select(Selector(1, 'mana-produced'))
    without = tuple(a for a in graph.abilities if a is not supplier)
    for abilities in [without, (*without, replace(supplier, conditions=('If you do',)))]:
        broken = replace(graph, abilities=abilities)
        assert not use(broken, first).mana
        assert len(use(broken, reveal(graph, 2)).mana) == 1
    assert use(graph, first, action=proposal(mana_value=3)).paid is False
    assert len(use(graph, first).mana) == 1


@pytest.mark.parametrize('actor', ['either', 'opponent', 'player', 'you'])
def test_matching_relative_labels_cannot_identify_the_payer(actor):
    graph = deck(host(), guest())
    action = proposal().model_copy(update={'actor': actor, 'origin_player': actor})
    payment = CastPaymentTotal('use', '0', actor, 3)
    result = use(graph, reveal(graph, origin_player=actor), action=action, payment=payment)
    assert result.paid is None and not result.mana
    assert len(use(graph, reveal(graph)).mana) == 1


def test_guest_owner_aliases_and_host_hand_must_agree_with_the_payer():
    graph = deck(host(), guest())
    for wrong in ({'owner': 'b'}, {'owner': 'b', 'object_owner': 'a'}, {'owner': 'a', 'object_owner': 'b'}):
        result = use(graph, reveal(graph, **wrong))
        assert result.paid is False and not result.mana
    for change, expected in [
        ({'origin': None}, None),
        ({'origin_player': None}, None),
        ({'origin_player': 'b'}, False),
    ]:
        result = use(graph, reveal(graph), action=proposal().model_copy(update=change))
        assert result.paid is expected and not result.mana
    assert len(use(graph, reveal(graph, owner='a', object_owner='you')).mana) == 1


def test_untargeted_instructions_reject_an_extra_announcement():
    from pipeline.transforms.strategy.participant_assignments import Member

    graph = deck(guest(), guest())
    args = {'action': proposal(mana_value=2), 'spent': 4}
    extra = {'body': (Member('body', 'object', zone='battlefield'),)}
    wrong = use(graph, reveal(graph), targets=extra, **args)
    assert wrong.paid is False and not wrong.instructions and not wrong.mana
    assert len(use(graph, reveal(graph), targets={}, **args).mana) == 2
