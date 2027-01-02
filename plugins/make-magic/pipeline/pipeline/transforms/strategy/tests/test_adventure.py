"""CR 716. The selected spell, its copy and the exiled card have different uses."""

from dataclasses import replace
from typing import Literal

import pytest

from pipeline.transforms.strategy import casting_payments, provision_copies, regulations
from pipeline.transforms.strategy.adventure_rules import Adventure
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_foundry import ResolutionMove
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    MAKE,
    OBJ,
    RESULT,
    SPIRIT,
    TOKEN,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_bound_copies import document
from pipeline.transforms.strategy.tests.test_cost_events import BASE as PRICE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION as BASE
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_reversal import TEXT, source

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct rules')
NORMAL = 'Promise of Aclazotz'
INSET = 'Foul Rebirth'
REVERSAL = {
    'oracle_id': 'd55f6c70-321f-4fb4-bd33-0850ae1a7c36',
    'name': "Narset's Reversal",
    'type_line': 'Instant',
    'oracle_text': TEXT,
    'mana_cost': '{U}{U}',
}
CARD = {
    'oracle_id': '4ef4b4f9-47cd-4862-8cbb-b6e624d6e6fc',
    'name': f'{NORMAL} // {INSET}',
    'type_line': 'Enchantment // Sorcery — Adventure',
    'mana_cost': '{1}{B} // {2}{B}',
    'oracle_text': 'At the beginning of your end step, you may sacrifice a non-Demon creature. If you do, populate. '
    "(Create a token that's a copy of a creature token you control.)\n//\n"
    'Sacrifice a non-Demon creature. If you do, create a 4/3 white and black Vampire Demon creature token with flying.',
}


def promise():
    """The two independent resolution prices stay on their own declarations."""
    victim = dict(OBJ, controller='you', fragment='t:creature -t:demon', zone='battlefield')
    price = dict(PRICE, events=[{'event': 'permanent-sacrificed', 'quantity': 1, 'subject': victim}])
    fee = {'cost': price, 'id': 'payment', 'line': 3, 'optional': False}
    make = effect(
        MAKE,
        line=3,
        subject=dict(TOKEN, controller='you'),
        definition='demon',
        quantity=1,
        payment='payment',
        result_id=None,
        optional=False,
    )
    demon = dict(
        SPIRIT, colors=['W', 'B'], keywords=['flying'], power=4, toughness=3, type_line='Creature — Vampire Demon'
    )
    populate = dict(make, line=1, rule='populate', definition=None, result_id='made')
    original = dict(TOKEN, controller='you', fragment='t:creature', zone='battlefield', snapshot='resolution')
    copy = effect(
        event='creature-copied',
        original=original,
        copy={'from': 'made', 'role': None, 'via': None},
        line=1,
        optional=False,
        payment='payment',
    )
    end = dict(
        BASE,
        kind='triggered',
        triggers=[{'step': 'end-step', 'player': 'you'}],
        created_by=None,
        missing_trigger=None,
        participants=[],
        payments=[dict(fee, line=1, optional=True)],
        effects=[populate, copy],
    )
    return packet(
        end,
        dict(spell([], make), line=3, payments=[fee]),
        ignored=[2],
        tokens=[{'definition': 'demon', 'token': demon}],
    )


def enchantment():
    text = 'You may have this enchantment enter as a copy of any enchantment on the battlefield.'
    card = {
        'oracle_id': '87bc0b1f-49ef-4c06-9049-2c148b467882',
        'name': 'Copy Enchantment',
        'type_line': 'Enchantment',
        'oracle_text': text,
        'mana_cost': '{2}{U}',
    }
    term = {
        'kind': 'copy-entry',
        'match': trigger('permanent-enters-battlefield', subject='self')['match'],
        'original': dict(OBJ, fragment='t:enchantment', zone='battlefield', controller='either'),
        'optional': True,
        'added_ability': None,
        'clause': text,
    }
    return card, document(dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=term)]))


def game(face: object = INSET, *others, **changes):
    return deck((dict(CARD, selected_face=face) | changes, promise()), *others)


def cast(
    g,
    units=('C', 'C', 'B'),
    *,
    actor='A',
    zone: Literal['hand', 'exile'] = 'hand',
    via=None,
    timing=True,
    priority=True,
    permanent=False,
    identity='S',
    position=0,
    view=None,
    value=None,
    evidence=None,
):
    (edge,) = (e for e, p in g.native if e.position == position and p.event == 'spell-cast')
    obj = edge.object_id
    action = regulations.Cast(
        kind='cast',
        actor=actor,
        subject=obj,
        origin=zone,
        origin_player=actor,
        priority=priority,
        permanent_spell=permanent,
        mana_value=value,
    )
    facts = {'actor': 'you', 'caster': actor, 'origin': zone, 'object': obj, 'source': obj, 'cast_id': identity}
    obs = Observation(
        'spell-cast',
        facts | (evidence or {}),
        {obj: g.cards[position] if view is None else view},
        producer_key=edge.key,
        action=edge.source_id,
        cause=edge.source_id,
        cast_payment=CastPaymentTotal(identity, obj, actor, len(units)),
    )
    return casting_payments.assess(g, action, [], obs, units, timing=timing, via=via)


SPELL = Member('S', 'spell', 0, 'B', 'A', 'stack', facts={'copy': False, 'is_card': True})
MOVE = ResolutionMove('S', 'A', 'A', 'stack', 'graveyard', True, 'resolution', None, None, 'E')
EXILE = Member('E', 'object', 0, owner='A', zone='exile')


def issuer(g):
    (edge,) = g.select(Selector(0, 'card-exiled'))
    (route,) = [r for r in g.discover_regulations(source=edge) if r.edge is edge]
    assert isinstance(route, Adventure)
    return route


def test_one_choice_and_price_with_no_divider_or_sibling_characteristics():
    adv, normal = game(), game(NORMAL)
    assert not adv.gaps and not normal.gaps
    assert not game((NORMAL, INSET)).native and not game(None).native
    assert adv.sources[0].lines == (3,) and normal.sources[0].lines == (1,)
    assert not normal.select(Selector(0, 'card-exiled'))
    assert cast(adv, value=3).permitted is True
    assert cast(adv, view=normal.cards[0]).permitted is False
    combined = dict(adv.cards[0], card_faces=[normal.cards[0], adv.cards[0]])
    assert cast(adv, view=combined).permitted is False
    assert cast(adv, permanent=True).permitted is False
    assert cast(normal, ('C', 'B'), permanent=True, value=2).permitted is True
    assert cast(normal, ('C', 'B'), permanent=True, view=adv.cards[0]).permitted is False
    assert cast(adv, value=2).permitted is False
    assert not game(layout='split').select(Selector(0, 'card-exiled'))
    assert not game(type_line='Enchantment // Sorcery').select(Selector(0, 'card-exiled'))
    assert cast(adv, value=3).permitted is True


def test_exile_is_independent_of_resolving_price_but_needs_this_spells_resolution():
    g = game()
    rule = issuer(g)
    (fee,) = g.select(Selector(0, 'permanent-sacrificed'))
    (token,) = g.select(Selector(0, 'token-created'))
    assert rule.edge.line == token.line == 3 and token.payment_id == fee.payment_id
    assert rule.edge.payment_id is None and rule.edge.output and rule.edge.output.origin == 'stack'
    assert g.replace_pending(rule.edge, Observation('card-exiled', {}, {}), ()).observed is None
    paid = cast(g)

    def check(member=SPELL, move=MOVE, allocation: casting_payments.Assessment | None = paid):
        return rule.depart(member, move, cast=allocation)

    result = check()
    assert result.applies is True and result.outcome and result.outcome.status == 'substituted'
    assert result.outcome.proposed.event == 'card-enters-graveyard'
    event = result.outcome.observed
    assert event and event.completed and event.event == 'card-exiled' and event.producer_key == rule.edge.key
    assert event.facts['actor'] == 'B' and event.facts['object'] == 'S'
    assert result.outcome.proposed.objects['S']['name'] == INSET
    assert event.objects['S']['name'] == NORMAL and 'destination_owner' not in event.facts
    for change, expected in [
        ({'cause': 'counter'}, False),
        ({'cause': None}, None),
        ({'destination_owner': 'B'}, False),
        ({'origin': 'hand'}, False),
        ({'spell': 'other'}, False),
        ({'destination': 'exile'}, False),
    ]:
        rejected = check(move=replace(MOVE, **change))
        assert rejected.applies is expected and rejected.outcome is None
    assert check(replace(SPELL, controller=None)).applies is None
    assert check(replace(SPELL, resolution=game(NORMAL).cards[0])).applies is False
    assert check(allocation=cast(g, ('B',))).applies is False
    assert check(allocation=cast(game())).applies is False
    assert check(allocation=None).applies is None
    assert check().applies is True


def test_normal_cast_requires_the_controller_and_same_exile_and_still_pays():
    g, normal = game(), game(NORMAL)
    result = issuer(g).depart(SPELL, MOVE, cast=cast(g))

    def use(current=EXILE, units=('C', 'B'), **change):
        props = {
            'actor': 'B',
            'zone': 'exile',
            'permanent': True,
            'identity': 'later',
            'via': result.permission(current),
        }
        return cast(normal, units, **(props | change))

    assert use().permitted is True and use().price == '{1}{B}'
    assert use(actor='A').route is False
    assert use(evidence={'object_owner': 'A', 'exile_occurrence': 'E'}).route is True
    assert use(evidence={'object_owner': 'B'}).route is False
    assert use(evidence={'exile_occurrence': 'again'}).route is False
    assert use(evidence={'is_card': False, 'copy': True}).route is False
    assert use(identity='S').route is False
    assert use(via=replace(result).permission(EXILE)).route is False
    assert use(replace(EXILE, identity='again')).route is False
    assert use(replace(EXILE, identity=None)).route is None
    assert use(replace(EXILE, zone='hand')).route is False
    assert use(replace(EXILE, position=1)).route is False
    assert use(timing=False).permitted is False and use(timing=None).permitted is None
    assert use(priority=False).permitted is False and use(zone='hand').permitted is False
    assert use(units=('C', 'W')).paid is False
    assert use(units=('B',)).paid is False
    assert use(via=None).route is False
    assert cast(g, actor='B', zone='exile', via=result.permission(EXILE), identity='later').route is False
    assert use().permitted is True


def test_copies_keep_the_correct_characteristics_but_create_no_cast_permission():
    g = game(INSET, (REVERSAL, source()))
    (effect_edge,) = g.select(Selector(0, 'token-created'))
    (copy_edge,) = g.select(Selector(1, 'spell-copied'))
    copied = provision_copies.selected_copy(
        g,
        copy_edge,
        spell=effect_edge,
        original=SPELL,
        actor='C',
        stack_identity='R',
        copy_identity='copy',
        old={},
        original_is_card=True,
    )
    assert copied.possible is copied.targets_valid is True and copied.copy
    assert copied.copy.resolution
    assert copied.copy.resolution['name'] == INSET and copied.copy.resolution['mana_cost'] == '{2}{B}'
    assert compile_fragment('t:sorcery -t:enchantment')(copied.copy.resolution) is True
    move = replace(MOVE, spell='copy', owner='C', destination_owner='C', is_card=False)
    result = issuer(g).depart(copied.copy, move, copy=copied)
    assert result.applies is True and result.outcome and result.outcome.observed
    assert result.outcome.observed.facts['actor'] == 'C'
    assert (
        cast(
            game(NORMAL),
            ('C', 'B'),
            permanent=True,
            zone='exile',
            actor='C',
            via=result.permission(EXILE),
            identity='later',
        ).route
        is False
    )
    normal = game(NORMAL, enchantment())
    (modifier,) = normal.modifiers
    choice = normal.copy_entry(modifier, Member('0', 'object', 0, zone='battlefield'), actor='A', accept=True)
    assert choice.possible is True and choice.values
    face = choice.values.face
    assert face['name'] == NORMAL and face['adventure']['name'] == INSET
    assert compile_fragment('t:enchantment -t:sorcery')(face) is True


def test_structured_adventurer_with_no_printed_normal_ability():
    faces = [
        {
            'name': 'Curious Pair',
            'type_line': 'Creature — Human Peasant',
            'mana_cost': '{1}{G}',
            'oracle_text': '',
            'power': '1',
            'toughness': '3',
        },
        {
            'name': 'Treats to Share',
            'type_line': 'Sorcery — Adventure',
            'mana_cost': '{G}',
            'oracle_text': 'Create a Food token. (Then exile this card. You may cast the creature later from exile. '
            'A Food token is an artifact with "{2}, {T}, Sacrifice this token: You gain 3 life.")',
        },
    ]
    card = {
        'name': 'Curious Pair // Treats to Share',
        'type_line': 'Creature — Human Peasant // Sorcery — Adventure',
        'layout': 'adventure',
        'oracle_id': 'e67bd8eb-66db-48af-82f8-74f5595f1928',
        'card_faces': faces,
    }
    make = effect(
        MAKE,
        rule='food',
        quantity=1,
        subject=dict(TOKEN, controller='you'),
        definition=None,
        result_id=None,
        optional=False,
    )
    doc = packet(spell([], make))
    normal, g = [deck((dict(card, selected_face=f['name']), doc)) for f in faces]
    assert not normal.gaps and not g.gaps
    assert g.select(Selector(0, 'token-created'))
    route = issuer(g)
    grant = route.depart(SPELL, MOVE, cast=cast(g, ('G',))).permission(EXILE)
    assert (
        cast(normal, ('C', 'G'), zone='exile', actor='B', via=grant, identity='later', permanent=True).permitted is True
    )
    assert (
        cast(normal, ('C', 'B'), zone='exile', actor='B', via=grant, identity='later', permanent=True).permitted
        is False
    )


def test_countering_the_paid_adventure_leaves_the_ordinary_graveyard_move():
    from pipeline.transforms.strategy.tests.test_wc_pending_contract import counterspell
    from pipeline.transforms.strategy.tests.test_wc_pending_contract import document as counter_document

    negate = {
        'name': 'Negate',
        'oracle_id': '3407fe41-fdd3-4119-8f70-4bc4590a379f',
        'type_line': 'Instant',
        'mana_cost': '{1}{U}',
        'oracle_text': 'Counter target noncreature spell.',
    }
    action = counterspell()
    action['effects'] = action['effects'][:1]
    g = game(INSET, (negate, counter_document(action)))
    (move,) = g.select(Selector(1, 'card-enters-graveyard'))
    paid = cast(g)
    facts = {
        'object': 'S',
        'actor': 'you',
        'origin': 'stack',
        'kind': 'spell',
        'copy': False,
        'is_card': True,
        'counterable': True,
        'stack_identity': 'negate',
        'cast_id': 'S',
        'caster': 'A',
    }
    pending = Observation('card-enters-graveyard', facts, {'S': g.cards[0]}, cast_payment=paid.spell.cast_payment)
    result = g.replace_pending(move, pending, (), cast=paid)
    assert result.observed and result.observed.event == 'card-enters-graveyard'
    assert result.observed.completed and result.observed.facts['object'] == SPELL.identity
    assert issuer(g).depart(SPELL, replace(MOVE, cause='counter'), cast=paid).applies is False
    assert issuer(g).depart(SPELL, MOVE, cast=paid).applies is True


def test_exile_receipt_cannot_change_its_card_or_object_kind():
    g = game()
    normal = game(NORMAL)
    paid = cast(g)
    grant = issuer(g).depart(SPELL, MOVE, cast=paid)

    def check(current, graph=normal):
        return cast(
            graph, ('C', 'B'), zone='exile', actor='B', identity='later', permanent=True, via=grant.permission(current)
        ).route

    assert check(EXILE) is True
    assert check(replace(EXILE, facts={'copy': True, 'is_card': False})) is False
    assert check(replace(EXILE, owner='another')) is False
    assert check(replace(EXILE, resolution=g.cards[0])) is False
    assert check(EXILE, game(NORMAL, mana_cost='{1}{B} // {3}{B}')) is False
    assert check(EXILE, deck(enchantment())) is False
    assert check(EXILE) is True


def test_another_sorcery_at_resolution_cannot_supply_the_adventure_copy():
    g = game(INSET, (REVERSAL, source()))
    (copier,) = g.select(Selector(1, 'spell-copied'))
    (effect_edge,) = g.select(Selector(0, 'token-created'))

    def duplicate(current):
        return provision_copies.selected_copy(
            g,
            copier,
            spell=effect_edge,
            original=replace(SPELL, resolution=current),
            actor='C',
            stack_identity='R',
            copy_identity='copy',
            old={},
        )

    assert duplicate(g.cards[0]).possible is True
    assert duplicate({'type_line': 'Sorcery', 'name': 'Wrath of God'}).possible is False
    assert duplicate({}).possible is None
    assert duplicate(g.cards[0]).possible is True


def test_a_second_copy_of_the_card_cannot_consume_or_discover_the_first_grant():
    from pipeline.transforms.strategy.provision_permissions import ProposedAction

    second = (dict(CARD, selected_face=NORMAL), promise())
    g = game(INSET, second)
    normal = game(NORMAL, second)

    def available(subject):
        action = ProposedAction('cast', 'B', subject, source_zone='exile')
        return [r.edge.position for r in g.discover_regulations(action) if isinstance(r, Adventure)]

    route = issuer(g)
    receipt = route.depart(SPELL, MOVE, cast=cast(g))

    def use(position, current):
        return cast(
            normal,
            ('C', 'B'),
            zone='exile',
            permanent=True,
            actor='B',
            position=position,
            identity='later',
            via=receipt.permission(current),
        ).permitted

    assert use(0, EXILE) is True
    assert use(1, EXILE) is False
    assert use(1, replace(EXILE, position=1)) is False
    assert use(0, replace(EXILE, position=1)) is False
    assert available('0') == [0] and available('1') == []
    assert use(0, EXILE) is True


def test_adventure_permission_requires_three_distinct_occurrences():
    g, normal = game(), game(NORMAL)
    rule, paid = issuer(g), cast(g)
    for occurrence, recast, expected in [
        ('E', 'later', True),
        ('S', 'later', False),
        ('later', 'later', False),
        ('E', 'E', False),
        (None, 'later', None),
        ('E', 'opponent', None),
        ('E', 'later', True),
    ]:
        result = rule.depart(SPELL, replace(MOVE, exile_occurrence=occurrence), cast=paid)
        assert result.applies is True and result.outcome and result.outcome.observed
        assert result.outcome.observed.event == 'card-exiled'
        current = replace(EXILE, identity=occurrence)
        proposal = cast(
            normal, ('C', 'B'), zone='exile', actor='B', identity=recast, permanent=True, via=result.permission(current)
        )
        assert proposal.paid is True
        assert proposal.route is expected and proposal.permitted is expected
