"""Changing a base price must preserve the caster, timing and the exact issuing graph."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.regulations import Cast
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_modify_x import native

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical keyword prices')


def keyword(name, kind, text, price):
    face = card(name, kind, text, mana_cost=price)
    face['keywords'] = [text.split()[0]]
    rule = dict(BASE, line=1, keyword={'name': text.split()[0].lower(), 'clause': text})
    return face, packet(keywords=[rule])


@pytest.fixture(scope='module')
def board():
    # Only the printed keyword is needed for these price and timing checks.
    return deck(
        keyword("Sevinne's Reclamation", 'Sorcery', 'Flashback {4}{W}', '{2}{W}'),
        keyword('Battle Mammoth', 'Creature', 'Foretell {2}{G}{G}', '{3}{G}{G}'),
        keyword('Think Twice', 'Instant', 'Flashback {2}{U}', '{1}{U}'),
    )


def propose(board, edge, units, owner: str | None = 'A', priority=True, origin=None, *, actor='A'):
    assert edge.output
    origin = origin or edge.output.origin
    action = Cast(
        kind='cast',
        subject=edge.object_id,
        actor=actor,
        origin=origin,
        origin_player=owner,
        priority=priority,
        mana_value=None,
        permanent_spell=None,
    )
    facts = {
        'object': edge.object_id,
        'actor': 'you',
        'caster': actor,
        'cast_id': 'c',
        'origin': origin,
        'origin_player': owner,
    }
    total = CastPaymentTotal('c', edge.object_id, actor, len(units))
    return action, Observation('spell-cast', facts, {edge.object_id: board.cards[edge.position]}, cast_payment=total)


@pytest.mark.parametrize('position,fee,normal', [(0, 'CCCCW', 'CCW'), (1, 'CCGG', 'CCCGG'), (2, 'CCU', 'CU')])
def test_exact_keyword_only_replaces_the_native_base(board, position, fee, normal):
    (edge,) = board.select(Selector(position, 'spell-cast'))

    def allocate(units, *, owner: str | None = 'A', priority=True, origin=None, via=edge, **options):
        action, obs = propose(board, edge, units, owner, priority, origin)
        return assess(board, action, (), obs, tuple(units), via=via, timing=True, **options)

    assert allocate(fee).permitted is True
    assert allocate(fee[:-1] + 'C').paid is False
    assert allocate(normal).paid is False
    if edge.keyword_rule == 'flashback':
        assert allocate(fee, owner='B').route is False
        assert allocate(fee, owner=None).route is None
    else:
        # Exile is shared. Its label cannot identify who foretold the card.
        for seat in ('B', None, 'either'):
            assert allocate(fee, owner=seat).route is True
    assert allocate(fee, priority=False).route is False
    assert allocate(fee, origin='hand').route is False
    assert allocate(fee, via=replace(edge)).permitted is False
    assert allocate(fee, via=None).permitted is False
    assert allocate(normal, origin='hand', via=None).permitted is True
    assert allocate('C' + fee, increase=1).permitted is True
    assert allocate(fee[1:], reduction=1).permitted is True
    assert allocate(fee, increase=1).paid is False
    assert allocate(fee[2:], reduction=1).paid is False


@pytest.mark.parametrize('position,fee,normal', [(0, 'CCCCW', 'CCW'), (1, 'CCGG', 'CCCGG'), (2, 'CCU', 'CU')])
def test_keyword_accepts_its_own_bound_cast_only(board, position, fee, normal):
    (edge,) = board.select(Selector(position, 'spell-cast'))
    (other,) = board.select(Selector((position + 1) % 3, 'spell-cast'))
    printed = native(board, position)
    action, spell = propose(board, edge, fee)
    allowed, bound = board.bind_pending(edge, spell)
    assert allowed is True
    assert (bound.producer_key, bound.action, bound.cause) == (edge.key, edge.source_id, edge.source_id)

    def pay(proposal, via=edge):
        return assess(board, action, (), proposal, tuple(fee), via=via, timing=True)

    assert pay(bound).permitted is True
    assert pay(bound, via=replace(edge)).permitted is False
    competing = replace(spell, producer_key=printed.key, action=printed.source_id, cause=printed.source_id)
    result = pay(competing)
    assert result.paid is True and result.route is False and result.permitted is False
    for wrong in (printed, other):
        assert pay(replace(bound, producer_key=wrong.key)).permitted is False
        assert pay(replace(bound, action=wrong.source_id)).permitted is False
        assert pay(replace(bound, cause=wrong.source_id)).permitted is False
    assert pay(replace(bound, facts=bound.facts | {'source': other.object_id})).permitted is False
    assert pay(bound).permitted is True

    hand, ordinary = propose(board, edge, normal, origin='hand')
    for producer, expected in ((printed, True), (edge, False), (printed, True)):
        marked = replace(ordinary, action=producer.source_id, cause=producer.source_id, producer_key=producer.key)
        assert assess(board, hand, (), marked, tuple(normal), timing=True).permitted is expected


@pytest.mark.parametrize('actor,seat', [('A', 'either'), ('either', 'A'), ('either', 'either')])
def test_flashback_needs_a_specific_graveyard_and_caster(board, actor, seat):
    (edge,) = board.select(Selector(0, 'spell-cast'))
    action, spell = propose(board, edge, 'CCCCW', seat, actor=actor)
    assert board.bind_pending(edge, spell)[0] is None
    for owner in ('A', 'either'):
        changed = replace(spell, facts=spell.facts | {'object_owner': owner})
        result = assess(board, action, (), changed, ('C', 'C', 'C', 'C', 'W'), via=edge, timing=True)
        assert result.paid is True and result.route is None and result.permitted is None


def test_shared_exile_cannot_identify_a_wildcard_caster(board):
    (edge,) = board.select(Selector(1, 'spell-cast'))
    for seat in ('A', 'either'):
        action, spell = propose(board, edge, 'CCGG', seat, actor='either')
        assert board.bind_pending(edge, spell)[0] is None
        assert assess(board, action, (), spell, ('C', 'C', 'G', 'G'), via=edge, timing=True).permitted is None


def test_keyword_checks_do_not_turn_an_instant_into_a_sorcery(board):
    for position in range(3):
        (edge,) = board.select(Selector(position, 'spell-cast'))
        facts = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', 'A', True, True)
        assert board.check_restrictions(edge, facts).possible is True
        assert board.check_restrictions(edge, replace(facts, empty_stack=False)).possible is (position == 2)
        assert board.check_restrictions(edge, replace(facts, priority='B')).possible is False


def test_flashback_ownership_and_foretell_evidence_stay_on_the_cast(board):
    (flash,) = board.select(Selector(0, 'spell-cast'))
    for owner, expected in (('A', True), ('B', False), (None, None)):
        _, spell = propose(board, flash, 'CCCCW', owner)
        assert board.bind_pending(flash, spell)[0] is expected

    (later,) = board.select(Selector(1, 'spell-cast'))
    (setup,) = board.select(Selector(1, 'card-exiled'))
    assert setup in board.dependencies(later)
    _, spell = propose(board, later, 'CCGG')
    missing = replace(board, abilities=tuple(a for a in board.abilities if a is not setup))
    assert missing.bind_pending(later, spell)[0] is None
    for name, allowed in (('face_up', True), ('face_down', False), ('this_turn', False)):
        for evidence, expected in ((allowed, True), (not allowed, False), (None, None), (int(allowed), None)):
            changed = replace(spell, facts=spell.facts | {'face_up': True, name: evidence})
            assert board.bind_pending(later, changed)[0] is expected


def test_exile_orientation_uses_the_actual_movement_and_not_a_previous_zone(board):
    (setup,) = board.select(Selector(1, 'card-exiled'))
    facts = {
        'object': '1',
        'actor': 'you',
        'object_owner': 'you',
        'origin': 'hand',
        'destination': 'exile',
        'token': False,
    }
    move = Observation('card-exiled', facts, {'1': board.cards[1]}, action=setup.source_id)

    def exile(**supplied):
        return board.replace_pending(setup, replace(move, facts=facts | supplied), ())

    receipt = exile()
    assert receipt.observed and receipt.observed.facts.get('face_up') is False
    assert exile(face_down=False).permitted is False
    assert exile(face_up=True).permitted is False
    assert exile(face_up=False, face_down=False).permitted is False
    assert exile(face_down=True).permitted is True
    assert exile(face_up=0).permitted is None
    assert exile(face_up=None).permitted is None
    assert exile().permitted is True


def test_a_graveyard_selection_uses_the_destination_to_determine_visibility():
    from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, ref
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

    land = Member('buried', 'object', owner='Ben', zone='graveyard', token=False, resolution={'type_line': 'Land'})
    target = named('pick', targeting=True, eligible=dict(OBJ, controller='either', zone='graveyard', token=False))
    result = dict(
        RESULT, event='recursion-from-graveyard', subject=ref('pick'), destination='exile', tapped=None, optional=False
    )
    action = dict(SPELL, targets=[target], effects=[result])
    graph = deck((card('Cremate', 'Instant', 'Exile target card from a graveyard.'), declaration(action)))
    (move,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    facts = {'object': 'buried', 'actor': 'you', 'origin': 'graveyard', 'destination': 'exile', 'token': False}

    def exile(**extra):
        pending = Observation(
            'recursion-from-graveyard',
            facts | extra,
            {},
            cast_payment=CastPaymentTotal('cast', '0', 'Ada', 1),
            participants=ParticipantEvidence(move, {'pick': (land,)}, {}, 'Ada'),
        )
        return graph.replace_pending(move, pending, ())

    ordinary = exile()
    assert ordinary.observed and ordinary.observed.facts.get('face_up') is True
    assert exile(face_down=True).permitted is False
    assert exile(face_up=False).permitted is False
    assert exile(face_down=False).permitted is True
