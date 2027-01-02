"""The selected original and the token due at the next end step are different objects."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.entrant_copy import CopyDeparture
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, PRICE, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical target copies')

CREATE = "Create a token that's a copy of target creature you control."
DELAY = 'Sacrifice it at the beginning of the next end step.'
FACE = {'name': 'Grizzly Bears', 'type_line': 'Creature — Bear'}


def copy_action(*, spell=False, original='chosen', success: str | None = 'child'):
    slot = named(targeting=True)
    slot['eligible'].update(
        controller='either' if spell else 'you', fragment='type:creature' if spell else 't:creature'
    )
    make = effect(
        MAKE, rule='copy', quantity=1, definition=None, subject=ref('chosen'), result_id='child', optional=False
    )
    link = effect(
        event='creature-copied',
        original=ref(original),
        copy=ref('child'),
        optional=False,
        requires=[{'succeeded': success}] if success else [],
    )
    return dict(ACTION, participants=[slot], effects=[make, link], id='make')


def build(*, spell=False, original='chosen', sacrifice='child', success: str | None = 'child'):
    """Use the activation of The Fire Crystal or the spell instruction of Spitting Image."""
    action = copy_action(spell=spell, original=original, success=success)
    if spell:
        source = card('Spitting Image', 'Sorcery', "Create a token that's a copy of target creature.")
        doc = packet(dict(action, kind='spell', additional=None))
    else:
        source = card('The Fire Crystal', 'Legendary Artifact', f'{{4}}{{R}}{{R}}, {{T}}: {CREATE} {DELAY}')
        tap = {'event': 'became-tapped', 'subject': ref('self'), 'symbol': '{T}'}
        price = dict(PRICE, mana='{4}{R}{R}', events=[tap])
        delay = dict(
            ACTION,
            kind='triggered',
            occurrence=2,
            source_clause=DELAY,
            created_by=ref('make', 'action'),
            triggers=[{'step': 'end-step', 'player': 'either'}],
            missing_trigger=None,
            participants=[],
            effects=[effect(event='permanent-sacrificed', subject=ref(sacrifice), optional=False)],
        )
        doc = packet(dict(action, kind='activated', cost=price), delay)
    return deck((source, doc), (card(FACE['name'], FACE['type_line']), packet()))


def proposal(maker, *, controller='A', current=FACE):
    target = Member('bear', 'object', 1, controller, zone='battlefield', resolution=current)
    proof = ParticipantEvidence(maker, {'chosen': (target,)}, {}, 'A')
    facts = {'object': 'copy', 'original': 'bear', 'actor': 'you', 'object_controller': 'A', 'token': True}
    return Observation('token-created', facts, {'copy': FACE}, participants=proof)


@pytest.mark.parametrize('spell', [False, True])
def test_target_supplies_one_template_and_the_creation_supplies_the_copy(spell):
    graph = build(spell=spell)
    assert not graph.gaps and not graph.tokens
    (choice,) = graph.select(Selector(0, 'became-target'))
    (make,) = graph.select(Selector(0, 'token-created'))
    (link,) = graph.select(Selector(0, 'creature-copied'))
    assert graph.dependency_roles(make)['subject'] == (choice,)
    assert graph.requires(link) == (make,)
    pending = proposal(make)
    reduced = replace(graph, abilities=tuple(a for a in graph.abilities if a is not choice))
    assert reduced.bind_pending(make, pending)[0] is None
    assert graph.bind_pending(make, replace(pending, participants=None))[0] is None
    for wrong in [{'original': 'other'}, {'object': 'bear'}, {'object_controller': 'B'}]:
        assert graph.bind_pending(make, replace(pending, facts=pending.facts | wrong))[0] is False
    made = graph.replace_pending(make, pending, ()).observed
    assert made and made.completed
    copied = Observation('creature-copied', pending.facts, pending.objects, trigger=made)
    assert graph.bind_pending(link, copied)[0] is True
    assert graph.bind_pending(link, replace(copied, trigger=None))[0] is None
    assert graph.bind_pending(link, replace(copied, facts=pending.facts | {'object': 'other'}))[0] is False


@pytest.mark.parametrize('spell', [False, True])
@pytest.mark.parametrize('toughness', ['2', '1+*'])
def test_target_copy_requires_consistent_copiable_values(spell, toughness):
    graph = build(spell=spell)
    (make,) = graph.select(Selector(0, 'token-created'))
    (link,) = graph.select(Selector(0, 'creature-copied'))
    original = dict(FACE, power='2', toughness=toughness, colors=['G'], tapped=True)
    pending = proposal(make, current=original)
    child = dict(original, type_line='Token Creature — Bear', power=2, tapped=False)
    valid = replace(pending, objects={'copy': child})
    made = graph.replace_pending(make, valid, ()).observed
    assert made and made.completed
    copied = Observation('creature-copied', pending.facts, valid.objects, trigger=made)
    for change in (
        {'type_line': 'Creature — Wolf'},
        {'power': '3'},
        {'toughness': '1'},
        {'colors': []},
        {'name': 'Wolf'},
    ):
        objects = {'copy': child | change}
        denied = graph.replace_pending(make, replace(valid, objects=objects), ())
        assert denied.permitted is False and not denied.observed
        forged = replace(copied, trigger=replace(made, objects=objects))
        assert graph.bind_pending(link, forged)[0] is False
        assert graph.bind_pending(link, replace(copied, objects=objects))[0] is False
    assert graph.bind_pending(link, copied)[0] is True


@pytest.mark.parametrize('spell', [False, True])
@pytest.mark.parametrize(
    'original, child, expected',
    [
        (2.0, 2, True),
        (2, 2.0, True),
        (0.0, 0, True),
        (2.0, 3, False),
        (2, 2.5, False),
        (2**53 + 1, float(2**53), False),
        (None, 2, None),
        (1, True, None),
        (False, 0, None),
        (2, '2', None),
        (-1, -1, None),
        (2, float('inf'), None),
    ],
)
def test_target_copy_compares_mana_values_exactly(spell, original, child, expected):
    graph = build(spell=spell)
    (make,) = graph.select(Selector(0, 'token-created'))
    pending = proposal(make, current=dict(FACE, cmc=original))
    result = graph.replace_pending(make, replace(pending, objects={'copy': dict(FACE, cmc=child)}), ())
    assert result.permitted is expected
    if expected:
        assert result.observed and result.observed.completed
    else:
        assert not result.observed


@pytest.mark.parametrize('missing', [{'type_line': None}, {'type_line': 1}, {'colors': 4}, {'power': '2'}])
def test_target_copy_cannot_verify_missing_or_malformed_characteristics(missing):
    graph = build()
    (make,) = graph.select(Selector(0, 'token-created'))
    pending = proposal(make, current=dict(FACE, colors=['G']))
    unknown = graph.replace_pending(make, replace(pending, objects={'copy': missing}), ())
    assert unknown.permitted is None and not unknown.observed


def test_a_named_token_supplies_success_and_the_selector_checks_the_original_at_both_times():
    for spell in (True, False):
        graph = build(spell=spell, success=None)
        assert not graph.gaps
        (make,) = graph.select(Selector(0, 'token-created'))
        (link,) = graph.select(Selector(0, 'creature-copied'))
        assert graph.requires(link) == (make,)
        assert graph.bind_pending(make, proposal(make, controller='B'))[0] is spell
        assert graph.bind_pending(make, proposal(make, current=FACE | {'controller': 'B'}))[0] is spell
        assert graph.bind_pending(make, proposal(make, current={'type_line': 'Land'}))[0] is False
        assert graph.bind_pending(make, proposal(make, current=None))[0] is None
        assert graph.bind_pending(make, proposal(make))[0] is True


def test_only_the_created_token_still_controlled_at_the_first_end_step_can_be_sacrificed():
    graph = build()
    assert not graph.gaps
    (make,) = graph.select(Selector(0, 'token-created'))
    (sac,) = graph.select(Selector(0, 'permanent-sacrificed'))
    assert sac.created_by == make.key and graph.dependency_roles(sac)['subject'] == (make,)
    made = graph.replace_pending(make, proposal(make), ()).observed
    assert made
    facts = {'object': 'copy', 'token': True, 'actor': 'you', 'object_controller': 'A', 'origin': 'battlefield'}
    survivor = Member('copy', 'object', controller='A', zone='battlefield', token=True)
    pending = CopyDeparture('permanent-sacrificed', facts, {}, trigger=made, survivor=survivor, beginning=1)
    assert graph.bind_pending(sac, replace(pending, beginning=2))[0] is False
    assert graph.bind_pending(sac, replace(pending, survivor=replace(survivor, identity='bear')))[0] is False
    assert graph.bind_pending(sac, replace(pending, beginning=None))[0] is None
    assert graph.bind_pending(sac, replace(pending, survivor=replace(survivor, controller='B')))[0] is False
    assert graph.bind_pending(sac, pending)[0] is True
    for wrong in [{'object': 'bear'}, {'object': 'other'}, {'object_controller': 'B'}, {'token': False}]:
        assert graph.bind_pending(sac, replace(pending, facts=facts | wrong))[0] is False
    assert graph.bind_pending(sac, replace(pending, trigger=None))[0] is None
    assert graph.bind_pending(sac, replace(pending, trigger=replace(made, completed=False)))[0] is None
    assert graph.bind_pending(sac, replace(pending, trigger=replace(made, participants=None)))[0] is None
    assert graph.bind_pending(sac, replace(pending, trigger=replace(made, producer_key=sac.key)))[0] is False
    assert graph.bind_pending(sac, pending)[0] is True


def test_bad_links_do_not_authorize_a_different_original_or_sacrifice():
    assert build(original='self').gaps
    assert build(success='unrelated').gaps
    wrong = build(sacrifice='chosen')
    assert wrong.gaps and not wrong.select(Selector(0, 'permanent-sacrificed'))
    assert wrong.select(Selector(0, 'token-created'))


def test_copy_exception_remains_unsupported():
    source = card(
        'Quantum Misalignment',
        'Sorcery',
        "Create a token that's a copy of target creature you control, except it isn't legendary.",
    )
    action = dict(copy_action(), kind='spell', additional=None)
    gap = {'line': 1, 'reason': "The copy isn't legendary."}
    graph = deck((source, packet(action, unsupported=[gap])))
    assert graph.gaps and graph.gaps[0].lines == (1,) and not graph.tokens
