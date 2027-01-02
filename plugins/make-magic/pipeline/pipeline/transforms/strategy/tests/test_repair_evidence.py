"""A compiler gap can disappear even when the second author removes evidence."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.extraction_repair import propose_repair
from pipeline.transforms.strategy.structured_author import StructuredAuthor
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    DRAW,
    MAKE,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    Cost,
    archived_packet,
    card,
    live_reply,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_cost_events import BASE as PRICE
from pipeline.transforms.strategy.tests.test_cost_events import TAP
from pipeline.transforms.strategy.tests.test_extraction_repair import saved
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_damage_source import COMBAT, LINE, combat_response


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def propose(source, original, reply):
    backend = Mock(spec=StructuredAuthor)
    backend.generate.return_value = live_reply(reply)
    data = card_input(source)
    previous = live_reply(original).encode()
    proposal = propose_repair(data, previous, backend, record=saved(data, previous))
    backend.generate.assert_called_once()
    return proposal


def test_restoring_a_keyword_does_not_hide_a_changed_commander_guard():
    source = card('Observer', 'Legendary Creature', LINE + '\nPartner')
    original = combat_response()
    keyword = dict(
        BASE, line=2, keyword={'name': 'partner', 'clause': 'Partner', 'value': None, 'mana': None, 'land_type': None}
    )
    action = original.model_dump(by_alias=True)['abilities'][0]
    guard = action['triggers'][0]['match']['guards'][0]
    assert guard['condition'] == 'event.controller == "you" && event.commander'
    guard['condition'] = 'event.controller == "you" && event.commander == 1'
    with pytest.raises(ValidationError):
        packet(action, keywords=[keyword])
    guard['condition'] = 'event.controller == "you" && event.commander && event.goaded'
    reply = packet(action, keywords=[keyword])
    proposal = propose(source, original, reply)
    assert proposal.before.gaps == {2} and not proposal.after.gaps
    (old,) = proposal.before.abilities
    (new,) = (edge for edge in proposal.after.abilities if edge.trigger)
    facts = {'actor': 'opponent', 'object': 'first', 'victim_type': 'player', 'dealer': 'a', 'dealer_controller': 'you'}
    hit = Observation(COMBAT, facts, {'a': {'role': 'commander'}})
    assert old.trigger and hit.check(old.trigger, holder=old.object_id) is True
    assert new.trigger and hit.check(new.trigger, holder=new.object_id) is None
    for goaded in (False, True):
        supplied = replace(hit, facts=dict(facts, goaded=goaded))
        assert supplied.check(new.trigger, holder=new.object_id) is goaded
    assert proposal.lost_abilities == (old,)
    assert proposal.lost_triggers == {1}
    assert proposal.original_packet.model_dump_json() == original.model_dump_json()
    assert proposal.packet.model_dump_json() == reply.model_dump_json()


def test_ignoring_a_rejected_return_trigger_clears_gaps_without_preserving_the_action():
    source = card('Host', 'Creature', 'When this creature leaves the battlefield, return the exiled card.')
    leaves = trigger('permanent-leaves-battlefield', subject='self', origin='battlefield')
    restore = dict(RESULT, event='creature-enters-battlefield', subject=ref('exiled'), tapped=None)
    original = packet(dict(TRIGGER, triggers=[leaves], effects=[restore]))
    proposal = propose(source, original, packet(ignored=[1]))
    assert proposal.before.gaps == {1} and not proposal.after.gaps
    assert not proposal.lost_abilities
    assert proposal.new_ignored == proposal.lost_triggers == {1}
    assert not proposal.new_author_omissions


def test_replacing_an_attachment_condition_with_omissions_on_the_same_line():
    source = card('Aura', 'Enchantment — Aura', 'Whenever enchanted player is attacked, draw a card.')
    attack = trigger('player-is-attacked', subject='player', actor='either')
    bound = dict(attack, same_as=ref('self', via='enchanted'))
    original = packet(dict(TRIGGER, triggers=[bound], effects=[DRAW]))
    omitted = dict(RESULT, unavailable='Cannot select the defending player.')
    reply = packet(
        dict(TRIGGER, triggers=[attack], effects=[omitted]),
        unsupported=[{'line': 1, 'reason': 'Cannot bind enchanted player.'}],
    )
    proposal = propose(source, original, reply)
    assert proposal.before.gaps == proposal.after.gaps == {1}
    assert not proposal.new_gaps and not proposal.new_ignored
    assert proposal.lost_triggers == {1}
    assert [(d.line, d.code, d.pointer) for d in proposal.new_author_omissions] == [
        (1, 'declared-unsupported', '/unsupported/0'),
        (1, 'declared-unavailable', '/abilities/0/effects/0'),
    ]


def test_paid_dependencies_follow_renumbered_branches_but_cannot_split_or_switch_suppliers():
    source = card('Reader', 'Artifact', '{T}: Draw a card.\n{T}: Draw a card. If you do, draw two cards.')
    tap = dict(ACT, cost=Cost(tap=True).model_dump())
    first = dict(tap, effects=[DRAW])
    second = dict(tap, line=2, effects=[dict(DRAW, result_id='seen'), dict(DRAW, quantity=2, after=[ref('seen')])])
    proposal = propose(source, packet(second), packet(first, second))
    assert not proposal.after.gaps
    paid, supplier, dependent = proposal.before.abilities
    moved = [edge for edge in proposal.after.abilities if edge.line == 2]
    assert paid.action_id != moved[0].action_id and paid.payment_id != moved[0].payment_id
    assert dependent.after == (supplier.branch,) and moved[2].after == (moved[1].branch,)
    assert dependent.after != moved[2].after
    assert not proposal.lost_abilities

    def lost(**changes):
        edges = [paid, supplier, replace(dependent, **changes)]
        return replace(proposal, after=replace(proposal.after, abilities=edges)).lost_abilities

    assert dependent in lost(action_id=(0, 9))
    assert dependent in lost(payment_id=(0, 9))
    assert dependent in lost(after=(paid.branch,))


def test_repaired_draw_cannot_mask_a_change_in_controller_on_entry():
    source = card(
        'Marsh Key',
        'Sorcery',
        'Return target creature card from a graveyard to the battlefield under your control.\nDraw a card.',
    )
    target = named(
        targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='graveyard', destination='battlefield')
    )
    move = dict(
        RESULT,
        event='recursion-from-graveyard',
        subject=ref('chosen'),
        destination='battlefield',
        tapped=None,
        conditions=['under your control'],
    )
    original = dict(SPELL, targets=[target], effects=[dict(move, entry_controller='you')])
    proposal = propose(
        source, packet(original), packet(dict(original, effects=[move]), dict(SPELL, line=2, effects=[DRAW]))
    )
    (old,) = proposal.before.abilities
    assert not proposal.after.gaps
    assert old.controller_on_entry('p0') == 'p0'
    assert proposal.after.abilities[0].controller_on_entry('p0') is None
    assert proposal.lost_abilities == (old,)


def test_participant_bound_is_compared_even_for_non_targeting_groups():
    source = card('Twin Key', 'Instant', 'Choose two creatures. Untap them.\nDraw a card.')

    def action(n):
        slot = named(count={'kind': 'exact', 'amount': n})
        return dict(SPELL, targets=[slot], effects=[dict(RESULT, event='untap', subject=ref('chosen'))])

    proposal = propose(source, packet(action(2)), packet(action(1), dict(SPELL, line=2, effects=[DRAW])))
    assert not proposal.after.gaps
    (old,) = proposal.before.abilities
    assert proposal.lost_abilities == (old,)


def test_omissions_follow_source_instead_of_list_order_and_survive_earlier_rejection():
    source = card('Ice Study', 'Sorcery', 'Scry 2.\nDraw a card.')
    unknown = dict(RESULT, unavailable='Unrepresented operation.')
    omit = dict(SPELL, effects=[unknown])
    draw = dict(SPELL, line=2, effects=[DRAW])
    reordered = propose(source, packet(omit), packet(draw, omit))
    assert not reordered.new_author_omissions
    rejected = dict(SPELL, effects=[dict(unknown, payment='absent')])
    proposal = propose(source, packet(draw), packet(rejected, draw))
    assert any(d.source == 'compiler' for d in proposal.after.diagnostics)
    (omitted,) = proposal.new_author_omissions
    assert (omitted.line, omitted.pointer, omitted.reason) == (1, '/abilities/0/effects/0', unknown['unavailable'])


def test_changed_token_definitions_do_not_disappear_with_their_rejected_trigger():
    text = 'When this token dies, draw a card.'
    source = card('Grey Key', 'Sorcery', f'Create a 1/1 Spirit creature token with "{text}".')
    create = dict(SPELL, effects=[dict(MAKE, quantity=1)])
    nested = dict(
        TRIGGER,
        triggers=[trigger('permanent-dies', subject='self', origin='battlefield')],
        effects=[dict(DRAW, subject=ref('absent'))],
    )

    def doc(actions):
        return packet(create, tokens=[{'definition': 'spirit', 'token': dict(SPIRIT, lines=[text], abilities=actions)}])

    proposal = propose(source, doc([nested]), doc([]))
    assert proposal.changed_tokens == {'spirit'}


@pytest.mark.parametrize(
    'owner',
    [
        SPELL,
        dict(ACT, moves_library=True, cost=dict(PRICE, events=[TAP])),
        dict(TRIGGER, triggers=[trigger('creature-attacks', subject='self')]),
    ],
)
def test_deleting_a_rejected_draw_cannot_clear_review_with_a_surviving_sibling(owner):
    prefix = {'spell': '', 'activated': '{T}: ', 'triggered': 'Whenever this creature attacks, '}[owner['kind']]
    source = card('Key', 'Sorcery' if owner == SPELL else 'Creature', prefix + 'Draw a card. Then draw two cards.')
    first = dict(DRAW, result_id='first')
    second = dict(DRAW, quantity=2, after=[ref('absent')])
    original = archived_packet(dict(owner, effects=[first, second]))
    proposal = propose(source, original, archived_packet(dict(owner, effects=[first])))
    assert proposal.before.gaps == {1} and not proposal.after.gaps
    assert not proposal.lost_abilities and not proposal.lost_triggers
    assert proposal.review_required and proposal.lost_outcomes == {1}

    corrected = archived_packet(dict(owner, effects=[first, dict(second, after=[ref('first')])]))
    repaired = propose(source, original, corrected)
    assert not repaired.after.gaps and not repaired.review_required


def test_rejected_ability_cannot_be_replaced_by_an_extra_draw_on_another_occurrence(tmp_path):
    from pipeline.transforms.strategy.card_extraction import materialize_card_edges
    from pipeline.transforms.strategy.tests.test_wc_validation import Replies

    source = card('Key', 'Sorcery', 'Draw a card. Then draw two cards.')
    first = dict(SPELL, effects=[DRAW])
    second = dict(SPELL, occurrence=2, effects=[dict(DRAW, quantity=2, after=[ref('absent')])])
    reply = archived_packet(dict(first, effects=[DRAW, dict(DRAW, quantity=2)]))
    original = archived_packet(first, second)
    backend = Replies(live_reply(original), live_reply(reply))

    def read(force=False):
        return materialize_card_edges([source], model_id='offline', store_dir=tmp_path, backend=backend, force=force)[
            source['oracle_id']
        ]

    stored = read()
    assert stored.packet == original
    with pytest.raises(ValueError, match='Evidence loss'):
        read(force=True)
    assert read() == stored
