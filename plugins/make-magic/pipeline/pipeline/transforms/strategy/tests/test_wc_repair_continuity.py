"""Repair and same-source refresh must preserve the same independently supported claims."""

import pytest

from pipeline.transforms.strategy import extraction_repair
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    Cost,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_repair_evidence import propose
from pipeline.transforms.strategy.tests.test_wc_immediate_exile import issuer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import grant


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_repairing_a_sibling_preserves_renamed_exile_and_fallback_references():
    source, before = issuer()
    source['oracle_text'] += '\nDraw a card.'
    raw = before.model_dump_json(by_alias=True)
    renamed = type(before).model_validate_json(raw.replace('"away"', '"chosen"').replace('"return"', '"leftover"'))
    draw = dict(SPELL, line=3, effects=[DRAW])
    after = packet(draw, *renamed.abilities, keywords=renamed.keywords)
    proposal = propose(source, before, after)
    assert proposal.before.gaps == {3} and not proposal.after.gaps
    assert not proposal.lost_abilities
    assert not proposal.review_required
    review = extraction_repair.review_evidence(card_input(source), before, after)
    assert not review.review_required and not review.lost_abilities
    assert before.model_dump_json(by_alias=True) == raw


def test_missing_one_of_two_equal_triggers_keeps_the_other_and_an_independent_activation():
    source = card('Host', 'Creature', 'Whenever this creature attacks, draw a card.\n{T}: Draw a card.')
    attack = trigger('creature-attacks', subject='self')
    action = dict(TRIGGER, triggers=[attack, attack], effects=[DRAW])
    tap = dict(ACT, line=2, cost=Cost(tap=True).model_dump(), effects=[DRAW])
    before = packet(action, tap)
    data = card_input(source)
    proposal = propose(
        dict(source, oracle_text=source['oracle_text'] + '\n{T}: Draw a card.'),
        before,
        packet(tap, dict(action, triggers=[attack]), dict(tap, line=3)),
    )
    assert not proposal.after.gaps and proposal.lost_triggers == {1}
    assert [e.line for e in proposal.lost_abilities] == [1]
    assert proposal.review_required
    review = extraction_repair.review_evidence(data, before, packet(tap, dict(action, triggers=[attack])))
    assert not review.after.gaps and review.lost_triggers == {1}
    assert [e.line for e in review.lost_abilities] == [1]
    assert review.review_required
    assert not extraction_repair.review_evidence(data, before, packet(tap, action)).review_required


def test_changed_predicate_on_a_gap_free_grant_needs_review():
    source, before = grant('Issuer')
    _, after = grant('Issuer', timing='actor != turn_player')
    data = card_input(source)
    review = extraction_repair.review_evidence(data, before, after)
    assert not review.before.gaps and not review.after.gaps
    (lost,) = review.lost_abilities
    assert lost.line == 1 and not lost.output
    assert review.review_required
    assert not extraction_repair.review_evidence(data, before, before).review_required


def test_price_rejection_drops_only_paid_effects_while_renaming_the_same_payment_is_safe():
    from pipeline.transforms.strategy.tests.test_contingent_payments import PAID, TEXT, fee, scheduled

    data = card_input(card('Host', 'Enchantment', TEXT))
    before = scheduled(DRAW, PAID, payments=[fee()])
    wrong = scheduled(DRAW, PAID, payments=[fee(Cost(life=3))])
    review = extraction_repair.review_evidence(data, before, wrong)
    assert not review.before.gaps and review.new_gaps == {1}
    assert [e.output.event for e in review.lost_abilities if e.output] == ['permanent-sacrificed', 'lifegain']
    (free,) = review.after.abilities
    assert free.output and free.output.event == 'draw-a-card' and not free.cost
    assert review.review_required
    restored = scheduled(DRAW, dict(PAID, payment='price'), payments=[fee(id='price')])
    assert not extraction_repair.review_evidence(data, before, restored).review_required


def test_renaming_the_creator_and_its_target_preserves_both_delayed_draws():
    from pipeline.transforms.strategy.tests.test_delayed_diagnostics import DATA, actions

    before = packet(*actions())
    raw = before.model_dump_json(by_alias=True)
    after = type(before).model_validate_json(raw.replace('"pending"', '"chosen"').replace('"interrupt"', '"cast"'))
    review = extraction_repair.review_evidence(DATA, before, after)
    assert not review.before.gaps and not review.after.gaps
    assert len(review.after.abilities) == 3
    assert not review.lost_triggers and not review.lost_abilities
    assert not review.review_required


def test_moved_payment_omission_needs_review_even_with_the_same_gaps_and_free_draw():
    data = card_input(card('Study', 'Sorcery', 'Draw a card. You may pay {2}. If you do, scry 1.'))

    def reply(payment):
        missing = dict(RESULT, unavailable='Unknown result', payment=payment)
        return packet(dict(SPELL, effects=[DRAW, missing]))

    before = reply(None)
    review = extraction_repair.review_evidence(data, before, reply('fee'))
    assert review.before.gaps == review.after.gaps == {1}
    assert not review.lost_abilities and not review.new_gaps
    (issue,) = review.new_author_omissions
    assert (issue.line, issue.pointer) == (1, '/abilities/0/effects/1')
    assert review.review_required
    assert not extraction_repair.review_evidence(data, before, reply(None)).review_required


def test_token_trigger_loss_behind_failed_binding_still_needs_review():
    line = 'When this token dies, draw a card.'
    data = card_input(card('Maker', 'Sorcery', f'Create a Spirit creature token with "{line}".\nDraw a card.'))
    action = dict(
        TRIGGER,
        triggers=[trigger('permanent-dies', subject='self', origin='battlefield')],
        effects=[dict(DRAW, subject=ref('absent'))],
    )

    def reply(actions):
        token = dict(SPIRIT, lines=[line], abilities=actions)
        return packet(
            dict(SPELL, effects=[dict(MAKE, quantity=1)]),
            dict(SPELL, line=2, effects=[DRAW]),
            tokens=[{'definition': 'spirit', 'token': token}],
        )

    before = reply([action])
    review = extraction_repair.review_evidence(data, before, reply([]))
    assert review.before.gaps == {1} and not review.new_gaps
    assert review.changed_tokens == {'spirit'} and review.review_required
    assert not review.lost_abilities
    assert any(e.line == 2 for e in review.after.abilities)
    assert not extraction_repair.review_evidence(data, before, reply([action])).review_required


def test_ignoring_a_gap_or_dropping_an_ignored_line_requires_review():
    data = card_input(card('Study', 'Sorcery', 'Draw a card.\n(Reminder text.)'))
    draw = dict(SPELL, effects=[DRAW])
    before, after = packet(draw), packet(draw, ignored=[2])
    ignored = extraction_repair.review_evidence(data, before, after)
    assert ignored.new_ignored == {2} and not ignored.new_gaps and ignored.review_required
    gap = extraction_repair.review_evidence(data, after, before)
    assert gap.new_gaps == {2} and not gap.new_ignored and gap.review_required


@pytest.mark.parametrize('reverse', [True, False])
def test_invalid_citation_aborts_the_whole_review(reverse):
    data = card_input(card('Study', 'Sorcery', 'Draw a card.'))
    good = packet(dict(SPELL, effects=[DRAW]))
    bad = packet(*good.abilities, dict(SPELL, line=2, effects=[DRAW]))
    with pytest.raises(ValueError):
        extraction_repair.review_evidence(data, good if reverse else bad, bad if reverse else good)


def test_same_trigger_reference_must_still_point_at_the_same_printed_creator():
    from pipeline.transforms.strategy.tests.test_delayed_diagnostics import DATA, actions

    before = packet(*actions())
    cast, offer, own = actions()
    cast['id'] = 'renamed'
    own['created_by'] = ref('renamed', 'action')
    review = extraction_repair.review_evidence(DATA, before, packet(cast, offer, own))
    assert review.lost_triggers == {1} and review.review_required
    assert [e.line for e in review.lost_abilities] == [1]
    assert any(e.line == 2 and e.next_upkeep_from for e in review.after.abilities)


def test_renaming_the_price_of_an_omission_differs_from_changing_its_terms():
    from pipeline.transforms.strategy.tests.test_contingent_payments import PRICE, TEXT, fee, scheduled

    data = card_input(card('Host', 'Enchantment', TEXT))

    def reply(name, price):
        missing = dict(RESULT, unavailable='Unknown result', payment=name)
        return scheduled(DRAW, missing, payments=[fee(price, id=name)])

    before = reply('fee', PRICE)
    moved = extraction_repair.review_evidence(data, before, reply('fee', Cost(life=3)))
    assert moved.before.gaps == moved.after.gaps == {1}
    assert moved.new_author_omissions and moved.review_required
    assert not extraction_repair.review_evidence(data, before, reply('price', PRICE)).review_required


def test_independent_actions_can_reuse_then_rename_a_local_target():
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    data = card_input(card('Study', 'Instant', 'Choose a creature. Untap it.\nChoose a creature. Untap it.'))

    def untap(line, name, amount=1):
        slot = named(name, count={'kind': 'exact', 'amount': amount})
        return dict(SPELL, line=line, targets=[slot], effects=[dict(RESULT, event='untap', subject=ref(name))])

    before = packet(untap(1, 'chosen'), untap(2, 'chosen'))
    changed = packet(untap(2, 'chosen'), untap(1, 'selected', 2))
    review = extraction_repair.review_evidence(data, before, changed)
    assert not review.before.gaps and not review.after.gaps and review.review_required
    assert [e.line for e in review.lost_abilities] == [1]
    restored = packet(untap(2, 'chosen'), untap(1, 'selected'))
    assert not extraction_repair.review_evidence(data, before, restored).review_required


def test_removing_one_token_activation_loses_only_its_maker():
    lines = ['{T}: Draw a card.', '{T}: Draw a card, then draw a card.']
    text = f'Create a Spirit creature token with "{lines[0]}" and "{lines[1]}".\nDraw a card.'
    data = card_input(card('Maker', 'Sorcery', text))
    tap = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW])

    def reply(name):
        actions: list[dict] = [tap]
        if name:
            effects = [dict(DRAW, result_id=name), dict(DRAW, after=[ref(name, 'action')])]
            actions.append(dict(tap, line=2, effects=effects))
        token = dict(SPIRIT, lines=lines, abilities=actions)
        return packet(
            dict(SPELL, effects=[dict(MAKE, quantity=1)]),
            dict(SPELL, line=2, effects=[DRAW]),
            tokens=[{'definition': 'spirit', 'token': token}],
        )

    before = reply('first')
    review = extraction_repair.review_evidence(data, before, reply(None))
    assert not review.before.gaps and review.after.gaps == {1}
    assert [e.line for e in review.lost_abilities] == [1]
    assert [e.line for e in review.after.abilities] == [2]
    assert review.changed_tokens == {'spirit'} and review.review_required
    restored = extraction_repair.review_evidence(data, before, reply('drawn'))
    assert not restored.after.gaps and not restored.lost_abilities
    assert not restored.changed_tokens and not restored.review_required


def test_shared_choice_keeps_the_exact_supplier_through_renames():
    from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER, GAIN, SHARED, TEXT

    data = card_input(card('Offer', 'Sorcery', TEXT))
    before = packet(dict(SPELL, effects=[DRAW_OFFER, SHARED]))
    separate = packet(dict(SPELL, effects=[DRAW_OFFER, GAIN]))
    changed = extraction_repair.review_evidence(data, before, separate)
    (lost,) = changed.lost_abilities
    assert lost.choice_from == changed.before.abilities[0].branch and changed.review_required
    renamed = [dict(DRAW_OFFER, result_id='first'), dict(GAIN, optional=ref('first', 'action'))]
    for restored in (before, packet(dict(SPELL, effects=renamed))):
        review = extraction_repair.review_evidence(data, before, restored)
        assert not review.after.gaps and not review.lost_abilities and not review.review_required


def test_restoring_a_draw_keeps_the_cave_check_bound_to_the_land_that_entered(tmp_path):
    from pipeline.transforms.strategy.card_extraction import materialize_card_edges
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, archived_packet, live_reply
    from pipeline.transforms.strategy.tests.test_wc_validation import Replies

    source = card(
        'Spelunking',
        'Enchantment',
        'When this enchantment enters, draw a card. You may put a land card from your hand onto the battlefield. '
        'If you put a Cave onto the battlefield this way, you gain 4 life.',
    )
    land: dict = dict(
        RESULT,
        result_id='land_entry',
        event='land-enters-battlefield',
        subject=dict(OBJ, fragment='t:land', zone='hand', destination='battlefield', controller='you'),
        tapped=None,
    )
    guard = {'fragment': 't:cave', 'condition': None, 'slot': 'object', 'snapshot': 'resolution'}
    gain = dict(
        RESULT,
        event='lifegain',
        quantity=4,
        subject=ref('you'),
        after=[ref('land_entry')],
        check=[{'participant': ref('land_entry'), 'guard': guard}],
    )
    action = dict(TRIGGER, triggers=[trigger('permanent-enters-battlefield', subject='self')])
    before = archived_packet(dict(action, effects=[land, gain]))
    after = archived_packet(dict(action, effects=[DRAW, land, gain]))
    data = card_input(source)
    review = extraction_repair.review_evidence(data, before, after)
    assert review.before.gaps == {1} and not review.after.gaps
    assert not review.lost_abilities and not review.review_required

    def publish(doc, force=False):
        return materialize_card_edges(
            [source], backend=Replies(live_reply(doc)), model_id='offline', store_dir=tmp_path, force=force
        )[source['oracle_id']]

    assert publish(before).packet == before
    assert publish(after, force=True).packet == after
    alternate = dict(land, subject=dict(land['subject'], fragment='t:forest'))
    changed = archived_packet(dict(action, effects=[DRAW, dict(land, result_id='other'), alternate, gain]))
    transfer = extraction_repair.review_evidence(data, after, changed)
    assert not transfer.after.gaps
    assert [edge.output.event for edge in transfer.lost_abilities if edge.output] == ['lifegain']
    with pytest.raises(ValueError, match='Evidence loss'):
        publish(changed, force=True)
