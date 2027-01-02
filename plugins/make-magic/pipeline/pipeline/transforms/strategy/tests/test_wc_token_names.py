"""A local token definition and a result can share a spelling without sharing a role."""

import pytest

from pipeline.transforms.strategy.card_extraction import _check_refresh, card_input
from pipeline.transforms.strategy.extraction_repair import review_evidence
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    HASTE,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    Cost,
    archived_packet,
    card,
    live_reply,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_extraction_repair import saved
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


def _creation(definition='spirit', result='spirit'):
    make = dict(MAKE, definition=definition, result_id=result)
    return packet(
        dict(SPELL, effects=[make, dict(HASTE, subject=ref(result))]),
        tokens=[{'definition': definition, 'token': SPIRIT}],
    )


@pytest.mark.parametrize(('definition', 'result'), [('spirit', 'made'), ('holder', 'spirit'), ('other', 'other')])
def test_definition_and_result_rename_independently_on_repair_and_refresh(definition, result):
    data = card_input(card('Maker', 'Sorcery', 'Create two Spirit tokens. They gain haste until end of turn.'))
    before = _creation()
    after = _creation(definition, result)
    review = review_evidence(data, before, after)
    assert not review.before.gaps and not review.after.gaps
    maker, grant = review.after.abilities
    assert grant.from_results == (maker.branch,)
    assert not review.lost_abilities
    assert not review.changed_tokens and not review.review_required
    _check_refresh(saved(data, live_reply(before).encode()), after, data)


def _makers(first='one', second='two', *, swapped=False, power=2):
    holders = [{'definition': first, 'token': SPIRIT}, {'definition': second, 'token': dict(SPIRIT, power=power)}]
    names = [second, first] if swapped else [first, second]
    return packet(
        *(
            dict(SPELL, line=i, effects=[dict(MAKE, definition=name, result_id=None)])
            for i, name in enumerate(names, 1)
        ),
        tokens=holders,
    )


def test_changing_the_holder_or_rewiring_its_maker_requires_review():
    data = card_input(card('Maker', 'Sorcery', 'Create two Spirits.\nCreate two Spirits.'))
    before = _makers()
    for after, changed in [(_makers(swapped=True), {'one', 'two'}), (_makers(power=3), {'two'})]:
        review = review_evidence(data, before, after)
        assert not review.before.gaps and not review.after.gaps
        assert review.changed_tokens == changed and review.review_required
        with pytest.raises(ValueError, match='Evidence loss'):
            _check_refresh(saved(data, live_reply(before).encode()), after, data)
    assert not review_evidence(data, before, _makers('two', 'one')).review_required


def test_renaming_a_rejected_holder_preserves_its_omission_but_cannot_hide_its_loss():
    line = '{T}: Draw a card.'
    data = card_input(card('Maker', 'Sorcery', f'Create two Spirit tokens with "{line}".'))

    def reply(name, effects):
        action = dict(ACT, cost=Cost(tap=True).model_dump(), effects=effects)
        token = dict(SPIRIT, lines=[line], abilities=[action])
        return packet(dict(SPELL, effects=[dict(MAKE, definition=name)]), tokens=[{'definition': name, 'token': token}])

    missing = dict(RESULT, unavailable='Unsupported effect')
    before = reply('one', [missing])
    renamed = reply('two', [missing])
    same = review_evidence(data, before, renamed)
    assert same.before.gaps == same.after.gaps == {1}
    assert not same.new_author_omissions and not same.review_required
    with pytest.raises(ValueError, match='Incomplete'):
        _check_refresh(saved(data, live_reply(before).encode()), renamed, data)
    changed = review_evidence(data, before, reply('two', [DRAW]))
    assert changed.changed_tokens == {'one'} and changed.review_required


def test_dangling_or_ambiguous_definition_cannot_replace_a_bound_holder():
    data = card_input(card('Maker', 'Sorcery', 'Create two Spirit tokens. They gain haste until end of turn.'))
    before = _creation()
    for tokens in ([], before.tokens * 2, _creation('other').tokens):
        after = packet(*before.abilities, tokens=tokens)
        review = review_evidence(data, before, after)
        assert review.new_gaps == {1} and review.lost_abilities
        assert review.changed_tokens == {'spirit'} and review.review_required
    assert not review_evidence(data, before, _creation()).review_required


def test_redirecting_a_grant_to_another_creation_is_not_a_rename():
    data = card_input(card('Maker', 'Sorcery', 'Create two Spirits. Create two more. The first two gain haste.'))

    def reply(granted):
        effects = [MAKE, dict(MAKE, result_id='other'), dict(HASTE, subject=ref(granted))]
        return packet(dict(SPELL, effects=effects), tokens=[{'definition': 'spirit', 'token': SPIRIT}])

    before = reply('group')
    review = review_evidence(data, before, reply('other'))
    assert not review.before.gaps and not review.after.gaps
    assert review.lost_abilities == (review.before.abilities[2],) and review.review_required
    assert not review_evidence(data, before, reply('group')).review_required


def test_unbound_nested_definition_cannot_be_renamed_by_a_local_result():
    line = '{T}: Create a token.'
    data = card_input(card('Maker', 'Sorcery', f'Create two Spirit tokens with "{line}".'))

    def reply(result, missing):
        make = dict(MAKE, definition=missing, result_id=result)
        action = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[make])
        token = dict(SPIRIT, lines=[line], abilities=[action])
        return packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])

    before = reply('one', 'one')
    changed = review_evidence(data, before, reply('two', 'two'))
    assert changed.before.gaps == changed.after.gaps == {1}
    assert changed.changed_tokens == {'spirit'} and changed.review_required
    assert not review_evidence(data, before, reply('two', 'one')).review_required


def _activations(*, reverse=False, name='first', linked=True, repeat=False):
    lines = ['{T}: Untap target creature.', '{T}: Untap this token, then draw a card.']
    source = card('Maker', 'Sorcery', f'Create a Spirit creature token with "{lines[0]}" and "{lines[1]}".')
    tap = dict(ACT, cost=Cost(tap=True).model_dump())
    target = dict(
        tap, targets=[named('body', targeting=True)], effects=[dict(RESULT, event='untap', subject=ref('body'))]
    )
    untap = dict(RESULT, event='untap', subject=ref('self'), result_id=name)
    draw = dict(DRAW, after=[ref(name, 'action')] if linked else [])
    other = dict(tap, line=2, effects=[untap, draw, draw] if repeat else [untap, draw])
    token = dict(SPIRIT, lines=lines, abilities=[other, target] if reverse else [target, other])
    return source, packet(
        dict(SPELL, effects=[dict(MAKE, quantity=1)]), tokens=[{'definition': 'spirit', 'token': token}]
    )


def test_token_activation_order_keeps_the_maker_and_bound_results(monkeypatch):
    from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    original = deck(_activations())
    moved = deck(_activations(reverse=True, name='ready'))
    for graph in (original, moved):
        assert not graph.gaps
        (maker,) = graph.select(Selector(0, 'token-created'))
        (draw,) = graph.select(Selector(0, 'draw-a-card', line=2, holder=maker.key))
        (untap,) = graph.select(Selector(0, 'untap', line=2, holder=maker.key))
        assert graph.requires(draw) == (untap,)
    unchanged(original.traverse(), moved.traverse())
    unchanged(moved.traverse(), original.traverse())


def test_repair_keeps_independent_token_actions_but_checks_each_ordered_effect(monkeypatch):
    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, before = _activations()
    data = card_input(source)
    record = saved(data, live_reply(before).encode())
    graph = deck((source, before)).traverse()
    for _, changed in (_activations(reverse=True, linked=False), _activations(reverse=True, repeat=True)):
        review = review_evidence(data, before, changed)
        assert not review.before.gaps and not review.after.gaps
        assert review.changed_tokens == {'spirit'} and review.review_required
        assert compare_graphs(graph, deck((source, changed)).traverse()).abilities.lost
        with pytest.raises(ValueError, match='Evidence loss'):
            _check_refresh(record, changed, data)
    for _, restored in (_activations(reverse=True, name='ready'), _activations()):
        review = review_evidence(data, before, restored)
        assert not review.changed_tokens and not review.lost_abilities and not review.review_required
        _check_refresh(record, restored, data)


def test_reversing_dependent_or_repeated_rejected_token_actions_still_needs_review():
    source, before = _activations()
    data = card_input(source)
    _, other = before.tokens[0].token.abilities
    supplier = other.model_copy(update={'line': 1, 'effects': other.effects[:1]})
    reader = other.model_copy(update={'effects': other.effects[1:]})

    def reply(*actions):
        token = before.tokens[0].token.model_copy(update={'abilities': list(actions)})
        return packet(*before.abilities, tokens=[{'definition': 'spirit', 'token': token}])

    original = reply(supplier, reader)
    for changed in (reply(reader, supplier), reply(supplier, reader, reader)):
        review = review_evidence(data, original, changed)
        assert review.before.gaps == review.after.gaps == {1}
        assert review.changed_tokens == {'spirit'} and review.review_required
    assert not review_evidence(data, original, reply(supplier, reader)).review_required


@pytest.mark.parametrize('used', [False, True])
def test_activation_choices_survive_reordering_but_not_deletion_or_rebinding(tmp_path, monkeypatch, used):
    from pipeline.transforms.strategy import machine_vocab
    from pipeline.transforms.strategy.benchmark_continuity import compare_graphs
    from pipeline.transforms.strategy.card_extraction import materialize_card_edges
    from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged
    from pipeline.transforms.strategy.tests.test_wc_validation import Replies

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    line = '{T}: Choose a creature. Choose two creatures. ' + ('Untap the first. ' if used else '') + 'Draw a card.'
    source = card('Maker', 'Sorcery', f'Create a Spirit creature token with "{line}".')
    data = card_input(source)

    def build(one, two, *, reverse=False, redirect=False, amount=2):
        slots = [named(one)]
        if amount:
            slots.append(named(two, count={'kind': 'exact', 'amount': amount}))
        effects = [DRAW]
        if used:
            effects = [dict(RESULT, event='untap', subject=ref(two if redirect else one)), DRAW]
        action = dict(ACT, cost=Cost(tap=True).model_dump(), targets=slots[::-1] if reverse else slots, effects=effects)
        body = dict(SPIRIT, lines=[line], abilities=[action])
        return packet(dict(SPELL, effects=[dict(MAKE, quantity=1)]), tokens=[{'definition': 'spirit', 'token': body}])

    def read(*docs, force=False):
        backend = Replies(*(live_reply(doc) for doc in docs))
        return materialize_card_edges([source], backend=backend, model_id='offline', store_dir=tmp_path, force=force)[
            source['oracle_id']
        ]

    original = build('one', 'two')
    current = read(original)
    path = machine_vocab.card_record_path(tmp_path, source['oracle_id'])
    baseline = deck((source, original)).traverse()
    for one, two in [('one', 'two'), ('right', 'left')]:
        moved = build(one, two, reverse=True)
        raw = live_reply(moved)
        after = deck((source, moved)).traverse()
        unchanged(baseline, after)
        unchanged(after, baseline)
        review = review_evidence(data, original, moved)
        assert not review.before.gaps and not review.after.gaps
        assert not review.changed_tokens and not review.review_required
        assert live_reply(moved) == raw
        current = read(moved, force=True)
        assert current.packet == moved and read() == current
        previous = path.read_bytes()
        changes = [build(one, two, amount=0), build(one, two, amount=1)]
        if used:
            changes.append(build(one, two, redirect=True))
        for changed in changes:
            loss = review_evidence(data, moved, changed)
            assert not loss.after.gaps
            assert loss.changed_tokens == {'spirit'} and loss.review_required
            assert compare_graphs(after, deck((source, changed)).traverse()).abilities.lost
            with pytest.raises(ValueError, match='Evidence loss'):
                read(changed, force=True)
            assert path.read_bytes() == previous and read() == current
    assert read(original, force=True).packet == original


def test_rejected_token_keeps_unresolved_and_ambiguous_selection_references():
    line = '{T}: Choose creatures. Untap one.'
    data = card_input(card('Maker', 'Sorcery', f'Create a Spirit creature token with "{line}".'))

    def reply(name, subject):
        slots = [named(name), named(name, count={'kind': 'exact', 'amount': 2})]
        effect = dict(RESULT, event='untap', subject=subject)
        action = dict(ACT, cost=Cost(tap=True).model_dump(), targets=slots, effects=[effect])
        token = dict(SPIRIT, lines=[line], abilities=[action])
        return packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])

    before = reply('same', ref('same'))
    for candidate in (
        reply('other', ref('other')),
        reply('same', ref('missing')),
        reply('same', ref('same', 'source')),
    ):
        review = review_evidence(data, before, candidate)
        assert review.before.gaps == review.after.gaps == {1}
        assert review.changed_tokens == {'spirit'} and review.review_required
    assert not review_evidence(data, before, reply('same', ref('same'))).review_required


def test_rejected_reader_still_names_the_same_selection_on_the_other_activation():
    lines = ['{T}: Choose a creature. Choose two creatures. Draw a card.', '{T}: Untap one.']
    source = card('Maker', 'Sorcery', f'Create a Spirit creature token with "{lines[0]}" and "{lines[1]}".')
    data = card_input(source)

    def reply(first, second, *, reverse=False, redirect=False):
        slots = [named(first), named(second, count={'kind': 'exact', 'amount': 2})]
        tap = dict(ACT, cost=Cost(tap=True).model_dump())
        supplier = dict(tap, targets=slots[::-1] if reverse else slots, effects=[DRAW])
        effect = dict(RESULT, event='untap', subject=ref(second if redirect else first))
        reader = dict(tap, line=2, effects=[effect])
        token = dict(SPIRIT, lines=lines, abilities=[supplier, reader])
        return packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])

    before = reply('one', 'two')
    for redirect in (True, False):
        candidate = reply('right', 'left', reverse=True, redirect=redirect)
        review = review_evidence(data, before, candidate)
        assert review.before.gaps == review.after.gaps == {1}
        assert review.changed_tokens == ({'spirit'} if redirect else set())
        assert review.review_required is redirect
        with pytest.raises(ValueError, match='Incomplete'):
            _check_refresh(saved(data, live_reply(before).encode()), candidate, data)


def test_rejected_archived_target_keeps_its_unrepresentable_bounds():
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE

    line = '{T}: Untap target creature.'
    data = card_input(card('Maker', 'Sorcery', f'Create a Spirit creature token with "{line}".'))

    def reply(minimum):
        effect = dict(RESULT, event='untap', subject=ref('body'))
        target = dict(CREATURE, minimum=minimum, maximum=1)
        action = dict(ACT, cost=Cost(tap=True).model_dump(), targets=[target], effects=[effect])
        token = dict(SPIRIT, lines=[line], abilities=[action])
        return packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])

    before = reply(2)
    for minimum in (3, 2):
        review = review_evidence(data, before, reply(minimum))
        assert review.before.gaps == review.after.gaps == {1}
        assert review.changed_tokens == ({'spirit'} if minimum == 3 else set())
        assert review.review_required is (minimum == 3)


@pytest.mark.parametrize('read_from', ['first', 'second', 'ambiguous', 'future'])
def test_invalid_selection_use_preserves_only_a_unique_earlier_supplier(read_from):
    tap = dict(ACT, cost=Cost(tap=True).model_dump())

    def build(first, second):
        before = dict(tap, targets=[named(first)], effects=[DRAW])
        another = dict(tap, targets=[named(first if read_from == 'ambiguous' else second)], effects=[DRAW])
        use = dict(tap, effects=[dict(RESULT, event='untap', subject=ref(second if read_from == 'second' else first))])
        actions = [use, before, another] if read_from == 'future' else [before, another, use]
        lines = ['{T}: Untap one.' if a is use else '{T}: Choose a creature. Draw a card.' for a in actions]
        text = 'Create a Spirit creature token with ' + ' and '.join(f'"{line}"' for line in lines) + '.'
        parts = [dict(a, line=i) for i, a in enumerate(actions, 1)]
        token = dict(SPIRIT, lines=lines, abilities=parts)
        doc = packet(dict(SPELL, effects=[dict(MAKE, quantity=1)]), tokens=[{'definition': 'spirit', 'token': token}])
        return card_input(card('Maker', 'Sorcery', text)), doc

    data, original = build('one', 'two')
    _, renamed = build('left', 'right')
    review = review_evidence(data, original, renamed)
    assert review.before.gaps == review.after.gaps == {1}
    assert review.review_required is (read_from in ('ambiguous', 'future'))
    assert not review_evidence(data, original, original).review_required


def test_restored_draw_does_not_move_the_spirit_definition_or_redirect_haste(monkeypatch):
    from pipeline.transforms.strategy.tests.test_repair_evidence import propose

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'Draw a card. Create two 1/1 colorless Spirit creature tokens. They gain haste until end of turn.'
    source = card('Maker', 'Sorcery', text)
    tokens = [{'definition': 'spirit', 'token': SPIRIT}]
    before = archived_packet(dict(SPELL, effects=[MAKE, HASTE]), tokens=tokens)
    after = archived_packet(dict(SPELL, effects=[DRAW, MAKE, HASTE]), tokens=tokens)
    proposal = propose(source, before, after)
    assert proposal.before.gaps == {1} and not proposal.after.gaps
    assert not proposal.changed_tokens and not proposal.lost_abilities and not proposal.review_required
    data = card_input(source)
    _check_refresh(saved(data, live_reply(before).encode()), after, data)
