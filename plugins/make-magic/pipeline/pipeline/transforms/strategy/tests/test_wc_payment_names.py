"""Repairs and refreshes must follow each supplier independently of unrelated names."""

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs
from pipeline.transforms.strategy.card_extraction import card_input, materialize_card_edges
from pipeline.transforms.strategy.extraction_repair import review_evidence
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
    live_reply,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
from pipeline.transforms.strategy.tests.test_contingent_payments import PAID, PRICE, TEXT, fee, scheduled
from pipeline.transforms.strategy.tests.test_delayed_diagnostics import DATA, actions
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_repair_evidence import propose
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import RELIC, activation, reaction
from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged
from pipeline.transforms.strategy.tests.test_wc_validation import Replies

SOURCE = card('Host', 'Enchantment', TEXT + '\n{T}: Draw a card.')
TAP = dict(ACT, line=2, cost=Cost(tap=True).model_dump(), effects=[DRAW])


pytestmark = pytest.mark.usefixtures('payment_graph')


@pytest.fixture
def payment_graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def check_refresh(tmp_path, source, original, renamed, changed):
    """Accept the alias, protect stored evidence on loss, then restore the original."""

    def read(*docs, force=False):
        return materialize_card_edges(
            [source],
            backend=Replies(*(live_reply(doc) for doc in docs)),
            model_id='offline',
            store_dir=tmp_path,
            force=force,
        )[source['oracle_id']]

    assert read(original).packet == original
    refreshed = read(renamed, force=True)
    assert refreshed.packet == renamed and read() == refreshed
    path = machine_vocab.card_record_path(tmp_path, source['oracle_id'])
    stored = path.read_bytes()
    with pytest.raises(ValueError, match='Evidence loss'):
        read(changed, force=True)
    assert path.read_bytes() == stored and read() == refreshed
    assert read(original, force=True).packet == original and read().packet == original


def paid(action='other', price='price', *, remove=False):
    draw = dict(DRAW, result_id='seen')
    effects = [draw] if remove else [draw, dict(PAID, payment=price)]
    first = scheduled(*effects, payments=[] if remove else [fee(id=price)])
    return packet(*first.abilities, dict(TAP, id=action))


@pytest.mark.parametrize(
    ('action', 'price'), [('price', 'price'), ('you', 'price'), ('other', 'you'), ('other', 'seen')]
)
def test_refresh_preserves_the_paid_listener_and_blocks_deletion(tmp_path, action, price):
    def witness(doc):
        graph = deck((SOURCE, doc), watcher('lifegain', subject='player'))
        assert not graph.gaps
        traversal = graph.traverse()
        free, payment, gain = [edge for edge in traversal.abilities if edge.position == 0 and edge.line == 1]
        assert not free.payment_id and payment.payment_id and payment.payment_id == gain.payment_id
        assert payment.cost == gain.cost == PRICE
        assert [path.source for path in traversal.paths if path.target.position == 1] == [gain]
        return traversal

    original, renamed = paid(), paid(action, price)
    unchanged(witness(original), witness(renamed))
    deleted = paid(action, price, remove=True)
    review = review_evidence(card_input(SOURCE), renamed, deleted)
    assert not review.after.gaps and review.review_required
    assert [edge.output and edge.output.event for edge in review.lost_abilities] == ['permanent-sacrificed', 'lifegain']
    check_refresh(tmp_path, SOURCE, original, renamed, deleted)


@pytest.mark.parametrize('alias', ['price', 'you'])
def test_repair_can_fill_an_independent_gap_without_capturing_the_price(alias):
    before = packet(paid().abilities[0])
    proposal = propose(SOURCE, before, paid(alias))
    assert proposal.before.gaps == {2} and not proposal.after.gaps
    assert not proposal.lost_abilities and not proposal.review_required


def test_omission_distinguishes_an_unbound_or_ambiguous_price_from_an_action():
    def reply(name, count):
        omitted = dict(RESULT, unavailable='Unknown outcome', payment=name)
        first = scheduled(DRAW, omitted, payments=[fee(id=name)] * count)
        return packet(*first.abilities, dict(TAP, id=name))

    for count in (0, 1, 2):
        original = reply('price', count)
        review = review_evidence(card_input(SOURCE), original, reply('renamed', count))
        assert review.before.gaps == review.after.gaps == {1}
        assert bool(review.new_author_omissions) is (count != 1)
        assert not review_evidence(card_input(SOURCE), original, reply('price', count)).review_required


def test_creator_and_same_as_can_name_distinct_suppliers_with_the_same_spelling():
    original = packet(activation(), reaction())
    renamed = packet(dict(activation(), id='gone'), reaction(created_by=ref('gone')))
    unchanged(deck((RELIC, original)).traverse(), deck((RELIC, renamed)).traverse())
    review = review_evidence(card_input(RELIC), original, renamed)
    assert not review.before.gaps and not review.after.gaps
    assert not review.lost_triggers and not review.review_required
    broken = packet(dict(activation(), id='gone'), reaction(created_by=ref('move')))
    assert review_evidence(card_input(RELIC), renamed, broken).lost_triggers == {1}
    assert not review_evidence(card_input(RELIC), renamed, original).review_required


def test_delayed_recipient_is_the_creators_selection_even_when_their_names_match():
    cast, offered, own = actions()
    cast['id'] = 'pending'
    own['created_by'] = offered['created_by'] = ref('pending', 'action')
    review = review_evidence(DATA, packet(*actions()), packet(cast, offered, own))
    assert not review.before.gaps and not review.after.gaps
    assert not review.lost_abilities and not review.lost_triggers and not review.review_required


def test_a_granted_action_can_share_the_builtin_holder_name():
    source, issuer, use, _ = chapter()
    before = packet(issuer, use)
    issuer['effects'][0]['granted_ability'] = 'self'
    after = packet(issuer, dict(use, id='self'))
    review = review_evidence(card_input(source), before, after)
    assert not review.before.gaps and not review.after.gaps
    grant, tap, mana = review.after.abilities
    assert tap.granted_by == mana.granted_by == grant.key
    assert not review.review_required


def test_token_action_does_not_supply_a_dangling_payment():
    line = '{T}: Draw a card.'
    data = card_input(card('Maker', 'Sorcery', f'Create a Spirit creature token with "{line}".'))

    def reply(name, payment):
        missing = dict(RESULT, payment=payment, unavailable='Unknown outcome')
        action = dict(TAP, line=1, id=name, effects=[DRAW, missing])
        token = dict(SPIRIT, lines=[line], abilities=[action])
        return packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])

    before = reply('first', 'first')
    changed = review_evidence(data, before, reply('second', 'second'))
    assert changed.before.gaps == changed.after.gaps == {1}
    assert changed.changed_tokens == {'spirit'} and changed.new_author_omissions
    assert not review_evidence(data, before, reply('you', 'first')).review_required


def test_a_payment_bound_reads_the_price_even_when_its_selection_has_the_same_name():
    source = card('Study', 'Sorcery', 'You may discard a card. When you do, draw a card.')

    def study(price, supplier):
        count = {'kind': 'exact', 'amount': {'from': 'payment', 'property': supplier}}
        slot = named('body', count=count)
        cost = fee(Cost(discard=1), id=price)
        return packet(dict(SPELL, targets=[slot], payments=[cost], effects=[dict(DRAW, payment=price)]))

    before = study('fee', 'fee')
    alias = study('body', 'body')
    original, renamed = (deck((source, doc)) for doc in (before, alias))
    assert not original.gaps and not renamed.gaps
    unchanged(original.traverse(), renamed.traverse())
    assert not review_evidence(card_input(source), before, alias).review_required
    changed = review_evidence(card_input(source), alias, study('body', 'action'))
    assert not changed.after.gaps and changed.lost_abilities and changed.review_required
    assert not review_evidence(card_input(source), alias, before).review_required


@pytest.fixture(params=['target', 'result'])
def trigger_names(request):
    supplier = request.param
    hit = dict(trigger('damage-dealt', subject='player', actor='opponent', amount=None), role='recipient')
    first = dict(TRIGGER, triggers=[hit], effects=[dict(DRAW, subject=ref('trigger', 'recipient'))])
    text = 'Untap target creature.' if supplier == 'target' else 'Draw a card, then draw a card.'
    source = card(
        'Observer', 'Artifact', 'Whenever an opponent is dealt damage, that player draws a card.\n{T}: ' + text
    )

    def activation_named(name):
        if supplier == 'target':
            untap = dict(RESULT, event='untap', subject=ref(name))
            return dict(TAP, targets=[named(name, targeting=True)], effects=[untap])
        return dict(TAP, effects=[dict(DRAW, result_id=name), dict(DRAW, after=[ref(name, 'action')])])

    original = packet(first, activation_named('local'))
    renamed = packet(first, activation_named('trigger'))
    changed = packet(dict(first, effects=[DRAW]), activation_named('trigger'))
    return source, original, renamed, changed


def test_repair_keeps_the_trigger_recipient_when_an_activation_reuses_its_name(trigger_names):
    source, original, renamed, changed = trigger_names

    def witness(doc):
        graph = deck(
            (source, doc),
            watcher('draw-a-card', subject='player', actor='opponent'),
            (card('Body', 'Creature'), packet()),
        )
        assert not graph.gaps and not graph.incomplete
        return graph.traverse()

    old = witness(original)
    unchanged(old, witness(renamed))
    delta = compare_graphs(old, witness(changed))
    (lost,) = delta.paths.lost
    path = old.paths[lost]
    assert path.source.line == 1 and path.target.position == 1
    assert path.source.output and path.source.output.actor == 'opponent'
    assert delta.abilities.lost == (old.abilities.index(path.source),)
    for reply, losses in ((renamed, []), (changed, [1]), (original, [])):
        proposal = propose(source, packet(original.abilities[0]), reply)
        assert proposal.before.gaps == {2} and not proposal.after.gaps
        assert [edge.line for edge in proposal.lost_abilities] == losses
        assert proposal.review_required is bool(losses)


def test_refresh_accepts_a_local_trigger_name_but_blocks_a_changed_recipient(tmp_path, trigger_names):
    source, original, renamed, changed = trigger_names
    check_refresh(tmp_path, source, original, renamed, changed)


def test_delayed_draw_uses_its_creator_even_when_a_later_selection_shares_the_name():
    data = dict(DATA, lines=[*DATA['lines'], 'Choose a creature. Untap it.'])
    untap = dict(RESULT, event='untap', subject=ref('pending'))
    later = dict(SPELL, line=3, targets=[named('pending')], effects=[untap])
    cast, offered, own = actions()
    cast['targets'][0]['id'] = 'trigger'
    cast['effects'][0]['subject'] = ref('trigger')
    offered['effects'][0]['subject'] = ref('trigger', via='controller-before-move')
    review = review_evidence(data, packet(*actions(), later), packet(cast, offered, own, later))
    assert not review.before.gaps and not review.after.gaps
    assert not review.lost_triggers and not review.review_required


def test_a_token_trigger_keeps_its_own_recipient_across_local_renames(trigger_names):
    source, original, renamed, changed = trigger_names
    lines = source['oracle_text'].splitlines()
    text = f'Create a Spirit creature token with "{lines[0]}" and "{lines[1]}".'
    data = card_input(card('Maker', 'Sorcery', text))

    def make(doc):
        token = dict(SPIRIT, lines=lines, abilities=doc.abilities)
        return packet(dict(SPELL, effects=[dict(MAKE, quantity=1)]), tokens=[{'definition': 'spirit', 'token': token}])

    review = review_evidence(data, make(original), make(renamed))
    assert not review.before.gaps and not review.after.gaps
    assert not review.changed_tokens and not review.review_required
    assert review_evidence(data, make(renamed), make(changed)).changed_tokens == {'spirit'}


@pytest.mark.parametrize('supply', ['result', 'selection'])
def test_review_reports_a_missing_supplier_and_its_dependents(supply):
    from dataclasses import replace

    from pipeline.transforms.strategy.tests import test_schedule_transfer as schedule

    if supply == 'result':
        data = card_input(card('Delay', 'Instant', schedule.TEXT))
        before = packet(schedule.CAST, schedule.LATER)
        exile = dict(schedule.EXILE, result_id='away')
        entry = dict(schedule.RETURN, subject=ref('away'))
        after = packet(dict(schedule.CAST, effects=[exile]), dict(schedule.LATER, effects=[entry]))
        event = 'card-exiled'
    else:
        data = DATA
        before = after = packet(*actions())
        event = 'spell-countered'

    review = review_evidence(data, before, after)
    assert not review.before.gaps and not review.after.gaps and not review.review_required
    edges = [edge for edge in review.after.abilities if not edge.output or edge.output.event != event]
    partial = replace(review, after=replace(review.after, abilities=edges))
    lost = [edge.output.event for edge in partial.lost_abilities if edge.output]
    assert lost == ([event, schedule.ENTER] if supply == 'result' else [event, 'draw-a-card', 'draw-a-card'])
    assert not review.review_required
