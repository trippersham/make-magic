"""Compare a cast's printed X with its stack value independently of its payment."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_x import Resolution
from pipeline.transforms.strategy.regulations import compatible_uses, may_begin_cast, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_action_permissions import BRISELA
from pipeline.transforms.strategy.tests.test_wc_cast_assessment import spending_ban
from pipeline.transforms.strategy.tests.test_wc_improvise_price import taps
from pipeline.transforms.strategy.tests.test_wc_modify_x import TEXT, native
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import multiplier, upgrade
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import ELIGIBLE, GRANT, cast, source

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct cast assessment')


def whir():
    keyword = dict(BASE, line=1, keyword={'name': 'improvise', 'clause': 'Improvise'})
    face = card('Whir of Invention', 'Instant', 'Improvise', mana_cost='{X}{U}{U}{U}') | {'cmc': 3}
    return face, packet(keywords=[keyword])


def pending(graph, position=0):
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    edge = native(graph, position)
    total = CastPaymentTotal('first', edge.object_id, 'Ada', 3)
    use = action_values(graph, edge, identity='first', actor='Ada', chosen_x=2, payment=total)
    return Observation(
        'spell-cast', {'actor': 'you', 'object': edge.object_id}, {}, cast_payment=total, announcement=use
    )


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_improvise_does_not_lower_the_proposed_spells_value():
    graph = deck(whir(), whir())
    event = pending(graph)
    a, b, *_ = taps(graph, event.cast_payment)
    units = (a, b, 'U', 'U', 'U')

    def pay(value, spell=event, **changes):
        action = cast(
            subject='0', actor='Ada', origin_player='Ada', origin='hand', permanent_spell=False, mana_value=value
        )
        return assess(graph, action.model_copy(update=changes), (), spell, units, timing=True)

    assert pay(5).permitted is True
    assert pay(3).paid is True and pay(3).route is False
    assert pay(5, permanent_spell=True).permitted is False
    assert pay(5, origin='exile').permitted is False
    assert pay(5, replace(event, announcement=None)).permitted is None
    assert pay(5, replace(event, cast_payment=None)).permitted is None
    other = pending(graph, position=1)
    assert pay(5, replace(event, announcement=other.announcement)).permitted is False
    assert pay(5).permitted is True


def test_repeated_printed_x_precedes_cost_changes_and_a_later_multiplier():
    face = card('Walking Ballista', 'Artifact Creature — Construct', mana_cost='{X}{X}') | {'cmc': 0.0}
    listener = card('Unbound Flourishing', 'Enchantment', TEXT), packet(upgrade(multiplier()))
    graph = deck((face, packet()), listener)
    edge = native(graph, 0)
    (rule,) = graph.provisions
    proof = Resolution(rule, edge, 'one', 'you')
    use = action_values(graph, edge, actor='you', identity='one', chosen_x=2, resolved=(proof,))
    event = Observation('spell-cast', {'actor': 'you', 'object': '0', 'cast_id': 'one'}, {}, announcement=use)
    assert use.effective_x == 4
    for value in (4, 0, 2, 3, 8, 4):
        action = cast(subject='0', actor='you', origin_player='you', origin='hand', mana_value=value)
        result = assess(graph, action, (), event, ('C',) * 3, timing=True, increase=1, reduction=2)
        assert result.paid is True
        assert result.permitted is (value == 4)
    assert graph.cards[0]['cmc'] == 0


def brisela():
    rule = dict(
        spending_ban(), clause=BRISELA, eligibility='opponent && mana_value <= 3', disposition={'kind': 'prohibit'}
    )
    ban_card = card('Brisela, Voice of Nightmares', 'Legendary Creature — Eldrazi Angel', BRISELA)
    return ban_card, packet(dict(STATIC, effects=[effect(regulate=rule)]))


def test_opposing_prohibition_reads_the_same_cast_even_when_value_is_omitted():
    graph = deck(whir(), brisela())
    action = cast(subject='0', actor='a', origin='hand', permanent_spell=False, mana_value=None)
    (ban,) = graph.regulations_for(action)

    def check(x, proposal=action, identity='one', actor='a'):
        edge = native(graph, 0)
        use = action_values(graph, edge, actor=actor, identity=identity, chosen_x=x)
        event = Observation('spell-cast', {'actor': 'you', 'object': '0', 'cast_id': 'one'}, {}, announcement=use)
        evidence = [ban.bind(graph, proposal, source(ban, controller='b', opponents=('a',)))]
        return assess(graph, action, evidence, event, ('U',) * (3 + (x or 0)), timing=True)

    assert check(1).permitted is True
    assert check(0).paid is True and check(0).route is False
    assert check(None).route is None
    assert check(1, identity='other').paid is False
    assert check(1, actor='other').paid is False
    with pytest.raises(ValueError, match='different proposed action'):
        check(1, proposal=action.model_copy())
    assert action.mana_value is None and check(1).permitted is True


def test_standalone_route_cannot_use_a_stale_value_for_a_known_choice():
    graph = deck(whir())
    for value in (3, 5, 3):
        proposed = cast(
            subject='0', actor='Ada', origin_player='Ada', origin='hand', permanent_spell=False, mana_value=value
        )
        assert resolve(graph, proposed, (), ordinary=True, chosen_x=2) is (value == 5)


@pytest.mark.parametrize(
    'x, value, expected',
    [(0, None, False), (1, None, True), (None, None, None), (0, 4, False), (1, 3, False), (1, 4, True)],
)
def test_ban_uses_the_same_announcement_alone_and_in_a_joint_check(x, value, expected):
    graph = deck(whir(), brisela())
    action = cast(subject='0', origin='hand', permanent_spell=False, mana_value=value)
    (ban,) = graph.regulations_for(action)
    proof = source(ban, controller='b', opponents=('a',))
    decision = ban.bind(graph, action, proof, chosen_x=x)
    assert decision.action is action
    assert decision.permits() is expected
    assert compatible_uses(graph, [decision]) is expected
    assert resolve(graph, action, [decision], ordinary=True, chosen_x=x) is expected
    assert action.mana_value is value and graph.cards[0]['cmc'] == 3


def test_choices_belong_to_one_action_even_when_the_proposals_are_equal():
    graph = deck(whir(), brisela())
    action = cast(subject='0', origin='hand', permanent_spell=False, mana_value=None)
    (ban,) = graph.regulations_for(action)
    proof = source(ban, controller='b', opponents=('a',))
    high = ban.bind(graph, action, proof, chosen_x=1)
    unknown = ban.bind(graph, action.model_copy(), proof)
    other = ban.bind(graph, action.model_copy(), proof, chosen_x=2)
    assert high.action == other.action and high.action is not other.action
    for pair in ([high, other], [other, high], [high, high]):
        assert compatible_uses(graph, pair) is True
    assert compatible_uses(graph, [high, unknown]) is None
    assert compatible_uses(graph, [high, ban.bind(graph, action, proof)]) is True
    conflicting = ban.bind(graph, action, proof, chosen_x=2)
    for pair in ([high, conflicting], [conflicting, high]):
        assert compatible_uses(graph, pair) is False
    assert resolve(graph, action, [high], ordinary=True, chosen_x=2) is False
    with pytest.raises(ValueError, match='different proposed action'):
        resolve(graph, action, [other], ordinary=True, chosen_x=2)
    assert compatible_uses(graph, [high]) is True


def ballista_and_lurrus(*others):
    rule = dict(
        spending_ban(),
        clause=GRANT,
        eligibility=ELIGIBLE,
        timing='actor == turn_player',
        disposition={'kind': 'allow-origin', 'origin': 'graveyard'},
        limit={'maximum': 1, 'scope': 'grant', 'reset': 'turn'},
    )
    issuer = card('Lurrus of the Dream-Den', 'Legendary Creature — Cat Nightmare', GRANT)
    ballista = card('Walking Ballista', 'Artifact Creature — Construct', mana_cost='{X}{X}') | {'cmc': 0.0}
    return deck((ballista, packet()), (issuer, packet(dict(STATIC, effects=[effect(regulate=rule)]))), *others)


def test_graveyard_grant_counts_each_printed_x_and_retains_the_original_limit():
    graph = ballista_and_lurrus()
    assert not graph.gaps
    action = cast(subject='0', mana_value=None)
    (grant,) = graph.regulations_for(action)
    proof = source(grant)
    for x, expected in ((1, True), (2, False), (None, None), (1, True)):
        decision = grant.bind(graph, action, proof, chosen_x=x)
        assert decision.action is action and decision.applicable is expected
        assert decision.permits(prior=0) is expected
        assert decision.permits(prior=1) is False
        assert compatible_uses(graph, [decision, decision]) is expected
        assert resolve(graph, action, [decision], ordinary=False, prior=[(decision, 0)]) is expected
        assert resolve(graph, action, [decision], ordinary=False, prior=[(decision, 1)]) is False
    second = grant.bind(graph, action.model_copy(), proof, chosen_x=0)
    assert compatible_uses(graph, [decision, second]) is False
    assert graph.cards[0]['cmc'] == 0 and action.mana_value is None


def test_the_choice_stays_with_its_exact_action_and_never_supplies_a_missing_cast_receipt():
    graph = deck(whir(), brisela())
    action = cast(subject='0', origin='hand', permanent_spell=False, mana_value=None)
    (ban,) = graph.regulations_for(action)
    proof = source(ban, controller='b', opponents=('a',))
    decision = ban.bind(graph, action, proof, chosen_x=1)
    event = Observation('spell-cast', {'actor': 'you', 'object': '0', 'cast_id': 'one'}, {})
    result = assess(graph, action, [decision], event, ('U',) * 4, timing=True)
    assert result.route is result.permitted is None
    assert resolve(graph, action, [decision], ordinary=True) is True
    with pytest.raises(ValueError, match='different proposed action'):
        replace(decision, action=action.model_copy())
    assert compatible_uses(graph, [decision]) is True


def test_missing_face_or_opponent_evidence_stays_unknown():
    graph = deck(whir(), brisela())
    action = cast(subject='0', origin='hand', permanent_spell=False, mana_value=None)
    (ban,) = graph.regulations_for(action)
    unknown = ban.bind(graph, action, source(ban, controller='b'), chosen_x=0)
    assert unknown.permits() is None and compatible_uses(graph, [unknown]) is None
    linked = action.model_copy(update={'subject': 'linked'})
    for x, expected in ((0, False), (1, True), (0, False)):
        decision = ban.bind(graph, linked, source(ban, controller='b', opponents=('a',)), chosen_x=x)
        assert decision.permits() is None
        assert compatible_uses(graph, [decision]) is None
        assert resolve(graph, linked, [decision], ordinary=True, subject_position=0) is expected
        assert decision.action is linked and linked.mana_value is None


def test_begin_cast_checks_uncommitted_choices_against_the_same_ban():
    might = card('Untamed Might', 'Instant', mana_cost='{X}{G}') | {'cmc': 1}
    ballista = card('Walking Ballista', 'Artifact Creature — Construct', mana_cost='{X}{X}') | {'cmc': 0}
    ritual = card('Desperate Ritual', 'Instant — Arcane', mana_cost='{1}{R}') | {'cmc': 2}
    graph = deck((might, packet()), whir(), (ballista, packet()), (ritual, packet()), brisela())
    assert not graph.gaps
    for pos, low, high in ((0, 2, 3), (1, 0, 1), (2, 1, 2)):
        action = cast(subject=str(pos), origin='hand', permanent_spell=pos == 2, mana_value=None)
        (ban,) = graph.regulations_for(action)
        decision = ban.bind(graph, action, source(ban, controller='b', opponents=('a',)))

        def begin(choices, free: bool | None = True, action=action, decision=decision):
            return may_begin_cast(graph, action, [decision], ordinary=True, possible_x=choices, unconstrained_x=free)

        assert begin((low, high)) is True
        assert resolve(graph, action, [decision], ordinary=True, chosen_x=low) is False
        assert begin((low,)) is None
        assert begin(()) is None
        assert begin((high,), None) is None
        assert begin((high,), False) is None
        assert begin((high,)) is True
        assert decision.action is action and action.mana_value is None
        assert resolve(graph, action, [decision], ordinary=True) is None

    fixed = cast(subject='3', origin='hand', mana_value=2, permanent_spell=False)
    (ban,) = graph.regulations_for(fixed)
    for active, expected in ((True, False), (False, True), (None, None), (True, False)):
        check = ban.bind(graph, fixed, source(ban, controller='b', opponents=('a',), active=active))
        assert may_begin_cast(graph, fixed, [check], ordinary=True) is expected
        with pytest.raises(ValueError, match='printed X'):
            may_begin_cast(graph, fixed, [check], ordinary=True, possible_x=[3], unconstrained_x=True)


def test_begin_cast_cannot_replace_an_announcement_or_borrow_a_policy():
    graph = deck(whir(), brisela())
    action = cast(subject='0', origin='hand', permanent_spell=False, mana_value=None)
    (ban,) = graph.regulations_for(action)
    facts = source(ban, controller='b', opponents=('a',))
    original = ban.bind(graph, action, facts)

    def begin(proposal=action, decisions=(original,), choices=(1,), **context):
        return may_begin_cast(
            graph, proposal, decisions, ordinary=True, possible_x=choices, unconstrained_x=True, **context
        )

    assert begin() is True
    with pytest.raises(ValueError, match='different proposed action'):
        begin(action.model_copy())
    with pytest.raises(ValueError, match='every relevant rule'):
        begin(decisions=())
    locked = action.model_copy(update={'mana_value': 4})
    with pytest.raises(ValueError, match='unannounced'):
        begin(locked, [ban.bind(graph, locked, facts)])
    with pytest.raises(ValueError, match='unannounced'):
        begin(decisions=[ban.bind(graph, action, facts, chosen_x=1)])
    for bad in (-1, True, 1.0):
        with pytest.raises(ValueError, match='nonnegative'):
            begin(choices=(1, bad))
    other = action.model_copy(update={'subject': 'unknown'})
    assert begin(other, [ban.bind(graph, other, facts)]) is None
    with pytest.raises(ValueError, match='different face'):
        begin(decisions=[replace(original, subject_position=1)])
    assert begin(timing=False) is False
    assert begin(timing=None) is None
    assert begin() is True


def test_begin_cast_requires_one_witness_for_the_grant_and_the_ban():
    graph = ballista_and_lurrus(brisela())
    action = cast(subject='0', mana_value=None)
    grant, ban = graph.regulations_for(action)
    use = grant.bind(graph, action, source(grant))

    def begin(active, count):
        other = source(ban, controller='b', opponents=('a',), active=active)
        return may_begin_cast(
            graph,
            action,
            [use, ban.bind(graph, action, other)],
            ordinary=False,
            possible_x=(1, 2),
            unconstrained_x=True,
            prior=[(use, count)],
        )

    # Lurrus allows X=1. Only X=2 clears Brisela. These are samples, not an exhaustive domain.
    assert begin(False, 0) is True
    assert begin(True, 0) is None
    assert begin(False, 1) is False
    assert begin(False, None) is None
    assert begin(False, 0) is True
