"""Ask the direct consumer the same reviewed questions across independent snapshots."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import inspect_card
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, RESULT, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_inline_choices import _alternatives
from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER
from pipeline.transforms.strategy.tests.test_restrictions import LIMIT, facts
from pipeline.transforms.strategy.tests.test_restrictions import activation as clock
from pipeline.transforms.strategy.tests.test_selected_face import flat
from pipeline.transforms.strategy.tests.test_trigger_links import (
    BODY,
    CLAUSE,
    RELIC,
    ROCK,
    activation,
    reaction,
    record,
)
from tools.whole_card_observation import Ref, absence, dependency, interaction, operation, restriction

DRAW = Ref('Riddlesmith', 'Riddlesmith', 1, 'draw-a-card')
DISCARD = replace(DRAW, event='discard')
EXILE = Ref('Relic', 'Relic', 1, 'card-exiled')
COUNTER = replace(EXILE, event='counter-placed', clause=CLAUSE, occurrence=2)


pytestmark = pytest.mark.usefixtures('direct')


@pytest.fixture
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def riddlesmith(name='offer'):
    source = card(
        'Riddlesmith',
        'Creature — Human Artificer',
        'Whenever you cast an artifact spell, you may draw a card. If you do, discard a card.',
    )
    discard = dict(
        RESULT,
        event='discard',
        quantity=1,
        optional=False,
        payment=name,
        subject=dict(OBJ, zone='hand', destination='graveyard', controller='you'),
        conditions=['If you do'],
    )
    effects = [dict(DRAW_OFFER, result_id=name), discard]
    action = dict(TRIGGER, triggers=[trigger('spell-cast', fragment='t:artifact')], effects=effects)
    return inspect_card(source, record(source, packet(action)), set(load_assets().events))


@pytest.mark.parametrize('name', ['offer', 'renamed'])
def test_payment_is_required_but_success_of_the_draw_is_not(name):
    graph = riddlesmith(name)
    assert dependency(graph, DISCARD, DRAW, role='payment').status == 'compatible'
    assert dependency(graph, DISCARD, DRAW, role='after').status == 'incompatible'
    assert dependency(graph, DISCARD, DRAW, required=False).status == 'incompatible'
    assert dependency(graph, DISCARD, DRAW, role='after', required=False).status == 'compatible'
    draw, discard = graph.abilities
    assert dependency(replace(graph, abilities=(discard,)), DISCARD, DRAW, required=False).status == 'missing'
    broken = replace(graph, abilities=(draw, replace(discard, choice_from='lost')))
    assert dependency(broken, DISCARD, DRAW, required=False).status == 'unknown'
    assert dependency(replace(graph, abilities=(discard, draw)), DISCARD, DRAW).status == 'compatible'


def test_only_an_independent_intact_anchor_can_prove_absence():
    graph = riddlesmith()
    query = replace(DRAW, event='lifegain')
    assert absence(graph, query, required=(DISCARD,)).status == 'absent'
    assert absence(graph, DRAW, required=(DISCARD,)).status == 'compatible'
    for anchors in ((), (query,), (replace(DRAW, event='untap'),)):
        assert absence(graph, query, required=anchors).status == 'missing'
    _, discard = graph.abilities
    broken = replace(graph, abilities=(discard,))
    assert absence(broken, query, required=(DISCARD,)).status == 'unknown'
    assert absence(graph, query, required=(DISCARD,)).status == 'absent'


def inspector(name):
    source = card(name, 'Creature', 'When this creature enters, investigate.')
    clue = dict(MAKE, definition=None, rule='clue', quantity=1)
    return source, packet(
        dict(TRIGGER, triggers=[trigger('creature-enters-battlefield', subject='self')], effects=[clue])
    )


@pytest.mark.parametrize('reverse', [False, True])
def test_identical_clue_prices_follow_their_actual_holder(reverse):
    first, second = 'Thraben Inspector', 'Novice Inspector'
    pairs = (inspector(first), inspector(second))
    graph = deck(*reversed(pairs)) if reverse else deck(*pairs)
    maker = Ref(first, first, 1, 'token-created')
    other = Ref(second, second, 1, 'token-created')
    draw = replace(maker, event='draw-a-card', holder=maker)
    cost = replace(draw, event='permanent-sacrificed')
    decoy = replace(other, event=cost.event, holder=other)
    assert operation(graph, draw).status == 'compatible'
    assert operation(graph, replace(draw, holder=other)).status == 'missing'
    assert dependency(graph, draw, cost, role='price').status == 'compatible'
    assert dependency(graph, draw, decoy, role='price').status == 'incompatible'
    assert dependency(graph, draw, decoy, role='price', required=False).status == 'compatible'
    (edge,) = operation(graph, draw).operations
    (wrong,) = operation(graph, decoy).operations
    assert edge.cost == wrong.cost and edge.payment_id != wrong.payment_id
    crossed = replace(edge, payment_id=wrong.payment_id)
    broken = replace(graph, abilities=tuple(crossed if a is edge else a for a in graph.abilities))
    assert dependency(broken, draw, cost, role='price').status == 'incompatible'
    assert dependency(broken, draw, decoy, role='price', required=False).status == 'incompatible'
    assert operation(broken, maker).status == 'compatible'
    assert dependency(graph, draw, cost, role='price').status == 'compatible'


def test_granted_action_needs_the_reviewed_issuer_and_clause():
    source, issuer, use, tokens = chapter(token=True)
    graph = deck((source, packet(issuer, use, tokens=tokens)))
    grant = Ref('Chronicle', 'Chronicle', 1, 'ability-granted')
    make = replace(grant, event='token-created', grant=grant, clause=use['source_clause'], occurrence=2)
    assert operation(graph, make).status == 'compatible'
    assert operation(graph, replace(make, grant=replace(grant, event='became-tapped'))).status == 'missing'
    assert operation(graph, replace(make, clause='Another ability')).status == 'missing'
    assert operation(graph, replace(make, occurrence=1)).status == 'missing'


def test_native_supply_needs_the_right_face_and_fresh_source():
    source = flat()
    saved = record(source, packet(unsupported=[{'line': n, 'reason': 'unverified'} for n in (1, 3, 4)], ignored=[2]))
    events = set(load_assets().events)
    query = Ref('adventure-id', 'Foul Rebirth', 0, 'spell-cast')
    graph = inspect_card(source, saved, events)
    assert operation(graph, query).status == 'compatible'
    assert operation(graph, replace(query, face='Promise of Aclazotz')).status == 'missing'
    assert operation(graph, replace(query, line=4, event='token-created')).status == 'unsupported'
    for rec in (None, saved.model_copy(update={'fingerprint': 'stale'})):
        assert operation(inspect_card(source, rec, events), query).status == 'missing'
    assert (
        operation(deck(inspector('Copy'), inspector('Copy')), Ref('Copy', 'Copy', 1, 'token-created')).status
        == 'invalid'
    )


def test_assignment_and_replayed_path_have_distinct_negative_evidence():
    graph = deck((ROCK, packet()), (RELIC, packet(activation(), reaction())), (BODY, packet()))
    assert dependency(graph, COUNTER, EXILE, role='trigger').status == 'compatible'
    for position, expected in [(2, 'compatible'), (0, 'incompatible'), (None, 'unknown')]:
        member = Member('target', 'object', position, zone='battlefield', controller='p')

        def check(edge, member=member):
            return graph.participants(edge, {'body': (member,)}, actor='p').possible

        assert restriction(graph, COUNTER, check).status == expected
    hit = interaction(graph, EXILE, COUNTER, participant=('Body', 'Body'))
    miss = interaction(graph, EXILE, COUNTER, participant=('Rock', 'Rock'))
    assert hit.status == 'compatible' and miss.status == 'incompatible'
    assert hit.receipt and miss.receipt
    (path,) = hit.receipt.witnesses
    assert path in graph.traverse().paths and path.source is operation(graph, EXILE).operations[0]
    assert miss.receipt.excluded and all(p.position == 0 for p in miss.receipt.excluded)
    with pytest.raises(ValueError):
        replace(miss.receipt, excluded=hit.receipt.witnesses).verify()
    assert interaction(graph, EXILE, COUNTER, participant=('Lost', 'Lost')).status == 'missing'


def test_conditional_path_cannot_answer_a_situation_with_missing_facts():
    graph = clock(LIMIT)
    draw = Ref('Clock', 'Clock', 1, 'draw-a-card')
    listener = Ref('Listener', 'Listener', 1, 'draw-a-card')
    route = interaction(graph, draw, listener, participant='you')
    assert route.status == 'conditional' and route.receipt and route.receipt.witnesses[0].conditions
    for empty, expected in [(True, 'compatible'), (False, 'incompatible'), (None, 'unknown')]:

        def check(edge, empty=empty):
            supplied = facts(edge, priority='p', turn_player='p', main_phase=True, empty_stack=empty)
            return graph.check_restrictions(edge, supplied).possible

        assert restriction(graph, draw, check).status == expected


def test_no_negative_credit_for_a_misspelled_role_or_unresolved_supplier():
    graph = riddlesmith()
    assert dependency(graph, DISCARD, DRAW, role='paymant', required=False).status == 'invalid'
    draw, discard = graph.abilities
    broken = replace(graph, abilities=(draw, replace(discard, choice_from='lost')))
    assert dependency(broken, DISCARD, DRAW, role='payment', required=False).status == 'unknown'


def test_a_stale_activation_port_cannot_outlive_its_owner():
    graph = clock(LIMIT)
    activated = Ref('Clock', 'Clock', 1, 'ability-activated')
    assert operation(graph, activated).status == 'compatible'
    removed = replace(graph, abilities=tuple(a for a in graph.abilities if a.card != 'Clock'))
    assert operation(removed, activated).status == 'missing'


def test_a_duplicate_anchor_cannot_witness_two_obligations():
    graph = riddlesmith()
    anchors = (DRAW, replace(DRAW, actor='you'))
    assert absence(graph, replace(DRAW, event='lifegain'), required=anchors).status == 'invalid'


def test_activation_does_not_attest_to_the_wrong_assignment():
    graph = clock(LIMIT)
    draw = Ref('Clock', 'Clock', 1, 'draw-a-card')
    listener = Ref('Listener', 'Listener', 1, 'draw-a-card')
    (source,) = operation(graph, draw).operations
    detached = replace(graph, abilities=tuple(replace(a, conditions=()) if a is source else a for a in graph.abilities))
    assert interaction(detached, draw, listener, participant='you').status == 'invalid'


def test_local_mode_labels_cannot_identify_a_reviewed_choice():
    graph = _alternatives('food', 'treasure', modes=('two', 'one'))
    label = Ref('Supplier', 'Supplier', 1, 'token-created', mode='one')
    assert operation(graph, label).status == 'invalid'
    price = Ref('Supplier', 'Supplier', 1, 'permanent-sacrificed', holder=label)
    assert absence(graph, replace(price, event='lifegain'), required=(price,)).status == 'invalid'


def test_held_ports_and_anchors_do_not_answer_printed_questions():
    graph = deck(inspector('Inspector'))
    maker = Ref('Inspector', 'Inspector', 1, 'token-created')
    cost = replace(maker, event='permanent-sacrificed', holder=maker)
    draw = replace(maker, event='draw-a-card')
    life = replace(maker, event='lifegain')
    for event in ('draw-a-card', 'ability-activated'):
        printed = replace(draw, event=event)
        assert operation(graph, printed).status == 'missing'
        assert absence(graph, printed, required=(maker,)).status == 'absent'
        held = replace(printed, holder=maker)
        found = absence(graph, held, required=(cost,))
        assert found.status == 'compatible'
        assert found.operations[0] is operation(graph, held).operations[0]
    assert absence(graph, life, required=(cost,)).status == 'missing'
    assert absence(graph, replace(life, holder=maker), required=(cost,)).status == 'absent'


def test_granted_results_cannot_answer_or_anchor_ungranted_questions():
    source, issuer, use, tokens = chapter(token=True)
    graph = deck((source, packet(issuer, use, tokens=tokens)))
    issuer_ref = Ref('Chronicle', 'Chronicle', 1, 'ability-granted')
    token = replace(issuer_ref, event='token-created')
    price = replace(issuer_ref, event='became-tapped', grant=issuer_ref)
    assert absence(graph, token, required=(issuer_ref,)).status == 'absent'
    assert absence(graph, replace(token, event='lifegain'), required=(price,)).status == 'missing'
    assert absence(graph, replace(token, grant=issuer_ref), required=(price,)).status == 'compatible'
    any_grant = replace(token, grant='*')
    assert operation(graph, any_grant).status == 'compatible'
    assert absence(graph, any_grant, required=(issuer_ref,)).status == 'compatible'


def test_search_cannot_use_a_deleted_or_detached_supplier():
    graph = riddlesmith()
    (draw,) = operation(graph, DRAW).operations
    (discard,) = operation(graph, DISCARD).operations
    for abilities, expected in [((discard,), 'missing'), ((discard, replace(draw)), 'invalid')]:
        broken = replace(graph, abilities=abilities)
        assert absence(broken, DRAW, required=(DISCARD,)).status == expected
        assert operation(broken, DISCARD).operations[0] is discard
    restored = riddlesmith('restored')
    result = absence(restored, DRAW, required=(DISCARD,))
    assert result.status == 'compatible' and result.operations[0] is operation(restored, DRAW).operations[0]


def test_a_search_cannot_hide_an_ambiguous_primary_behind_one_supply():
    graph = riddlesmith()
    (draw,) = operation(graph, DRAW).operations
    duplicate = replace(draw, branch='duplicate')
    broken = replace(graph, abilities=(*graph.abilities, duplicate))
    assert operation(broken, DRAW).status == 'invalid'
    assert absence(broken, DRAW, required=(DISCARD,)).status == 'invalid'
    assert absence(graph, DRAW, required=(DISCARD,)).status == 'compatible'


def test_named_choices_keep_their_own_prices_and_results_through_renames_and_swaps():
    maker = Ref('Supplier', 'Supplier', 1, 'token-created', trigger='land-enters-battlefield')
    food, treasure = (replace(maker, rule=rule) for rule in ('food', 'treasure'))
    price = Ref('Supplier', 'Supplier', 1, 'permanent-sacrificed', holder=food)
    other = replace(price, holder=treasure)
    for names in [('one', 'two'), ('alpha', 'beta'), ('two', 'one'), ('one', 'two')]:
        graph = _alternatives('food', 'treasure', modes=names)
        assert not graph.gaps
        assert operation(graph, maker).status == 'invalid'
        for ref, fee, decoy, event in [(food, price, other, 'lifegain'), (treasure, other, price, 'mana-produced')]:
            created = operation(graph, ref)
            assert created.status == 'compatible'
            (owner,) = created.operations
            assert owner.rule == ref.rule
            outcome = replace(fee, event=event)
            result = dependency(graph, outcome, fee, role='price')
            assert result.status == 'compatible'
            effect, paid = result.operations
            assert effect.holder == paid.holder == owner.key
            assert dependency(graph, outcome, decoy, role='price').status == 'incompatible'
            found = absence(graph, outcome, required=(fee,))
            assert found.status == 'compatible' and found.operations[0] is effect
            assert absence(graph, outcome, required=(decoy,)).status == 'missing'
            assert absence(graph, replace(outcome, holder=decoy.holder), required=(decoy,)).status == 'absent'


def test_wildcards_are_explicit_and_keep_ambiguity_visible():
    graph = _alternatives('food', 'treasure')
    fee = Ref('Supplier', 'Supplier', 1, 'permanent-sacrificed', holder='*')
    life = replace(fee, event='lifegain')
    assert operation(graph, fee).status == 'invalid'
    assert operation(graph, life).status == 'compatible'
    assert absence(graph, fee, required=(life,)).status == 'invalid'
    assert absence(graph, life, required=(replace(fee, rule='food'),)).status == 'compatible'
    assert operation(graph, replace(life, holder=None, grant='*')).status == 'missing'


def test_a_present_result_can_cite_only_its_own_maker():
    graph = _alternatives('food', 'treasure')
    maker = Ref('Supplier', 'Supplier', 1, 'token-created', rule='food')
    other = replace(maker, rule='treasure')
    life = Ref('Supplier', 'Supplier', 1, 'lifegain', holder=maker)
    assert absence(graph, life, required=(maker,)).status == 'compatible'
    assert absence(graph, life, required=(other,)).status == 'missing'
    assert absence(graph, replace(life, event='mana-produced'), required=(maker,)).status == 'missing'


def test_repeated_and_detached_activation_ports_cannot_supply_a_search():
    graph = deck(inspector('Inspector'))
    maker = Ref('Inspector', 'Inspector', 1, 'token-created')
    draw = replace(maker, event='draw-a-card', holder=maker)
    activated = replace(draw, event='ability-activated')
    (owner,) = operation(graph, activated).operations
    removed = replace(graph, abilities=tuple(a for a in graph.abilities if a is not owner))
    assert absence(removed, activated, required=(draw,)).status == 'missing'
    duplicate = replace(graph, _ordinary=(*graph.supplies, *graph.secondary))
    assert operation(duplicate, activated).status == 'invalid'
    assert absence(duplicate, activated, required=(draw,)).status == 'invalid'
    assert absence(graph, activated, required=(draw,)).status == 'compatible'


def test_malformed_holder_or_grant_does_not_mean_printed():
    graph = riddlesmith()
    for bad in (replace(DRAW, holder='any'), replace(DRAW, grant='any')):
        assert operation(graph, bad).status == 'invalid'
        assert absence(graph, bad, required=(DISCARD,)).status == 'invalid'
