"""Pending batches are checked against compiled operations, including shared consequences."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    BASE,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE, force

VIZIER = (
    'If one or more -1/-1 counters would be put on a creature you control, '
    'that many -1/-1 counters minus one are put on it instead.'
)
OBJECTS = "Counters can't be put on artifacts, creatures, enchantments, or lands."
PLAYERS = "Players can't get counters."
BATCH = trigger('counter-placed', fragment='t:creature', guards=[guard('event.counter_kind == "-1/-1"')])['match']
MINUS = {'kind': 'adjust', 'delta': -1}
BAN = {'kind': 'prohibit'}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def static(clause, match, disposition, *, line=1) -> dict:
    claim = {'kind': 'pending', 'match': match, 'clause': clause, 'disposition': disposition}
    return dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=claim)], line=line)


def modifier(name, clause, match, disposition):
    return card(name, 'Enchantment', clause), packet(static(clause, match, disposition))


def prohibitions():
    subject = trigger(
        'counter-placed', actor='either', fragment='(t:artifact or t:creature or t:enchantment or t:land)'
    )
    player = trigger('counter-placed', actor='either', subject='player')
    return card('Solemnity', 'Enchantment', PLAYERS + '\n' + OBJECTS), archived_packet(
        static(PLAYERS, player['match'], BAN), static(OBJECTS, subject['match'], BAN, line=2)
    )


def placement(*extras, quantity=None, kind='-1/-1', subject=None):
    # A variable batch stands in for a placement effect. Its amount comes from the proposal.
    source = card('Place', 'Sorcery', f'Put X {kind} counters on each permanent.')
    effect = dict(
        RESULT,
        event='counter-placed',
        subject=subject or dict(OBJ, zone='battlefield', controller='either'),
        counter_kind=kind,
        quantity=quantity,
        placer=None,
    )
    graph = deck(
        (source, packet(dict(SPELL, effects=[effect]))),
        modifier('Vizier', VIZIER, BATCH, MINUS),
        prohibitions(),
        *extras,
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    return graph, edge


def proposed(n, *, body: str | None = 'Creature', **changes):
    facts = {'object': 'body', 'actor': 'you', 'counter_kind': '-1/-1', 'origin': 'battlefield', 'amount': n}
    return Observation('counter-placed', {**facts, **changes}, {'body': {'type_line': body}})


def test_prohibition_checks_the_proposal_even_when_a_change_would_reduce_it_to_zero():
    graph, edge = placement(watcher('counter-placed'))
    vizier, players, permanents = graph.modifiers
    assert all(m.output is None and m.trigger is None for m in graph.modifiers)
    attempted = proposed(1)
    assert graph.matches_replacement(players, edge, attempted) is False
    unchanged = graph.replace_pending(edge, attempted, [])
    assert unchanged.status == 'unchanged' and unchanged.observed and unchanged.observed.facts['amount'] == 1
    paid = graph.replace_pending(edge, attempted, [vizier])
    assert paid.producer is edge and paid.permitted is True and paid.observed is None
    assert paid.applied == (vizier.key,) and paid.status == 'modified'
    assert paid.proposed.facts['amount'] == 1 and paid.proposed.cause == edge.source_id
    (listener,) = graph.select(Selector(3, 'draw-a-card'))
    assert graph.matches_outcome(listener, paid) is False
    assert graph.matches_outcome(listener, unchanged) is True
    for changes in ([vizier, permanents], [permanents, vizier]):
        barred = graph.replace_pending(edge, attempted, changes)
        assert barred.status == 'prohibited' and barred.permitted is False and barred.observed is None
        assert barred.applied == (permanents.key,) and graph.matches_outcome(listener, barred) is False
    assert 'source' not in attempted.facts


def test_adjusts_once_per_batch_and_exposes_only_the_surviving_amount():
    listener = watcher('counter-placed', guards=[guard('event.amount == 2')])
    graph, edge = placement(listener)
    vizier, *_ = graph.modifiers
    attempted = proposed(3)
    adjusted = graph.replace_pending(edge, attempted, [vizier])
    assert adjusted.observed and adjusted.observed.cause == edge.source_id
    assert adjusted.observed.facts == {**adjusted.proposed.facts, 'amount': 2}
    (listen,) = graph.select(Selector(3, 'draw-a-card'))
    assert graph.matches_outcome(listen, adjusted) is True
    assert graph.matches_outcome(listen, graph.replace_pending(edge, attempted, [])) is False
    assert graph.replace_pending(edge, attempted, [vizier, vizier]).status == 'rejected'
    assert graph.replace_pending(edge, adjusted.observed, [vizier]).status == 'rejected'
    assert attempted.facts['amount'] == 3
    unknown = graph.replace_pending(edge, proposed(None), [vizier])
    assert unknown.permitted is True and unknown.status == 'unknown' and unknown.observed is None
    assert graph.matches_outcome(listen, unknown) is None


@pytest.mark.parametrize(
    ('body', 'eligible'),
    [('Planeswalker', False), ('Artifact Creature', True), ('Enchantment', True), ('Land', True), (None, None)],
)
def test_object_ban_never_targets_a_player_and_needs_type_evidence(body, eligible):
    graph, edge = placement()
    _, players, objects = graph.modifiers
    assert graph.matches_replacement(objects, edge, proposed(2, body=body)) is eligible
    assert graph.matches_replacement(players, edge, proposed(2, body=body)) is False


def suspended_creature():
    clause = 'Suspend 2—{G}'
    keyword = dict(BASE, keyword={'name': 'suspend', 'clause': clause, 'mana': None, 'land_type': None, 'value': None})
    return card('Waiting', 'Creature', clause), archived_packet(keywords=[keyword])


@pytest.mark.parametrize('scope,actor', [('a permanent', 'either'), ('a permanent you control', 'you')])
def test_permanent_multiplier_excludes_suspend_counters(scope, actor):
    clause = f'If one or more counters would be put on {scope}, twice that many counters are put on it instead.'
    match = trigger('counter-placed', actor=actor)['match']
    double = static(clause, match, {'kind': 'multiply', 'factor': 2})
    source = card('Place', 'Sorcery', 'Put two time counters on target permanent.')
    mark = dict(
        RESULT,
        event='counter-placed',
        subject=dict(OBJ, zone='battlefield', controller='either'),
        counter_kind='time',
        quantity=2,
        placer=None,
    )
    graph = deck(
        suspended_creature(),
        (source, archived_packet(dict(SPELL, effects=[mark]))),
        (card('Double', 'Enchantment', clause), archived_packet(double)),
    )
    assert not graph.gaps
    for position, zone, status, amount in [(1, 'battlefield', 'modified', 4), (0, 'exile', 'unchanged', 2)]:
        (edge,) = graph.select(Selector(position, 'counter-placed'))
        obj = 'body' if position else edge.object_id
        facts = {'object': obj, 'actor': 'you', 'origin': zone}
        pending = Observation('counter-placed', facts, {obj: dict(graph.cards[0], zone=zone)})
        result = graph.replace_pending(edge, pending, graph.modifiers)
        assert result.status == status and result.observed and result.observed.facts['amount'] == amount


@pytest.mark.parametrize('origin,expected', [(None, False), ('exile', True)])
def test_suspended_creature_only_fires_a_creature_listener_scoped_to_exile(origin, expected):
    graph = deck(suspended_creature(), watcher('counter-placed', actor='either', fragment='t:creature', origin=origin))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    (listen,) = graph.select(Selector(1, 'draw-a-card'))
    facts = {'object': edge.object_id, 'actor': 'you', 'origin': 'exile'}
    pending = Observation('counter-placed', facts, {edge.object_id: dict(graph.cards[0], zone='exile')})
    result = graph.replace_pending(edge, pending, [])
    assert result.observed and graph.matches_outcome(listen, result) is expected
    if origin is None:
        unknown = graph.replace_pending(edge, replace(pending, objects={edge.object_id: graph.cards[0]}), [])
        assert unknown.observed and graph.matches_outcome(listen, unknown) is None


def test_suspended_creature_gets_time_counters_unless_the_modifier_selects_cards_in_exile():
    source, doc = suspended_creature()
    selector = trigger('counter-placed', actor='either', fragment='t:creature', origin='exile')
    cards = modifier('Cards', "Counters can't be put on creature cards in exile.", selector['match'], BAN)
    graph = deck((source, doc), prohibitions(), cards)
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    _, permanents, exiled = graph.modifiers
    facts = {'object': edge.object_id, 'actor': 'you', 'origin': 'exile'}
    pending = Observation('counter-placed', facts, {edge.object_id: dict(source, zone='exile')})
    result = graph.replace_pending(edge, pending, [permanents])
    assert result.status == 'unchanged' and result.observed
    assert result.observed.producer_key == edge.key and result.observed.cause == edge.source_id
    assert result.observed.facts['counter_kind'] == 'time' and result.observed.facts['amount'] == 2
    assert graph.replace_pending(edge, pending, [exiled]).status == 'prohibited'
    wrong = replace(pending, facts=dict(facts, origin='hand'))
    assert graph.replace_pending(edge, wrong, [permanents]).status == 'rejected'


@pytest.mark.parametrize(
    ('zone', 'destination', 'expected'),
    [
        ('exile', None, False),
        ('hand', None, False),
        (None, 'graveyard', False),
        ('exile', 'battlefield', True),
        ('battlefield', None, True),
        (None, None, None),
    ],
)
def test_counter_modifier_checks_the_recipient_at_placement(zone, destination, expected):
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    graph, _ = placement()
    adjust, _, prohibit = graph.modifiers
    proposal = proposed(2, origin='exile', destination=destination, source='spell')
    objects = {'body': {'type_line': 'Creature'}, 'spell': {'zone': 'stack'}}
    if zone:
        objects['body']['zone'] = zone
    pending = replace(proposal, objects=objects)
    assert match_modifier(prohibit, pending) is expected
    assert match_modifier(adjust, pending) is expected


def test_player_ban_stays_on_the_player_and_blocks_the_named_resource_too():
    source = card('Gift', 'Sorcery', 'You get four energy counters.')
    mark = dict(RESULT, event='counter-placed', subject=ref('you'), quantity=4, placer=None, counter_kind='energy')
    graph = deck((source, packet(dict(SPELL, effects=[mark]))), prohibitions(), watcher('energy', subject='player'))
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    (listen,) = graph.select(Selector(2, 'draw-a-card'))
    player, objects = graph.modifiers
    pending = proposed(4, object='you', counter_kind='energy')
    assert graph.matches_replacement(objects, edge, pending) is False
    assert graph.matches_replacement(player, edge, pending) is True
    assert graph.matches_outcome(listen, graph.replace_pending(edge, pending, [])) is True
    assert graph.matches_outcome(listen, graph.replace_pending(edge, pending, [player])) is False


def test_invalid_or_missing_identity_is_not_an_unchanged_occurrence():
    graph, edge = placement(quantity=3)
    vizier, *_ = graph.modifiers
    for amount in (2, 0, True, 3.0, -1):
        assert graph.replace_pending(edge, proposed(amount), [vizier]).status == 'rejected'
    for wrong in (
        proposed(3, counter_kind='+1/+1'),
        proposed(3, source='wrong'),
        proposed(3, origin='exile'),
        replace(proposed(3), cause=vizier.source_id),
        replace(proposed(3), event='untap'),
    ):
        assert graph.matches_replacement(vizier, edge, wrong) is False
        assert graph.replace_pending(edge, wrong, [vizier]).status == 'rejected'
    for absent in (proposed(3, object=None), proposed(3, actor=None), proposed(3, body=None)):
        assert graph.matches_replacement(vizier, edge, absent) is None
        assert graph.replace_pending(edge, absent, [vizier]).status == 'unknown'
    for foreign, changes in ((replace(edge), [vizier]), (edge, [replace(vizier)])):
        with pytest.raises(ValueError, match='graph'):
            graph.replace_pending(foreign, proposed(3), changes)
    bound = graph.replace_pending(edge, proposed(None), [vizier])
    assert bound.observed and bound.observed.facts['amount'] == 2


def test_nonmatching_modifiers_do_nothing_and_distinct_ones_can_compose():
    clause = 'If one or more counters would be put on a permanent, twice that many counters are put on it instead.'
    second = modifier(
        'Double', clause, trigger('counter-placed', actor='either')['match'], {'kind': 'multiply', 'factor': 2}
    )
    graph, edge = placement(second)
    vizier, _, _, double = graph.modifiers
    for pending in (proposed(3, actor='opponent'), proposed(3, body='Artifact')):
        assert graph.replace_pending(edge, pending, [vizier]).status == 'unchanged'
    for order, amount in (([vizier, double], 4), ([double, vizier], 5)):
        result = graph.replace_pending(edge, proposed(3), order)
        assert result.observed and result.observed.facts['amount'] == amount
        assert result.applied == tuple(m.key for m in order)
    empty = graph.replace_pending(edge, proposed(1), [vizier, double])
    assert empty.observed is None and empty.applied == (vizier.key,)
    graph, edge = placement(kind='+1/+1')
    assert graph.replace_pending(edge, proposed(3, counter_kind='+1/+1'), graph.modifiers[:1]).status == 'unchanged'


def test_shared_graveyard_move_can_be_displaced_without_erasing_the_counter():
    clause = 'If a card would be put into a graveyard from anywhere, exile it instead.'
    result = dict(RESULT, event='card-exiled', subject=ref('trigger', 'subject'), optional=False)
    change = modifier(
        'Exile',
        clause,
        trigger('card-enters-graveyard', actor='either')['match'],
        {'kind': 'substitute', 'result': result},
    )
    source = card('Counter', 'Instant', FORCE.split('.')[0] + '.')
    graph = deck(
        (source, packet(dict(force(replacement=False), effects=force()['effects'][:1]))),
        change,
        watcher('card-exiled', actor='either'),
    )
    (move,) = graph.select(Selector(0, 'card-enters-graveyard'))
    (counter,) = graph.select(Selector(0, 'spell-countered'))
    (listener,) = graph.select(Selector(2, 'draw-a-card'))
    assert graph.derived_from(move) is counter
    pending = Observation(
        'card-enters-graveyard',
        {'actor': 'you', 'object': 'spell', 'origin': 'stack'},
        {'spell': {'type_line': 'Sorcery'}},
    )
    replaced = graph.replace_pending(move, pending, graph.modifiers)
    assert replaced.status == 'substituted' and replaced.observed and replaced.observed.event == 'card-exiled'
    assert replaced.observed.facts['object'] == 'spell' and replaced.observed.cause == counter.source_id
    assert graph.matches_outcome(listener, replaced) is True
    assert (
        graph.replace_pending(counter, replace(pending, event='spell-countered'), graph.modifiers).status == 'unchanged'
    )


def test_prohibition_is_not_limited_to_a_fixed_catalog_of_pending_events():
    line = "Players can't draw cards."
    graph = deck(
        (card('Draw', 'Sorcery', 'Draw a card.'), packet(dict(SPELL, effects=[DRAW]))),
        modifier('Bar', line, trigger('draw-a-card', subject='player', actor='either')['match'], BAN),
    )
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    observed = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {})
    assert graph.replace_pending(edge, observed, graph.modifiers).permitted is False


@pytest.mark.parametrize(
    ('event', 'disposition'),
    [
        ('untap', MINUS),
        ('counter-placed', {'kind': 'adjust', 'delta': 0}),
        ('counter-placed', {'kind': 'multiply', 'factor': 1}),
        ('counter-placed', {'kind': 'prevent', 'amount': None, 'result': None}),
        ('counter-placed', {'kind': 'prohibit', 'delta': 1}),
        ('damage-dealt', {'kind': 'prevent', 'amount': 0, 'result': None}),
        ('damage-dealt', {'kind': 'substitute', 'result': DRAW}),
        ('damage-dealt', {'kind': 'adjust', 'delta': True}),
    ],
)
def test_illegal_dispositions_are_rejected(event, disposition):
    port = trigger(event, **({'amount': None} if event == 'damage-dealt' else {}))['match']
    with pytest.raises(ValidationError):
        ev.ReplacementResult.model_validate(static(VIZIER, port, disposition)['effects'][0])


@pytest.mark.parametrize(
    ('match', 'claim', 'text'),
    [
        (BATCH, MINUS, 'Draw a card.'),
        (BATCH, {'kind': 'adjust', 'delta': 1}, VIZIER),
        (BATCH, {'kind': 'multiply', 'factor': 2}, VIZIER),
        (BATCH, BAN, VIZIER),
        (dict(BATCH, guards=[]), MINUS, VIZIER),
        (dict(BATCH, actor='either'), MINUS, VIZIER),
        (dict(BATCH, subject='player', fragment=''), BAN, OBJECTS),
    ],
)
def test_bad_static_claim_leaves_a_gap_and_preserves_an_independent_sibling(match, claim, text):
    source = card('Invalid', 'Enchantment', text + "\nPlayers can't get counters.")
    other = trigger('counter-placed', subject='player', actor='either')['match']
    graph = deck((source, packet(static(text, match, claim), static(PLAYERS, other, BAN, line=2))))
    assert graph.gaps and [(a.position, a.line) for a in graph.modifiers] == [(0, 2)]


@pytest.mark.parametrize('event', ['damage-dealt', 'combat-damage-dealt'])
def test_damage_qualification_preserves_dealer_controller_and_allows_either_recipient(event):
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    text = 'All damage is dealt as though its source had wither.'
    match = trigger(event, actor='either', **({'amount': None} if event == 'damage-dealt' else {}))['match']
    graph = deck(modifier('Condition', text, match, {'kind': 'as-wither'}))
    (mod,) = graph.modifiers
    for victim in ('player', 'creature'):
        assert match_modifier(mod, Observation(event, {'object': 'a', 'victim_type': victim}, {})) is True
    assert deck(modifier('Invalid', 'Damage is doubled.', match, {'kind': 'as-wither'})).gaps
    with pytest.raises(ValidationError):
        ev.ReplacementResult.model_validate(static(text, BATCH, {'kind': 'as-wither'})['effects'][0])


def test_damage_rule_uses_dealer_not_producing_ability():
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    text = 'If a source you control would deal damage to a creature, put that many -1/-1 counters on it instead.'
    match = trigger(
        'damage-dealt',
        actor='either',
        fragment='t:creature',
        amount=None,
        guards=[dict(guard('event.controller == "you"'), slot='source')],
    )['match']
    result = dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        counter_kind='-1/-1',
        quantity={'from': 'trigger', 'property': 'amount'},
        placer={'kind': 'player', 'player': 'you', 'guards': []},
        optional=False,
    )
    graph = deck(modifier('Substitution', text, match, {'kind': 'substitute', 'result': result}))
    (mod,) = graph.modifiers
    for controller, want in [('opponent', False), ('you', True), (None, None)]:
        facts = {
            'object': 'victim',
            'dealer': 'attacker',
            'source': 'ability',
            'controller': 'you',
            'dealer_controller': controller,
        }
        hit = Observation('damage-dealt', facts, {'victim': {'type_line': 'Creature'}})
        assert match_modifier(mod, hit) is want


def test_player_resource_uses_the_same_prohibition_on_either_view():
    mark = dict(RESULT, event='energy', subject=ref('you'))
    graph = deck(
        (card('Charge', 'Sorcery', 'You get an energy counter.'), packet(dict(SPELL, effects=[mark]))),
        prohibitions(),
        watcher('counter-placed', subject='player', guards=[guard('event.counter_kind == "energy"')]),
    )
    (source,) = graph.select(Selector(0, 'energy'))
    (listener,) = graph.select(Selector(2, 'draw-a-card'))
    for event in ('energy', 'counter-placed'):
        pending = Observation(event, {'object': 'you', 'actor': 'you', 'amount': 1}, {})
        assert graph.matches_outcome(listener, graph.replace_pending(source, pending, [])) is True
        assert graph.matches_replacement(graph.modifiers[0], source, pending) is True
        result = graph.replace_pending(source, pending, graph.modifiers)
        assert result.status == 'prohibited' and graph.matches_outcome(listener, result) is False


def test_legacy_and_pending_token_changes_share_binding_and_reach_the_entrant_listener():
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT

    clause = 'If one or more tokens would be created under your control, twice that many tokens are created instead.'
    match = trigger('token-created')['match']
    regular = modifier('Second', clause, match, {'kind': 'multiply', 'factor': 2})
    legacy = {'kind': 'multiply-tokens', 'factor': 2, 'match': match, 'clause': clause}
    original = packet(dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=legacy)]))
    creator = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    graph = deck(
        (card('Create', 'Sorcery', 'Create two 1/1 Spirit creature tokens.'), creator),
        (card('First', 'Enchantment', clause), original),
        regular,
        watcher('creature-enters-battlefield'),
    )
    (edge,) = graph.select(Selector(0, 'token-created'))
    (listener,) = graph.select(Selector(3, 'draw-a-card'))
    pending = Observation(
        'token-created', {'actor': 'you', 'object': 'new', 'token': True}, {'new': {'type_line': 'Creature — Spirit'}}
    )
    changed = graph.replace_pending(edge, pending, graph.modifiers)
    assert changed.observed and changed.observed.facts['amount'] == 8
    assert graph.matches_outcome(listener, changed) is True
    projected = graph.modified_creation(edge, pending, graph.modifiers)
    assert projected and projected.result.quantity == 8 and projected.applied == changed.applied
    wrong = replace(pending, producer_key=graph.modifiers[0].key)
    assert graph.matches_replacement(graph.modifiers[1], edge, wrong) is False


def test_derived_counter_match_excludes_the_wrong_receiving_role():
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    graph, _ = placement()
    _, player, permanent = graph.modifiers
    assert match_modifier(player, proposed(1)) is False
    assert match_modifier(permanent, proposed(1)) is True
    missing = Observation('counter-placed', {'amount': 1, 'actor': 'you'}, {})
    assert match_modifier(player, missing) is None


def test_missing_evidence_never_outvotes_a_verified_prohibition():
    line = "Counters can't be put on creatures."
    port = trigger('counter-placed', actor='either', fragment='t:creature', guards=[guard('event.goaded')])['match']
    with pytest.raises(ValidationError):
        modifier('Unknown field', line, dict(port, guards=[guard('event.missing')]), BAN)
    graph, edge = placement(modifier('Conditional', line, port, BAN))
    _, _, permanents, conditional = graph.modifiers
    assert graph.replace_pending(edge, proposed(1, goaded=True), [conditional]).permitted is False
    assert graph.replace_pending(edge, proposed(1, goaded=False), [conditional]).permitted is True
    assert graph.replace_pending(edge, proposed(1), [conditional]).permitted is None
    assert graph.replace_pending(edge, proposed(1), [conditional, permanents]).permitted is False
    assert graph.replace_pending(edge, proposed(1, quantity=2), []).status == 'rejected'


def test_zero_amount_never_activates_a_counter_modifier():
    graph, edge = placement()
    for change in graph.modifiers:
        assert graph.matches_replacement(change, edge, proposed(0)) is False
    result = graph.replace_pending(edge, proposed(0), graph.modifiers)
    assert not result.applied and result.observed is None


def test_printed_prohibition_cannot_be_reassigned_or_cover_an_unrelated_instruction():
    wrong = modifier('Wrong', PLAYERS, trigger('draw-a-card', actor='either', subject='player')['match'], BAN)
    graph = deck(wrong)
    assert graph.gaps and not graph.modifiers
    extra = modifier(
        'Extra', PLAYERS + ' Draw a card.', trigger('counter-placed', actor='either', subject='player')['match'], BAN
    )
    assert deck(extra).gaps


def test_quantity_source_cannot_be_replaced_by_a_guess():
    hit = dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        counter_kind='-1/-1',
        quantity={'from': 'trigger', 'property': 'amount'},
        placer=None,
    )
    from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER

    line = 'Whenever this creature is dealt damage, put that many -1/-1 counters on it.'
    entry = trigger('damage-dealt', subject='self', amount=None)
    graph = deck(
        (card('Suffer', 'Creature', line), packet(dict(TRIGGER, triggers=[entry], effects=[hit]))),
        modifier('Reduce', VIZIER, BATCH, MINUS),
    )
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    incoming = Observation(
        'damage-dealt',
        {'actor': 'you', 'object': '0', 'dealer': 'other', 'amount': 3},
        {'0': {'type_line': 'Creature'}},
        action=edge.source_id,
    )
    pending = Observation(
        'counter-placed', {'object': '0', 'actor': 'you', 'counter_kind': '-1/-1'}, incoming.objects, trigger=incoming
    )
    outcome = graph.replace_pending(edge, pending, graph.modifiers)
    assert outcome.observed and outcome.observed.facts['amount'] == 2
    assert outcome.observed.trigger is incoming
    wrong = replace(pending, facts={**pending.facts, 'amount': 4})
    assert graph.replace_pending(edge, wrong, graph.modifiers).status == 'rejected'
    assert graph.replace_pending(edge, replace(wrong, trigger=None), graph.modifiers).status == 'unknown'


@pytest.mark.parametrize('fragment', ['', 't:creature or t:planeswalker', 't:creature t:land'])
def test_cited_counter_selector_must_not_silently_widen_or_drop_a_type(fragment):
    changed = modifier('Broadened', VIZIER, dict(BATCH, fragment=fragment), MINUS)
    narrowed = modifier('Narrowed', OBJECTS, trigger('counter-placed', actor='either', fragment=fragment)['match'], BAN)
    graph = deck(changed, narrowed)
    assert not graph.modifiers and graph.incomplete == (0, 1)


def test_prevention_clause_requires_the_same_amount_and_one_linked_participant():
    line = 'Prevent the next 2 damage that would be dealt to you this turn.'
    match = trigger('damage-dealt', subject='player', amount=None)['match']
    change = {'kind': 'prevent', 'amount': 2, 'result': None}
    graph = deck(modifier('Shield', line, match, change))
    assert not graph.gaps and len(graph.modifiers) == 1
    for amount in (1, None):
        wrong = deck(modifier('Wrong', line, match, dict(change, amount=amount)))
        assert wrong.gaps and not wrong.modifiers
    placement_result = dict(
        RESULT,
        event='counter-placed',
        counter_kind='+1/+1',
        quantity={'from': 'trigger', 'property': 'amount'},
        subject=ref('trigger', 'recipient'),
        placer={'kind': 'player', 'player': 'you', 'guards': []},
        optional=False,
    )
    match = trigger('damage-dealt', subject='other', amount=None, fragment='t:creature')['match']
    for bad in ({'subject': ref('self')}, {'quantity': 1}, {'after': [ref('other', 'action')]}, {'placer': None}):
        invalid = dict(change, result={**placement_result, **bad})
        with pytest.raises(ValidationError):
            ev.ReplacementResult.model_validate(static(line, match, invalid)['effects'][0])


def test_same_source_cannot_swap_completed_or_bound_sibling_receipts():
    source = card('Twice', 'Sorcery', 'Draw a card. Draw a card.')
    graph = deck((source, packet(dict(SPELL, effects=[DRAW, DRAW]))), watcher('draw-a-card', subject='player'))
    a, b = graph.select(Selector(0, 'draw-a-card'))
    (listener,) = graph.select(Selector(1, 'draw-a-card'))
    assert a.source_id == b.source_id and a.key != b.key
    outcome = graph.replace_pending(a, Observation('draw-a-card', {'object': 'you', 'actor': 'you'}, {}), [])
    assert graph.matches_outcome(listener, outcome) is True
    assert graph.replace_pending(b, outcome.proposed, []).status == 'rejected'
    assert graph.matches_outcome(listener, replace(outcome, producer=b)) is False


def test_provider_examples_have_valid_dispositions_and_adjustments_exclude_zero():
    from jsonschema import Draft202012Validator

    schema = ev.PendingReplacement.model_json_schema()
    field = schema['properties']['disposition']
    check = Draft202012Validator({'$defs': schema['$defs'], **field})
    for example in field['examples']:
        check.validate(example)
    assert not check.is_valid({'kind': 'adjust', 'delta': 0})
    for bad in ({'kind': 'prevent', 'amount': 1}, {'kind': 'adjust', 'delta': -1, 'other': True}):
        assert not check.is_valid(bad)


def test_completed_receipts_cannot_change_the_proposal_or_reverse_a_displacement():
    graph, edge = placement()
    pending = proposed(3)
    unchanged = graph.replace_pending(edge, pending, [])
    assert unchanged.observed
    unchanged.observed.facts['amount'] = 2
    assert unchanged.proposed.facts['amount'] == pending.facts['amount'] == 3
    assert graph.replace_pending(edge, unchanged.observed, graph.modifiers).status == 'rejected'


def test_unknown_batch_cannot_turn_an_unrelated_listener_into_an_unknown_match():
    graph, edge = placement(watcher('card-exiled'))
    (listener,) = graph.select(Selector(3, 'draw-a-card'))
    result = graph.replace_pending(edge, proposed(None), graph.modifiers[:1])
    assert result.status == 'unknown'
    assert graph.matches_outcome(listener, result) is False


def test_combat_hits_match_general_damage_only_with_the_actual_combat_flag():
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    line = 'All damage is dealt as though its source had wither.'
    match = trigger('damage-dealt', actor='either', amount=None)['match']
    graph = deck(modifier('Damage', line, match, {'kind': 'as-wither'}))
    (rule,) = graph.modifiers
    hit = Observation('combat-damage-dealt', {'object': 'body', 'victim_type': 'creature', 'amount': 3}, {})
    assert match_modifier(rule, hit) is True
    assert match_modifier(rule, replace(hit, facts={**hit.facts, 'combat': False})) is False
    shield = 'Prevent all noncombat damage that would be dealt to creatures.'
    restricted = dict(match, guards=[guard('!event.combat')], fragment='t:creature')
    (noncombat,) = deck(
        modifier('Shield', shield, restricted, {'kind': 'prevent', 'amount': None, 'result': None})
    ).modifiers
    assert match_modifier(noncombat, hit) is False


def linked_counters(kind):
    return dict(
        RESULT,
        event='counter-placed',
        subject=ref('trigger', 'recipient'),
        counter_kind=kind,
        quantity={'from': 'trigger', 'property': 'amount'},
        optional=False,
        placer={'kind': 'player', 'player': 'you', 'guards': []},
    )


def test_prevention_of_damage_to_another_creature_excludes_the_holder():
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    text = (
        'If damage would be dealt to another creature you control, prevent that damage. '
        'Put a +1/+1 counter on that creature for each 1 damage prevented this way.'
    )
    disposition = {'kind': 'prevent', 'amount': None, 'result': linked_counters('+1/+1')}
    recipient = trigger('damage-dealt', actor='you', subject='other', amount=None, fragment='t:creature')['match']
    for bad in ({'subject': 'self'}, {'subject': 'any'}, {'actor': 'either'}, {'fragment': ''}):
        view = deck(modifier('Rejected', text, {**recipient, **bad}, disposition))
        assert view.gaps and not view.modifiers, bad
    graph = deck(modifier('Protector', text, recipient, disposition))
    assert not graph.gaps
    (rule,) = graph.modifiers
    for obj, expected in ((rule.object_id, False), ('other', True), (None, None)):
        hit = Observation(
            'damage-dealt',
            {'actor': 'you', 'object': obj, 'amount': 3, 'victim_type': 'creature'},
            {rule.object_id: {'type_line': 'Creature'}, 'other': {'type_line': 'Creature'}},
        )
        assert match_modifier(rule, hit) is expected


def test_noncombat_substitution_requires_independent_dealer_and_recipient_restrictions():
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    text = (
        'If a source you control would deal noncombat damage to a creature an opponent controls, '
        'put that many -1/-1 counters on that creature instead.'
    )
    disposition = {'kind': 'substitute', 'result': linked_counters('-1/-1')}
    dealer = dict(guard('event.controller == "you"'), slot='source')
    noncombat = guard('!event.combat')
    target = trigger('damage-dealt', actor='opponent', fragment='t:creature', amount=None, guards=[dealer, noncombat])[
        'match'
    ]
    for bad in (
        {'actor': 'either', 'guards': []},
        {'actor': 'either'},
        {'actor': 'you'},
        {'fragment': ''},
        {'fragment': 't:creature or t:land'},
        {'guards': [dealer]},
        {'guards': [noncombat]},
        {'guards': [dealer, guard('event.combat')]},
        {'guards': [guard('event.controller == "you"'), noncombat]},
        {'guards': [dict(guard('event.controller == "opponent"'), slot='source'), noncombat]},
    ):
        graph = deck(modifier('Rejected', text, {**target, **bad}, disposition))
        assert graph.gaps and not graph.modifiers, bad
    with pytest.raises(ValidationError):
        modifier('Rejected', text, dict(target, guards=[dealer, guard('event.combat == 0')]), disposition)
    graph = deck(modifier('Replacement', text, target, disposition))
    (rule,) = graph.modifiers
    assert not graph.gaps
    facts = {
        'dealer': 'dealer',
        'object': 'recipient',
        'actor': 'opponent',
        'dealer_controller': 'you',
        'victim_type': 'creature',
        'amount': 3,
        'combat': False,
    }
    for changes, expected in (
        ({}, True),
        ({'actor': 'you'}, False),
        ({'dealer_controller': 'opponent'}, False),
        ({'combat': True}, False),
        ({'combat': None}, None),
        ({'dealer_controller': None}, None),
    ):
        seen = Observation('damage-dealt', {**facts, **changes}, {'recipient': {'type_line': 'Creature'}})
        assert match_modifier(rule, seen) is expected


def test_forged_observed_sibling_is_rejected_even_when_its_source_and_amount_agree():
    graph = deck(
        (card('Twin', 'Sorcery', 'Draw a card. Draw a card.'), packet(dict(SPELL, effects=[DRAW, DRAW]))),
        watcher('draw-a-card', subject='player'),
    )
    first, second = graph.select(Selector(0, 'draw-a-card'))
    (listener,) = graph.select(Selector(1, 'draw-a-card'))
    supplied = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {})
    left, right = (graph.replace_pending(edge, supplied, []) for edge in (first, second))
    assert left.observed and right.observed and left.observed.cause == right.observed.cause
    assert left.observed.facts == right.observed.facts
    assert graph.matches_outcome(listener, left) is True and graph.matches_outcome(listener, right) is True
    for forged in (
        replace(left, observed=right.observed),
        replace(left, proposed=right.proposed),
        replace(left, producer=second),
        replace(left, observed=left.proposed),
        replace(left, observed=replace(left.observed, cause=listener.source_id)),
    ):
        assert graph.matches_outcome(listener, forged) is False


def test_a_counter_batch_cannot_apply_one_modifier_twice_by_replaying_its_key():
    """The quantity reducer is also used without a printed counter producer."""
    from pipeline.transforms.strategy.replacement_rules import apply_pending

    graph, edge = placement(modifier('Vizier of Remedies', VIZIER, BATCH, MINUS))
    first, _, _, second = graph.modifiers
    change = proposed(3)
    for ordered in ((first, second), (second, first)):
        result = apply_pending(None, change, ordered)
        assert result.observed and result.observed.facts['amount'] == 1
        assert result.applied == tuple(rule.key for rule in ordered)
    repeated = (first, replace(first))
    assert apply_pending(None, change, repeated).status == 'rejected'
    assert graph.replace_pending(edge, change, (first, first)).status == 'rejected'
    restored = apply_pending(None, change, [first])
    assert restored.observed and restored.observed.facts['amount'] == 2
