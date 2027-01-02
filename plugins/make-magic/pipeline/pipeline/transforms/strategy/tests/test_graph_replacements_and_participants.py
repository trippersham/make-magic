"""Check pending occurrences and proposed selections on the graph a consumer actually sees."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    DRAW,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE, force, guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def test_replaced_move_cannot_reappear_as_a_derived_port_or_trigger():
    counter = card('Change destination', 'Instant', FORCE)
    source = (card('Study', 'Sorcery'), packet())
    listener = watcher('card-enters-graveyard', actor='either')
    view = deck((counter, packet(force())), source, listener)
    assert not view.gaps
    (success,) = view.select(Selector(0, 'spell-countered'))
    (exile,) = view.select(Selector(0, 'card-exiled'))
    assert success in view.dependencies(exile)
    assert not view.select(Selector(0, 'card-enters-graveyard'))
    assert not any(p.source.position == 0 for p in view.traverse().paths)
    ordinary = deck((counter, packet(force(replacement=False))), source, listener)
    assert ordinary.select(Selector(0, 'card-enters-graveyard'))


def test_modifier_belongs_to_the_producers_occurrence_and_never_supplies_an_event():
    line = (
        'If one or more tokens would be created under your control, '
        'twice that many of those tokens are created instead.'
    )
    change = {'kind': 'multiply-tokens', 'match': trigger('token-created')['match'], 'factor': 2, 'clause': line}
    static = packet(dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=change)]))
    maker = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    view = deck(
        (card('First multiplier', 'Enchantment', line), static),
        (card('Second multiplier', 'Enchantment', line), static),
        (card('Make', 'Sorcery', 'Create two 1/1 Spirit creature tokens.'), maker),
        watcher('token-created'),
    )
    assert not view.gaps
    (creation,) = view.select(Selector(2, 'token-created'))
    assert all(not m.output and not m.trigger for m in view.modifiers)
    assert {p.source.position for p in view.traverse().paths} == {2}
    seen = Observation(
        'token-created',
        {'object': 'group', 'token': True, 'actor': 'you'},
        {'group': {'type_line': 'Creature — Spirit'}},
    )
    (left, right) = view.modifiers
    assert view.matches_replacement(left, creation, seen) is True
    with pytest.raises(ValueError, match='graph'):
        view.matches_replacement(left, replace(creation, position=1), seen)
    assert view.matches_replacement(left, creation, replace(seen, facts={'object': 'group', 'token': True})) is None
    assert view.matches_replacement(left, creation, replace(seen, facts=dict(seen.facts, actor='opponent'))) is False
    assert view.matches_replacement(left, creation, replace(seen, cause=right.source_id)) is False
    for wrong in ({'type_line': 'Token Artifact — Treasure'}, {'power': 2}, {'colors': ['R']}):
        altered = replace(seen, objects={'group': {**seen.objects['group'], **wrong}})
        assert view.matches_replacement(left, creation, altered) is False
    changed = view.modified_creation(creation, seen, [right, left])
    assert changed is not None
    assert changed.producer is creation and changed.result.quantity == 8
    assert changed.applied == (right.key, left.key) and creation.quantity == 2
    assert view.modified_creation(creation, seen, [right, right]) is None
    assert len(view.tokens) == 1


def test_exact_count_is_an_assignment_constraint_and_never_implies_targeting():
    amount = {'from': 'action', 'property': 'effective_x'}
    slot = named(count={'kind': 'exact', 'amount': amount})
    result = dict(RESULT, event='untap', subject=ref('chosen'))
    source = card('Many', 'Instant', 'Choose X creatures. Untap them.', mana_cost='{X}{U}') | {'cmc': 1}
    view = deck((source, packet(dict(SPELL, targets=[slot], effects=[result]))), (card('Body', 'Creature'), packet()))
    assert not view.gaps and not view.select(Selector(0, 'became-target'))
    (untap,) = view.select(Selector(0, 'untap'))
    members = {'chosen': (Member('a', 'object', position=1, zone='battlefield'),)}
    assert view.participants(untap, members).possible is None
    use = action_values(view, untap, identity='first', actor='you', chosen_x=1)
    other = action_values(view, untap, identity='second', actor='you', chosen_x=2)
    assert view.participants(untap, members, context=use.context()).possible is True
    assert view.participants(untap, members, context=other.context()).possible is False
    assert view.participants(untap, members, context=replace(use, resolved=None).context()).possible is None
    assert view.participants(untap, members, actor='opponent', context=use.context()).possible is None
    assert view.participants(untap, members, scalars={('action', 'effective_x'): 1}).possible is None
    assert view.participants(untap, members, context=use.context()).possible is True


def scute_pair():
    text = (
        'Whenever a land you control enters, create a 1/1 green Insect creature token. '
        'If you control six or more lands, create a token that is a copy of this creature instead.'
    )
    source = card('Scute', 'Creature — Insect', text)
    source.update(cmc=3, power='1', toughness='1', colors=['G'])
    insect = dict(SPIRIT, type_line='Creature — Insect', colors=['G'])
    ordinary = dict(MAKE, definition='insect', result_id='insect', quantity=1)
    copied = dict(MAKE, subject=ref('self'), rule='copy', definition=None, result_id='copy', quantity=1)
    clause = 'If you control six or more lands, create a token that is a copy of this creature instead.'
    change = dict(
        RESULT,
        guards=[guard('event.lands_controlled >= 6')],
        replace={
            'kind': 'local',
            'pending': ref('insect', 'action'),
            'consequence': 'result',
            'outcome': 'copy',
            'optional': False,
            'clause': clause,
        },
    )
    action = dict(TRIGGER, triggers=[trigger('land-enters-battlefield')], effects=[ordinary, copied, change])
    return source, packet(action, tokens=[{'definition': 'insect', 'token': insect}])


def test_scute_copy_retains_source_mana_value_in_real_graph():
    view = deck(scute_pair())
    assert not view.gaps
    by_maker = {token.maker: token for token in view.tokens}
    creations = view.select(Selector(0, 'token-created'))
    original = next(edge for edge in creations if edge.replacement and edge.replacement.role == 'original')
    copied = next(edge for edge in creations if edge.replacement and edge.replacement.role == 'replacement')
    assert by_maker[original.key].mana_value == 0
    assert by_maker[copied.key].mana_value == 3


def test_scute_copy_supplies_eligible_downstream_listener():
    view = deck(scute_pair(), watcher('creature-enters-battlefield', fragment='mv>=2'))
    walk = view.traverse()
    copies = [
        edge
        for edge in view.select(Selector(0, 'token-created'))
        if edge.replacement and edge.replacement.role == 'replacement'
    ]
    assert any(path.source in copies and path.target.position == 1 for path in walk.paths)


def test_attachment_preserves_two_chosen_roles_and_the_resolution_snapshot():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ

    text = 'Choose a creature you control. Attach any number of Equipment you control to it.'
    chosen = dict(OBJ, zone='battlefield', controller='you', snapshot='resolution')
    recipient = named(
        'recipient', count={'kind': 'if-possible', 'amount': 1}, eligible=dict(chosen, fragment='t:creature')
    )
    gear = named('gear', count={'kind': 'any'}, eligible=dict(chosen, fragment='t:equipment'))
    attach = dict(RESULT, event='permanent-attached', source=ref('gear'), recipient=ref('recipient'))
    view = deck((card('Outfit', 'Instant', text), packet(dict(SPELL, targets=[recipient, gear], effects=[attach]))))
    assert not view.gaps
    assert not view.select(Selector(0, 'became-target'))
    (edge,) = view.select(Selector(0, 'permanent-attached'))
    assert edge.output and edge.output.fragment == 't:creature'
    assert edge.output.snapshot == 'resolution'
    (guard,) = [g for g in edge.output.guards if g.slot == 'attachment']
    assert guard.snapshot == 'resolution' and guard.fragment == 't:equipment'
    facts = {'attachment': 'gear', 'attachment_controller': 'you'}
    snap = {'gear': {'type_line': 'Artifact — Equipment'}}
    assert guard.check(facts, snap) is None
    assert guard.check(facts, {}, snap) is True
    assert guard.check(facts, snap, {'gear': {'type_line': 'Land'}}) is False


def test_a_grouped_declaration_cannot_supply_a_single_token_controller():
    from pipeline.transforms.strategy.direct_participants import participants

    text = 'Target opponent creates two 1/1 Spirit creature tokens.'
    creator = {'kind': 'player', 'player': 'opponent', 'guards': []}
    make = dict(MAKE, subject=dict(TOKEN, controller=ref('chosen')))
    for group in (None, 'controller'):
        slot = named(eligible=creator, targeting=True, group_by=group)
        ability = packet(dict(SPELL, targets=[slot], effects=[make])).abilities[0]
        bound = participants(ability, text).model_dump(by_alias=True)['effects'][0]
        assert bound['subject']['controller'] == (ref('chosen') if group else 'opponent')


def test_unrelated_citation_cannot_supply_a_replacement():
    action = force()
    action['effects'][-1]['line'] = 2
    source = card('Change destination', 'Instant', FORCE + '\nDraw a card.')
    view = deck((source, packet(action, dict(SPELL, line=2, effects=[DRAW]))))
    assert view.select(Selector(0, 'draw-a-card', line=2))
    assert view.gaps


def test_disabled_replacement_cannot_supply_a_listener():
    source, document = scute_pair()
    payload = document.model_dump(mode='json')
    replacement = payload['abilities'][0]['effects'][-1]
    replacement['guards'][0].update(condition='event.lands_controlled >= 6 && 0 > 1', snapshot='objects')
    view = deck((source, type(document).model_validate(payload)), watcher('token-created'))
    creations = view.select(Selector(0, 'token-created'))
    by_role = {edge.replacement.role: edge for edge in creations if edge.replacement}
    observed = [p.source for p in view.traverse().paths if p.target.position == 1]
    assert by_role['original'] in observed
    assert by_role['replacement'] not in observed


@pytest.mark.parametrize('actor', ['opponent', 'either'])
def test_token_multiplier_cannot_ignore_printed_controller_restriction(actor):
    clause = (
        'If one or more tokens would be created under your control, '
        'twice that many of those tokens are created instead.'
    )
    match = trigger('token-created', actor=actor)['match']
    change = {'kind': 'multiply-tokens', 'match': match, 'factor': 2, 'clause': clause}
    static = packet(dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=change)]))
    view = deck((card('Multiplier', 'Enchantment', clause), static))
    assert view.gaps and not view.modifiers


def linked_copy(original='self', created='copy', **fields):
    source, doc = scute_pair()
    payload = doc.model_dump(mode='json', by_alias=True)
    effects = payload['abilities'][0]['effects']
    effects[1]['subject'] = dict(TOKEN, controller='you')
    effects.insert(2, dict(RESULT, event='creature-copied', original=ref(original), copy=ref(created), **fields))
    return deck((source, type(doc).model_validate(payload)), watcher('creature-enters-battlefield', fragment='mv>=2'))


def test_separate_copy_relationship_supplies_the_specific_created_token():
    view = linked_copy()
    assert not view.gaps
    (copied,) = view.select(Selector(0, 'creature-copied'))
    assert copied.output and copied.output.subject == 'self'
    assert len(view.tokens) == 2 and {t.mana_value for t in view.tokens} == {0, 3}
    assert any(p.target.position == 1 for p in view.traverse().paths)
    assert copied.replacement and copied.replacement.role == 'replacement'


@pytest.mark.parametrize('override', [{'original': 'different'}, {'created': 'insect'}, {'line': 2}])
def test_unwitnessed_or_cross_line_copy_does_not_create_a_self_copy(override):
    view = linked_copy(**override)
    assert view.gaps
    assert not any(t.mana_value == 3 for t in view.tokens)


@pytest.mark.parametrize('broken', [None, 'line', 'requires_displaced'])
def test_replacement_on_continuation_must_cite_that_same_operation(broken):
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_wc_pending_contract import document

    text = 'Return target creature card from your graveyard to your hand.'
    clause = (
        'Return that card from your graveyard to the battlefield instead '
        'if you have seven or more cards in your graveyard.'
    )
    line = 'Threshold — ' + clause
    slot = named(targeting=True, eligible=dict(OBJ, zone='graveyard', controller='you', fragment='t:creature'))
    move = dict(
        RESULT,
        line=1,
        result_id='to_hand',
        tapped=None,
        event='recursion-from-graveyard',
        subject=ref('chosen'),
        destination='hand',
    )
    other: dict = dict(move, line=2, result_id='to_play', destination='battlefield')
    if broken == 'requires_displaced':
        other['after'] = [ref('to_hand', 'action')]
    change = dict(
        RESULT,
        line=1 if broken == 'line' else 2,
        conditions=['if you have seven or more cards in your graveyard'],
        replace={
            'kind': 'local',
            'pending': ref('to_hand', 'action'),
            'outcome': 'to_play',
            'consequence': 'result',
            'optional': False,
            'clause': clause,
        },
    )
    doc = document(dict(SPELL, targets=[slot], effects=[move, other, change]))
    view = deck((card('Return', 'Sorcery', text + '\n' + line), doc))
    moves = view.select(Selector(0, 'recursion-from-graveyard'))
    if broken:
        assert view.gaps and not moves
        return
    assert not view.gaps
    assert {(e.output.destination, e.replacement.role) for e in moves if e.output and e.replacement} == {
        ('hand', 'original'),
        ('battlefield', 'replacement'),
    }


def test_other_than_trigger_uses_the_occurrence_identity():
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    chosen = dict(named(), distinct_from=['trigger'])
    doc = packet(
        dict(
            TRIGGER,
            triggers=[trigger('creature-attacks')],
            targets=[chosen],
            effects=[dict(RESULT, event='untap', subject=ref('chosen'))],
        )
    )
    view = deck(
        (card('Watch', 'Enchantment', 'Whenever a creature attacks, choose another creature. Untap it.'), doc),
        (card('Candidate', 'Creature'), packet()),
    )
    (untap,) = view.select(Selector(0, 'untap'))
    assert untap.output and any(g.condition == 'candidate.identity != trigger.identity' for g in untap.output.guards)
    assignment = {'chosen': (Member('one', 'object', 1, zone='battlefield'),)}
    for candidate, want in [('one', False), ('two', True), (None, None)]:
        ctx = PredicateContext({}, {}, trigger=PredicateContext({'object': candidate}, {}))
        assert view.participants(untap, assignment, context=ctx).possible is want


@pytest.mark.parametrize('legacy', [False, True])
def test_self_copy_survives_cold_admission_and_reload(tmp_path, legacy):
    from pipeline.transforms.strategy import machine_vocab
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.card_extraction import materialize_card_edges
    from pipeline.transforms.strategy.graph_observation import compile_graph
    from pipeline.transforms.strategy.tests.test_ability_compiler import live_reply

    source, doc = scute_pair()
    source['type_line'] = 'Creature — Plant'
    source['name'] = 'Sprout'

    class Author:
        calls = 0

        def generate(self, prompt, *, schema):
            self.calls += 1
            return live_reply(doc)

    author = Author()
    for step in range(2):
        records = materialize_card_edges([source], backend=author, model_id='offline', store_dir=tmp_path)
        record = records[source['oracle_id']]
        assert record.has_results
        edges, gaps = record.direct_evidence()
        assert not gaps
        assert {e.output.token_type for e in edges if e.output and e.output.event == 'token-created'} == {
            'Creature — Insect',
            'Creature — Plant',
        }
        graph = compile_graph([source], records, set(load_assets().events))
        assert {token.mana_value for token in graph.tokens} == {0, 3}
        assert not graph.gaps and author.calls == 1
        if step == 0:
            path = machine_vocab.card_record_path(tmp_path, source['oracle_id'])
            assert machine_vocab.read_card(path).source_type_line == source['type_line']
            if legacy:
                path.write_text(record.model_dump_json(by_alias=True, exclude={'source_type_line'}))


def test_self_copy_cannot_inherit_the_default_tokens_type_if_the_source_type_is_unknown():
    source, doc = scute_pair()
    source.pop('type_line')
    graph = deck((source, doc))
    assert graph.gaps
    assert not graph.select(Selector(0, 'token-created'))
