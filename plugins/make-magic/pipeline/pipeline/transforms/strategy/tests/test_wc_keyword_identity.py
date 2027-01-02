"""CR 702.49. A keyword belongs to one paid ability on one holder."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ninjutsu
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    BASE,
    DRAW,
    HASTE,
    OBJ,
    card,
    packet,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost

ORDINARY = 'Ninjutsu {1}{U}'
COMMAND = 'Commander ninjutsu {U}{B}'
MEMBERSHIP = 'event.keyword in ["ninjutsu", "commander-ninjutsu"]'
ENTRY = 'creature-enters-battlefield'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def printed(name='commander-ninjutsu', clause=COMMAND, *, text=None, extra=False):
    keyword = {'name': name, 'clause': clause, 'value': None, 'mana': None, 'land_type': None}
    source = card('Agent', 'Creature — Ninja', (text or clause) + ('\n{T}: Draw a card.' if extra else ''))
    sibling = [dict(ACT, line=2, cost=Cost(tap=True).model_dump(), effects=[DRAW])] if extra else []
    return source, packet(*sibling, keywords=[dict(BASE, keyword=keyword)])


def listener(condition=MEMBERSHIP, event='ability-activated'):
    return watcher(event, guards=[{'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': condition}])


@pytest.mark.parametrize(
    'name,clause,mana', [('ninjutsu', ORDINARY, '{1}{U}'), ('commander-ninjutsu', COMMAND, '{U}{B}')]
)
def test_only_the_matching_activation_qualifies_once(name, clause, mana):
    source = printed(name, clause, text=clause + ' (Reminder.)', extra=True)
    graph = deck(source, listener())
    assert not graph.gaps
    result = graph.traverse()
    [path] = result.paths
    assert path.source.keyword_rule == name and path.source.line == 1
    assert [p.source.line for p in result.unresolved] == [2]
    edges = [e for e in graph.abilities if e.source_id == path.source.source_id]
    assert {e.payment_id for e in edges} == {path.source.payment_id}
    assert {e.output.event for e in edges if e.output} == {
        'permanent-returned',
        'permanent-leaves-battlefield',
        'card-revealed',
        ENTRY,
    }
    assert all(e.cost == Cost(mana=mana, return_permanent='t:creature', return_count=1) for e in edges)
    assert {
        e.output.event: e.payment_component
        for e in edges
        if e.output and (e.payment_component or e.output.event == ENTRY)
    } == {
        'permanent-returned': 1,
        'card-revealed': 2,
        ENTRY: None,
    }
    [entry] = [e for e in edges if e.output and e.output.event == ENTRY]
    assert entry.tapped and entry.output and entry.output.subject == 'self' and entry.targets is False
    assert len(deck(source, listener(f'event.keyword == "{name}"')).traverse().paths) == 1
    assert not deck(source, listener(f'event.keyword != "{name}"')).traverse().paths
    assert not deck(source, listener(event=ENTRY)).traverse().paths
    for event in ('creature-attacks', 'spell-cast'):
        assert {p.source.line for p in deck(source, watcher(event)).traverse().paths} == {0}


@pytest.mark.parametrize(
    'name,clause,text',
    [
        ('ninjutsu', COMMAND, COMMAND),
        ('commander-ninjutsu', ORDINARY, ORDINARY),
        ('ninjutsu', ORDINARY, 'Ninjutsu {U}'),
        ('ninjutsu', ORDINARY, f'Flying ({ORDINARY})'),
        ('ninjutsu', ORDINARY, f'This creature has {ORDINARY}.'),
        ('ninjutsu', 'Ninjutsu {T}', 'Ninjutsu {T}'),
    ],
)
def test_unverified_keyword_cannot_activate_but_the_sibling_can(name, clause, text):
    graph = deck(printed(name, clause, text=text, extra=True), watcher('ability-activated'))
    assert graph.gaps
    assert [p.source.line for p in graph.traverse().paths] == [2]


def observations(edge, origin='command', mana='{U}{B}', kind='planeswalker'):
    common = {'actor': 'you', 'source': edge.object_id, 'activation_id': 'first'}
    holder = dict(common, object=edge.object_id, origin=origin)
    target = {
        'attack_target': 'B',
        'attack_target_kind': kind,
        'attacking': True,
        'blocked': False,
        'object_controller': 'you',
    }

    def observed(event, fields):
        return Observation(event, fields, {'C': {'type_line': 'Creature'}}, cause=edge.source_id)

    return {
        'activation': observed(
            'ability-activated',
            dict(
                holder, priority=True, mana_paid=mana, keyword=edge.keyword_rule, object_owner='you', grant_active=True
            ),
        ),
        'reveal': observed('card-revealed', dict(holder, revealed_until_leaves_stack=True)),
        'returned': observed(
            'permanent-returned',
            dict(
                common,
                **target,
                object='C',
                object_owner='Ben',
                origin='battlefield',
                destination='hand',
                destination_player='Ben',
                declared_blockers=0,
            ),
        ),
        'entry': observed(
            ENTRY, dict(holder, **target, destination='battlefield', tapped=True, declared=False, defender_present=True)
        ),
    }


def entrant(graph, position=0):
    [edge] = [e for e in graph.abilities if e.position == position and e.output and e.output.event == ENTRY]
    return edge


@pytest.mark.parametrize(
    'variant,clause,origin,price,kind',
    [
        ('ninjutsu', ORDINARY, 'hand', '{1}{U}', 'player'),
        ('commander-ninjutsu', COMMAND, 'hand', '{U}{B}', 'battle'),
        ('commander-ninjutsu', COMMAND, 'command', '{U}{B}', 'planeswalker'),
    ],
)
def test_payment_and_entry_retain_the_actual_holder_and_attacked_object(variant, clause, origin, price, kind):
    graph = deck(printed(variant, clause))
    edge = entrant(graph)
    events = observations(edge, origin, price, kind)
    proof = ninjutsu.evidence(graph, edge, **events)
    assert proof.activated is True and proof.returned_to == 'Ben'
    assert proof.entry.enters is True and proof.entry.attacking is True and proof.entry.defender == 'B'
    assert proof.entry.attacker == edge.object_id
    for zone in ['graveyard', 'battlefield'] + (['command'] if variant == 'ninjutsu' else []):
        assert ninjutsu.evidence(graph, edge, **observations(edge, zone, price)).activated is False


@pytest.mark.parametrize(
    'part,field,value,expected',
    [
        ('activation', 'actor', 'opponent', False),
        ('activation', 'object_owner', 'opponent', False),
        ('activation', 'priority', False, False),
        ('activation', 'source_controller', 'opponent', False),
        ('activation', 'token', True, False),
        ('activation', 'mana_ability', True, False),
        ('activation', 'blockers_declared', False, False),
        ('reveal', 'token', True, False),
        ('activation', 'keyword', 'ninjutsu', False),
        ('activation', 'mana_paid', '{U}', False),
        ('activation', 'mana_paid', None, None),
        ('activation', 'object', 'other', False),
        ('activation', 'activation_id', None, None),
        ('returned', 'amount', 2, False),
        ('returned', 'quantity', 2, False),
        ('returned', 'quantity', True, False),
        ('returned', 'owner', 'other', False),
        ('reveal', 'object_owner', 'opponent', False),
        ('reveal', 'owner', 'opponent', False),
        ('activation', 'owner', 'opponent', False),
        ('returned', 'blocked', True, False),
        ('returned', 'attacking', False, False),
        ('returned', 'declared_blockers', 1, False),
        ('returned', 'declared_blockers', None, None),
        ('returned', 'object_controller', 'opponent', False),
        ('returned', 'object_controller', None, None),
        ('returned', 'destination_player', 'you', False),
        ('returned', 'activation_id', 'second', False),
        ('returned', 'source', 'other', False),
        ('returned', 'object', '0', False),
        ('reveal', 'activation_id', 'second', False),
        ('reveal', 'object', 'other', False),
        ('reveal', 'origin', 'hand', False),
        ('reveal', 'revealed_until_leaves_stack', False, False),
    ],
)
def test_no_decoy_can_pay_for_another_activation(part, field, value, expected):
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    if value is None:
        del events[part].facts[field]
    else:
        events[part].facts[field] = value
    proof = ninjutsu.evidence(graph, edge, **events)
    assert proof.activated is expected and proof.entry.enters is expected
    assert proof.entry.attacking is expected


@pytest.mark.parametrize(
    'field,value,enters,attacking',
    [
        ('defender_present', False, True, False),
        ('attack_target', 'other', True, False),
        ('attack_target_kind', 'battle', True, False),
        ('declared', True, True, False),
        ('blocked', True, True, False),
        ('tapped', False, False, False),
        ('object_controller', 'opponent', False, False),
        ('object', 'other', False, False),
        ('token', True, False, False),
        ('cast', True, False, False),
        ('object_owner', 'opponent', False, False),
        ('attack_target_actor', 'you', True, False),
        ('activation_id', 'second', False, False),
    ],
)
def test_an_invalid_destination_never_redirects_the_entry(field, value, enters, attacking):
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    events['entry'].facts[field] = value
    proof = ninjutsu.evidence(graph, edge, **events)
    assert proof.activated is True and proof.entry.enters is enters and proof.entry.attacking is attacking
    assert proof.entry.defender is None
    del events['returned'].facts['attack_target']
    events['entry'] = observations(edge)['entry']
    missing = ninjutsu.evidence(graph, edge, **events)
    assert missing.activated and missing.entry.enters and missing.entry.attacking is None


def grant(text='Each creature card in your hand has ninjutsu {2}{U}{B}.', keyword='ninjutsu', **delta):
    recipient = dict(OBJ, zone='hand', fragment='t:creature', token=False, controller='you')
    result = dict(HASTE, subject=recipient, granted_keyword=keyword, until='while-source-applies') | delta
    return card('Instructor', 'Creature', text), packet(dict(ACTION, kind='static', modifies=None, effects=[result]))


def test_grant_is_scoped_to_one_activation_on_each_eligible_holder():
    others = [(card(name, kind), packet()) for name, kind in [('A', 'Creature'), ('B', 'Creature'), ('Land', 'Land')]]
    graph = deck(grant(), *others, listener())
    assert not graph.gaps
    assert sorted(p.source.position for p in graph.traverse().paths) == [1, 2]
    a, b = entrant(graph, 1), entrant(graph, 2)
    [giver] = [e for e in graph.abilities if e.output and e.output.event == 'ability-granted']
    assert a.granted_by == b.granted_by == giver.key and a.payment_id != b.payment_id
    assert a.keyword_rule == b.keyword_rule == 'ninjutsu'
    events = observations(a, 'hand', '{2}{U}{B}')
    assert ninjutsu.evidence(graph, a, **events).activated is True
    assert ninjutsu.evidence(graph, b, **events).activated is False
    events['activation'].facts['grant_active'] = False
    assert ninjutsu.evidence(graph, a, **events).activated is False
    for invalid in [
        grant(keyword='commander-ninjutsu'),
        grant(until='end-of-turn'),
        grant(optional=True),
        grant('Each creature card in your hand has ninjutsu.'),
        grant('Each creature card in your hand has ninjutsu {T}.'),
    ]:
        assert not deck(invalid, *others, listener()).traverse().paths


def test_source_receipt_must_be_admitted_and_match_each_payment():
    graph = deck(printed(), (card('Other', 'Creature'), packet()))
    edge = entrant(graph)
    events = observations(edge)
    events['returned'].cause = edge.source_id._replace(occurrence=2)
    assert ninjutsu.evidence(graph, edge, **events).activated is False
    with pytest.raises(ValueError):
        ninjutsu.evidence(graph, replace(edge, position=1), **events)


def test_maker_keyword_is_unknown_on_the_created_tokens_activation():
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, TOKEN, TRIGGER, trigger

    source, doc = printed()
    source['oracle_text'] += '\nWhen this creature enters, create a Clue token.'
    create = dict(MAKE, subject=dict(TOKEN, controller='you'), rule='clue', quantity=1, definition=None, result_id=None)
    action = dict(TRIGGER, line=2, triggers=[trigger(ENTRY, subject='self')], effects=[create])
    graph = deck((source, packet(action, keywords=doc.keywords)), listener())
    assert not graph.gaps
    result = graph.traverse()
    [payment] = [p for p in result.paths if p.event == 'ability-activated']
    [unknown] = [p for p in result.unresolved if p.event == 'ability-activated']
    assert payment.source.keyword_rule == 'commander-ninjutsu'
    assert unknown.source.holder and unknown.source.keyword_rule is None


@pytest.mark.parametrize('part', ['returned', 'reveal', 'entry'])
def test_a_different_producer_cannot_supply_the_same_occurrence(part):
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    events[part].producer_key = (0, 1, 'foreign')
    result = ninjutsu.evidence(graph, edge, **events)
    assert result.activated is (part == 'entry') and result.entry.enters is False


def test_combat_occurrence_is_independent_of_the_activation_and_cannot_be_swapped():
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    events['returned'].facts['occurrence'] = 'combat-A'
    events['entry'].facts['occurrence'] = 'combat-B'
    result = ninjutsu.evidence(graph, edge, **events)
    assert result.activated and result.entry.enters and result.entry.attacking is False
    events['entry'].facts['occurrence'] = 'combat-A'
    assignment = ninjutsu.evidence(graph, edge, **events).entry
    assert assignment.attacking is True and assignment.combat == 'combat-A'


def test_two_independent_grants_cannot_swap_a_payment_even_at_the_same_price():
    one = grant()
    two = card('Tutor', 'Creature', one[0]['oracle_text']), one[1]
    graph = deck(one, two, (card('Student', 'Creature'), packet()), listener())
    student = [e for e in graph.abilities if e.position == 2 and e.output and e.output.event == ENTRY]
    a, b = student
    assert a.granted_by != b.granted_by and a.source_id != b.source_id
    events = observations(a, 'hand', '{2}{U}{B}')
    events['reveal'].cause = b.source_id
    assert ninjutsu.evidence(graph, a, **events).activated is False
    events['reveal'].cause = a.source_id
    assert ninjutsu.evidence(graph, a, **events).activated is True


@pytest.mark.parametrize('price', ['', ' {T}'])
def test_unsupported_grant_keeps_its_declaration_and_independent_activation(price):
    source = grant(f'Each creature card in your hand has ninjutsu{price}.')
    graph = deck(source, printed(), listener())
    [issuer] = [e for e in graph.abilities if e.output and e.output.granted_keyword == 'ninjutsu']
    assert issuer.position == 0 and issuer.printed_result is not None
    assert [(g.position, g.reason, g.lines) for g in graph.gaps] == [(0, 'unsupported', (1,))]
    assert [p.source.keyword_rule for p in graph.traverse().paths] == ['commander-ninjutsu']


def test_a_grant_requires_its_actual_issuer_even_when_another_grant_survives():
    first = grant()
    second = card('Tutor', 'Creature', first[0]['oracle_text']), first[1]
    graph = deck(first, second, (card('Student', 'Creature'), packet()))
    a, b = [e for e in graph.abilities if e.position == 2 and e.output and e.output.event == ENTRY]
    without = replace(graph, abilities=tuple(e for e in graph.abilities if e.key != a.granted_by))
    for current, edge, expected in [(graph, a, True), (without, a, False), (without, b, True), (graph, a, True)]:
        events = observations(edge, 'hand', '{2}{U}{B}')
        assert ninjutsu.evidence(current, edge, **events).activated is expected


def pending_entry(graph, edge, events, parts=('returned', 'reveal')):
    components = {e.output.event: e for e in graph.payment_components if e.source_id == edge.source_id and e.output}
    for part in parts:
        receipt = events[part]
        receipt.producer_key = components[receipt.event].key
    events['entry'].producer_key = edge.key
    return graph.replace_pending(edge, events['entry'], (), payments=[events[part] for part in parts])


@pytest.mark.parametrize(
    'part,field,value,expected',
    [
        ('entry', 'cast', True, False),
        ('entry', 'tapped', False, False),
        ('entry', 'tapped', None, None),
        ('entry', 'object_owner', 'opponent', False),
        ('entry', 'token', True, False),
        ('entry', 'origin', 'hand', False),
        ('entry', 'activation_id', 'other', False),
        ('returned', 'activation_id', 'other', False),
        ('returned', 'activation_id', None, None),
        ('returned', 'declared_blockers', 1, False),
        ('returned', 'destination_player', 'other', False),
        ('returned', 'destination_player', None, None),
        ('returned', 'quantity', 2, False),
        ('reveal', 'object_owner', 'opponent', False),
        ('reveal', 'revealed_until_leaves_stack', False, False),
        ('reveal', 'origin', 'hand', False),
    ],
)
def test_pending_entry_requires_the_same_paid_return_and_reveal(part, field, value, expected):
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    if value is None:
        del events[part].facts[field]
    else:
        events[part].facts[field] = value
    assert ninjutsu.evidence(graph, edge, **events).entry.enters is expected
    outcome = pending_entry(graph, edge, events)
    assert outcome.observed is None and outcome.permitted is expected
    restored = pending_entry(graph, edge, observations(edge))
    assert restored.observed and restored.observed.completed


@pytest.mark.parametrize('zone,expected', [('hand', True), ('command', True), ('graveyard', False)])
def test_only_the_admitted_zones_release_a_pending_commander_entry(zone, expected):
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge, zone)
    assert ninjutsu.evidence(graph, edge, **events).entry.enters is expected
    result = pending_entry(graph, edge, events)
    assert result.permitted is expected
    assert bool(result.observed and result.observed.completed) is expected


@pytest.mark.parametrize('parts', [(), ('returned',), ('reveal',)])
def test_missing_payment_never_completes_the_entry(parts):
    graph = deck(printed())
    edge = entrant(graph)
    outcome = pending_entry(graph, edge, observations(edge), parts)
    assert outcome.observed is None and outcome.permitted is None


@pytest.mark.parametrize('choice', ['Front', 'Back'])
@pytest.mark.parametrize('front,back,expected', [('Creature', 'Land', [1]), ('Land', 'Creature', [])])
def test_hand_grant_checks_the_front_face_even_when_the_cast_choice_differs(choice, front, back, expected):
    faces = [
        {'name': 'Front', 'type_line': front, 'mana_cost': '{2}', 'cmc': 2, 'oracle_text': ''},
        {'name': 'Back', 'type_line': back, 'mana_cost': '', 'cmc': 0, 'oracle_text': ''},
    ]
    student = card('Front // Back', f'{front} // {back}', layout='modal_dfc', card_faces=faces, selected_face=choice)
    graph = deck(grant(), (student, packet()), listener())
    assert not graph.gaps
    assert [p.source.position for p in graph.traverse().paths] == expected


def test_hand_grant_checks_the_issuing_face_on_the_battlefield():
    source, doc = grant()
    faces = [
        {'name': 'Place', 'type_line': 'Land', 'oracle_text': '{T}: Draw a card.'},
        {'name': 'Teacher', 'type_line': 'Creature', 'oracle_text': source['oracle_text']},
    ]
    issuer = card('Place // Teacher', 'Land // Creature', layout='modal_dfc', card_faces=faces)
    both = packet(
        dict(ACT, line=1, cost=Cost(tap=True).model_dump(), effects=[DRAW]),
        doc.abilities[0].model_copy(update={'line': 2}),
    )
    for choice, expected in [('Teacher', [(1, 2)]), ('Place', []), ('Teacher', [(1, 2)])]:
        graph = deck((dict(issuer, selected_face=choice), both), (card('Student', 'Creature'), packet()), listener())
        assert not graph.gaps
        assert [(p.source.position, p.source.source_id.line) for p in graph.traverse().paths] == expected


def test_only_the_active_grant_can_release_its_pending_entry():
    graph = deck(grant(), (card('Student', 'Creature'), packet()))
    edge = entrant(graph, 1)
    without = replace(graph, abilities=tuple(e for e in graph.abilities if e.key != edge.granted_by))
    events = observations(edge, 'hand', '{2}{U}{B}')
    assert pending_entry(graph, edge, events).permitted is None
    events['entry'].facts['grant_active'] = True
    assert pending_entry(graph, edge, events).permitted is True
    assert pending_entry(without, edge, events).permitted is False
    events['entry'].facts['grant_active'] = False
    assert pending_entry(graph, edge, events).permitted is False


@pytest.mark.parametrize(
    'field,value', [('attack_target_actor', 'you'), ('attack_target', 'other'), ('declared', True)]
)
def test_pending_entry_cannot_publish_a_false_attack(field, value):
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    events['entry'].facts[field] = value
    proof = ninjutsu.evidence(graph, edge, **events)
    assert proof.entry.enters and proof.entry.attacking is False
    assert pending_entry(graph, edge, events).permitted is False
    lost = observations(edge)
    lost['entry'].facts.update(defender_present=False, attacking=False)
    outcome = pending_entry(graph, edge, lost)
    assert outcome.observed and outcome.observed.completed and outcome.observed.facts['attacking'] is False


def test_unknown_attack_destination_cannot_establish_a_pending_attack():
    graph = deck(printed())
    edge = entrant(graph)
    events = observations(edge)
    del events['returned'].facts['attack_target']
    assert pending_entry(graph, edge, events).permitted is None
    events['returned'].facts['attack_target'] = 'B'
    assert pending_entry(graph, edge, events).permitted is True


@pytest.mark.parametrize(
    'changes,expected',
    [
        ({'defender_present': True}, False),
        ({'defender_present': None}, None),
        ({'defender_present': False}, True),
        ({'defender_present': False, 'attack_target': 'other'}, False),
        ({'defender_present': False, 'attack_target_kind': 'battle'}, False),
        ({'defender_present': False, 'occurrence': 'other'}, False),
    ],
)
def test_pending_nonattacking_entry_requires_a_lost_defender(changes, expected):
    from pipeline.transforms.strategy.keyword_rules import KeywordUse
    from pipeline.transforms.strategy.tests.test_ability_compiler import archived_packet

    keyword = dict(BASE, keyword=KeywordUse(name='commander-ninjutsu', clause=COMMAND).model_dump())
    graph = deck((card('Agent', 'Creature — Ninja', COMMAND), archived_packet(keywords=[keyword])))
    edge = entrant(graph)
    events = observations(edge)
    events['returned'].facts['occurrence'] = 'combat'
    events['entry'].facts.update({'attacking': False, 'occurrence': 'combat'} | changes)
    outcome = pending_entry(graph, edge, events)
    assert outcome.permitted is expected
    assert bool(outcome.observed and outcome.observed.completed) is (expected is True)
