"""CR 702.116. An equipped attacker controls its own choices and delayed exile."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.myriad_rules import Choice, evidence
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, BASE, HASTE, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def keyword(name, clause, line):
    return dict(
        BASE, line=line, keyword={'name': name, 'clause': clause, 'value': None, 'mana': None, 'land_type': None}
    )


def gear(name='Mirror', ability='myriad', recipient: str | None = 'equipped'):
    source = card(name, 'Artifact — Equipment', f'Equipped creature has {ability}.\nEquip {{2}}')
    grant = dict(HASTE, subject=ref('self', via=recipient), granted_keyword=ability, until='while-source-applies')
    return source, packet(
        dict(ACTION, kind='static', moves_library=False, modifies=None, effects=[grant]),
        keywords=[keyword('equip', 'Equip {2}', 2)],
    )


def body(name='Courier', *, printed=False):
    source = card(name, 'Creature — Bird', 'Myriad' if printed else '', power='2', toughness='3', colors=['U'])
    source['cmc'] = 3
    return source, packet(keywords=[keyword('myriad', 'Myriad', 1)] if printed else [])


def attack(**changes):
    facts = {
        'object': '1',
        'actor': 'you',
        'object_controller': 'Ben',
        'declared': True,
        'occurrence': 'combat-a',
        'attack_target_kind': 'planeswalker',
        'attack_target': 'walker',
        'defending_player': 'Ada',
        'attachment': '0',
        'attached_to': '1',
        'attachment_controller': 'Ada',
    }
    return Observation(
        'creature-attacks',
        facts | changes,
        {
            '1': {'type_line': 'Creature — Bird', 'power': '5', 'counters': 3},
            'walker': {'type_line': 'Planeswalker', 'controller': 'Ada'},
        },
    )


def maker(graph, position=1, issuer=0):
    (grant,) = graph.select(Selector(issuer, 'ability-granted'))
    edges = graph.select(Selector(position, 'token-created', grant=grant.key, trigger='creature-attacks'))
    assert len(edges) == 1
    return edges[0]


def test_equipment_creates_one_conditional_route_per_creature_and_keeps_equip():
    graph = deck(
        gear(), body(), body('Other'), (card('Rock', 'Artifact'), packet()), watcher('creature-enters-battlefield')
    )
    assert not graph.gaps
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (equip,) = graph.select(Selector(0, 'permanent-attached'))
    assert equip.cost and equip.cost.mana == '{2}'
    assert {e.position for e in graph.abilities if e.granted_by == grant.key} == {1, 2}
    edge = maker(graph)
    (copy,) = graph.select(Selector(1, 'creature-copied', grant=grant.key))
    (exile,) = graph.select(Selector(1, 'card-exiled', kind='delayed', grant=grant.key))
    assert copy.source_id == edge.source_id and edge.evidence == grant.evidence
    assert exile.created_by == edge.key and not exile.trigger
    (token,) = [t for t in graph.tokens if t.maker == edge.key]
    assert token.tapped and token.original == 1 and token.mana_value == 3
    assert (token.name, token.power, token.toughness, token.colors) == ('Courier', 2, 3, ('U',))
    assert 'myriad' not in token.keywords
    assert not graph.select(Selector(1, 'creature-attacks', grant=grant.key))
    assert any(p.source is edge and p.target.position == 4 for p in graph.traverse().paths)


def test_an_attachment_at_declaration_only_supplies_its_actual_bearer():
    graph = deck(gear(), body(), body('Other'), gear('Second'))
    edge = maker(graph)
    for supplied, expected in [
        (attack(), True),
        (attack(attached_to='2'), False),
        (attack(attachment='3'), False),
        (attack(attached_to=None), None),
        (attack(declared=False), False),
        (attack(), True),
    ]:
        found = graph.combat_triggers(edge, [supplied, supplied])
        assert (len(found.triggers), len(found.unresolved)) == (int(expected is True), int(expected is None))
    assert not graph.combat_triggers(maker(graph, 2), [attack()]).triggers
    assert not graph.combat_triggers(maker(graph, issuer=3), [attack()]).triggers


def test_removing_the_grant_keeps_an_independent_printed_trigger():
    for ability, count in [('myriad', 2), ('haste', 1), ('myriad', 2)]:
        graph = deck(gear(ability=ability), body(printed=True))
        edges = graph.select(Selector(1, 'token-created'))
        assert len(edges) == count
        (native,) = [e for e in edges if not e.granted_by]
        assert graph.combat_triggers(native, [attack(attached_to=None)]).triggers
        assert graph.select(Selector(0, 'permanent-attached'))


def proposal(
    graph,
    *choices,
    edge=None,
    declaration=None,
    chooser: str | None = 'Ben',
    opponents: frozenset[str] | None = frozenset({'Ada', 'Cy', 'Di'}),
):
    return evidence(
        graph, edge or maker(graph), declaration or attack(), chooser=chooser, opponents=opponents, choices=choices
    )


def test_attacker_controls_the_trigger_after_detachment_and_selects_one_copy_per_opponent():
    graph = deck(gear(), body())
    edge = maker(graph)
    snapshot = {'plane': {'type_line': 'Planeswalker', 'controller': 'Cy'}, '0': {'attached_to': None}}
    declared = replace(attack(), resolution=snapshot)
    proof = proposal(graph, Choice('Cy', 'T', 'plane'), Choice('Di', 'U'), declaration=declared)
    assert proof.triggered is True and proof.possible is True
    assert (proof.controller, proof.defender) == ('Ben', 'Ada')
    assert [(o.facts['object'], o.facts['attack_target'], o.facts['attack_target_kind']) for o in proof.entries] == [
        ('T', 'plane', 'planeswalker'),
        ('U', 'Di', 'player'),
    ]
    for entry in proof.entries:
        token = entry.facts['object']
        assert entry.event == 'creature-enters-battlefield' and entry.producer_key == edge.key
        assert entry.facts['object_controller'] == 'Ben' and entry.facts['source'] == '1'
        assert entry.facts['tapped'] and entry.facts['attacking'] and entry.facts['declared'] is False
        assert entry.objects[token]['power'] == 2 and 'counters' not in entry.objects[token]
        assert not graph.combat_triggers(edge, [entry]).triggers
    assert proof.cleanup and proof.cleanup.created_by == edge.key


def test_separate_elections_and_rejections_leave_the_attack_intact():
    graph = deck(gear(), body())
    one = Choice('Cy', 'T')
    declared = replace(
        attack(),
        resolution={
            'battle': {'type_line': 'Battle', 'controller': 'Cy'},
            'plane': {'type_line': 'Planeswalker', 'controller': 'Di'},
        },
    )
    for choices, chooser, expected in [
        ((one,), 'Ben', True),
        ((one,), 'Ada', False),
        ((one,), None, None),
        ((Choice('Ada', 'T'),), 'Ben', False),
        ((Choice('Else', 'T'),), 'Ben', False),
        ((one, Choice('Cy', 'U')), 'Ben', False),
        ((one, Choice('Di', 'T')), 'Ben', False),
        ((Choice('Cy', '1'),), 'Ben', False),
        ((Choice('Cy', 'T', 'battle'),), 'Ben', False),
        ((Choice('Cy', 'T', 'plane'),), 'Ben', False),
        ((Choice('Cy', 'T', 'unknown'),), 'Ben', None),
        ((one,), 'Ben', True),
    ]:
        proof = proposal(graph, *choices, chooser=chooser, declaration=declared)
        assert proof.triggered is True and proof.possible is expected
        assert len(proof.entries) == int(expected is True)
        assert bool(proof.cleanup) == (expected is True)
    for opponents in (frozenset({'Ada'}), frozenset({'Ada', 'Cy'})):
        decline = proposal(graph, opponents=opponents)
        assert decline.possible and not decline.entries and not decline.cleanup
    assert proposal(graph, one, opponents=frozenset({'Ada'})).possible is False
    assert proposal(graph, one, opponents=None).possible is None


def test_cleanup_uses_the_maker_and_same_combat_and_only_surviving_members():
    graph = deck(gear(), body(), gear('Spare'))
    one = Choice('Cy', 'T')
    result = proposal(graph, one)
    (entry,) = result.entries
    other = maker(graph, issuer=2)
    for candidate, present, combat, step, expected in [
        (entry, True, 'combat-a', 'end-of-combat', True),
        (entry, False, 'combat-a', 'end-of-combat', False),
        (entry, None, 'combat-a', 'end-of-combat', None),
        (entry, True, 'combat-b', 'end-of-combat', False),
        (entry, True, 'combat-a', 'end-step', False),
        (replace(entry, facts=dict(entry.facts, object='1')), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, facts=dict(entry.facts, object='twin')), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, facts=dict(entry.facts, occurrence='other')), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, facts=dict(entry.facts, source='2')), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, cause=other.source_id), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, trigger=attack(occurrence='later')), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, producer_key=other.key), True, 'combat-a', 'end-of-combat', False),
        (replace(entry, producer_key=None), True, 'combat-a', 'end-of-combat', None),
        (entry, True, 'combat-a', 'end-of-combat', True),
    ]:
        assert result.cleanup
        assert result.exiles(candidate, present=present, combat=combat, step=step) is expected


def test_missing_actual_witnesses_cannot_be_replaced_by_another_holder_or_sibling():
    graph = deck(gear(), body(), gear('Second'))
    edge = maker(graph)
    one = Choice('Cy', 'T')
    for changes, expected in [
        ({'object': '0'}, False),
        ({'object_controller': None}, None),
        ({'attached_to': None}, None),
        ({'attachment': '2'}, False),
        ({'declared': None}, None),
        ({'declared': False}, False),
        ({'occurrence': None}, None),
        ({}, True),
    ]:
        proof = proposal(graph, one, declaration=attack(**changes))
        assert proof.triggered is expected and proof.possible is expected
    for lost in ('ability-granted', 'creature-copied', 'card-exiled'):
        missing = replace(
            graph,
            abilities=tuple(
                a
                for a in graph.abilities
                if not (
                    a.output
                    and a.output.event == lost
                    and (a.key == edge.granted_by or a.granted_by == edge.granted_by)
                )
            ),
        )
        proof = proposal(missing, one, edge=edge)
        assert not proof.cleanup
        assert missing.select(Selector(0, 'permanent-attached'))
        assert proof.triggered is (lost != 'ability-granted')
        assert bool(proof.entries) == (lost == 'card-exiled')
    assert proposal(graph, one).cleanup


def test_new_bearer_against_a_player_or_a_battle_uses_the_defender_of_that_attack():
    graph = deck(body('Falcon'), gear('Pennant'))
    edge = maker(graph, 0, 1)
    for kind, target in [('player', 'Di'), ('battle', 'siege')]:
        new = attack(
            object='0',
            attached_to='0',
            attachment='1',
            attack_target=target,
            attack_target_kind=kind,
            defending_player=None,
            object_controller='Nia',
        )
        new = replace(
            new, objects={'0': graph.cards[0], 'siege': {'type_line': 'Battle', 'protector': 'Di', 'controller': 'Ada'}}
        )
        okay = proposal(graph, Choice('Ada', 'new'), edge=edge, declaration=new, chooser='Nia')
        assert okay.possible and okay.defender == 'Di' and okay.entries[0].objects['new']['name'] == 'Falcon'
        assert proposal(graph, Choice('Di', 'new'), edge=edge, declaration=new, chooser='Nia').possible is False


def test_unrelated_recipient_and_inconsistent_defender_cannot_create_copies():
    graph = deck(gear(recipient=None), body())
    assert graph.select(Selector(0, 'permanent-attached')) and not graph.select(Selector(1, 'token-created'))
    graph = deck(gear(), body())
    take = Choice('Cy', 'T')
    assert proposal(graph, take, declaration=attack(defending_player='Di')).possible is False
    unknown = replace(attack(defending_player=None), objects={'1': graph.cards[1]})
    assert proposal(graph, take, declaration=unknown).possible is None
    assert proposal(graph, take, declaration=attack()).possible is True


def test_equip_rechecks_the_same_target_and_attachment_separately_from_payment():
    from pipeline.transforms.strategy.myriad_rules import equip

    graph = deck(gear(), body())
    (edge,) = graph.select(Selector(0, 'permanent-attached'))
    facts = {
        'source': '0',
        'object': '1',
        'actor': 'you',
        'origin': 'battlefield',
        'mana_paid': '{2}',
        'priority': 'Ada',
        'main_phase': True,
        'turn_player': 'Ada',
        'empty_stack': True,
    }
    source = dict(graph.cards[0], controller='Ada', zone='battlefield')
    creature = dict(graph.cards[1], controller='Ada', zone='battlefield')
    animated = dict(source, type_line='Artifact Creature — Equipment')
    current = {'0': source, '1': creature}
    taken = dict(creature, controller='Ben')
    for changes, before, after, activated, attached in [
        ({}, current, current, True, True),
        ({'mana_paid': '{1}'}, current, current, False, False),
        ({'main_phase': False}, current, current, False, False),
        ({'priority': 'Ben'}, current, current, False, False),
        ({'empty_stack': False}, current, current, False, False),
        ({'turn_player': 'Ben'}, current, current, False, False),
        ({}, {'0': source, '1': taken}, current, False, False),
        ({}, {'0': source, '1': dict(creature, controller=None)}, current, None, None),
        ({}, current, {'0': source, '1': taken}, True, False),
        ({}, current, {'0': source, '1': dict(creature, zone='graveyard')}, True, False),
        ({}, current, {'0': source, '2': creature}, True, None),
        ({}, {'0': animated, '1': creature}, {'0': animated, '1': creature}, True, False),
        ({}, current, {'0': {'zone': 'battlefield'}, '1': creature}, True, None),
        ({}, current, current, True, True),
    ]:
        target = Observation(
            'became-target', facts | changes, before, after, cause=edge.source_id, producer_key=edge.key
        )
        result = equip(graph, edge, target)
        assert (result.activated, result.attached) == (activated, attached)


def test_the_issuer_must_still_be_capable_of_equipping_at_declaration():
    graph = deck(gear(), body())
    original = attack()
    for source, expected in [
        (graph.cards[0], True),
        (dict(graph.cards[0], type_line='Artifact Creature — Equipment'), False),
        (dict(graph.cards[0], zone='graveyard'), False),
        (graph.cards[0], True),
    ]:
        declared = replace(original, objects=original.objects | {'0': source})
        result = proposal(graph, Choice('Cy', 'T'), declaration=declared)
        assert result.triggered is expected and result.possible is expected


@pytest.mark.parametrize(('attacking', 'expected'), [(True, True), (False, False), (None, None)])
def test_declaration_cannot_override_contradictory_attacking_evidence(attacking, expected):
    graph = deck(gear(), body())
    proof = proposal(graph, Choice('Cy', 'T'), declaration=attack(attacking=attacking))
    assert proof.triggered is expected and proof.possible is expected
    assert len(proof.entries) == int(expected is True)
    assert bool(proof.cleanup) == (expected is True)


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'attachment': '2'}, False),
        ({'attached_to': '2'}, False),
        ({'object_controller': 'Eve'}, False),
        ({'declared': False}, False),
        ({'attacking': False}, False),
        ({'attack_target': 'other'}, False),
        ({'attachment': None}, None),
        ({'object_controller': None}, None),
        ({'declared': None}, None),
    ],
)
def test_exile_requires_the_original_declaration_even_after_detachment(change, expected):
    graph = deck(gear(), body(), gear('Spare'))
    declaration = replace(attack(attacking=True), resolution={'0': {'attached_to': None}})
    proof = proposal(graph, Choice('Cy', 'T'), declaration=declaration)
    (entry,) = proof.entries

    def check(candidate):
        return proof.exiles(candidate, present=True, combat='combat-a', step='end-of-combat')

    assert check(entry) is True
    substitute = replace(declaration, facts=declaration.facts | change)
    assert check(replace(entry, trigger=substitute)) is expected
    assert check(entry) is True


def test_cleanup_distinguishes_two_elections_on_the_same_trigger():
    graph = deck(gear(), body())
    proof = proposal(graph, Choice('Cy', 'T'), Choice('Di', 'U'))
    first, second = proof.entries
    for candidate, expected in [
        (first, True),
        (second, True),
        (replace(first, facts=first.facts | {'object': 'U'}), False),
        (replace(first, facts=first.facts | {'defending_player': 'Di'}), False),
        (replace(first, objects={'T': dict(first.objects['T'], power=99)}), False),
        (replace(first, trigger=None), None),
        (replace(first, facts=first.facts | {'object': None}), None),
        (replace(first, event='token-created', facts=first.facts | {'object': None}), False),
        (replace(first, cause=None), None),
        (first, True),
    ]:
        assert proof.exiles(candidate, present=True, combat='combat-a', step='end-of-combat') is expected


@pytest.mark.parametrize('token', ['T', 'unrelated'])
def test_bare_delayed_proposal_cannot_observe_an_exile(token):
    graph = deck(gear(), body())
    proof = proposal(graph, Choice('Cy', 'T'))
    (entry,) = proof.entries
    assert proof.cleanup and proof.exiles(entry, present=True, combat='combat-a', step='end-of-combat')
    bare = Observation(
        'card-exiled',
        {
            'object': token,
            'token': True,
            'origin': 'battlefield',
            'actor': 'you',
            'source': '1',
            'occurrence': 'combat-b',
        },
        {token: entry.objects['T']},
    )
    assert graph.bind_pending(proof.cleanup, bare)[0] is None
    outcome = graph.replace_pending(proof.cleanup, bare, [])
    assert outcome.status == 'unknown' and outcome.permitted is None and outcome.observed is None


def test_proposed_exile_checks_the_creation_survivor_and_boundary_before_replacement():
    from pipeline.transforms.strategy.myriad_rules import ExileObservation

    graph = deck(gear(), body(), gear('Spare'), body('Other'))
    proof = proposal(graph, Choice('Cy', 'T'))
    (entry,) = proof.entries
    assert proof.cleanup
    other = proposal(graph, Choice('Cy', 'T'), edge=maker(graph, issuer=2), declaration=attack(attachment='2'))
    another = attack(object='3', attached_to='3')
    another.objects['3'] = graph.cards[3]
    holder = proposal(graph, Choice('Cy', 'T'), edge=maker(graph, 3), declaration=another)
    assert other.cleanup and holder.cleanup
    facts = {
        'object': 'T',
        'token': True,
        'origin': 'battlefield',
        'actor': 'you',
        'occurrence': 'combat-a',
        'source': '1',
    }
    pending = ExileObservation(
        'card-exiled', facts, entry.objects, trigger=entry, proof=proof, present=True, step='end-of-combat'
    )

    def check(candidate, expected, edge=proof.cleanup):
        assert graph.bind_pending(edge, candidate)[0] is expected
        outcome = graph.replace_pending(edge, candidate, [])
        assert outcome.permitted is expected
        if expected is True:
            assert outcome.observed and outcome.observed.event == 'card-exiled'
            assert outcome.observed.producer_key == edge.key and outcome.observed.facts['object'] == 'T'
        else:
            assert outcome.observed is None

    check(pending, True)
    check(pending, False, other.cleanup)
    check(replace(pending, facts=facts | {'source': '3'}), False, holder.cleanup)
    missing = replace(graph, abilities=tuple(a for a in graph.abilities if a.key != proof.cleanup.created_by))
    assert missing.bind_pending(proof.cleanup, pending)[0] is False
    assert missing.replace_pending(proof.cleanup, pending, []).observed is None
    check(replace(pending, trigger=other.entries[0]), False)
    check(replace(pending, trigger=replace(entry, trigger=attack(object_controller='Eve'))), False)
    check(replace(pending, trigger=replace(entry, producer_key=None)), None)
    check(replace(pending, trigger=None), None)
    check(replace(pending, proof=None), None)
    check(replace(pending, trigger=replace(entry, facts=entry.facts | {'object': None})), None)
    check(replace(pending, proof=replace(proof, entries=())), None)
    check(replace(pending, proof=replace(proof, entries=other.entries)), False)
    check(replace(pending, proof=replace(proof, cleanup=other.cleanup)), False)
    check(replace(pending, present=None), None)
    check(replace(pending, present=False), False)
    check(replace(pending, step=None), None)
    check(replace(pending, step='end-step'), False)
    for field, value, expected in [
        ('object', 'unrelated', False),
        ('occurrence', 'combat-b', False),
        ('occurrence', None, None),
        ('token', False, False),
        ('source', '3', False),
        ('origin', 'exile', False),
    ]:
        check(replace(pending, facts=facts | {field: value}), expected)
    check(pending, True)


def test_native_myriad_retains_an_independent_creation_snapshot():
    graph = deck(gear(), body(printed=True))
    (native,) = [e for e in graph.select(Selector(1, 'token-created')) if not e.granted_by]
    declaration = attack()
    proof = proposal(graph, Choice('Cy', 'T'), edge=native, declaration=declaration)
    (entry,) = proof.entries
    granted = proposal(graph, Choice('Cy', 'T'))

    def check(candidate):
        return proof.exiles(candidate, present=True, combat='combat-a', step='end-of-combat')

    assert check(entry) is True
    assert check(granted.entries[0]) is False
    declaration.facts['object_controller'] = 'Eve'
    assert check(entry) is False
    declaration.facts['object_controller'] = 'Ben'
    assert check(entry) is True
    entry.facts['object'] = 'unrelated'
    assert check(entry) is False
    entry.facts['object'] = 'T'
    assert check(entry) is True


@pytest.mark.parametrize('printed', ['trample', 'flying'])
def test_copy_keeps_bearers_printed_keyword_without_the_equipment_grant(printed):
    source, _ = body()
    source['oracle_text'] = printed.title()
    grant = gear()
    bearer = source, packet(keywords=[keyword(printed, printed.title(), 1)])
    graph = deck(grant, bearer, body('Other'))
    copy = next(t for t in graph.tokens if t.maker == maker(graph).key)
    sibling = next(t for t in graph.tokens if t.maker == maker(graph, 2).key)
    assert copy.keywords == (printed,)
    assert not sibling.keywords


@pytest.mark.parametrize(('prior', 'changed'), [('2', True), ('1', False), ('2', True)])
def test_a_legal_equip_needs_a_different_bearer_to_create_an_attachment(prior, changed):
    graph = deck(gear(), body(), body('Other'))
    (edge,) = graph.select(Selector(0, 'permanent-attached'))
    objects = {
        '0': dict(graph.cards[0], attached_to=prior, zone='battlefield', controller='Ada'),
        '1': dict(graph.cards[1], zone='battlefield', controller='Ada'),
        '2': graph.cards[2],
    }
    facts = {'object': '1', 'actor': 'you', 'origin': 'battlefield', 'source': '0', 'attachment': '0'}
    pending = Observation('permanent-attached', facts, objects)
    outcome = graph.replace_pending(edge, pending, ())
    assert outcome.permitted is True
    assert (outcome.observed is not None) is changed
