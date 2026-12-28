"""One supplied declaration or damage step can support several different listeners."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_attacking_players import P, Q, attacker, check, guard, reward
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

ATTACK = 'creature-attacks'
ATTACKED = 'player-is-attacked'
HIT = 'combat-damage-dealt'
DAMAGED = 'player-takes-combat-damage'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def listener(event, text, **fields):
    entry = trigger(event, **({'actor': 'either'} | fields))
    source = card(event, 'Enchantment', f'Whenever {text}, draw a card.')
    return source, packet(dict(TRIGGER, triggers=[entry], effects=[DRAW]))


def attack(
    body: str | None = 'a',
    target: str | None = 'defender',
    occurrence: str | None = 'declaration',
    controller: str | None = 'p',
    kind: str | None = 'player',
    **facts,
):
    return Observation(
        ATTACK,
        {
            'occurrence': occurrence,
            'object': body,
            'object_controller': controller,
            'actor': 'opponent',
            'attack_target': target,
            'attack_target_kind': kind,
            'attached_to': 'defender',
            **facts,
        },
        {body: {'type_line': 'Creature'}} if body is not None else {},
    )


def hit(
    body: str | None = 'a',
    target: str | None = 'p',
    occurrence: str | None = 'step',
    types: str | None = 'Artifact Creature',
    controller: str | None = 'you',
    **facts,
):
    return Observation(
        HIT,
        {
            'occurrence': occurrence,
            'object': target,
            'actor': 'opponent',
            'victim_type': 'player',
            'dealer': body,
            'dealer_controller': controller,
            **facts,
        },
        {body: {'type_line': types}} if body is not None else {},
    )


def test_grouped_attack_is_discoverable_but_native_attack_alone_lacks_direction():
    assert {ATTACKED, DAMAGED} <= EXTRA_EVENTS
    graph = deck(
        listener(ATTACKED, 'a player is attacked', subject='player'),
        listener(ATTACK, 'a creature attacks'),
        (card('Scout', 'Creature'), packet()),
    )
    assert not graph.gaps
    (grouped,) = graph.select(Selector(0, 'draw-a-card', trigger=ATTACKED))
    (single,) = graph.select(Selector(1, 'draw-a-card', trigger=ATTACK))
    walk = graph.traverse()
    assert any(p.target is single for p in walk.paths)
    assert not any(p.target is grouped for p in walk.paths)
    assert any(p.target is grouped and p.producer.event == ATTACK for p in walk.unresolved)
    a, b = attack(), attack('b', controller='q')
    batch = [
        a,
        b,
        attack('c', 'other'),
        attack('d', kind='battle'),
        attack('e', kind='planeswalker'),
        attack(occurrence='extra'),
        a,
    ]
    groups = graph.combat_triggers(grouped, batch)
    assert not groups.unresolved
    assert [(t.occurrence, t.player, len(t.members)) for t in groups.triggers] == [
        ('declaration', 'defender', 2),
        ('declaration', 'other', 1),
        ('extra', 'defender', 1),
    ]
    assert groups.triggers[0].members == (a, b)
    singles = graph.combat_triggers(single, batch).triggers
    assert len({t.key for t in singles}) == len(singles) == 6
    assert singles[0].members[0] is groups.triggers[0].members[0]


@pytest.mark.parametrize('token', [True, False])
def test_grouped_attack_uses_independent_resolution_pool(monkeypatch, token):
    graph, edges = reward(monkeypatch, event=ATTACKED, token=token)
    assert not graph.gaps and len(edges) == 2
    edge = next(e for e in edges if e.result_index == 1)
    a, b = attack(), attack('b')
    (group,) = graph.combat_triggers(edge, [a, b, attack('c', 'other')]).triggers
    assert group.members == (a, b)
    assert group.edge is edge
    other = next(e for e in edges if e.result_index == 0)
    (shared,) = graph.combat_triggers(other, [b, a]).triggers
    assert shared.key == group.key
    assert check(graph, edge, attacker('q'), chosen=(Q,), context=group.context()) is True
    assert check(graph, edge, attacker('q'), chosen=(P,), context=group.context()) is False
    assert check(graph, edge, attacker('p', 'other'), attacker('q', identity='b'), context=group.context()) is False
    for miss in (attack(attached_to='other'), attack(kind='planeswalker')):
        assert not graph.combat_triggers(edge, [miss]).triggers


def test_grouped_attack_checks_controller_and_direction_on_the_same_witness():
    selector = guard('objects', 'event.object_controller == "p" && event.attack_target == "defender"')
    graph = deck(listener(ATTACKED, 'a player is attacked', subject='player', guards=[selector]))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    assert not graph.combat_triggers(edge, [attack(target='other'), attack('b', controller='q')]).triggers
    assert len(graph.combat_triggers(edge, [attack()]).triggers) == 1
    for missing in (attack(occurrence=None), attack(controller=None), attack(kind=None), attack(target=None)):
        assert graph.combat_triggers(edge, [missing]).unresolved == (missing,)
    assert not graph.combat_triggers(edge, [attack(controller='defender')]).triggers
    assert not graph.combat_triggers(edge, [replace(attack(), event=ATTACKED)]).triggers
    with pytest.raises(ValueError):
        graph.combat_triggers(replace(edge), [attack()])
    with pytest.raises(ValueError):
        graph.combat_triggers(edge, [attack(), attack(target='other')])


def test_grouped_damage_shares_members_not_quantity_or_unrelated_facts():
    source = dict(guard('objects', 'event.controller == "you"'), slot='source', fragment='t:artifact t:creature')
    graph = deck(
        *(
            listener(
                event,
                f'{count} artifact creatures you control deal combat damage to a player',
                subject='player',
                guards=[source],
            )
            for event, count in [(DAMAGED, 'one or more'), (HIT, 'individual')]
        )
    )
    assert not graph.gaps
    (grouped,) = graph.select(Selector(0, 'draw-a-card', trigger=DAMAGED))
    (single,) = graph.select(Selector(1, 'draw-a-card', trigger=HIT))
    a, b = hit(amount=3), hit('b', amount=1)
    hits = [a, b, hit('c', 'q'), hit(occurrence='first'), a]
    groups = graph.combat_triggers(grouped, hits)
    assert [(g.occurrence, g.player, len(g.members), g.edge.quantity) for g in groups.triggers] == [
        ('step', 'p', 2, 1),
        ('step', 'q', 1, 1),
        ('first', 'p', 1, 1),
    ]
    assert groups.triggers[0].members == (a, b)
    assert len(graph.combat_triggers(single, hits).triggers) == 4
    misses = [
        hit(types='Artifact'),
        hit('b', types='Creature'),
        hit('c', controller='opponent'),
        hit('d', victim_type='planeswalker'),
        hit('e', amount=0),
        replace(a, event='damage-dealt'),
    ]
    assert not graph.combat_triggers(grouped, misses).triggers
    for unknown in (
        hit(target='player'),
        hit(controller=None),
        hit(occurrence=None),
        hit(types=None),
        hit(victim_type=None),
        hit(body=None),
    ):
        result = graph.combat_triggers(grouped, [unknown])
        assert not result.triggers and result.unresolved == (unknown,)
    assert not graph.combat_triggers(grouped, [replace(a, action=single.source_id)]).triggers
    assert len(graph.combat_triggers(grouped, [a, hit('a', 'q')]).triggers) == 2


def test_grouped_attacked_player_is_the_defender_and_attacker_filters_keep_their_subject():
    creature = dict(guard('objects'), slot='attacker', fragment='t:creature')
    graph = deck(listener(ATTACKED, 'you are attacked', subject='player', actor='you', guards=[creature]))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    toward = attack(attack_target_actor='you')
    away = attack(actor='you', attack_target_actor='opponent')
    assert graph.combat_triggers(edge, [toward]).triggers
    assert not graph.combat_triggers(edge, [away]).triggers
    assert not graph.combat_triggers(edge, [attack(actor='you', attack_target_actor='you')]).triggers
    assert graph.combat_triggers(edge, [attack()]).unresolved
    assert not graph.combat_triggers(edge, [replace(toward, objects={'a': {'type_line': 'Land'}})]).triggers


def test_grouped_damage_conflicting_controllers_do_not_prove_a_hit():
    graph = deck(listener(DAMAGED, 'a player is dealt combat damage', subject='player'))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    with pytest.raises(ValueError):
        graph.combat_triggers(edge, [hit(), hit(target='q', controller='opponent')])
    assert not graph.combat_triggers(edge, [hit(combat=False)]).triggers
    assert not graph.combat_triggers(edge, [replace(hit(), event=DAMAGED)]).triggers


@pytest.mark.parametrize('event,member', [(ATTACKED, attack()), (DAMAGED, hit())])
def test_grouped_predicate_requires_member_and_draw_keeps_combat_timing(event, member):
    graph = deck(
        listener(
            event, 'a player is attacked' if event == ATTACKED else 'a player takes combat damage', subject='player'
        ),
        listener(
            'draw-a-card',
            'you draw outside your draw step',
            subject='player',
            guards=[guard('objects', '!event.first_in_own_draw_step')],
        ),
    )
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    assert edge.trigger
    assert member.check(edge.trigger, holder=edge.object_id) is True
    assert replace(member, event=event).check(edge.trigger, holder=edge.object_id) is False
    assert not member.check(edge.trigger, holder=edge.object_id, producer=True)
    assert any(p.source is edge and p.target.position == 1 for p in graph.traverse().paths)


def test_grouped_attack_requires_declaration_and_includes_crew_candidates():
    from pipeline.transforms.strategy.tests.test_ability_compiler import BASE

    receipt = dict(BASE, keyword={'name': 'crew', 'value': 2, 'clause': None, 'mana': None, 'land_type': None})
    graph = deck(
        listener(ATTACKED, 'a player is attacked', subject='player'),
        (card('Carriage', 'Artifact — Vehicle', 'Crew 2'), packet(keywords=[receipt])),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    assert not graph.combat_triggers(edge, [attack(declared=False)]).triggers
    assert any(p.target is edge and p.support and p.support.keyword_rule == 'crew' for p in graph.traverse().unresolved)


def test_grouped_damage_does_not_depend_on_a_known_amount_or_export_a_single_dealer():
    graph = deck(listener(DAMAGED, 'a player takes combat damage', subject='player'))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    members = [hit(amount=None), hit('b', amount=7)]
    (group,) = graph.combat_triggers(edge, members).triggers
    assert group.members == tuple(members)
    with pytest.raises(ValueError):
        group.context()
