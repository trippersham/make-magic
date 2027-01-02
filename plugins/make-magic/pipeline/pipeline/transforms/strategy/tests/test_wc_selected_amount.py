"""One revealed card supplies both the hand move and a quantity on another Event."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_participants import row
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

TEXT = (
    'Whenever this creature deals combat damage to a player, reveal the top card of your library '
    "and put that card into your hand. Each opponent loses life equal to that card's mana value."
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def example(*, top=1, read='selected', destination='hand', value=6, controlled=False):
    slot = named(
        'selected',
        count={'kind': 'library', 'owner': 'you', 'top': top},
        eligible=dict(OBJ, zone='library', destination=destination, token=False),
    )
    players = named(
        'opponents', count={'kind': 'each'}, eligible={'kind': 'player', 'player': 'opponent', 'guards': []}
    )
    reveal = dict(RESULT, event='card-revealed', subject=ref('selected'), from_top=True, optional=False)
    move = dict(RESULT, event='card-put-into-hand', subject=ref('selected'), optional=False)
    lose = dict(
        RESULT,
        event='life-loss-drain',
        subject=ref('opponents'),
        optional=False,
        quantity={'from': read, 'property': 'mana_value'},
    )
    guards = []
    text = TEXT
    if controlled:
        from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE

        guards.append(dict(SOURCE, condition='event.source_controller == "you"'))
        text = TEXT.replace('this creature', 'a creature you control')
    action = dict(
        TRIGGER,
        moves_library=True,
        targets=[slot, players],
        triggers=[trigger('combat-damage-dealt', subject='player', actor='either', guards=guards)],
        effects=[reveal, move, lose],
    )
    return deck(
        (card('Supplier', 'Creature', text), packet(action)), (dict(card('Top', 'Land', ''), cmc=value), packet())
    )


def assign(graph, edge, chosen, *, roster=('rival', 'third'), use='top', complete=True):
    opponents = (Member('rival', 'player'), Member('third', 'player'))
    return graph.participants(
        edge,
        {'selected': (chosen,), 'opponents': tuple(p for p in opponents if p.identity in roster)},
        pools={'opponents': CandidatePool(opponents, complete=complete)},
        actor='me',
        uses={(0, 'subject'): ('top',), (1, 'subject'): (use,), (2, 'subject'): roster},
    )


@pytest.mark.parametrize('value', [6, 0, 9])
def test_move_without_drawing_and_same_card_value(value):
    graph = example(value=value)
    assert not graph.gaps
    reveal, move, loss = (
        graph.select(Selector(0, name))[0] for name in ('card-revealed', 'card-put-into-hand', 'life-loss-drain')
    )
    assert reveal.output and move.output
    assert reveal.output.origin == move.output.origin == 'library'
    assert reveal.output.destination is None and move.output.destination == 'hand'
    assert not graph.select(Selector(0, 'draw-a-card'))
    assert not graph.select(Selector(0, 'spell-cast'))
    top = row('top', 1, owner='me', position=1)
    proof = assign(graph, loss, top)
    assert proof.possible is True and proof.quantity == value
    for wrong in (replace(top, owner='rival'), replace(top, zone='graveyard'), replace(top, facts={'library_rank': 2})):
        invalid = assign(graph, loss, wrong)
        assert invalid.possible is False and invalid.quantity is None
    assert assign(graph, loss, top, use='decoy').possible is False
    assert assign(graph, loss, top, roster=('rival',)).possible is False
    assert assign(graph, loss, top, complete=False).possible is None
    assert assign(graph, loss, replace(top, position=None)).quantity is None
    assert assign(graph, loss, top).quantity == value


@pytest.mark.parametrize('kwargs', [{'read': 'opponents'}, {'read': 'absent'}, {'top': 2}])
def test_a_scalar_cannot_come_from_an_unbound_or_plural_slot(kwargs):
    graph = example(**kwargs)
    assert graph.gaps and not graph.select(Selector(0, 'life-loss-drain'))


def test_a_conflicting_destination_cannot_turn_into_a_hand_move():
    graph = example(destination='exile')
    assert graph.gaps and not graph.select(Selector(0, 'card-put-into-hand'))


def test_an_empty_or_conflicting_library_cannot_supply_the_quantity():
    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    opponents = (Member('rival', 'player'),)
    top = row('top', 1, owner='me', position=1)

    def check(chosen, known, *, complete=True):
        return graph.participants(
            loss,
            {'selected': chosen, 'opponents': opponents},
            pools={
                'opponents': CandidatePool(opponents, complete=True),
                'selected': CandidatePool(known, complete=complete),
            },
            actor='me',
        )

    empty = check((), ())
    assert empty.possible is True and empty.quantity is None
    assert check((), (), complete=False).possible is None
    assert check((), (top,)).possible is False
    for invalid in (replace(top, position=0), replace(top, identity='other')):
        rejected = check((invalid,), (top,))
        assert rejected.possible is False and rejected.quantity is None
    assert check((top,), (top,)).quantity == 6


def test_an_alias_cannot_launder_a_different_zone_to_hand():
    from pipeline.transforms.strategy.ability_resolution import Supply

    source = Supply(
        'object',
        {'actor': 'you', 'origin': 'library', 'destination': 'exile'},
        event='search-library',
        role='found',
        receipt='searched',
    )
    with pytest.raises(ValueError):
        source.transferred('card-put-into-hand')
    with pytest.raises(ValueError):
        replace(source, event='card-exiled').transferred('card-put-into-hand')
    valid = replace(source, fields={'actor': 'you', 'origin': 'library', 'destination': 'hand'})
    assert valid.transferred('card-put-into-hand')['destination'] == 'hand'


@pytest.mark.parametrize(
    'layout,selection,value', [('split', 'Left', 3), ('split', 'Right', 3), ('modal_dfc', 'Small', 4)]
)
def test_library_value_is_independent_of_the_proposed_spell(layout, selection, value):
    from pipeline.transforms.strategy.tests.test_wc_fuse import source

    graph = example()
    if layout == 'split':
        item, draft = source(selection)
    else:
        faces = [
            {'name': 'Large', 'mana_cost': '{4}', 'cmc': 4, 'type_line': 'Creature', 'oracle_text': ''},
            {'name': 'Small', 'mana_cost': '', 'cmc': 0, 'type_line': 'Land', 'oracle_text': ''},
        ]
        item = card('Large // Small', 'Creature // Land', layout=layout, card_faces=faces, selected_face=selection)
        draft = packet()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    assert loss.declaration
    primary = dict(graph._cards[0])
    graph = deck((primary, packet(loss.declaration)), (dict(item, cmc=value), draft))
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    assert graph._cards[1]['name'] == selection
    assert assign(graph, loss, row('top', 1, owner='me', position=1)).quantity == value


def test_known_library_identity_supplies_the_value_even_when_the_assignment_is_sparse():
    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    top = row('top', 1, owner='me', position=1)
    players = (Member('b', 'player'),)
    for copy in [replace(top, position=None), replace(top, position=None, resolution={'cmc': 999}), top]:
        proof = graph.participants(
            loss,
            {'selected': (copy,), 'opponents': players},
            actor='me',
            pools={'selected': CandidatePool((top,), True), 'opponents': CandidatePool(players, True)},
        )
        assert proof.quantity == 6


def _hit(edge, **facts):
    from pipeline.transforms.strategy.event_evidence import Observation

    base = {
        'object': 'b',
        'actor': 'opponent',
        'dealer': '0',
        'dealer_controller': 'you',
        'amount': 1,
        'victim_type': 'player',
        'combat': True,
        'occurrence': 'step',
    }
    return Observation('combat-damage-dealt', base | facts, {'0': {'type_line': 'Creature'}}, action=edge.source_id)


def test_only_real_hits_can_supply_combat_trigger_groups():
    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    hit = _hit(loss)
    assert len(graph.combat_triggers(loss, [hit]).triggers) == 1
    for bad in [replace(hit, pending_damage=True), replace(hit, producer_key=loss.key), _hit(loss, object='0')]:
        assert not graph.combat_triggers(loss, [bad]).triggers


@pytest.mark.parametrize('value', [6, 999])
def test_a_claimed_quantity_cannot_replace_the_selection(value):
    from pipeline.transforms.strategy.event_evidence import Observation

    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    proposal = Observation(
        'life-loss-drain', {'object': 'b', 'actor': 'opponent', 'amount': value}, {}, trigger=_hit(loss)
    )
    assert not graph.replace_pending(loss, proposal, ()).observed


def test_pending_quantity_uses_this_graph_and_the_same_selected_participants():
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence

    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    top = row('top', 1, owner='me', position=1)
    players = (Member('b', 'player'),)
    proof = ParticipantEvidence(
        loss, {'selected': (top,), 'opponents': players}, {'opponents': CandidatePool(players, True)}, 'me'
    )
    ob = Observation(
        'life-loss-drain', {'object': 'b', 'actor': 'opponent'}, {}, trigger=_hit(loss), participants=proof
    )
    for facts in ({}, {'amount': 6}, {'quantity': 6}):
        ok = graph.replace_pending(loss, replace(ob, facts=ob.facts | facts), ())
        assert ok.observed and ok.observed.completed and ok.observed.facts['amount'] == 6
    other = example(value=999).select(Selector(0, 'life-loss-drain'))[0]
    for bad in (
        replace(ob, trigger=replace(_hit(loss, combat=False), event='damage-dealt')),
        replace(ob, trigger=_hit(loss, victim_type='planeswalker')),
        replace(ob, trigger=replace(_hit(loss), pending_damage=True)),
        replace(ob, trigger=replace(_hit(loss), action=loss.source_id._replace(position=9))),
        replace(ob, participants=replace(proof, edge=other)),
        replace(ob, participants=replace(proof, actor='b')),
        replace(ob, participants=replace(proof, pools={})),
        replace(ob, facts=ob.facts | {'object': 'c'}),
        replace(ob, facts=ob.facts | {'amount': 999}),
        replace(ob, facts=ob.facts | {'amount': 6, 'quantity': 1}),
    ):
        assert not graph.replace_pending(loss, bad, ()).observed

    missing = replace(ob, trigger=None)
    assert graph.bind_pending(loss, missing)[0] is None
    assert not graph.replace_pending(loss, missing, ()).observed
    assert graph.replace_pending(loss, ob, ()).observed


def test_controlled_hit_uses_the_actor_even_when_another_opponent_loses_life():
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence

    graph = example(controlled=True)
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    top = row('top', 1, owner='me', position=1)
    players = (Member('b', 'player'), Member('third', 'player'))
    proof = ParticipantEvidence(
        loss, {'selected': (top,), 'opponents': players}, {'opponents': CandidatePool(players, True)}, 'me'
    )

    def drain(**facts):
        proposal = Observation(
            'life-loss-drain',
            {'object': 'third', 'actor': 'opponent'},
            {},
            trigger=_hit(loss, **facts),
            participants=proof,
        )
        seen = graph.replace_pending(loss, proposal, ()).observed
        return seen.facts['amount'] if seen and seen.completed else None

    assert drain() == 6
    assert drain(object='you', actor='you') == 6
    assert drain(object='opponent') == 6
    assert drain(dealer_controller_id='me') == 6
    assert drain(dealer_controller_id='third') is None
    assert drain(dealer_controller_id='third', dealer_controller='opponent') is None
    assert drain(dealer_controller_id='me', dealer_controller=None) is None
    assert drain(dealer_controller_id='me') == 6


@pytest.mark.parametrize('event', ['damage-dealt', 'combat-damage-dealt', 'damage-prevented'])
@pytest.mark.parametrize('conflict', [{'dealer_controller_id': 'me'}, {'object': 'me'}, {'actor': 'you'}])
def test_an_earlier_damage_binding_cannot_contradict_the_participant_actor(event, conflict):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence

    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    top = row('top', 1, owner='me', position=1)
    players = (Member('b', 'player'), Member('third', 'player'))
    proof = ParticipantEvidence(
        loss, {'selected': (top,), 'opponents': players}, {'opponents': CandidatePool(players, True)}, 'me'
    )
    earlier = replace(_hit(loss, dealer_controller='opponent', dealer_controller_id='third'), event=event)

    def check(hit, expected):
        incoming = replace(_hit(loss, dealer_controller_id='me'), trigger=hit)
        proposal = Observation(
            'life-loss-drain', {'object': 'b', 'actor': 'opponent'}, {}, trigger=incoming, participants=proof
        )
        result = graph.participants(
            loss, proof.assignments, pools=proof.pools, actor=proof.actor, context=proposal.context()
        )
        assert result.possible is expected
        assert result.quantity == (6 if expected else None)
        assert graph.bind_pending(loss, proposal)[0] is expected

    check(earlier, True)
    check(replace(earlier, facts=earlier.facts | conflict), False)
    check(earlier, True)


def test_population_trigger_cannot_count_from_a_conflicting_controller():
    from pipeline.transforms.strategy.participant_assignments import Population
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT
    from pipeline.transforms.strategy.tests.test_population_quantities import SIZE, member, slot

    source = card(
        'Captain', 'Creature', 'Whenever a creature deals damage to a player, create a Spirit for each Elf you control.'
    )
    entry = trigger('damage-dealt', subject='player', actor='either', amount=None)
    action = dict(TRIGGER, triggers=[entry], targets=[slot()], effects=[dict(MAKE, quantity=SIZE)])
    graph = deck((source, packet(action, tokens=[{'definition': 'spirit', 'token': SPIRIT}])))
    (edge,) = graph.select(Selector(0, 'token-created'))
    pool = CandidatePool((member('one', 'Creature — Elf', 'me'),), True)

    def count(controller, amount=1):
        hit = replace(_hit(edge, dealer_controller_id=controller, amount=amount), event='damage-dealt')
        proof = Population(edge, 'team', 'me', 'resolution', pool, hit)
        return graph.population_value(edge, proof, actor='me', trigger=hit).amount

    assert count('me') == 1
    with pytest.raises(ValueError):
        count('me', amount=0)
    with pytest.raises(ValueError):
        count('third')
    assert count('me') == 1


@pytest.mark.parametrize('complete, expected', [(True, False), (False, None)])
def test_no_card_is_different_from_an_unknown_mana_value(complete, expected):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence

    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    players = (Member('b', 'player'),)
    proof = ParticipantEvidence(
        loss,
        {'selected': (), 'opponents': players},
        {'selected': CandidatePool((), complete), 'opponents': CandidatePool(players, True)},
        'me',
    )
    proposed = Observation(
        'life-loss-drain', {'object': 'b', 'actor': 'opponent', 'amount': 4}, {}, trigger=_hit(loss), participants=proof
    )
    assert graph.replace_pending(loss, proposed, ()).permitted is expected
    assert not graph.replace_pending(loss, proposed, ()).observed


@pytest.mark.parametrize(
    ('zone', 'eligible'), [('battlefield', True), ('command', False), ('graveyard', False), (None, None)]
)
def test_damage_listener_checks_its_own_supplied_location(zone, eligible):
    graph = example()
    (loss,) = graph.select(Selector(0, 'life-loss-drain'))
    hit = _hit(loss, dealer='ninja')
    hit = replace(
        hit,
        objects={
            'ninja': {'type_line': 'Creature — Ninja', 'zone': 'battlefield'},
            '0': dict(graph.cards[0], zone=zone),
        },
    )
    assert graph.damage_listener(loss, hit) is eligible
    groups = graph.combat_triggers(loss, [hit])
    assert bool(groups.triggers) is (eligible is True)
    assert bool(groups.unresolved) is (eligible is None)
