"""A play offer can authorize one selected land without spending or adding a land play."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.provision_exile import CastRequest, offers
from pipeline.transforms.strategy.provision_land import authorized_entry
from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction
from pipeline.transforms.strategy.regulation_discovery import LandRegulation, ProvisionRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_land import rule
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses the canonical land rule')
PLAY = ProposedAction('play-land', 'p', 'land', source_zone='exile')
ORIGIN = {'kind': 'allow-origin', 'origin': 'exile', 'exiled': 'group'}


def grants(text, *, later=False, origin=ORIGIN):
    """The two proposals share the move. Only the cast has a price."""
    dependency = [{'succeeded': 'group'}]
    land = rule(text, origin, duration='next-turn' if later else 'end-of-turn')
    cast = {
        'kind': 'cast-from-exile',
        'clause': text,
        'exiled': 'group',
        'window': 'next-turn' if later else 'turn',
        'mana_cost': 'ordinary',
        'card_filter': '',
        'spell_filter': '',
    }
    return [
        effect(regulate={'operation': 'cast', 'disposition': cast}, requires=dependency),
        effect(regulate=land, requires=dependency),
    ]


def impulse(later=False, *, origin=ORIGIN):
    name, count, number, duration = (
        ('Reckless Impulse', 2, 'two', 'Until the end of your next turn')
        if later
        else ('Act on Impulse', 3, 'three', 'Until end of turn')
    )
    text = f'Exile the top {number} cards of your library. {duration}, you may play those cards.'
    move = effect(event='card-exiled', result_id='group', subject=ref('selected'))
    action = spell([library_slot(top=count)], move)
    action['effects'].extend(grants(text, later=later, origin=origin))
    return card(name, 'Sorcery', text), packet(action)


def routes(graph, members):
    assert not graph.gaps
    (land,) = graph.discover_regulations(PLAY)
    (cast,) = graph.discover_regulations(replace(PLAY, kind='cast'))
    assert isinstance(land, LandRegulation) and land.role == 'allow-origin' and land.bound
    assert isinstance(cast, ProvisionRegulation)
    (move,) = [e for e in graph.abilities if e.result_port('card-exiled')]
    assert land.edge.after == cast.edge.after == (move.branch,)
    assert not any(p.event == 'card-played' for _, p in graph.supplies)
    receipt = ParticipantEvidence(move, {'selected': members}, {}, 'p')
    facts = PermissionFacts(
        0,
        land.edge.object_id,
        'p',
        resolved=True,
        result_eligible=True,
        current_turn='t',
        effect_turn='t',
        turn_player='p',
        exile=receipt,
    )
    return land, cast.bound, facts, receipt


def test_act_on_impulse_needs_the_same_ordered_exile_and_resolved_offer():
    graph = deck(impulse())
    group = tuple(
        Member(identity, 'object', zone='library', owner='p', token=False, facts={'library_rank': rank})
        for rank, identity in enumerate(('first', 'land', 'last'), 1)
    )
    route, _, facts, receipt = routes(graph, group)
    land = replace(group[1], zone='exile', resolution={'type_line': 'Basic Land — Forest'})
    for patch, want in [
        ({}, True),
        ({'current_turn': 'u', 'through_next_turn': True}, False),
        ({'current_turn': None}, None),
        ({'exile': None}, None),
        ({'exile': replace(receipt, assignments={})}, None),
        ({'exile': replace(receipt, edge=replace(receipt.edge))}, False),
        ({'exile': replace(receipt, actor='q')}, False),
        ({'exile': replace(receipt, assignments={'selected': group[::-1]})}, False),
        ({'resolved': False}, False),
        ({'result_eligible': False}, False),
        ({'result_eligible': None}, None),
        ({'turn_player': 'q'}, False),
        ({}, True),
    ]:
        assert route.evaluate(graph, PLAY, land, replace(facts, **patch)) is want
    for patch, want in [
        ({'identity': 'elsewhere'}, False),
        ({'identity': None}, None),
        ({'zone': 'hand'}, False),
        ({'zone': None}, None),
        ({'token': True}, False),
        ({'resolution': {'type_line': 'Instant'}}, False),
        ({'resolution': {}}, None),
        ({}, True),
    ]:
        candidate = replace(land, **patch)
        assert route.evaluate(graph, replace(PLAY, subject=candidate.identity), candidate, facts) is want
    for patch in [{'source_zone': 'hand'}, {'kind': 'cast'}, {'actor': 'q'}]:
        assert route.evaluate(graph, replace(PLAY, **patch), land, facts) is False


def test_reckless_impulse_needs_the_granted_window_for_each_proposal():
    graph = deck(impulse(True))
    group = tuple(
        Member(identity, 'object', zone='library', owner='p', token=False, facts={'library_rank': rank})
        for rank, identity in enumerate(('land', 'spell'), 1)
    )
    route, cast, facts, receipt = routes(graph, group)
    land = replace(group[0], zone='exile', resolution={'type_line': 'Land'})
    request = CastRequest('spell', receipt.edge, 'p', 'exile', {'type_line': 'Instant'})
    for active in (True, False, None, True):
        evidence = replace(facts, current_turn='u', through_next_turn=active)
        assert route.evaluate(graph, PLAY, land, evidence) is active
        result = offers(
            graph,
            cast,
            group,
            (request,),
            actor='p',
            during_resolution=False,
            same_turn=False,
            through_next_turn=active,
        )
        assert result.possible is active
        assert not result.mana_cost_waived and not result.additional_costs_waived


def test_a_mismatched_result_cannot_authorize_the_land():
    graph = deck(impulse(origin=dict(ORIGIN, exiled='other')))
    assert graph.gaps and not graph.discover_regulations(PLAY)
    assert len(graph.discover_regulations(replace(PLAY, kind='cast'))) == 1


def test_targeted_graveyard_exile_keeps_the_selection_on_the_front_face():
    text = (
        'When Thor enters, exile target Equipment, instant, or sorcery card from your graveyard. '
        'Until the end of your next turn, you may play that card.'
    )
    guard = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.object_owner == event.actor'}
    slot = named(
        'selected',
        targeting=True,
        eligible=dict(
            OBJ,
            zone='graveyard',
            destination='exile',
            token=False,
            controller='either',
            fragment='(t:equipment or t:instant or t:sorcery)',
            guards=[guard],
        ),
    )
    move = effect(
        event='recursion-from-graveyard', subject=ref('selected'), destination='exile', tapped=None, result_id='group'
    )
    action = dict(
        ACTION,
        kind='triggered',
        participants=[slot],
        created_by=None,
        missing_trigger=None,
        triggers=[trigger('permanent-enters-battlefield', subject='self')],
        effects=[move, *grants(text, later=True)],
    )
    source = card('Thor, God of Thunder', 'Legendary Creature — God', text)
    faces = [
        {'name': 'Valakut Awakening', 'type_line': 'Instant', 'oracle_text': ''},
        {'name': 'Valakut Stoneforge', 'type_line': 'Land', 'oracle_text': ''},
    ]
    modal = card(
        'Valakut Awakening // Valakut Stoneforge',
        'Instant // Land',
        layout='modal_dfc',
        card_faces=faces,
        selected_face='Valakut Stoneforge',
    )
    graph = deck(
        (source, packet(action)),
        (modal, packet()),
        (card('Forest', 'Basic Land — Forest'), packet()),
        (card('Lightning Bolt', 'Instant'), packet()),
    )
    assert graph.card_at_rest(1)['type_line'] == 'Instant'
    assert graph.cards[1]['type_line'] == 'Land'
    chosen = Member('land', 'object', 1, zone='graveyard', owner='p', token=False)
    route, cast, facts, receipt = routes(graph, (chosen,))
    land = replace(chosen, zone='exile')
    active = replace(facts, through_next_turn=True)
    assert route.evaluate(graph, PLAY, replace(land, position=2), active) is False
    bolt = replace(chosen, position=3)
    other = replace(active, exile=replace(receipt, assignments={'selected': (bolt,)}))
    assert route.evaluate(graph, PLAY, replace(bolt, zone='exile', resolution={'type_line': 'Land'}), other) is False
    for patch, want in [({}, True), ({'owner': 'q'}, False), ({'position': 2}, False), ({'position': None}, None)]:
        selected = replace(chosen, **patch)
        evidence = replace(facts, exile=replace(receipt, assignments={'selected': (selected,)}), through_next_turn=True)
        assert route.evaluate(graph, PLAY, replace(land, position=selected.position), evidence) is want
        request = CastRequest('land', receipt.edge, 'p', 'exile', {'type_line': 'Instant'})
        assert (
            offers(
                graph,
                cast,
                (selected,),
                (request,),
                actor='p',
                during_resolution=False,
                same_turn=False,
                through_next_turn=True,
            ).possible
            is want
        )


def test_permission_only_joins_the_matching_native_entry():
    graph = deck(impulse(True), (card('Forest', 'Basic Land — Forest'), packet()))
    group = tuple(
        Member(
            str(i),
            'object',
            position=1 if i == 1 else None,
            zone='library',
            owner='you',
            token=False,
            facts={'library_rank': i},
        )
        for i in (1, 2)
    )
    route, _, facts, receipt = routes(graph, group)
    assert route.bound
    play = replace(PLAY, subject='1', actor='you')
    land = replace(group[0], zone='exile')
    facts = replace(
        facts, controller='you', turn_player='you', through_next_turn=True, exile=replace(receipt, actor='you')
    )
    event = {
        'actor': 'you',
        'object': '1',
        'source': '1',
        'token': False,
        'origin': 'exile',
        'destination': 'battlefield',
        'played': True,
    }
    for patch, want in [({}, True), ({'origin': 'hand'}, False), ({'cast': True}, False), ({'played': False}, False)]:
        move = Observation('land-enters-battlefield', event | patch, {'1': graph.cards[1]})
        assert authorized_entry(graph, route.bound, play, land, facts, move) is want
    projected = replace(graph, abilities=tuple(e for e in graph.abilities if e is not receipt.edge))
    assert route.evaluate(projected, play, land, facts) is None


def test_next_turn_does_not_authorize_an_allowance_or_a_waiver():
    source, doc = impulse(True)
    raw = doc.model_dump(mode='json', by_alias=True)['abilities'][0]
    _, cast, land = raw['effects']
    cast['regulate']['disposition']['mana_cost'] = 'waived'
    land['regulate']['disposition'] = {'kind': 'additional-plays', 'count': 1}
    graph = deck((source, packet(raw)))
    assert graph.gaps and not graph.provisions


@pytest.mark.parametrize('prefix', ['', '• '])
def test_modal_land_grant_can_cite_the_complete_mode_with_or_without_its_bullet(prefix):
    from pipeline.transforms.strategy.tests.test_wc_terms import modal

    graph, (_, exile) = modal()
    source = graph.cards[0]
    assert exile.declaration is not None
    action = exile.declaration.model_dump(mode='json', by_alias=True)
    action['effects'][1]['result_id'] = 'group'
    clause = 'Exile the top three cards of your library. You may play them this turn.'

    def build(quote):
        (cast, land) = grants(quote)
        effects = [*action['effects'], dict(cast, mode='exile', line=3), dict(land, mode='exile', line=3)]
        return deck((source, packet(dict(action, effects=effects))))

    valid = build(prefix + clause)
    assert not valid.gaps
    (offer,) = [r for r in valid.discover_regulations() if isinstance(r, LandRegulation)]
    assert offer.edge.mode == 'exile' and offer.edge.line == 3
    for invalid in ['You may play them this turn.', 'Exile the top three cards of your library.', '• ' + clause[:-1]]:
        incomplete = build(invalid)
        assert incomplete.gaps and not any(isinstance(r, LandRegulation) for r in incomplete.discover_regulations())
