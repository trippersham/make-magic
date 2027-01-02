"""An isolated move cannot supply its own library prefix or controller evidence."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_library_participants import built, row


@pytest.fixture(autouse=True, params=['direct', 'reader'])
def builder(monkeypatch, request):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


def movement(edge, rank, *, owner='you', actor='you'):
    port = edge.output
    facts = {
        'object': 'row',
        'object_owner': owner,
        'actor': actor,
        'token': False,
        'origin': 'library',
        'library_rank': rank,
    }
    return Observation(port.event, facts, {}).check(port, holder=edge.object_id, producer=True)


def test_fixed_port_observes_only_one_known_position_in_its_own_library():
    _, edge = built(5)
    assert movement(edge, 5) is True
    assert movement(edge, 6) is False
    assert movement(edge, None) is None
    for invalid in (0, -1, 1.5, True):
        assert movement(edge, invalid) is False
    assert movement(edge, 1, owner='opponent') is False
    assert movement(edge, 1, owner='opponent', actor='opponent') is False


def test_single_move_cannot_decide_an_earlier_stop():
    _, edge = built({'through': '-t:land'}, owner='each-player')
    assert movement(edge, 1, actor='opponent', owner='opponent') is True
    assert movement(edge, 1, owner='opponent') is False
    assert movement(edge, 2) is None


def test_manifest_depends_on_target_selection_even_when_exile_does_not_happen():
    graph, edge = built(owner=ref('target_1', via='controller-before-move'))
    (target,) = graph.select(Selector(0, 'became-target'))
    assert edge.player_link is not None
    assert edge.player_link.role == 'controller-before-move'
    assert edge.from_results == edge.player_link.selectors == (target.branch,)
    assert not edge.unresolved_actor
    assert movement(edge, 1) is None
    assert movement(edge, 1, owner='opponent') is False


def test_a_static_deck_position_cannot_witness_a_library_position():
    source = card('Top five', 'Sorcery', 'Exile the top five cards of your library.')
    move = dict(RESULT, event='card-exiled', subject=ref('selected'), result_id='gone')
    action = dict(SPELL, targets=[library_slot()], effects=[move], moves_library=True)
    graph = deck((source, packet(action)), watcher('card-exiled'), (card('Bear', 'Creature'), packet()))
    assert not graph.gaps
    query = observe(graph, Selector(0, 'card-exiled'), Selector(1, 'draw-a-card'), participant=2)
    assert not query.witnesses


@pytest.mark.parametrize('fragment', ['unsupported:bar', '   '])
def test_unsupported_stopping_predicate_cannot_publish_an_unbounded_move(fragment):
    source = card('Until', 'Sorcery', 'Exile cards from the top of your library until you exile a creature card.')
    slot = library_slot(top={'through': fragment})
    move = dict(RESULT, event='card-exiled', subject=ref('selected'))
    action = dict(SPELL, targets=[slot], effects=[move], moves_library=True)
    graph = deck((source, packet(action)))
    assert graph.gaps
    assert not graph.select(Selector(0, 'card-exiled'))


def test_result_alias_can_prove_membership_without_publishing_a_cast():
    source = card('Temporary access', 'Sorcery', 'Exile the top card of your library. You may cast it this turn.')
    selection = library_slot(top=1)
    move = dict(RESULT, event='card-exiled', subject=ref('selected'), result_id='gone')
    use = dict(RESULT, event='spell-cast', subject=ref('gone'), conditions=['You may cast it this turn.'])
    action = dict(SPELL, targets=[selection], effects=[move, use], moves_library=True)
    graph = deck((source, packet(action)), (card('Body', 'Creature'), packet()))
    (edge,) = graph.select(Selector(0, 'card-exiled'))
    assert not graph.select(Selector(0, 'spell-cast'))
    assignment = {'selected': (row('a', 1, position=1),)}

    def check(*identities):
        return graph.participants(edge, assignment, actor='p0', uses={(1, 'subject'): identities}).possible

    assert check('a') is True
    assert check('b') is False
    assert check('a', 'a') is False


def test_non_targeting_choice_supplies_its_controller_without_a_target_event():
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    source = card('Choice', 'Sorcery', 'Choose a creature. Its controller manifests the top card of their library.')
    chosen = named('body', eligible=dict(OBJ, zone='battlefield', fragment='t:creature'))
    slot = library_slot(owner=ref('body', via='controller-before-move'), top=1)
    slot['eligible']['destination'] = 'battlefield'
    move = dict(RESULT, event='card-manifested', subject=ref('selected'))
    action = dict(SPELL, targets=[chosen, slot], effects=[move], moves_library=True)
    graph = deck((source, packet(action)), (card('Body', 'Creature'), packet()), (card('Top', 'Land'), packet()))
    assert not graph.gaps
    assert not graph.select(Selector(0, 'became-target'))
    (edge,) = graph.select(Selector(0, 'card-manifested'))
    body = Member('creature', 'object', 1, owner='p0', controller='p1', zone='battlefield', token=False)
    for owner in ('p0', 'p1'):
        proposal = {'body': (body,), 'selected': (row('top', 1, owner=owner),)}
        assert graph.participants(edge, proposal, actor='p0').possible is (owner == 'p1')


def test_alternative_library_suppliers_cannot_bypass_their_individual_bounds():
    source = card('Ambiguous', 'Sorcery', 'Exile the top card of your library.')
    slots = [library_slot(id='one', top=1), library_slot(id='two', top=2)]
    move = dict(RESULT, event='card-exiled', subject=ref(['one', 'two']))
    action = dict(SPELL, targets=slots, effects=[move], moves_library=True)
    graph = deck((source, packet(action)))
    assert graph.gaps
    assert not graph.select(Selector(0, 'card-exiled'))
