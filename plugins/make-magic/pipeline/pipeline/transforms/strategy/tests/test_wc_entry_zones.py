"""One shared land selection with two movement routes, exercised through the graph."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical selection alternatives')
LAND = card('Forest', 'Basic Land — Forest', '')


def guard(condition):
    return {'fragment': '', 'slot': 'object', 'snapshot': 'resolution', 'condition': condition}


def entry_graph(*, typed, reverse=False, entry_origin='hand', form='guards', checked='lands'):
    # The land mode of Riveteers Confluence. Keep the targeting and mode
    # machinery out of this check of the two movement routes.
    source = card(
        'Riveteers Confluence',
        'Sorcery',
        'You may put a land card from your hand or graveyard onto the battlefield tapped.',
    )
    participant, put, back = routes(typed, reverse, entry_origin, 1)
    results = [dict(put, guards=[])] if form == 'combined' else [put, back]
    if form == 'requires':
        for result in results:
            result['requires'] = [{'participant': ref(checked), 'guard': result['guards'].pop()}]
    spell = dict(ACTION, kind='spell', additional=None, participants=[participant], effects=results)
    return deck((source, packet(spell)))


def routes(typed, reverse, entry_origin, amount):
    choices = []
    for zone in ('hand', 'graveyard'):
        guards = [guard('event.object_owner == event.actor')]
        if not typed:
            guards.append(guard(f'event.origin == "{zone}"'))
        choices.append(
            dict(
                OBJ,
                fragment='t:land',
                zone=zone if typed else None,
                destination='battlefield',
                token=False,
                snapshot='resolution',
                controller='either',
                guards=guards,
            )
        )
    if reverse:
        choices.reverse()
    # Zero cards declines the shared offer. A selected card gets no second choice.
    participant = named('lands', eligible={'one_of': choices}, count={'kind': 'up-to', 'amount': amount})
    common = {'subject': ref('lands'), 'tapped': True, 'optional': False}
    put = effect(event='land-enters-battlefield', guards=[guard(f'event.origin == "{entry_origin}"')], **common)
    back = effect(
        event='recursion-from-graveyard',
        destination='battlefield',
        entry_controller='you',
        guards=[guard('event.origin == "graveyard"')],
        **common,
    )
    return participant, put, back


@pytest.mark.parametrize('typed,reverse', [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize('form', ['guards', 'combined', 'requires'])
def test_one_choice_is_checked_on_the_correct_entry(typed, reverse, form):
    graph = entry_graph(typed=typed, reverse=reverse, form=form)
    assert not graph.gaps
    for event, zone, other in [
        ('land-enters-battlefield', 'hand', 'graveyard'),
        ('recursion-from-graveyard', 'graveyard', 'hand'),
    ]:
        (edge,) = graph.select(Selector(0, event))

        def enters(actual, *, claimed=zone, edge=edge, event=event, owner='you', tapped=True):
            land = Member(
                'card', 'object', owner=owner, zone=actual, token=False, resolution=LAND, facts={'origin': claimed}
            )
            proof = ParticipantEvidence(edge, {'lands': (land,)}, {}, 'you')
            facts = {
                'object': 'card',
                'object_owner': 'you',
                'object_controller': 'you',
                'actor': 'you',
                'origin': claimed,
                'destination': 'battlefield',
                'token': False,
                'tapped': tapped,
                'source': '0',
            }
            pending = Observation(event, facts, {'card': LAND}, participants=proof, resolution={'card': LAND})
            return graph.replace_pending(edge, pending, ()).permitted

        assert enters(zone) is True
        assert enters(other) is False
        assert enters('exile') is False
        assert enters(zone, claimed=other) is False
        assert enters(zone, owner='opponent') is False
        assert enters(zone, tapped=False) is False
        assert enters(None) is None
        assert enters(zone) is True


def test_entry_cannot_borrow_a_requirement_on_another_participant():
    graph = entry_graph(typed=True, form='requires', checked='self')
    assert graph.gaps
    assert not graph.select(Selector(0, 'land-enters-battlefield'))
    assert not graph.select(Selector(0, 'recursion-from-graveyard'))


def test_missing_zone_arm_cannot_supply_an_entry():
    graph = entry_graph(typed=True, entry_origin='exile')
    assert graph.gaps
    assert not graph.select(Selector(0, 'land-enters-battlefield'))


@pytest.mark.parametrize('combined', [False, True])
def test_untargeted_entries_still_need_a_legal_damage_target(combined):
    from pipeline.transforms.strategy.action_values import action_values

    source = card(
        "Worldsoul's Rage",
        'Sorcery',
        "Worldsoul's Rage deals X damage to any target. "
        'Put up to X land cards from your hand and/or graveyard onto the battlefield tapped.',
        mana_cost='{X}{R}{G}',
    )
    value = {'from': 'action', 'property': 'effective_x'}
    lands, put, back = routes(True, False, 'hand', value)
    target = named(
        'victim',
        targeting=True,
        eligible={
            'one_of': {
                'player': {'kind': 'player', 'player': 'either', 'guards': []},
                'permanent': dict(
                    OBJ, fragment='(t:creature or t:planeswalker or t:battle)', zone='battlefield', controller='either'
                ),
            }
        },
    )
    hit = effect(event='damage-dealt', recipient=ref('victim'), source=ref('self'), amount=value, optional=False)
    entries = [dict(put, guards=[])] if combined else [put, back]
    spell = dict(ACTION, kind='spell', additional=None, participants=[target, lands], effects=[hit, *entries])
    graph = deck((source, packet(spell)))
    assert not graph.gaps
    permanent = Member('victim', 'object', zone='battlefield', controller='opponent')
    image = {'type_line': 'Creature'}

    def enters(event, zone, current, x=1):
        (edge,) = graph.select(Selector(0, event))
        use = action_values(graph, edge, identity='cast', actor='you', chosen_x=x)
        land = Member('card', 'object', owner='you', zone=zone, token=False, resolution=LAND)
        proof = ParticipantEvidence(edge, {'victim': (permanent,), 'lands': (land,)}, {}, 'you')
        facts = {
            'object': 'card',
            'object_owner': 'you',
            'object_controller': 'you',
            'actor': 'you',
            'origin': zone,
            'destination': 'battlefield',
            'token': False,
            'tapped': True,
            'source': '0',
            'cast_id': 'cast',
        }
        pending = Observation(
            event,
            facts,
            {'card': LAND, 'victim': image},
            participants=proof,
            resolution={'card': LAND, 'victim': current},
            announcement=use,
        )
        return graph.replace_pending(edge, pending, ()).permitted

    for event, zone in [('land-enters-battlefield', 'hand'), ('recursion-from-graveyard', 'graveyard')]:
        assert enters(event, zone, image) is True
        assert enters(event, zone, {'type_line': 'Land'}) is False
        assert enters(event, zone, dict(image, zone='exile')) is False
        assert enters(event, zone, {}, 1) is None
        assert enters(event, zone, image, 0) is False
        assert enters(event, zone, {'type_line': 'Planeswalker'}) is True
