"""Participant affiliation and lethal assignment use only the supplied combat evidence."""

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    EMPTY,
    RESULT,
    TRIGGER,
    card,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_player_exclusions import (
    HIT,
    LINE,
    OTHER,
    PLAYER,
    RECIPIENT,
    THIRD,
    bound,
)
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_action_permissions import migrate


def packet(*abilities, **kwargs):
    raw = dict(EMPTY, abilities=list(abilities), **kwargs)
    return Extraction.model_validate(migrate(raw) if CANONICAL else raw)


def test_each_opponent_uses_the_same_source_affiliations_for_pool_and_selection():
    from pipeline.transforms.strategy.regulations import Source

    entry = dict(trigger('combat-damage-dealt', subject='self', actor='either', guards=[RECIPIENT]), role='source')
    group = dict(named('others', eligible=PLAYER, count={'kind': 'each'}), distinct_from=['trigger'])
    effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('others'), amount=1)
    doc = packet(dict(TRIGGER, triggers=[entry], targets=[group], effects=[effect]))
    graph = deck((card('Echo', 'Creature', LINE), doc))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    seats = Source(holder=edge.object_id, controller='me', active=True, opponents=('first', 'second'))
    pool = CandidatePool((Member('me', 'player'), HIT, OTHER, THIRD), complete=True)

    def assign(selected, source=seats):
        return graph.participants(
            edge,
            {'others': selected},
            pools={'others': pool},
            context=Observation('damage-dealt', {}, {}, trigger=bound(edge)).context(),
            actor='me',
            affiliations=source,
        ).possible

    assert assign((OTHER,)) is True
    assert assign((OTHER, THIRD)) is False
    assert assign((HIT, OTHER)) is False
    assert assign((OTHER,), seats.model_copy(update={'controller': 'other'})) is False
    assert assign((OTHER,), seats.model_copy(update={'holder': 'other'})) is False
    assert assign((OTHER,), seats.model_copy(update={'opponents': None})) is None
    same_team = seats.model_copy(update={'opponents': ('first', 'third')})
    assert assign((OTHER,), same_team) is False
    assert assign((THIRD,), same_team) is True
    assert assign((OTHER,)) is True


def test_trample_uses_only_the_named_blockers_mark_and_attacker_keywords():
    from pipeline.transforms.strategy.combat_events import trample_assignment

    claim = dict(BASE, keyword=KeywordUse(name='trample', clause='Trample').model_dump())
    graph = deck((card('Attacker', 'Creature', 'Trample'), packet(keywords=[claim])))
    (edge,) = graph.traverse().with_property('trample')
    attack = {'object': '0', 'attacking': True, 'attack_target': 'b', 'attack_target_kind': 'player'}
    guard = {'type_line': 'Creature', 'toughness': '3', 'marked': 2, 'keywords': ['Deathtouch']}

    def split(blocker, *, keywords=(), n=1, remaining=None):
        objects = {'0': {'keywords': list(keywords)}, 'guard': blocker, 'other': guard}
        return trample_assignment(
            graph,
            edge,
            Observation('creature-attacks', attack, objects),
            available=4,
            lethal={'guard': remaining},
            assigned={'guard': n, 'b': 4 - n},
        )

    assert split(guard) is True
    assert split(dict(guard, marked=1)) is False
    assert split(dict(guard, marked=None)) is None
    assert split(dict(guard, marked=False)) is None
    assert split(dict(guard, toughness='*')) is None
    assert split(guard, remaining=2) is False
    fresh = dict(guard, marked=0)
    assert split(fresh, keywords=('Deathtouch',)) is True
    assert split(fresh, keywords=('Deathtouch',), n=0) is False
    assert split(fresh, keywords=('First strike',)) is False
    assert split(guard) is True


def test_combat_excess_uses_the_surviving_dealer_and_the_same_creature():
    graph = deck((card('Blocker', 'Creature', ''), packet()))
    body = {'type_line': 'Creature', 'marked': 0, 'toughness': '7'}
    dealer = {'type_line': 'Creature', 'keywords': ['Deathtouch']}

    def excess(points, *, source=dealer, target=body, **extra):
        hit = Observation(
            'combat-damage-dealt',
            dict(
                object='victim',
                dealer='attacker',
                source='other',
                actor='opponent',
                dealer_controller='you',
                victim_type='creature',
                amount=points,
                combat=True,
                **extra,
            ),
            {'victim': target, 'attacker': source, 'other': dealer},
        )
        outcome = graph.external_damage(hit, ())
        assert outcome.observed
        return outcome.observed.facts.get('excess_damage')

    assert excess(2) == 1
    assert excess(1) == 0
    assert excess(3, source=dict(dealer, keywords=[])) == 0
    assert excess(3, source=dict(dealer, keywords=[]), target=dict(body, marked=5)) == 1
    assert excess(2, source={}) is None
    assert excess(2, target=dict(body, marked=None)) is None
    assert excess(2, target=dict(body, toughness='*')) is None
    assert excess(2, target=dict(body, type_line='Artifact Creature Planeswalker')) is None
    assert excess(2, excess_damage=None) is None
    assert excess(2) == 1
