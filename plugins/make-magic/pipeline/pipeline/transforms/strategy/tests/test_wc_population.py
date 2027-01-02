"""Counts on direct graph results use complete occurrence evidence at resolution."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import participant_assignments as pa
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, SPIRIT, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_population_quantities import CHANGE, SIZE
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect

SPELL = dict(ACTION, kind='spell', additional=None)
pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical population declarations')


def guard(condition):
    return {'fragment': '', 'slot': 'object', 'snapshot': 'resolution', 'condition': condition}


def graveyard(fragment='t:creature'):
    return dict(
        OBJ,
        zone='graveyard',
        controller='either',
        token=False,
        snapshot='resolution',
        fragment=fragment,
        guards=[guard('event.object_owner == event.actor')],
    )


def creature(identity, owner='a'):
    return pa.Member(
        identity, 'object', owner=owner, zone='graveyard', token=False, resolution={'type_line': 'Creature — Elf'}
    )


def build(source, action, result, eligible, **changes):
    slot = named('team', count={'kind': 'each'}, eligible=eligible)
    slot.update(changes)
    return deck((source, packet(dict(action, participants=[slot], effects=[result]))))


def songs(eligible, **changes):
    source = card('Songs of the Damned', 'Instant', 'Add {B} for each creature card in your graveyard.')
    result = mana('B', SIZE)
    return build(source, SPELL, result, eligible, **changes)


def read(graph, edge, *members, complete=True, affiliations=None):
    evidence = pa.Population(
        edge, 'team', 'a', 'resolution', pa.CandidatePool(members, complete), affiliations=affiliations
    )
    return graph.population_value(edge, evidence, actor='a')


def test_songs_counts_cards_by_owner_and_requires_a_complete_graveyard():
    graph = songs(graveyard())
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'mana-produced']
    own = creature('one')
    other = replace(creature('other', 'b'), controller='a', facts={'object_owner': 'a'})
    proof = read(
        graph, edge, own, other, replace(creature('hand'), zone='hand'), replace(creature('token'), token=True)
    )
    assert edge.quantity is None and proof.amount == 1 and proof.members == ('one',)
    assert read(graph, edge, other).amount == 0
    assert read(graph, edge, own, complete=False).amount is None
    for missing in ('zone', 'token', 'owner', 'resolution'):
        assert read(graph, edge, replace(own, **{missing: None})).amount is None
    with pytest.raises(ValueError):
        read(graph, edge, own, own)

    def proposed(amount, evidence=None):
        pending = Observation(
            'mana-produced',
            {'object': edge.object_id, 'actor': 'you', 'amount': amount, 'mana_symbol': 'B'},
            {},
            participants=evidence,
        )
        return graph.replace_pending(edge, pending, ()).permitted

    supplied = pa.ParticipantEvidence(edge, {'team': (own,)}, {'team': pa.CandidatePool((own, other), True)}, 'a')
    assert proposed(1, supplied) is True
    assert proposed(2, supplied) is False
    assert proposed(1) is None
    assert proposed(1, replace(supplied, assignments={'team': (other,)})) is False


@pytest.mark.parametrize(
    'change',
    [
        {'controller': 'you'},
        {'token': None},
        {'zone': 'hand'},
        {'snapshot': 'objects'},
        {'guards': [guard('event.object_owner == event.actor || event.tapped')]},
    ],
)
def test_unbound_or_wrong_graveyard_domains_are_not_populations(change):
    graph = songs(dict(graveyard(), **change))
    assert graph.gaps and not any(a.output and a.output.event == 'mana-produced' for a in graph.abilities)


@pytest.mark.parametrize(
    ('guards', 'members'),
    [
        ([guard('event.object_owner == event.actor')], ('own',)),
        ([guard('candidate.owner == actor.identity')], ('own',)),
        ([guard('event.owner == event.actor')], ('own',)),
        ([guard('event.zone == "graveyard" && !event.token && event.owner == event.actor')], ('own',)),
        ([guard('event.origin == "graveyard" && event.owner == event.actor')], ('own',)),
        ([], ('own', 'other')),
        ([guard('event.object_owner != event.actor')], ('other',)),
    ],
)
def test_songs_graph_distinguishes_missing_or_reversed_owner_filter(guards, members):
    """A legal filter can misrepresent Songs. Only the stated owner may satisfy its expected witness."""
    graph = songs(dict(graveyard(), guards=guards))
    assert not graph.gaps
    edge = next(a for a in graph.abilities if a.output and a.output.event == 'mana-produced')
    own, other = creature('own'), creature('other', 'b')
    assert read(graph, edge, own, other).members == members
    assignment = graph.participants(
        edge, {'team': (own,)}, pools={'team': pa.CandidatePool((own, other), True)}, actor='a'
    )
    assert assignment.possible is (members == ('own',))


def threshold(condition='event.count >= 7', **changes):
    text = 'Threshold — This creature gets +7/+7 as long as there are seven or more cards in your graveyard.'
    check = {'participant': ref('team'), 'guard': guard(condition)}
    result = effect(CHANGE, delta={'power': 7, 'toughness': 7, 'per': None}, requires=[check], optional=False)
    return build(card('Krosan Beast', 'Creature — Squirrel Beast', text), STATIC, result, graveyard(''), **changes)


def test_threshold_is_a_single_bonus_not_a_rate():
    graph = threshold()
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == CHANGE['event']]
    holder = pa.Member(edge.object_id, 'object', controller='a', zone='battlefield')
    rows = tuple(creature(f'elf{i}') for i in range(8))
    assert graph.population_value(edge).power is None
    for n, expected in [(0, 0), (6, 0), (7, 7), (8, 7)]:
        proof = read(graph, edge, holder, *rows[:n], creature('other', 'b'))
        assert (proof.amount, proof.power, proof.toughness) == (n, expected, expected)
    assert read(graph, edge, *rows).power is None
    assert read(graph, edge, holder, *rows, complete=False).power is None
    with pytest.raises(ValueError):
        read(graph, edge, replace(holder, controller='b'), *rows)


def test_threshold_must_read_one_local_exhaustive_population():
    for graph in (
        threshold('event.amount >= 7'),
        threshold('event.count >= 7 || event.paid'),
        threshold(id='other'),
        threshold(count={'kind': 'any'}),
    ):
        assert graph.gaps and not graph.abilities


def test_mana_geyser_checks_each_opposing_land_at_resolution():
    source = card('Mana Geyser', 'Sorcery', 'Add {R} for each tapped land your opponents control.')
    result = mana('R', SIZE)
    eligible = dict(
        OBJ,
        zone='battlefield',
        controller='opponent',
        fragment='t:land',
        snapshot='resolution',
        guards=[guard('event.tapped')],
    )
    graph = build(source, SPELL, result, eligible)
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'mana-produced']
    enemy = pa.Member(
        'land', 'object', controller='b', zone='battlefield', facts={'tapped': True}, resolution={'type_line': 'Land'}
    )
    others = (
        replace(enemy, identity='own', controller='a'),
        replace(enemy, identity='up', facts={'tapped': False}),
        replace(enemy, identity='elf', resolution={'type_line': 'Creature — Elf'}),
    )
    from pipeline.transforms.strategy.regulations import Source

    roster = Source(holder=edge.object_id, controller='a', active=True, opponents=('b', 'c'))
    assert read(graph, edge, enemy).amount is None
    assert read(graph, edge, *others, affiliations=roster).amount == 0
    assert (
        read(graph, edge, enemy, *others, replace(enemy, identity='third', controller='c'), affiliations=roster).amount
        == 2
    )
    for change in ({'controller': None}, {'facts': {}}, {'facts': {'tapped': 1}}, {'resolution': None}):
        assert read(graph, edge, replace(enemy, **change), affiliations=roster).amount is None
    # These two legal declarations are wrong for Mana Geyser. The printed witness
    # must fail even when the reversed filter happens to yield the right amount.
    for guards, members in (([], ('land', 'up')), ([guard('!event.tapped')], ('up',))):
        altered = build(source, SPELL, result, dict(eligible, guards=guards))
        assert not altered.gaps
        changed = next(a for a in altered.abilities if a.output and a.output.event == 'mana-produced')
        assert read(altered, changed, enemy, *others, affiliations=roster).members == members
        proof = altered.participants(
            changed,
            {'team': (enemy,)},
            pools={'team': pa.CandidatePool((enemy, *others), True)},
            actor='a',
            affiliations=roster,
        )
        assert proof.possible is False


def test_mill_counts_the_controllers_lessons_even_when_the_target_is_an_opponent():
    source = card(
        'Master Pakku',
        'Legendary Creature — Human Advisor Ally',
        'Whenever Master Pakku becomes tapped, target player mills X cards, '
        'where X is the number of Lesson cards in your graveyard.',
    )
    target = named('target_player', targeting=True, eligible={'kind': 'player', 'player': 'either', 'guards': []})
    lessons = named('team', count={'kind': 'each'}, eligible=graveyard('t:lesson'))
    action = dict(
        ACTION,
        kind='triggered',
        missing_trigger=None,
        created_by=None,
        triggers=[trigger('became-tapped', subject='self')],
        participants=[target, lessons],
        effects=[effect(event='mill', subject=ref('target_player'), quantity=SIZE, optional=False)],
    )
    graph = deck((source, packet(action)))
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'mill']
    own = replace(creature('one'), resolution={'type_line': 'Sorcery — Lesson'})
    other = replace(own, identity='other', owner='b')
    choices = {'team': (own,), 'target_player': (pa.Member('b', 'player'),)}
    pool = pa.CandidatePool((own, other, creature('elf')), True)
    evidence = pa.ParticipantEvidence(edge, choices, {'team': pool}, 'a')
    tap = Observation(
        'became-tapped', {'object': edge.object_id, 'actor': 'you', 'object_controller': 'a'}, {}, action=edge.source_id
    )

    def check(n, who='b', incoming: Observation | None = tap):
        pending = Observation(
            'mill', {'actor': 'opponent', 'object': who, 'amount': n}, {}, participants=evidence, trigger=incoming
        )
        return graph.replace_pending(edge, pending, ()).permitted

    assert check(1) is True
    assert check(2) is False
    assert check(1, 'a') is False
    assert check(1, incoming=None) is None
    assert check(1, incoming=replace(tap, facts={'object': edge.object_id, 'actor': 'you'})) is None
    assert check(1, incoming=replace(tap, facts={**tap.facts, 'object_controller': 'b'})) is False


def test_illuminate_history_uses_the_graveyard_at_the_token_instruction():
    # Isolate the last instruction. The caller supplies the post-discard, post-draw pool.
    source = card(
        'Illuminate History',
        'Sorcery — Lesson',
        'Discard any number of cards, then draw that many cards. '
        'Then if there are seven or more cards in your graveyard, create a 3/2 red and white Spirit creature token.',
    )
    check = {'participant': ref('team'), 'guard': guard('event.count >= 7')}
    create = effect(MAKE, quantity=1, optional=False, requires=[check])
    slot = named('team', count={'kind': 'each'}, eligible=graveyard(''))
    spirit = dict(SPIRIT, power=3, toughness=2, colors=['R', 'W'])
    action = dict(SPELL, participants=[slot], effects=[create])
    graph = deck((source, packet(action, tokens=[{'definition': 'spirit', 'token': spirit}])))
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'token-created']
    assert edge.quantity == 1

    def check_creation(n, complete=True):
        rows = tuple(creature(f'card{i}') for i in range(n))
        proof = pa.ParticipantEvidence(edge, {'team': rows}, {'team': pa.CandidatePool(rows, complete)}, 'a')
        pending = Observation(
            'token-created',
            {'actor': 'you', 'object': 'new', 'token': True, 'amount': 1, 'count': 99},
            {'new': {'type_line': 'Creature — Spirit'}},
            participants=proof,
        )
        return graph.replace_pending(edge, pending, ()).permitted

    assert check_creation(6) is False
    assert check_creation(7) is True
    assert check_creation(7, False) is None


def test_spider_spawning_cannot_invent_a_token_count_without_the_selected_graveyard():
    source = card(
        'Spider Spawning',
        'Sorcery',
        'Create a 1/2 green Spider creature token with reach for each creature card in your graveyard.',
    )
    team = named('team', count={'kind': 'each'}, eligible=graveyard())
    create = effect(MAKE, quantity=SIZE, optional=False, definition='spider')
    spider = dict(SPIRIT, type_line='Token Creature — Spider', colors=['G'], power=1, toughness=2, keywords=['reach'])
    graph = deck(
        (
            source,
            packet(
                dict(SPELL, participants=[team], effects=[create]), tokens=[{'definition': 'spider', 'token': spider}]
            ),
        )
    )
    assert not graph.gaps
    edge = next(e for e in graph.abilities if e.output and e.output.event == 'token-created')
    for n in (1, 99):
        pending = Observation(
            'token-created',
            {'object': 'new', 'actor': 'you', 'token': True, 'amount': n},
            {'new': {'type_line': 'Creature — Spider'}},
        )
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is None and outcome.observed is None
