"""A repeated keyword cites the fixed token even alongside a separate copy result."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import participant_assignments as pa
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, TOKEN, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_population import graveyard, guard

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical population checks')


def create(condition, clause, **fields):
    check = {'participant': ref('cards'), 'guard': guard(condition)}
    return effect(
        MAKE, result_id=None, quantity=1, tapped=True, optional=False, conditions=[clause], requires=[check], **fields
    )


def build(source, match, fragment, results, token):
    cards = named('cards', count={'kind': 'each'}, eligible=graveyard(fragment))
    action = dict(
        ACTION,
        kind='triggered',
        triggers=[match],
        participants=[cards],
        effects=results,
        missing_trigger=None,
        created_by=None,
    )
    return deck((source, packet(action, tokens=[{'definition': 'fixed', 'token': token}])))


COPY_CLAUSE = 'if seven or more land cards are in your graveyard'


def swarm(condition: str | None = 'event.count < 7', *, reverse=False, fixed=None, sibling=None, **changes):
    source = card(
        'Scouring Swarm',
        'Creature — Insect',
        "Whenever you sacrifice a land, create a tapped token that's a copy of this creature "
        'if seven or more land cards are in your graveyard. Otherwise, create a tapped 1/1 black '
        'Insect creature token with flying.',
    )
    copy = create(
        'event.count >= 7',
        COPY_CLAUSE,
        subject=ref('self'),
        rule='copy',
        definition=None,
    )
    make = create(condition, 'Otherwise', subject=dict(TOKEN, controller='you'), definition='fixed')
    if condition is None:
        make['requires'] = []
    results = [copy | (sibling or {}), make | (fixed or {})]
    token = dict(SPIRIT, type_line='Token Creature — Insect', colors=['B'], keywords=['flying'], lines=['flying'])
    return build(
        source,
        trigger('permanent-sacrificed', fragment='t:land', origin='battlefield'),
        't:land',
        results[::-1] if reverse else results,
        token | changes,
    )


def permits(graph, incoming, kind, n, complete=True):
    (edge,) = graph.select(Selector(0, 'token-created'))
    obj = edge.object_id if edge.trigger.subject == 'self' else 'land'
    event = Observation(
        incoming,
        {
            'object': obj,
            'actor': 'you',
            'object_controller': 'a',
            **({'origin': 'battlefield'} if kind == 'Land' else {}),
        },
        {obj: {'type_line': kind}},
        action=edge.source_id,
    )
    rows = tuple(
        pa.Member(f'card{i}', 'object', owner='a', zone='graveyard', token=False, resolution={'type_line': kind})
        for i in range(n)
    )
    proof = pa.ParticipantEvidence(edge, {'cards': rows}, {'cards': pa.CandidatePool(rows, complete)}, 'a')
    pending = Observation(
        'token-created',
        {'object': 'new', 'token': True, 'tapped': True, 'actor': 'you', 'object_controller': 'a', 'amount': 1},
        {},
        participants=proof,
        trigger=event,
    )
    return graph.replace_pending(edge, pending, ()).permitted


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('condition', ['event.count < 7', 'event.count <= 6'])
def test_fixed_token_keeps_its_own_population_check_and_no_copy_abilities(reverse, condition):
    graph = swarm(condition, reverse=reverse)
    assert graph.gaps
    (edge,) = graph.select(Selector(0, 'token-created'))
    assert edge.result_index == (0 if reverse else 1)
    assert edge.conditions == ('Otherwise',)
    (token,) = graph.tokens
    assert token.tapped and token.keywords == ('flying',) and token.original is None
    assert not any(edge.holder for edge in graph.abilities)
    assert permits(graph, 'permanent-sacrificed', 'Land', 6) is True
    assert permits(graph, 'permanent-sacrificed', 'Land', 7) is False
    assert permits(graph, 'permanent-sacrificed', 'Land', 6, False) is None
    assert permits(graph, 'permanent-dies', 'Land', 6) is False


@pytest.mark.parametrize('condition', ['event.count < 6', 'event.count == 0 || (event.count > 0 && event.count < 6)'])
def test_a_different_valid_predicate_stays_on_the_result_and_changes_the_answer(condition):
    graph = swarm(condition, reverse=True)
    (edge,) = graph.select(Selector(0, 'token-created'))
    assert edge.printed_result is not None
    (check,) = edge.printed_result.check
    assert check.guard.condition == condition
    assert permits(graph, 'permanent-sacrificed', 'Land', 0) is True
    assert permits(graph, 'permanent-sacrificed', 'Land', 5) is True
    assert permits(graph, 'permanent-sacrificed', 'Land', 6) is False
    assert permits(graph, 'permanent-sacrificed', 'Land', 5, False) is None


def test_malformed_condition_never_reaches_the_graph():
    with pytest.raises(ValidationError):
        swarm('event.count <')


def test_missing_or_contradictory_evidence_cannot_identify_the_fixed_alternative():
    for graph in (
        swarm(None),
        swarm(power=2),
        swarm(lines=['menace']),
        swarm(keywords=['menace'], lines=['menace']),
        swarm('event.count >= 7'),
        swarm('event.amount < 7'),
        swarm('event.count < 7 || event.amount == 0'),
    ):
        assert graph.gaps and not graph.tokens


@pytest.mark.parametrize(
    'changes',
    [
        {'fixed': {'conditions': [COPY_CLAUSE]}},
        {'fixed': {'conditions': [COPY_CLAUSE]}, 'sibling': {'conditions': ['Otherwise']}},
        {'fixed': {'conditions': ['Other']}},
        {'fixed': {'tapped': None}},
        {'fixed': {'quantity': 2}},
        {'sibling': {'conditions': []}},
        {'sibling': {'conditions': ['Otherwise']}},
        {'sibling': {'requires': []}},
        {'sibling': {'rule': None}},
        {'sibling': {'requires': [{'participant': ref('other'), 'guard': guard('event.count >= 7')}]}},
        {'sibling': {'definition': 'fixed'}},
    ],
)
def test_each_maker_needs_its_own_evidence(changes):
    graph = swarm(**changes)
    assert graph.gaps and not graph.tokens


def test_unsupported_copy_details_cannot_change_the_fixed_token():
    graph = swarm(sibling={'quantity': 2, 'tapped': None})
    assert graph.gaps
    assert permits(graph, 'permanent-sacrificed', 'Land', 6) is True
    assert permits(graph, 'permanent-sacrificed', 'Land', 7) is False


VILLAIN_CLAUSE = 'if there are two or more creature cards in your graveyard'


def troopers(clause):
    # Isolate the first result. The mill instruction is independent of the token definition.
    source = card(
        'HYDRA Troopers',
        'Creature — Human Soldier Villain',
        'When this creature enters, create a tapped 2/1 black Villain creature token with menace '
        'if there are two or more creature cards in your graveyard. Otherwise, mill two cards.',
    )
    make = create(
        'event.count >= 2',
        clause,
        subject=dict(TOKEN, controller='you'),
        definition='fixed',
    )
    token = dict(SPIRIT, type_line='Creature — Villain', power=2, colors=['B'], keywords=['menace'], lines=['Menace'])
    return build(source, trigger('creature-enters-battlefield', subject='self'), 't:creature', [make], token)


@pytest.mark.parametrize('clause', [VILLAIN_CLAUSE, VILLAIN_CLAUSE + '.'])
def test_hydra_troopers_tests_creatures_on_entry_for_its_villain(clause):
    graph = troopers(clause)
    (made,) = graph.tokens
    assert made.tapped and made.keywords == ('menace',)
    (edge,) = graph.select(Selector(0, 'token-created'))
    assert edge.conditions == (clause,)
    assert permits(graph, 'creature-enters-battlefield', 'Creature', 1) is False
    assert permits(graph, 'creature-enters-battlefield', 'Creature', 2) is True
    assert permits(graph, 'creature-enters-battlefield', 'Creature', 2, False) is None


@pytest.mark.parametrize('clause', ['Otherwise', 'menace', 'if there are two'])
def test_a_different_instruction_or_partial_citation_cannot_supply_the_villain(clause):
    graph = troopers(clause)
    assert graph.gaps and not graph.tokens
