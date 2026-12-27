"""Linked grants bind a printed activation to a different, eligible holder."""

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    DRAW,
    OBJ,
    RESULT,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_trigger_links import CLAUSE, EXILE, activation, reaction
from pipeline.transforms.strategy.token_rules import Cost

RECIPIENTS = 'Creatures you control with +1/+1 counters on them'
DONORS = 'all creature cards exiled with this artifact'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def relic(
    name='Relic',
    *,
    source='self',
    counter='+1/+1',
    kind='activated',
    fragment='t:creature',
    include=True,
    donors=DONORS,
    counter_fragment='',
):
    clause = f'{RECIPIENTS} have all activated abilities of {donors}.'
    lines = [clause, f'{EXILE} {CLAUSE}']
    guard = {
        'slot': 'object',
        'fragment': counter_fragment,
        'snapshot': 'objects',
        'mv_above': None,
        'bind': [{'fact': 'counter_kind', 'op': 'eq', 'value': counter}],
    }
    requires = {
        'clause': RECIPIENTS,
        'window': 'on-holder',
        'endpoint': {
            'event': 'counter-placed',
            'actor': 'either',
            'subject': 'self',
            'fragment': '',
            'guards': [guard],
        },
    }
    data = {
        'kind': kind,
        'source': ref(source),
        'eligible': dict(OBJ, zone='exile', fragment=fragment, token=False, controller='either'),
    }
    grant = dict(
        RESULT,
        event='ability-granted',
        granted_keyword=None,
        granted_ability=None,
        grant_amount=None,
        inherit=data,
        until='while-source-applies',
        optional=False,
        conditions=[RECIPIENTS, donors],
        requires=[requires],
        subject=dict(OBJ, zone='battlefield', controller='you', fragment='t:creature'),
    )
    static = dict(ACTION, kind='static', modifies=None, moves_library=False, effects=[grant])
    others = [dict(activation(), line=2), reaction(line=2)] if include else []
    return card(name, 'Artifact', '\n'.join(lines)), packet(static, *others, ignored=[] if include else [2])


def draw(name, kind='Creature'):
    return card(name, kind, '{T}: Draw a card.'), packet(dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW]))


def test_only_linked_creature_activations_can_move_to_a_counter_recipient():
    graph = deck(relic(), draw('Archivist'), draw('Tome', 'Artifact'), (card('Ally', 'Creature'), packet()))
    assert not graph.gaps
    walk = graph.traverse()
    (route,) = walk.inherited_activations
    assert route.grant.position == route.exile.position == 0
    assert route.donor.position == 1 and route.donor.cost and route.donor.cost.tap
    assert route.recipient.participant == ('printed', 3)
    assert route.recipient.source.output and route.recipient.source.output.event == 'counter-placed'
    assert route.donor.output and route.donor.output.event == 'draw-a-card'
    assert not any(x.position == 3 and x.output and x.output.event == 'draw-a-card' for x in graph.abilities)


def test_another_holder_cannot_rescue_a_missing_linked_ability():
    graph = deck(relic(include=False), relic('Other'), draw('Archivist'), (card('Ally', 'Creature'), packet()))
    assert 0 in graph.incomplete
    routes = graph.traverse().inherited_activations
    assert routes and all(r.grant.position == r.exile.position == 1 for r in routes)


@pytest.mark.parametrize(
    'changes', [{'kind': 'triggered'}, {'source': 'trigger'}, {'counter': 'charge'}, {'fragment': 't:artifact'}]
)
def test_mismatched_declaration_is_a_gap(changes):
    graph = deck(relic(**changes), draw('Archivist'), (card('Ally', 'Creature'), packet()))
    assert 0 in graph.incomplete
    assert not graph.traverse().inherited_activations


def test_one_activation_keeps_all_results_and_distinct_donors():
    # The same grant can read two different exiled cards. One paid use
    # of either ability cannot borrow the other one's payment.
    life = dict(RESULT, event='lifegain', quantity=1, subject=ref('you'))
    donor = card('Scribe', 'Creature', '{2}: Draw a card. You gain 1 life.')
    doc = packet(dict(ACT, cost=Cost(mana='{2}').model_dump(), effects=[DRAW, life]))
    g = deck(relic(), (donor, doc), draw('Archivist'), (card('Ally', 'Creature'), packet()))
    assert not g.gaps
    routes = [r for r in g.traverse().inherited_activations if r.recipient.position == 3]
    assert len(routes) == 2
    scribe, archivist = sorted(routes, key=lambda r: r.donor.position)
    assert {e.output.event for e in scribe.results if e.output} == {'draw-a-card', 'lifegain'}
    assert scribe.donor.cost and scribe.donor.cost.mana == '{2}'
    assert archivist.donor.cost and archivist.donor.cost.tap


def test_exile_without_a_counter_source_does_not_grant_any_activation():
    source, doc = relic()
    source['oracle_text'] = source['oracle_text'].removesuffix(' ' + CLAUSE)
    partial = doc.model_copy(update={'abilities': doc.abilities[:2]})
    g = deck((source, partial), draw('Archivist'), (card('Ally', 'Creature'), packet()))
    assert not g.gaps
    assert not g.traverse().inherited_activations


def test_the_linked_card_type_can_differ_from_the_recipient_type():
    source = relic('Archive', fragment='t:artifact', donors='all artifact cards exiled with Archive')
    graph = deck(source, draw('Scribe'), draw('Tome', 'Artifact'), (card('Ally', 'Creature'), packet()))
    assert not graph.gaps
    routes = graph.traverse().inherited_activations
    assert routes and {r.donor.position for r in routes} == {2}
    assert {r.recipient.position for r in routes} == {1, 3}


def test_uncited_recipient_restriction_is_not_silently_accepted():
    graph = deck(relic(counter_fragment='t:artifact'), draw('Scribe'), (card('Ally', 'Creature'), packet()))
    assert 0 in graph.incomplete
    assert not graph.traverse().inherited_activations
