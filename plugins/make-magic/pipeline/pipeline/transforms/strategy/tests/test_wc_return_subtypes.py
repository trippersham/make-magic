"""An entry listener sees a linked creature type setter only on the completed return."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_characteristics as changes
from pipeline.transforms.strategy.entrant_copy import _copiable
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

MOVE = 'recursion-from-graveyard'
ENTRY = 'permanent-enters-battlefield'
LINE = 'Artifact Creature — Equipment Elf'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def issuer(name, subtype=None):
    text = 'Return target creature card from a graveyard to the battlefield under your control.'
    target = named(targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='graveyard', controller='either'))
    move = dict(
        RESULT,
        event=MOVE,
        subject=ref('chosen'),
        destination='battlefield',
        entry_controller='you',
        tapped=None,
        result_id='body',
        optional=False,
        conditions=['under your control'],
    )
    effects: list[dict] = [move]
    if subtype:
        text += f' It is a {subtype} and loses its other creature types.'
        change = {
            'kind': 'characteristics',
            'subject': ref('body'),
            'duration': 'indefinite',
            'clause': text,
            'changes': [{'kind': 'creature-types', 'types': [subtype]}],
        }
        effects.append(dict(RESULT, after=[ref('body', 'action')], provision=change))
    return card(name, 'Sorcery', text), declaration(dict(SPELL, targets=[target], effects=effects))


def listener(subtype, snapshot, fragment=None):
    port = trigger(ENTRY, subject='other', fragment=fragment or f't:{subtype}', snapshot=snapshot)
    source = card(subtype, 'Enchantment', f'Whenever another {subtype} enters under your control, draw a card.')
    return source, declaration(dict(TRIGGER, triggers=[port], effects=[DRAW]))


def build(snapshot='objects'):
    graph = deck(
        issuer('Changed', 'Zombie'),
        issuer('Plain'),
        (card('Entrant', LINE), packet()),
        *(listener(t, snapshot) for t in ('elf', 'zombie', 'equipment')),
        listener('Zombie Equipment', snapshot, 'type:zombie t:equipment -t:elf'),
    )
    assert not graph.gaps, graph.gaps
    rows = {'picked': graph.cards[2]}
    member = Member('picked', 'object', 2, owner='you', zone='graveyard', token=False)
    facts = {
        'actor': 'you',
        'object': 'picked',
        'object_owner': 'you',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
    }
    offer = Observation(MOVE, facts, rows, rows)
    return graph, offer, member


def returned(graph, offer, member, position=0):
    (edge,) = graph.select(Selector(position, MOVE))
    selection = ParticipantEvidence(edge, {'chosen': (member,)}, {}, 'you') if member else None
    return graph.replace_pending(edge, replace(offer, participants=selection), ())


def heard(graph, outcome):
    return tuple(
        graph.matches_outcome(edge, outcome) for pos in (3, 4, 5) for edge in graph.select(Selector(pos, 'draw-a-card'))
    )


@pytest.mark.parametrize('snapshot', ['objects', 'resolution'])
def test_linked_subtype_changes_only_the_listener_view(snapshot):
    graph, offer, member = build(snapshot)
    changed = returned(graph, offer, member)
    plain = returned(graph, offer, member, 1)
    assert changed.observed and plain.observed
    assert heard(graph, plain) == (True, False, True)
    assert heard(graph, changed) == (False, True, True)
    assert heard(graph, plain) == (True, False, True)
    (mixed,) = graph.select(Selector(6, 'draw-a-card'))
    assert graph.matches_outcome(mixed, plain) is False
    assert graph.matches_outcome(mixed, changed) is True
    assert changed.observed.objects['picked']['type_line'] == graph.card_at_rest(2)['type_line'] == LINE
    assert changed.observed.resolution and offer.resolution
    template = replace(member, resolution=changed.observed.resolution['picked'])
    assert _copiable(template)['type_line'] == offer.resolution['picked']['type_line'] == LINE


def test_missing_selection_cannot_prove_either_creature_subtype():
    graph, offer, member = build()
    unknown = returned(graph, offer, None)
    assert unknown.observed
    assert heard(graph, unknown) == (None, None, True)
    assert heard(graph, returned(graph, offer, member)) == (False, True, True)


def test_wrong_target_cannot_supply_the_changed_type():
    graph, offer, member = build()
    wrong = returned(graph, offer, replace(member, identity='other'))
    if CANONICAL:
        assert not wrong.observed
        assert heard(graph, wrong) == (False, False, False)
    else:
        # The legacy contract admits proposals without binding the target.
        assert heard(graph, wrong)[:2] == (None, None)
    assert heard(graph, returned(graph, offer, member)) == (False, True, True)


def test_incomplete_receipts_and_withheld_setters_do_not_prove_a_type():
    graph, offer, member = build()
    outcome = returned(graph, offer, member)
    assert outcome.observed
    (bound,) = graph.provisions
    partial = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge is not bound.edge))
    assert heard(partial, outcome)[:2] == (None, None)
    swapped = replace(outcome.observed, participants=None)
    assert heard(graph, replace(outcome, observed=swapped))[:2] == (None, None)
    assert heard(graph, returned(graph, offer, member, 1)) == (True, False, True)
    assert heard(graph, outcome) == (False, True, True)


def test_listener_requires_the_projected_delta_on_the_exact_occurrence(monkeypatch):
    graph, offer, member = build()
    outcome = returned(graph, offer, member)
    project = changes.project

    def unresolved(deck, bound, body, **kwargs):
        (witness,) = kwargs['witnesses']
        assert witness.edge is outcome.producer and witness.members == (body,) and witness.satisfied
        assert body.identity == member.identity and body.zone == 'battlefield'
        assert kwargs['assignments'] == {'chosen': (member,)}
        kwargs['witnesses'] = ()
        return project(deck, bound, body, **kwargs)

    with monkeypatch.context() as isolated:
        isolated.setattr(changes, 'project', unresolved)
        assert heard(graph, outcome) == (None, None, True)
    assert heard(graph, outcome) == (False, True, True)
