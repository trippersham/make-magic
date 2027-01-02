"""A proposed counter can cite a card's destination without proving a second event."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_immediate_destination import HAND
from pipeline.transforms.strategy.tests.test_wc_pending_contract import counterspell, document
from pipeline.transforms.strategy.tests.test_wc_stack import ABILITY, EVENT, LEGEND


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def mixed():
    slot = named('focus', targeting=True, eligible={'one_of': [ABILITY, LEGEND]})
    effect = dict(RESULT, event=EVENT, subject=ref('focus'), unrestricted=True, optional=False)
    source = card('Intervene', 'Instant', 'Counter target activated ability, triggered ability, or legendary spell.')
    return deck(
        (source, document(dict(SPELL, targets=[slot], effects=[effect]))),
        (card('Legend', 'Legendary Creature'), document()),
    )


def test_physical_spell_in_a_mixed_counter_checks_only_a_supplied_destination():
    graph = mixed()
    (edge,) = graph.select(Selector(0, EVENT))
    target = Member('chosen', 'spell', 1, 'B', 'C', 'stack', facts={'is_card': True, 'copy': False})
    evidence = ParticipantEvidence(edge, {'focus': (target,)}, {}, 'A')
    facts = dict(target.facts, kind='spell', origin='stack', object='chosen', stack_identity='acting')

    def proposal(**changes):
        pending = Observation(EVENT, facts | changes, {'chosen': graph.cards[1]}, participants=evidence)
        return graph.replace_pending(edge, pending, ())

    bare = proposal()
    assert bare.observed and bare.observed.completed and 'destination' not in bare.observed.facts
    assert proposal(destination='graveyard').permitted is True
    for zone in ('hand', 'exile', 'library'):
        result = proposal(destination=zone)
        assert result.permitted is False and result.observed is None
    assert proposal(destination='graveyard', counterable=False).permitted is False
    assert proposal(destination='graveyard', copy=True).permitted is False
    assert proposal(destination='graveyard', object='acting').permitted is False
    assert proposal(destination='graveyard').permitted is True


@pytest.mark.parametrize('event', ['spell-countered', EVENT])
def test_counter_and_projection_respect_replacements_and_destination_guards(event):
    ordinary = card('Interruption', 'Instant', 'Counter target noncreature spell.')
    action = counterspell()
    action['effects'] = action['effects'][:1]
    guarded = dict(action, effects=[dict(action['effects'][0], guards=[HAND])])
    graph = deck(
        (ordinary, document(action)),
        (card('Force', 'Instant', FORCE), document(counterspell())),
        (card('Return', 'Instant', 'Counter target noncreature spell.'), document(guarded)),
    )
    assert not graph.gaps
    (plain,) = graph.select(Selector(0, event))
    (substituted,) = graph.select(Selector(1, event))
    (special,) = graph.select(Selector(2, event))
    assert substituted.replacement and substituted.replacement.role == 'cause'
    assert not graph.select(Selector(1, 'card-enters-graveyard'))
    facts = {'kind': 'spell', 'origin': 'stack', 'object': 'chosen', 'stack_identity': 'acting', 'is_card': True}

    def proposal(edge, **changes):
        pending = Observation(event, facts | changes, {'chosen': graph.cards[0]})
        return graph.replace_pending(edge, pending, ())

    assert proposal(plain, destination='graveyard').permitted is True
    assert proposal(plain, destination='exile').permitted is False
    assert proposal(plain, is_card=False, copy=True).permitted is True
    assert proposal(substituted, destination='exile').permitted is True
    bare = proposal(substituted)
    assert bare.observed and 'destination' not in bare.observed.facts
    assert proposal(special, destination='hand').permitted is True
    assert proposal(special, destination='graveyard').permitted is False
    assert proposal(special).permitted is None
