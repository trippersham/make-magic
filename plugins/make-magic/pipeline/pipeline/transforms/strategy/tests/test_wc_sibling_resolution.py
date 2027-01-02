"""Selection and resolution share an action, even when the result has another subject."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_response_shapes import COUNTER, responding
from pipeline.transforms.strategy.tests.test_wc_reversal import ORIGINAL, scenario

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct contract')


def test_player_protection_checks_the_targeted_seat_and_the_same_spell():
    clause = 'Counter target spell that targets you or a permanent you control.'
    rule = dict(COUNTER, clause=clause, protects_you=True)
    graph = deck(
        (card('Hindering Light', 'Instant', clause), packet(responding(rule))),
        (card('Rebuff the Wicked', 'Instant', str(COUNTER['clause'])), packet(responding(COUNTER))),
    )
    assert not graph.gaps
    selected = Member('bolt', 'spell', controller='B', zone='stack')

    def choose(position=0, **changes):
        (edge,) = graph.select(Selector(position, 'spell-countered'))
        facts = {
            'object': 'A',
            'kind': 'player',
            'targeting_source': 'bolt',
            'targeting_kind': 'spell',
            'targeting_controller': 'B',
        }
        event = Observation('became-target', facts | changes, {})
        return graph.participants(
            edge, {'selected': (selected,)}, actor='A', stack_identity='shield', context=event.context()
        ).possible

    assert choose() is True
    assert choose(object='C') is False
    assert choose(object=None) is None
    assert choose(targeting_source='other') is False
    assert choose(targeting_source=None) is None
    assert choose(1) is False
    assert choose(kind='object', object='bear', origin='battlefield', object_controller='A') is True
    assert choose(kind='object', object='bear', origin='graveyard', object_controller='A') is False


@pytest.mark.parametrize('branch', ['became-target', 'permanent-destroyed', 'ring-tempts'])
def test_sibling_replays_the_choice_before_checking_survivors(branch):
    destroy = effect(event='permanent-destroyed', subject=ref('victim'))
    tempt = effect(event='ring-tempts', subject={'kind': 'player', 'player': 'you', 'guards': []})
    action = spell([named('victim', targeting=True)], destroy)
    claim = card('Claim the Precious', 'Sorcery', 'Destroy target creature. The Ring tempts you.')
    document = packet(dict(action, effects=[destroy, tempt]))
    graph = deck((claim, document), (card('Grizzly Bears', 'Creature — Bear'), packet()), (claim, document))
    assert not graph.gaps
    (source,) = graph.select(Selector(0, branch))
    (other,) = graph.select(Selector(2, branch))
    (result,) = graph.select(Selector(0, 'ring-tempts'))
    bear = Member('bear', 'object', 1, controller='B', zone='battlefield')

    def resolve(group=(bear,), kind: str | None = 'Creature', issuer=source):
        proof = ParticipantEvidence(issuer, {'victim': group}, {}, 'A')
        facts = {'actor': 'you', 'object': 'A', 'stack_identity': 'claim', 'caster': 'A', 'cast_id': 'claim'}
        current = {'bear': {'type_line': kind}} if kind else {}
        pending = Observation('ring-tempts', facts, {'bear': graph.cards[1]}, current, participants=proof)
        outcome = graph.replace_pending(result, pending, ())
        assert bool(outcome.observed) == (outcome.permitted is True)
        return outcome.permitted

    assert resolve() is True
    assert resolve(kind='Land') is False
    assert resolve(kind=None) is None
    assert resolve(issuer=other) is False
    assert resolve(()) is False
    assert resolve((bear, replace(bear, identity='second'))) is False


def test_new_spell_is_distinct_from_both_the_selected_original_and_the_copier():
    graph, edge, _ = scenario()
    proof = ParticipantEvidence(edge, {'chosen': (ORIGINAL,)}, {}, 'A')

    def copy(identity, original: str | None = 'selected', evidence=proof, face=1):
        facts = {
            'object': identity,
            'original': original,
            'origin': 'stack',
            'actor': 'you',
            'stack_identity': 'source',
        }
        images = {'selected': graph.cards[1], identity: graph.cards[face]}
        pending = Observation('spell-copied', facts, images, images, participants=evidence)
        outcome = graph.replace_pending(edge, pending, ())
        assert bool(outcome.observed) == (outcome.permitted is True)
        return outcome.permitted

    assert copy('fresh') is True
    assert copy('source') is False
    assert copy('selected') is False
    assert copy('selected', original=None) is False
    assert copy('fresh', original='other') is False
    assert copy('fresh', face=4) is False
    assert copy('fresh', evidence=replace(proof, assignments={'chosen': ()})) is False
