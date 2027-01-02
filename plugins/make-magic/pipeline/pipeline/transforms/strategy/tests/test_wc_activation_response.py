"""A response can target an activation only after that activation's payment window."""

import os
import subprocess
import sys

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_stack import ABILITY, EVENT, LEGEND


def check_response() -> None:
    """Only the selected stack member supplies evidence that its activation is still in progress."""
    tale = card("Tale's End", 'Instant', 'Counter target activated ability, triggered ability, or legendary spell.')
    stifle = card('Stifle', 'Instant', 'Counter target activated or triggered ability.')

    def counter(event, eligible):
        slot = named('focus', targeting=True, eligible=eligible)
        result = effect(event=event, subject=ref('focus'), unrestricted=True, optional=False)
        return packet(spell([slot], result))

    graph = deck(
        (tale, counter(EVENT, {'one_of': [ABILITY, LEGEND]})),
        (stifle, counter('ability-countered', ABILITY)),
    )
    assert not graph.gaps
    for position, event in enumerate((EVENT, 'ability-countered')):
        (edge,) = graph.select(Selector(position, event))
        for fields, expected in (
            ({'paid': True}, True),
            ({'paid': False}, False),
            ({'paid': None}, None),
            ({'paid': 1}, None),
            ({'paid': True, 'mana_ability': True}, False),
            ({'paid': False, 'copy': True}, True),
            ({'paid': False, 'ability_kind': 'triggered'}, True),
            ({}, True),
            ({'paid': True}, True),
        ):
            details = {'activation_id': 'use', 'ability_kind': 'activated', 'mana_ability': False} | fields
            target = Member('use', 'ability', controller='you', zone='stack', facts=details)
            selection = {'focus': (target,)}
            result = graph.participants(edge, selection, stack_identity='answer')
            assert result.possible is expected
            evidence = ParticipantEvidence(edge, selection, {}, 'opponent')
            # Facts on the response are not the target's payment record.
            facts = {
                'object': 'use',
                'kind': 'ability',
                'actor': 'opponent',
                'origin': 'stack',
                'stack_identity': 'answer',
            }
            for paid in (False, True):
                request = Observation(event, dict(facts, paid=paid), {}, participants=evidence)
                answer = graph.replace_pending(edge, request, ())
                assert answer.permitted is expected
                assert (answer.observed is not None) is (expected is True)


def test_activation_response() -> None:
    if CANONICAL:
        check_response()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)


if __name__ == '__main__':
    assert CANONICAL
    test_activation_response()
