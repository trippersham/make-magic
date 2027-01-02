"""A self tap uses the actual payer of a variable-side cost."""

import os
import subprocess
import sys

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, leveler
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect


def check_powerstones():
    data = leveler(CREATOR)
    (action,) = data['abilities']
    action.pop('moves_library')
    action['participants'] = action.pop('targets')
    action['effects'] = [effect(result, optional=False) for result in action['effects']]
    graph = deck((LEVELER, packet(action, ignored=data['ignored'], unsupported=data['unsupported'])))
    taps = [e for e in graph.payment_components if e.output and e.output.event == 'became-tapped']
    assert len(taps) == 2
    for tap in taps:
        check_powerstone(graph, tap)


def check_powerstone(graph, tap):
    assert tap.output.actor == 'either'
    (mana,) = (e for e in graph.abilities if e.payment_id == tap.payment_id and e.output.event == 'mana-produced')
    (token,) = (t for t in graph.tokens if t.maker == tap.holder)
    holder = tap.object_id

    def paid(actor, controller, **fields):
        objects = {holder: token.subject()}
        base = {'actor': actor, 'object': holder, 'token': True, 'activation_id': 'use'}
        facts = dict(base, object_controller=controller, origin='battlefield', tapped=False)
        price = Observation('became-tapped', facts | fields, objects, producer_key=tap.key)
        use = Observation('mana-produced', base, objects)
        return graph.replace_pending(mana, use, (), payments=[price]).permitted

    for side, other in (('you', 'opponent'), ('opponent', 'you'), ('A', 'B')):
        assert paid(side, side) is True
        assert paid(side, other) is False
        assert paid(side, side, tapped=True) is False
        assert paid(side, side, entered_this_turn=True) is True
    assert paid(None, 'you') is None
    assert paid('either', 'you') is None


def test_tap_eligibility():
    if CANONICAL:
        check_powerstones()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)


if __name__ == '__main__':
    assert CANONICAL
    test_tap_eligibility()
