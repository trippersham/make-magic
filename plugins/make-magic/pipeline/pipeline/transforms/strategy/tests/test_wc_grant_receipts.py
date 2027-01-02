"""The actual granting action owns the definition and any keyword parameter."""

import os
import subprocess
import sys

from pipeline.transforms.strategy.benchmark_continuity import participant_uses
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.extraction_repair import review_evidence
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE, STATIC, effect, grant
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION
from pipeline.transforms.strategy.tests.test_wc_response_shapes import COUNTER, DIRECTED, responding


def definition(name):
    mana = effect(event='mana-produced', subject=ref('self'), symbol='any-color', spell_filter=None, quantity=1)
    result = grant({'ability': name}, subject=ref('self', via='equipped'))
    return packet(
        dict(STATIC, effects=[result]), dict(ACTIVATE, id=name, occurrence=2, participants=[], effects=[mana])
    )


def check_grant_binding():
    data = card_input(card('Mantle', 'Artifact — Equipment', 'Equipped creature has "{T}: Add one mana of any color."'))
    before = definition('produce')
    renamed = definition('other')
    change = review_evidence(data, before, renamed)
    assert change.before.abilities and not change.before.gaps and not change.after.gaps
    assert not change.review_required
    broken = packet(renamed.abilities[0])
    review = review_evidence(data, before, broken)
    assert review.review_required
    (issue,) = review.after.diagnostics
    assert issue.pointer == '/abilities/0/effects/0/grant/ability'
    assert 'grant.ability' in issue.expected and 'granted_ability' not in issue.observed
    assert not review_evidence(data, renamed, before).review_required


def check_stack_roles():
    for rule, expected in [
        (COUNTER, [('action/', 'selected')]),
        (DIRECTED, [('action/', 'selected'), ('replacement/', 'self')]),
    ]:
        result = packet(responding(rule)).abilities[0].effects[0]
        assert list(participant_uses(result)) == expected


def check_grant_observation():
    source = card('Guide', 'Creature', 'Guide has flying and ward {2}.')
    offers = [grant({'keyword': 'flying'}), grant({'keyword': 'ward', 'amount': 2})]
    values = [('flying', None), ('ward', 2)]
    for selection, expected in [
        (None, values),
        ({'keyword': 'flying'}, values[:1]),
        ({'keyword': 'haste'}, []),
        ({'keyword': 'ward', 'amount': 2}, values[1:]),
        ({'keyword': 'ward', 'amount': 3}, []),
        ({'keyword': 'ward'}, values[1:]),
    ]:
        observation = trigger('ability-granted', grant=selection)
        action = dict(
            ACTION,
            kind='triggered',
            participants=[],
            created_by=None,
            missing_trigger=None,
            triggers=[observation],
            effects=[effect(DRAW)],
        )
        listener = card('Listener', 'Enchantment', 'Whenever a creature gains an ability, draw a card.')
        doc = packet(action)
        # Preserve both printed grants. A filter must not borrow the amount of a sibling.
        for effects in (offers, [], offers[::-1]):
            if effects:
                issued = packet(dict(STATIC, effects=effects))
                graph = deck((source, issued), (listener, doc))
            else:
                graph = deck((listener, doc))
            assert not graph.gaps
            assert sorted((p.producer.granted_keyword, p.producer.grant_amount) for p in graph.traverse().paths) == (
                expected if effects else []
            )


def test_bound_contract_operands():
    if CANONICAL:
        check_stack_roles()
        check_grant_binding()
        check_grant_observation()
    else:
        result = subprocess.run(
            [sys.executable, '-B', '-m', __name__],
            env=dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct'),
            capture_output=True,
            text=True,
        )
        assert not result.returncode, result.stderr[:1400]


if __name__ == '__main__':
    assert CANONICAL
    test_bound_contract_operands()
