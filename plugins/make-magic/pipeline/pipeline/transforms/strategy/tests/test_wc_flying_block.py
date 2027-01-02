"""Effective creature snapshots for one proposed block, independent of attack legality."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Observation

# Minimal effective projections from the reviewed card records.
BRUNA = {
    'name': 'Bruna, the Fading Light',
    'type_line': 'Legendary Creature — Angel Horror',
    'keywords': ['flying', 'vigilance'],
}
GISELA = {
    'name': 'Gisela, the Broken Blade',
    'type_line': 'Legendary Creature — Angel Horror',
    'keywords': ['flying', 'first-strike', 'lifelink'],
}
KAALIA = {'name': 'Kaalia of the Vast', 'type_line': 'Legendary Creature — Human Cleric', 'keywords': ['flying']}
KODAMA = {
    'name': 'Kodama of the East Tree',
    'type_line': 'Legendary Creature — Spirit',
    'keywords': ['partner', 'reach'],
}
DRUID = {'name': 'Devoted Druid', 'type_line': 'Creature — Elf Druid', 'keywords': []}
VIGOR = {'name': 'Vigor', 'type_line': 'Creature — Elemental Incarnation', 'keywords': ['trample']}

PAIR = Endpoint(
    event='creature-becomes-blocked',
    subject='deck',
    fragment='t:creature',
    actor='either',
    guards=[Guard(slot='second', fragment='t:creature', condition='event.second != event.object')],
)


def proposed(attacker: dict, blocker: dict) -> Observation:
    return Observation(
        PAIR.event,
        {
            'object': 'a',
            'attacker': 'a',
            'actor': 'you',
            'object_controller': 'you',
            'second': 'b',
            'second_controller': 'opponent',
            'blocked': True,
        },
        {'a': dict(attacker, attacking=True), 'b': dict(blocker, blocking=True, tapped=False)},
    )


@pytest.mark.parametrize(
    'attacker,blocker,expected',
    [
        (BRUNA, DRUID, False),
        (BRUNA, KODAMA, True),
        (BRUNA, GISELA, True),
        (DRUID, BRUNA, True),
        (KAALIA, VIGOR, False),
        (KODAMA, VIGOR, True),
        (dict(BRUNA, keywords=['vigilance']), DRUID, True),
        (GISELA, dict(KODAMA, keywords=['partner']), False),
        (BRUNA, dict(KODAMA, keywords=['Reach']), True),
    ],
)
def test_block_pair(attacker, blocker, expected):
    assert proposed(attacker, blocker).check(PAIR, holder=None) is expected


def test_missing_effective_keywords_are_not_empty():
    obs = proposed(BRUNA, DRUID)
    del obs.objects['b']['keywords']
    assert obs.check(PAIR, holder=None) is None
    obs = proposed(KAALIA, VIGOR)
    del obs.objects['a']['keywords']
    assert obs.check(PAIR, holder=None) is None
    obs.objects['b'] = dict(KODAMA, blocking=True)
    assert obs.check(PAIR, holder=None) is True


def test_original_participant_controls():
    obs = proposed(BRUNA, KODAMA)
    assert replace(obs, facts=dict(obs.facts, second='a')).check(PAIR, holder=None) is False
    assert replace(obs, facts=dict(obs.facts, second=None)).check(PAIR, holder=None) is None


def test_attacker_only_and_already_completed_events_are_not_proposals():
    obs = proposed(BRUNA, DRUID)
    assert obs.check(PAIR.model_copy(update={'guards': []}), holder=None) is True
    assert replace(obs, completed=True).check(PAIR, holder=None) is True


def test_block_uses_the_bound_pair_at_declaration():
    obs = proposed(BRUNA, DRUID)
    later = {'a': dict(BRUNA, keywords=[]), 'b': KODAMA}
    assert replace(obs, resolution=later).check(PAIR, holder=None) is False
    obs.objects['other'] = dict(GISELA, blocking=True)
    assert obs.check(PAIR, holder=None) is False
    assert replace(obs, facts=dict(obs.facts, second='other')).check(PAIR, holder=None) is True


def test_only_a_proposed_blocker_qualifies_the_pair():
    obs = proposed(BRUNA, DRUID)
    obs.objects['b'] = DRUID
    assert obs.check(PAIR, holder=None) is True


def test_unavailable_keywords_do_not_mask_a_known_exclusion():
    obs = proposed(BRUNA, DRUID)
    obs.objects['a']['keywords'] = None
    assert replace(obs, facts=dict(obs.facts, second='a')).check(PAIR, holder=None) is False


def test_disagreeing_attacker_is_not_a_single_pair():
    obs = proposed(DRUID, KODAMA)
    obs.objects['other'] = dict(BRUNA, attacking=True)
    assert replace(obs, facts=dict(obs.facts, attacker='other')).check(PAIR, holder=None) is False
