"""Legendary instants and sorceries check the caster's battlefield only at casting."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.regulations import may_begin_cast, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_ability_selection import PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_damage_x import X, damage, hit, player
from pipeline.transforms.strategy.tests.test_wc_participant_contract import spell
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical cast assessment')


def witness(line='Legendary Creature'):
    return Member('ally', 'object', zone='battlefield', controller='a', resolution={'type_line': line})


def test_inferno_checks_the_caster_before_pricing_and_keeps_x_on_each_hit():
    cards = json.loads((Path(__file__).parent / 'fixtures/decks/owned__ozai.json').read_bytes())['cards']
    face = next(c for c in cards if c['name'] == "Jaya's Immolating Inferno")
    eligible = {'one_of': {'player': PLAYER, 'permanent': dict(PERMANENT, controller='either')}}
    victims = named('victims', targeting=True, eligible=eligible, count={'kind': 'up-to', 'amount': 3})
    graph = deck((face, packet(dict(spell([victims], damage(X)), line=2), ignored=[1])))
    assert not graph.gaps
    edge = player(graph)
    use = action_values(graph, edge, actor='a', identity='one', chosen_x=4)
    action = cast(origin='hand', subject='0', permanent_spell=False, mana_value=None)
    event = Observation('spell-cast', {'actor': 'you', 'object': '0', 'cast_id': 'one'}, {}, announcement=use)

    def pay(**kw):
        return assess(graph, action, (), event, ('C', 'C', 'C', 'C', 'R', 'R'), timing=True, **kw)

    assert pay().paid is True and pay().permitted is None
    good = witness()
    for pool, want in [
        (CandidatePool((), True), False),
        (CandidatePool((), False), None),
        (CandidatePool((witness('Legendary Land'), replace(witness('Creature'), identity='other')), True), False),
        (CandidatePool((witness('Legendary Artifact'),), False), None),
        (CandidatePool((replace(good, controller='b'),), True), False),
        (CandidatePool((replace(good, controller=None),), True), None),
        (CandidatePool((replace(good, zone='graveyard'),), True), False),
        (CandidatePool((replace(good, identity='0'),), True), False),
        (CandidatePool((replace(good, resolution={}),), True), None),
        (CandidatePool((good, replace(good, controller='b')), True), False),
        (CandidatePool((witness('Legendary Planeswalker'),), True), True),
        (CandidatePool((good,), False), True),
    ]:
        assert may_begin_cast(graph, action, (), ordinary=True, battlefield=pool) is want
        assert pay(battlefield=pool).permitted is want
    # Once cast, the hit needs no evidence of continued control.
    group = tuple(Member(i, 'player') for i in 'bc')
    proof = graph.participants(edge, {'victims': group}, actor='a', context=use.context())
    assert proof.possible is True and proof.evidence
    for member in group:
        assert member.identity
        pending = replace(hit(use, member.identity, caster='a'), participants=proof.evidence)
        result = graph.replace_pending(edge, pending, ())
        assert result.observed and result.observed.facts['amount'] == 4


@pytest.mark.parametrize(
    'kind, restricted',
    [('Legendary Instant', True), ('Legendary Sorcery', True), ('Sorcery', False), ('Legendary Creature', False)],
)
def test_legendary_cast_depends_on_the_proposed_face_even_without_reminder_text(kind, restricted):
    graph = deck((card('Transfer', kind, mana_cost='{U}'), packet()))
    action = cast(origin='hand', subject='0', permanent_spell='Creature' in kind, mana_value=None)
    assert resolve(graph, action, (), ordinary=True) is (None if restricted else True)
    assert resolve(graph, action, (), ordinary=True, battlefield=CandidatePool((), True)) is (not restricted)
    pool = CandidatePool((witness(),))
    assert resolve(graph, action, (), ordinary=True, battlefield=pool) is True
    assert resolve(graph, action, (), ordinary=True, timing=False, battlefield=pool) is False
