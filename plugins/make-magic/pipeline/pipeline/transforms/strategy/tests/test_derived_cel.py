"""Derived guards must keep each restriction on its own occurrence."""

from pipeline.transforms.strategy.card_rules import RedirectToSource
from pipeline.transforms.strategy.tests.test_death_copy import FACTS, build


def test_redirect_requires_the_actual_targeting_action():
    response = RedirectToSource(operation='change', kind='spell', clause='Change the target to this creature.')
    (guard,) = response.target().guards
    assert guard.condition == 'event.redirected && event.targeting_kind == "spell"'
    spell = {'redirected': True, 'targeting_kind': 'spell'}
    assert guard.check(spell, {}) is True
    assert guard.check({'redirected': True}, {}) is None
    assert guard.check(spell | {'targeting_kind': 'ability'}, {}) is False
    assert guard.check(spell | {'redirected': False}, {}) is False
    assert guard.check(spell, {}) is True


def test_death_copy_requires_the_complete_dealer_condition(monkeypatch):
    """A partial proof cannot authorize replacing the original guard with a damage listener."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    evidence = 'event.this_turn && event.dealer_controller == "you" && event.damaged == event.object'

    def graph(condition):
        def edit(action, token):
            action['triggers'][0]['match']['guards'][0]['condition'] = condition

        return build(FACTS, edit=edit)

    assert graph(evidence).tokens[0].original == 1
    for condition in (
        f'({evidence}) || event.cast',
        f'({evidence}) && (event.cast || event.token)',
        f'({evidence}) && !event.this_turn',
        f'({evidence}) && event.token',
    ):
        denied = graph(condition)
        assert 0 in denied.incomplete and not denied.tokens
    restored = graph(evidence)
    (support,) = [s for s in restored.traverse().requirements if s.target.key == restored.tokens[0].maker]
    assert [(p.position, p.linked.object_id) for p in support.witnesses if p.linked] == [(1, '2')]


def test_projected_damage_preserves_prior_filter_and_opaque_identities(monkeypatch):
    """The victim must satisfy both the required hit and the death restriction."""
    from pipeline.transforms.strategy.death_copy import damage_listener
    from pipeline.transforms.strategy.event_evidence import Observation

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = build(FACTS)
    maker = next(edge for edge in graph.abilities if edge.key == graph.tokens[0].maker)
    (prior,) = maker.requires
    prior = prior.model_copy(update={'endpoint': prior.endpoint.model_copy(update={'fragment': 't:artifact'})})
    victim = 'a" || event.cast || event.object == "b'
    dealer = '$object'
    death = Observation('permanent-dies', {'object': victim, 'dealer': dealer}, {})
    port = damage_listener(maker, prior, death)
    assert port

    def hit(kind, **changes):
        facts = {'object': victim, 'dealer': dealer, 'dealer_controller': 'you', 'cast': True}
        cards = {victim: {'type_line': kind}, dealer: {'type_line': 'Creature — Spider'}}
        return Observation('damage-dealt', facts | changes, cards).check(port, holder='maker')

    assert hit('Artifact Creature') is True
    assert hit('Creature') is False
    assert hit('Artifact') is False
    assert hit('Artifact Creature', dealer=None) is None
    assert hit('Artifact Creature', dealer=victim) is False
    assert hit('Artifact Creature') is True


def test_library_owner_can_follow_the_actor_without_losing_a_token_exclusion(monkeypatch):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import SPELL, card, packet
    from pipeline.transforms.strategy.tests.test_library_evidence import EXILE, SELECTION, TOP_CARD, deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    guard = {
        'slot': 'object',
        'snapshot': 'objects',
        'fragment': '',
        'condition': 'event.object_owner == event.actor && !event.token',
    }
    exile = dict(EXILE, subject=dict(SELECTION, guards=[guard]))
    source = card('Book', 'Sorcery', TOP_CARD)
    graph = deck((source, packet(dict(SPELL, moves_library=True, effects=[exile]))))
    (edge,) = graph.select(Selector(0, 'card-exiled'))
    assert edge.output
    facts = {'object': 'picked', 'origin': 'library', 'actor': 'you', 'object_owner': 'you'}
    for token, expected in [(False, True), (None, None), (True, False), (False, True)]:
        observed = Observation('card-exiled', facts | {'token': token}, {'picked': {'type_line': 'Land'}})
        assert observed.check(edge.output, holder='source', producer=True) is expected
