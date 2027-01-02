"""An entry replacement changes the pending move before any listener can observe it."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_events import PendingReplacement
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.replacement_rules import apply_pending
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    OBJ,
    RESULT,
    SPELL,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_payment_evidence import RETURN, SAC, activation
from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, modifier, static
from pipeline.transforms.strategy.tests.test_wc_attacking_entry import ARTIFACT, CREATURE, PERMANENT
from pipeline.transforms.strategy.tests.test_wc_entry_projection import listener
from pipeline.transforms.strategy.token_rules import Cost

EXILE = 'card-exiled'
CLAUSE = "If a nontoken creature would enter and it wasn't cast, exile it instead."


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def displace(event=CREATURE, clause=CLAUSE, condition='!event.token && !event.cast'):
    match = trigger(event, actor='either', snapshot='resolution', guards=[guard(condition)])['match']
    exile = dict(RESULT, event=EXILE, subject=ref('trigger', 'subject'), optional=False)
    return static(clause, match, {'kind': 'substitute', 'result': exile}, line=2)


def priest():
    source = card('Containment Priest', 'Creature — Human Cleric', 'Flash\n' + CLAUSE, keywords=['Flash'])
    flash = dict(BASE, keyword={'name': 'flash', 'clause': 'Flash', 'mana': None, 'land_type': None, 'value': None})
    return source, packet(displace(), keywords=[flash])


def movement(event, rule, *extras):
    source = card('Arrival', 'Sorcery', 'Put a permanent card from a graveyard onto the battlefield.')
    effect = dict(RESULT, event=event, subject=dict(OBJ, zone='graveyard', controller='either'), tapped=None)
    graph = deck(
        (source, packet(dict(SPELL, effects=[effect]))),
        rule,
        *(listener(e, actor='either') for e in (CREATURE, PERMANENT, EXILE)),
        *extras,
    )
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, event))
    return graph, edge


def arrival(event, line='Artifact Creature', zone='battlefield', **changes):
    facts = {
        'object': 'C',
        'actor': 'opponent',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
        'cast': False,
    }
    objects = {'C': {'type_line': 'Artifact'}, '1': {'zone': zone}, 'decoy': {'zone': 'battlefield'}}
    resolution = {
        'C': {'type_line': line},
        'decoy': {'type_line': 'Creature'},
        '1': {'zone': 'battlefield', 'type_line': 'Creature'},
    }
    return Observation(event, facts | changes, objects, resolution)


def heard(graph, result):
    return tuple(graph.matches_outcome(graph.select(Selector(i, 'draw-a-card'))[0], result) for i in (2, 3, 4))


@pytest.mark.parametrize('event', [CREATURE, PERMANENT, ARTIFACT])
def test_exile_displaces_every_view_of_the_same_entry(event):
    graph, edge = movement(event, priest())
    (change,) = graph.modifiers
    (prop,) = graph.traverse().with_property('flash')
    assert prop.position == 1 and prop.line == 1 and change.line == 2 and change.output is None
    proposal = arrival(event)
    assert graph.matches_replacement(change, edge, proposal) is True
    outcome = graph.replace_pending(edge, proposal, [change])
    assert outcome.status == 'substituted' and outcome.applied == (change.key,)
    assert outcome.producer is edge and outcome.proposed.event == event and outcome.proposed.facts['object'] == 'C'
    assert outcome.proposed.facts['destination'] == 'battlefield'
    assert outcome.observed and outcome.observed.completed and outcome.observed.event == EXILE
    assert outcome.observed.facts == dict(outcome.proposed.facts, destination='exile')
    assert outcome.observed.cause == edge.source_id and outcome.observed.producer_key == edge.key
    assert heard(graph, outcome) == (False, False, True)
    assert heard(graph, graph.replace_pending(edge, proposal, [])) == (True, True, False)
    assert graph.replace_pending(edge, outcome.observed, [change]).status == 'rejected'
    assert graph.replace_pending(edge, replace(proposal, producer_key=change.key), [change]).status == 'rejected'
    forged = replace(outcome.observed, facts=dict(outcome.observed.facts, object='decoy'))
    assert heard(graph, replace(outcome, observed=forged)) == (False, False, False)
    contradictory = replace(proposal, facts=dict(proposal.facts, destination='hand'))
    assert graph.replace_pending(edge, contradictory, [change]).status == 'rejected'


def test_two_holders_cannot_share_prior_presence_or_apply_twice():
    source = card('Arrival', 'Sorcery', 'Put a permanent card from your hand onto the battlefield.')
    effect = dict(RESULT, event=PERMANENT, subject=dict(OBJ, zone='hand', controller='you'), tapped=None)
    graph = deck((source, packet(dict(SPELL, effects=[effect]))), priest(), priest())
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, PERMANENT))
    first, second = graph.modifiers
    proposal = arrival(PERMANENT, origin='hand', actor='you', object=first.object_id, zone='hand')
    proposal = replace(proposal, objects={**proposal.objects, second.object_id: {'zone': 'battlefield'}})
    assert graph.replace_pending(edge, proposal, [first]).status == 'unchanged'
    for order in ([first, second], [second, first]):
        result = graph.replace_pending(edge, proposal, order)
        assert result.applied == (second.key,) and result.observed and result.observed.event == EXILE
        assert result.observed.facts['object'] == first.object_id
    with pytest.raises(ValueError, match='modifier'):
        graph.replace_pending(edge, proposal, [replace(second)])


def test_entry_exile_needs_original_subject_and_a_displaceable_move():
    claim = displace()['effects'][0]['replace']
    PendingReplacement.model_validate(claim)
    for bad in ({'subject': ref('self')}, {'subject': ref('trigger', 'dealer')}, {'event': 'untap'}):
        change = claim['disposition']
        with pytest.raises(ValidationError):
            PendingReplacement.model_validate(dict(claim, disposition=dict(change, result=change['result'] | bad)))
    with pytest.raises(ValidationError):
        PendingReplacement.model_validate(dict(claim, match=dict(claim['match'], event='became-tapped')))


def test_entry_filter_and_type_projection_use_one_prospective_object():
    source, document = priest()
    action = displace(condition='!event.cast')
    action['effects'][0]['replace']['match'].update(fragment='t:creature', snapshot='objects', token=False)
    graph, edge = movement(PERMANENT, (source, packet(action, keywords=document.keywords)))
    proposal = arrival(PERMANENT)
    outcome = graph.replace_pending(edge, proposal, graph.modifiers)
    assert outcome.status == 'substituted' and outcome.proposed.objects['C']['type_line'] == 'Artifact'
    missing = replace(proposal, resolution={'decoy': {'type_line': 'Creature'}})
    assert graph.replace_pending(edge, missing, graph.modifiers).status == 'unknown'


@pytest.mark.parametrize(
    'changes,match,entry',
    [
        ({'cast': True, 'mana_spent': 0}, False, True),
        ({'token': None, 'cast': True}, False, True),
        ({'line': 'Artifact'}, False, False),
        ({'zone': 'hand'}, False, True),
        ({'zone': None}, None, None),
        ({'cast': None}, None, None),
        ({'token': None}, None, None),
        ({'line': None}, None, None),
        ({'object': '1', 'zone': 'graveyard'}, False, True),
    ],
)
def test_only_prior_holder_and_same_prospective_creature_qualify(changes, match, entry):
    graph, edge = movement(PERMANENT, priest())
    (change,) = graph.modifiers
    proposal = arrival(PERMANENT, **changes)
    assert graph.matches_replacement(change, edge, proposal) is match
    outcome = graph.replace_pending(edge, proposal, [change])
    if match is None:
        assert outcome.status == 'unknown' and outcome.observed is None
        assert heard(graph, outcome) == (None, None, None)
    else:
        assert outcome.status == 'unchanged' and not outcome.applied
        assert heard(graph, outcome) == (entry, True, False)
    assert graph.replace_pending(edge, arrival(PERMANENT), [change]).status == 'substituted'


def test_token_entry_bypasses_priest_but_a_token_cannot_be_returned_from_a_graveyard():
    graph, edge = movement(PERMANENT, priest())
    (change,) = graph.modifiers
    returning = arrival(PERMANENT, token=True)
    assert graph.matches_replacement(change, edge, returning) is False
    outcome = graph.replace_pending(edge, returning, [change])
    assert outcome.status == 'rejected' and outcome.observed is None
    # A freshly created token enters without a move from the graveyard.
    fresh = arrival(PERMANENT, token=True, origin=None)
    admitted = apply_pending(None, fresh, [change])
    assert admitted.status == 'unchanged' and not admitted.applied
    assert admitted.observed and admitted.observed.facts['object'] == 'C'


def test_artifact_rule_uses_its_own_domain_and_guard_on_generic_entry():
    clause = 'If an artifact would enter under your control, exile it instead.'
    effect = displace(ARTIFACT, clause, 'event.actor == "you"')
    source = card('Barrier', 'Enchantment', clause)
    graph, edge = movement(PERMANENT, (source, packet(dict(effect, line=1))))
    for line, actor, status in [
        ('Artifact', 'you', 'substituted'),
        ('Creature', 'you', 'unchanged'),
        ('Artifact', 'opponent', 'unchanged'),
        ('Artifact Creature', 'you', 'substituted'),
    ]:
        pending = arrival(PERMANENT, line, actor=actor)
        assert graph.replace_pending(edge, pending, graph.modifiers).status == status
        # The same guard also applies to a token entering from a copied spell.
        token = arrival(PERMANENT, line, actor=actor, origin='stack', token=True, cast=False)
        assert apply_pending(None, token, graph.modifiers).status == status


def test_paid_return_preserves_the_sacrifice_and_replaces_only_the_returning_object():
    source = card('Return', 'Creature', 'Sacrifice a Food: Return this card from your graveyard to the battlefield.')
    action = activation(Cost(sacrifice='t:food'), RETURN)
    graph = deck(
        (source, packet(action)),
        priest(),
        *(listener(e, actor='either') for e in (CREATURE, PERMANENT, EXILE, SAC)),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (price,) = graph.payment_components
    assert edge.payment_id == price.payment_id
    pay = Observation(
        SAC, {'object': 'F', 'actor': 'you'}, {'F': {'type_line': 'Artifact — Food'}}, producer_key=price.key
    )
    paid = graph.replace_pending(price, pay, graph.modifiers)
    (watch,) = graph.select(Selector(5, 'draw-a-card'))
    assert paid.status == 'unchanged' and graph.matches_outcome(watch, paid) is True
    pending = arrival('recursion-from-graveyard', object='0', actor='you')
    proposal = replace(pending, resolution={'0': source, 'decoy': source})
    assert heard(graph, graph.replace_pending(edge, proposal, [], payments=[pay])) == (True, True, False)
    result = graph.replace_pending(edge, proposal, graph.modifiers, payments=[pay])
    assert result.status == 'substituted' and result.observed and result.observed.facts['object'] == '0'
    assert heard(graph, result) == (False, False, True)
    decoy = replace(proposal, facts=dict(proposal.facts, object='decoy'))
    assert graph.replace_pending(edge, decoy, graph.modifiers, payments=[pay]).status == 'rejected'
    wrong = replace(pay, producer_key=edge.key)
    assert graph.replace_pending(edge, proposal, graph.modifiers, payments=[wrong]).status == 'rejected'


def test_missing_identity_does_not_prove_either_destination():
    graph, edge = movement(PERMANENT, priest())
    proposal = arrival(PERMANENT, object=None)
    outcome = graph.replace_pending(edge, proposal, graph.modifiers)
    assert outcome.status == 'unknown' and heard(graph, outcome) == (None, None, None)
    assert heard(graph, graph.replace_pending(edge, proposal, [])) == (None, None, False)


def test_unresolved_prohibition_keeps_only_eligible_alternative_destinations_open():
    match = trigger(CREATURE, actor='either', guards=[guard('event.goaded')])['match']
    ban = modifier('Ban', "Goaded creatures can't enter the battlefield.", match, BAN)
    graph, edge = movement(PERMANENT, priest(), ban)
    rule, restriction = graph.modifiers
    proposal = arrival(PERMANENT)
    proposal.objects[restriction.object_id] = {'zone': 'battlefield'}
    for changes, expected in [([restriction], False), ([restriction, rule], None), ([rule, restriction], None)]:
        result = graph.replace_pending(edge, proposal, changes)
        assert result.status == 'unknown' and heard(graph, result)[2] is expected
    bypass = replace(proposal, facts=dict(proposal.facts, cast=True))
    assert heard(graph, graph.replace_pending(edge, bypass, graph.modifiers))[2] is False


def face_down(event, verb, destination, rule):
    source = card('Conceal', 'Sorcery', f'{verb} the top card of your library.')
    effect = dict(RESULT, event=event, subject=dict(OBJ, controller='you', zone='library', destination=destination))
    graph = deck(
        (source, packet(dict(SPELL, effects=[effect]))),
        rule,
        *(listener(e, actor='either') for e in (CREATURE, PERMANENT, EXILE, event, ARTIFACT)),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    return graph, edge


@pytest.mark.parametrize(('event', 'verb'), [('card-manifested', 'Manifest'), ('card-cloaked', 'Cloak')])
@pytest.mark.parametrize('destination', [None, 'battlefield'])
def test_face_down_entry_is_replaced_before_any_entry_listener(event, verb, destination):
    graph, edge = face_down(event, verb, destination, priest())
    (specific,) = graph.select(Selector(5, 'draw-a-card'))
    (artifact,) = graph.select(Selector(6, 'draw-a-card'))
    proposal = arrival(event, actor='you', origin='library', library_rank=1, line='Creature')
    ordinary = graph.replace_pending(edge, proposal, [])
    assert heard(graph, ordinary) == (True, True, False)
    assert graph.matches_outcome(specific, ordinary) is True
    assert graph.matches_outcome(artifact, ordinary) is False
    assert graph.matches_replacement(graph.modifiers[0], edge, proposal) is True
    result = graph.replace_pending(edge, proposal, graph.modifiers)
    assert result.status == 'substituted' and heard(graph, result) == (False, False, True)
    assert result.proposed.event == event and result.observed and result.observed.facts['object'] == 'C'
    assert graph.matches_outcome(specific, result) is False
    wrong = replace(proposal, facts=dict(proposal.facts, destination='hand'))
    assert graph.replace_pending(edge, wrong, graph.modifiers).status == 'rejected'


def test_exile_ban_cannot_restore_an_already_displaced_entry():
    match = trigger(EXILE, actor='either', guards=[guard('event.object_owner == "opponent"')])['match']
    ban = modifier('Stay', "Cards your opponents own can't be exiled.", match, BAN)
    graph, edge = movement(PERMANENT, priest(), ban)
    for owner, exile in [('opponent', False), ('you', True), (None, None)]:
        for order in (graph.modifiers, graph.modifiers[::-1]):
            result = graph.replace_pending(edge, arrival(PERMANENT, object_owner=owner), order)
            assert heard(graph, result) == (False, False, exile)


def test_substituted_exile_needs_a_consistent_completed_destination():
    graph, edge = movement(PERMANENT, priest())
    result = graph.replace_pending(edge, arrival(PERMANENT), graph.modifiers)
    assert result.observed
    forged = replace(result.observed, facts=dict(result.observed.facts, destination='battlefield'))
    assert heard(graph, replace(result, observed=forged)) == (False, False, False)
    assert heard(graph, result) == (False, False, True)


@pytest.mark.parametrize(('event', 'verb'), [('card-manifested', 'Manifest'), ('card-cloaked', 'Cloak')])
def test_face_down_entry_filter_cannot_see_the_printed_artifact(event, verb):
    source, document = priest()
    action = displace()
    action['effects'][0]['replace']['match'].update(fragment='t:creature -t:artifact')
    graph, edge = face_down(event, verb, None, (source, packet(action, keywords=document.keywords)))
    proposal = replace(arrival(event, actor='you', origin='library', library_rank=1), resolution=None)
    result = graph.replace_pending(edge, proposal, graph.modifiers)
    assert result.status == 'substituted' and heard(graph, result) == (False, False, True)
    assert result.proposed.objects['C']['type_line'] == 'Artifact'


def test_only_the_specific_face_down_action_matches_its_own_prohibition():
    event = 'card-cloaked'
    match = trigger(event, actor='either')['match']
    restriction = modifier('Limit', "Cards can't be cloaked.", match, BAN)
    for action, verb, permitted in [('card-cloaked', 'Cloak', False), ('card-manifested', 'Manifest', True)]:
        graph, edge = face_down(action, verb, None, restriction)
        proposal = arrival(action, actor='you', origin='library', library_rank=1)
        assert graph.replace_pending(edge, proposal, graph.modifiers).permitted is permitted
    graph, edge = movement(PERMANENT, restriction)
    assert graph.replace_pending(edge, arrival(PERMANENT), graph.modifiers).permitted is True
