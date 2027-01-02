"""Run the author's regulation and replacement examples through the direct consumer."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import provision_regulation as rules
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import ability_prompt, author_card, card_input
from pipeline.transforms.strategy.regulations import compatible_uses
from pipeline.transforms.strategy.tests import test_wc_immediate_exile as single
from pipeline.transforms.strategy.tests import test_wc_linked_exile as linked
from pipeline.transforms.strategy.tests import test_wc_movement as movement
from pipeline.transforms.strategy.tests import test_wc_prevention_receipt as shield
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import ref
from pipeline.transforms.strategy.tests.test_damage_rules import proposed, spark
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, issuer, source
from pipeline.transforms.strategy.tests.test_wc_validation import Replies


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def example(model, kind):
    """Read the provider annotation and require the same example in the rendered instructions."""
    definitions = Extraction.model_json_schema()['$defs']
    if model is rules.AllowImmediate:
        rows = definitions['AllowImmediate']['examples']
        choices = [row for row in rows if row['binding']['kind'] == kind]
    else:
        rows = definitions['PendingReplacement']['properties']['disposition']['examples']
        choices = [row for row in rows if row['kind'] == kind]
    assert choices, kind
    raw = model.model_validate(choices[0]).model_dump_json(by_alias=True)
    assert raw in ability_prompt(card_input(SOURCE))
    assert json.loads(raw) == choices[0]
    return choices[0]


def admit(card, draft):
    return card, author_card(card_input(card), Replies(json.dumps(draft)))


def test_cast_example_counts_only_uses_through_the_same_grant():
    examples = Extraction.model_json_schema()['$defs']['CastRule']['examples']
    limited = [rule for rule in examples if rule['limit'] and rule['limit']['scope'] == 'grant']
    assert limited
    rule = limited[0]
    assert rules.CastRule.model_validate(rule).model_dump_json() in ability_prompt(card_input(SOURCE))
    grants = [issuer(name, rule['clause'], rule) for name in ('First', 'Second')]
    graph = deck(*(admit(card, doc.model_dump(mode='json', by_alias=True)) for card, doc in grants))
    assert not graph.gaps
    first, second = graph.regulations_for(cast())
    decision = first.bind(graph, cast(), source(first))
    assert decision.permits(prior=0) is True
    assert decision.permits(prior=1) is False
    assert compatible_uses(graph, [decision, first.bind(graph, cast(), source(first))]) is False
    assert compatible_uses(graph, [decision, second.bind(graph, cast(), source(second))]) is True


def test_linked_exile_example_requires_payment_instead_of_successful_exile():
    offer = example(rules.AllowImmediate, 'linked-exile')
    card, doc = linked.issuer()
    draft = doc.model_dump(mode='json', by_alias=True)
    effect = draft['abilities'][1]['effects'][1]
    effect['provision']['consequence'] = offer
    graph = deck(admit(card, draft))
    assert not graph.gaps
    proposal = linked.proposal(graph)
    redirected = replace(proposal.payment, destination='hand', occurrence=None)
    assert linked.check(graph, replace(proposal, payment=redirected)) is True
    assert linked.check(graph, replace(proposal, payment=replace(redirected, started=False))) is False
    effect['after'] = [ref('deposit', 'action')]
    broken = deck(admit(card, draft))
    assert broken.gaps and not broken.regulations


def test_single_exile_example_needs_the_exact_move_before_the_offer_and_fallback():
    offer = example(rules.AllowImmediate, 'exiled-card')
    card, doc = single.issuer()
    draft = doc.model_dump(mode='json', by_alias=True)
    clause = 'You may cast that card without paying its mana cost.'
    text = f'Search your library for a card, exile it, then shuffle. {clause} Otherwise put it into your hand.'
    card = dict(card, oracle_text=text)
    draft['keywords'] = []
    draft['abilities'][0]['line'] = 1
    effect = draft['abilities'][0]['effects'][3]
    effect['provision'].update(clause=clause, eligibility='actor == controller')
    effect['provision']['consequence'] = offer
    graph = deck(admit(card, draft))
    assert not graph.gaps
    (grant,) = graph.regulations
    (exile,) = graph.dependency_roles(grant.edge)['after']
    assert exile and exile.output and exile.output.event == 'card-exiled'
    (fallback,) = [edge for edge in graph.abilities if edge.output and edge.output.event == 'card-moved-from-exile']
    assert fallback.from_results == fallback.after == (exile.branch,)
    effect['after'] = [ref('find', 'action')]
    broken = deck(admit(card, draft))
    assert broken.gaps and not broken.regulations


def test_chosen_source_example_excludes_a_second_hit():
    change = example(ev.PreventNext, 'prevent-next')
    card, doc = shield.mirror(slot='chosen')
    draft = doc.model_dump(mode='json', by_alias=True)
    draft['abilities'][0]['effects'][0]['replace']['disposition'] = change
    graph, producer = spark(admit(card, draft), player=True)
    (rule,) = graph.modifiers
    witness = shield.scope(rule, '0')
    for prior, amount in ((0, 3), (1, 0), (0, 3)):
        result = graph.replace_pending(
            producer, proposed(player=True), [rule], preventions=[replace(witness, prior=prior)]
        )
        assert result.prevented == amount


def test_substitution_example_reuses_only_the_displaced_entrant():
    change = example(ev.Substitute, 'substitute')
    card, doc = movement.priest()
    draft = doc.model_dump(mode='json', by_alias=True)
    draft['abilities'][0]['effects'][0]['replace']['disposition'] = change
    graph, edge = movement.movement(movement.CREATURE, admit(card, draft))
    for cast_before_entry, expected in ((False, 'card-exiled'), (True, movement.CREATURE)):
        proposal = movement.arrival(movement.CREATURE, cast=cast_before_entry)
        outcome = graph.replace_pending(edge, proposal, graph.modifiers)
        assert outcome.observed and outcome.observed.event == expected
        assert outcome.observed.facts['object'] == proposal.facts['object']
