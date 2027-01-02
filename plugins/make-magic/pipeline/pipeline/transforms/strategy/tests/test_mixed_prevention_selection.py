"""A mixed choice excludes the prevention holder on the permanent alternative alone."""

from dataclasses import replace

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_damage_prevention import VINDICATOR, guard, vindicator
from pipeline.transforms.strategy.tests.test_damage_rules import damage, proposed, shield, spark, vigor
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import static
from pipeline.transforms.strategy.tests.test_trigger_quantities import outcome


def reflection(*, mixed_exclusion=False):
    source, doc = vindicator(static(VINDICATOR.split('. ')[0] + '.', damage('either', 'self'), shield()))
    raw = doc.model_dump(by_alias=True, mode='json')
    slot = raw['abilities'][1]['targets'][0]
    permanent = slot['eligible']['one_of']['permanent']
    if mixed_exclusion:
        permanent['guards'] = []
        slot['distinct_from'] = ['self']
    else:
        other = 'candidate.identity != source.identity'
        permanent['guards'] = [guard(other)]
    return source, Extraction.model_validate(raw)


def test_mixed_self_exclusion_keeps_the_independent_prevention_only(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, doc = reflection(mixed_exclusion=True)
    data = card_input(source)
    result = compile_card(doc, data['lines'], data, 0)
    assert [(d.code, d.pointer) for d in result.diagnostics] == [
        ('selection-self-exclusion', '/abilities/1/targets/0'),
        ('reference-unavailable', '/abilities/1/effects/0'),
    ]
    assert 'event.object != event.source' in result.diagnostics[0].expected
    assert 'arm alone' in result.diagnostics[0].expected
    assert len(deck((source, doc)).modifiers) == 1
    assert not any(e.output and e.output.event == 'damage-dealt' for e in result.abilities)


def test_mixed_recipient_checks_occurrence_and_prevention_cause_together(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, doc = reflection()
    checked_document(doc.model_dump_json(by_alias=True).encode(), Extraction.model_json_schema())
    graph, producer = spark((source, doc), vigor())
    own, unrelated = graph.modifiers
    hit = replace(proposed(object='1'), objects={'1': source})
    prevented = graph.replace_pending(producer, hit, [own])
    (receipt,) = prevented.consequences
    assert receipt.cause == own.source_id and receipt.facts['amount'] == 3
    edges = {e.output.subject: e for e in graph.select(Selector(1, 'damage-dealt')) if e.output}
    assert set(edges) == {'player', 'deck'}
    body, player = edges['deck'], edges['player']
    holder = Member('1', 'object', position=1, zone='battlefield')
    copy = replace(holder, identity='copy')
    rival = Member('rival', 'player')

    def allowed(edge, member):
        return graph.participants(edge, {'other': (member,)}).possible

    assert allowed(body, holder) is False
    assert allowed(body, copy) is True
    assert allowed(body, replace(copy, identity=None)) is None
    assert allowed(body, rival) is False
    assert allowed(player, rival) is True
    assert allowed(player, copy) is False
    wrong = graph.replace_pending(producer, hit, [unrelated])
    for edge in (player, body):
        assert graph.matches_outcome(edge, prevented) is True
        assert graph.matches_outcome(edge, wrong) is False

    def redirected(member):
        result = outcome(
            body, receipt, object=member.identity, victim_type='creature', dealer='1', amount=3, origin='battlefield'
        )
        result = replace(result, objects={member.identity: source})
        return graph.trigger_quantity(body, receipt, result, assignments={'other': (member,)}, actor='me')

    assert redirected(copy).amount == 3
    assert redirected(holder).possible is False

    def reflected(incoming, **changes):
        facts = {'object': 'rival', 'victim_type': 'player', 'dealer': '1', 'amount': 3}
        result = outcome(player, incoming, **{**facts, **changes})
        return graph.trigger_quantity(player, incoming, result, assignments={'other': (rival,)}, actor='me')

    assert reflected(receipt).amount == 3
    assert reflected(receipt, object='other').possible is False
    assert reflected(receipt, amount=4).possible is False
    assert reflected(receipt, dealer='0').possible is False
    assert reflected(wrong.consequences[0]).possible is False
