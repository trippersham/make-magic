"""The keyword catalog remains authoritative when a model cites an individual clause."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, BASE, DRAW, card, graph, packet, watcher
from pipeline.transforms.strategy.token_rules import Cost


def read(text, cited, parameter=2):
    declaration = {'name': 'firebending', 'value': parameter, 'mana': None, 'land_type': None, 'clause': None}
    use = dict(BASE, source_clause=cited, keyword=declaration)
    return compile_abilities(packet(keywords=[use]), [text], source_name='Study')


def test_printed_member_with_a_redundant_source_receipt():
    result = read('Haste, firebending 2, flying', 'firebending 2')
    assert not result.diagnostics
    [branch] = result.compile().branches
    assert branch.keyword_rule == 'firebending' and branch.quantity == 2


@pytest.mark.parametrize(
    'text,citation',
    [
        ('Haste, firebending 2', 'Haste'),
        ('Firebending 2', 'firebending 3'),
        ('Firebending 3', 'Firebending 2'),
        ('Target creature gains firebending 2.', 'firebending 2'),
        ('Flying (Firebending 2)', 'Firebending 2'),
    ],
)
def test_partial_or_wrong_keyword_citations_do_not_supply_a_trigger(text, citation):
    result = read(text, citation)
    assert result.diagnostics and not result.compile().branches


@pytest.mark.parametrize('builder', ['direct', 'reader'])
def test_activation_listener_reads_the_keyword_of_the_activated_ability(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    source = card(
        'Toolkit',
        'Artifact — Equipment',
        '{T}: Draw a card.\nCycling {2}\nEquip {2}',
        keywords=['Cycling', 'Equip'],
    )
    doc = packet(
        dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW]),
        keywords=[
            dict(BASE, line=2, keyword=KeywordUse(name='cycling', mana='{2}').model_dump()),
            dict(BASE, line=3, keyword=KeywordUse(name='equip', clause='Equip {2}').model_dump()),
        ],
    )

    def lines(condition, event='ability-activated'):
        guard = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': condition}
        result = graph((source, doc), watcher(event, guards=[guard]))
        assert not result.incomplete
        return sorted(p.source.line for p in result.paths), sorted(p.source.line for p in result.unresolved)

    assert lines('!event.mana_ability') == ([1, 2, 3], [])
    assert lines('event.keyword == "cycling"') == ([2], [1])
    assert lines('event.keyword != "cycling"') == ([3], [1])
    assert lines('event.keyword == "equip"') == ([3], [1])
    # A keyword activation and its consequences are distinct observations.
    assert lines('event.keyword == "cycling"', 'discard') == ([], [2])


@pytest.mark.parametrize(
    'condition',
    [
        'event.keyword != "Cycling"',
        '"cycle" == event.keyword',
        'event.keyword in ["cycling", "Equip"]',
        'event.keyword == (event.token ? "equip" : "cycle")',
    ],
)
def test_listener_rejects_unknown_activation_ids_before_traversal(condition):
    guard = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': condition}
    with pytest.raises(ValidationError, match=r'Expected activation keyword.*cycling'):
        watcher('ability-activated', guards=[guard])


def test_unrecognized_keyword_evidence_cannot_prove_a_negative():
    guard = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.keyword != "cycling"'}
    _, doc = watcher('ability-activated', guards=[guard])
    listener = compile_abilities(doc, ['Whenever this happens, draw a card.'], source_name='Listener')
    (branch,) = listener.compile().branches
    assert branch.trigger
    for keyword, expected in [('equip', True), ('cycling', False), ('cycle', None), (None, None)]:
        facts = {'actor': 'you', 'object': 'A', 'keyword': keyword}
        assert Observation('ability-activated', facts, {}).check(branch.trigger, holder='B') is expected


@pytest.mark.parametrize('builder', ['direct', 'reader'])
@pytest.mark.parametrize(
    'text, use, occurrence',
    [
        ('Equip {2}', KeywordUse(name='equip', clause='Equip {2}'), 2),
        ('Equip {2}, equip {2}', KeywordUse(name='equip', clause='Equip {2}'), 3),
        ('Cycling {2} ({2}, Discard this card: Draw a card.)', KeywordUse(name='cycling', mana='{2}'), 2),
    ],
)
def test_impossible_keyword_occurrence_cannot_borrow_a_real_activation(monkeypatch, builder, text, use, occurrence):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    source = card('Toolkit', 'Artifact — Equipment', text)
    cited = dict(BASE, keyword=use.model_dump())
    listener = watcher('ability-activated')

    def activate(index):
        return graph((source, packet(keywords=[dict(cited, occurrence=index)])), listener)

    if builder == 'direct':
        result = compile_card(packet(keywords=[dict(cited, occurrence=occurrence)]), [text], source, 0)
        assert any(
            d.code == 'keyword-occurrence' and d.pointer == '/keywords/0/occurrence' and d.observed == str(occurrence)
            for d in result.diagnostics
        )
    bad = activate(occurrence)
    assert bad.incomplete == (0,)
    assert not bad.paths
    restored = activate(1)
    assert not restored.incomplete
    assert len({p.source.payment_id for p in restored.paths}) == occurrence - 1


def test_citation_can_refer_to_a_later_member_of_a_keyword_list():
    document = packet(keywords=[dict(BASE, occurrence=2, keyword=KeywordUse(name='firebending', value=2).model_dump())])
    result = compile_abilities(document, ['Haste, firebending 2'], source_name='Study')
    assert not result.diagnostics
    assert result.compile().branches[0].keyword_rule == 'firebending'
