"""The graph accepts only cited, source-bound rules and never fabricates an occurrence."""

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


def test_provision_is_an_outcome_on_the_owning_ability():
    schemas = Extraction.model_json_schema()['$defs']
    assert 'ProvisionResult' in schemas
    for kind in ('Activated', 'Static', 'Triggered', 'Spell'):
        results = schemas[kind + 'Ability']['properties']['effects']
        assert results == {'$ref': '#/$defs/Results'}
        results = schemas['Results']
        assert results['items'] == {'$ref': '#/$defs/Effect'}
        assert {'$ref': '#/$defs/ProvisionResult'} in schemas['Effect']['anyOf']
        assert results['minItems'] == 1


def test_an_ordinary_event_never_becomes_a_permission(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck((card('Test', 'Sorcery', 'Draw a card.'), packet(dict(SPELL, effects=[DRAW]))))
    assert not graph.gaps
    assert graph.provisions == ()


def timing(clause):
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT

    return dict(
        RESULT,
        provision={'kind': 'casting-as-flash', 'scope': 'spells-you-cast', 'until': 'end-of-turn', 'clause': clause},
    )


def test_non_event_preserves_the_activation_and_sacrifice(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT
    from pipeline.transforms.strategy.token_rules import Cost

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = 'You may cast spells this turn as though they had flash.'
    source = card('Sanctum', 'Land', '{1}, {T}, Sacrifice Sanctum: ' + text)

    def build(quote):
        declaration = dict(
            ACT, cost=Cost(tap=True, mana='{1}', sacrifice_self=True).model_dump(), effects=[timing(quote)]
        )
        return deck((source, packet(declaration)))

    graph = build(text)
    assert not graph.gaps
    (change,) = graph.provisions
    assert change.position == change.result_index == 0
    assert change.edge.output is None
    assert change.edge.cost and change.edge.cost.sacrifice_self
    assert any(
        port.event == 'permanent-sacrificed' and action.payment_id == change.edge.payment_id
        for action, port in graph.supplies
    )
    assert not build('You may cast anything.').provisions
