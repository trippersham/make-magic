"""Check declarations at their graph consumer, including selective failure."""

import pytest

from pipeline.transforms.strategy import provision_permissions as permissions
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_block_rechecks_the_selected_creature_at_resolution():
    clause = "Target creature can't block for as long as you control this artifact."
    effect = dict(
        RESULT,
        provision={
            'kind': 'blocking-prohibition',
            'clause': clause,
            'subject': ref('chosen'),
            'until': 'uninterrupted-control',
        },
        check=[
            {
                'participant': ref('chosen'),
                'guard': {
                    'slot': 'object',
                    'snapshot': 'resolution',
                    'fragment': 't:creature',
                    'bind': [],
                    'mv_above': None,
                },
            }
        ],
    )
    action = dict(ACT, cost=Cost(tap=True).model_dump(), targets=[named(targeting=True)], effects=[effect])
    graph = deck((card('Source', 'Artifact', '{T}: ' + clause), packet(action)))
    assert not graph.gaps
    (bound,) = graph.provisions

    def query(subject, continuous=True):
        action = permissions.ProposedAction('block', 'p1', subject)
        facts = permissions.PermissionFacts(
            0,
            'source',
            'p0',
            resolved=True,
            result_eligible=True,
            uninterrupted_control=continuous,
            resolution={'one': {'type_line': 'Creature'}, 'two': {'type_line': 'Land'}},
        )
        return permissions.evaluate(bound, action, facts, assignments={'chosen': (subject,)}).applies

    assert query('one') is True
    assert query('two') is False
    assert query('missing') is None
    assert query('one', False) is False


def test_two_other_sacrifices_check_each_member_of_the_union():
    source = card('Outlet', 'Creature', '{1}{W/P}{W/P}, Sacrifice two other artifacts and/or creatures: Draw a card.')

    def pay(fragment='(t:artifact or t:creature)', n=2):
        cost = Cost(mana='{1}{W/P}{W/P}', sacrifice=fragment, sacrifice_count=n)
        return deck((source, packet(dict(ACT, cost=cost.model_dump(), effects=[DRAW]))))

    graph = pay()
    assert not graph.gaps
    (paid,) = graph.select(Selector(0, 'permanent-sacrificed'))
    assert paid.cost and paid.cost.sacrifice_count == 2
    output = paid.output
    assert output

    def accepts(first, second):
        facts = {'source': 's', 'object': first, 'second': second, 'second_controller': 'you'}
        objects = {
            's': source,
            'r': {'type_line': 'Artifact'},
            'b': {'type_line': 'Creature'},
            'l': {'type_line': 'Land'},
        }
        return compile_fragment(output.fragment)(objects[first]) and all(
            guard.check(facts, objects) for guard in output.guards
        )

    assert accepts('r', 'b') and accepts('b', 'r')
    assert not any(accepts(*pair) for pair in [('r', 'r'), ('s', 'b'), ('r', 's'), ('l', 'r'), ('b', 'l')])
    for bad in [pay('t:artifact'), pay('t:creature t:artifact'), pay(n=1)]:
        assert bad.gaps and not bad.select(Selector(0, 'draw-a-card'))


def test_exact_generic_mana_filter_uses_cost_even_when_value_is_identical():
    eligible = compile_fragment('t:artifact (mana={0} or mana={1})')

    def check(mana):
        return eligible({'type_line': 'Artifact', 'mana_cost': mana, 'cmc': 1})

    assert check('{0}') and check('{1}')
    for mana in ('{W}', '{X}{1}', '{2}', ''):
        assert check(mana) is False
    assert check(None) is None
    assert eligible({'type_line': 'Land', 'mana_cost': '{0}'}) is False
    assert eligible({'type_line': 'Artifact', 'mana_cost': '{1} // {0}'}) is None


def test_explicit_populate_annotation_must_agree_with_the_shared_selector():
    source = card('Replicate', 'Sorcery', 'Populate.')
    supplier = card('Supply', 'Sorcery', 'Create a 1/1 Spirit creature token.')
    token = dict(
        RESULT,
        definition=None,
        rule=None,
        event='token-created',
        subject=dict(OBJ, token=True, controller='you'),
        tapped=None,
        quantity=1,
    )
    maker = dict(token, definition='spirit')
    supply = (supplier, packet(dict(SPELL, effects=[maker]), tokens=[{'definition': 'spirit', 'token': SPIRIT}]))

    def build(**changes):
        original = dict(
            OBJ, token=True, zone='battlefield', fragment='t:creature', snapshot='resolution', controller='you'
        )
        pair = dict(RESULT, event='creature-copied', original=original | changes, copy=ref('new'))
        action = dict(SPELL, effects=[dict(token, rule='populate', result_id='new'), pair])
        return deck((source, packet(action)), supply)

    graph = build()
    assert not graph.gaps
    prior, copy = graph.tokens
    assert copy.original == prior.maker
    for change in [{'token': False}, {'controller': 'opponent'}, {'fragment': 't:land'}, {'zone': 'hand'}]:
        bad = build(**change)
        assert bad.gaps and len(bad.tokens) == 1


def keyword(name, clause, value=None):
    return {
        'line': 1,
        'conditions': [],
        'requires': [],
        'source_clause': None,
        'occurrence': 1,
        'id': None,
        'keyword': {'name': name, 'clause': clause, 'land_type': None, 'mana': None, 'value': value},
    }


def test_mixed_printed_properties_do_not_hide_numbered_keywords():
    source = card('Source', 'Creature', 'Trample, firebending 3, haste')
    claims = [keyword('trample', 'Trample'), keyword('firebending', None, 3), keyword('haste', 'haste')]
    graph = deck((source, packet(keywords=claims)))
    assert not graph.gaps
    assert {'trample', 'haste'} <= {a.property_name for a in graph.abilities}
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    assert mana.quantity == 3 and mana.trigger and mana.trigger.event == 'creature-attacks'
    partial = deck((source, packet(keywords=[claims[0], claims[2]])))
    assert partial.gaps and not partial.select(Selector(0, 'mana-produced'))
    for invalid in ('Creatures have trample, firebending 3, haste', 'Trample, firebending 2, haste'):
        assert not deck((card('Other', 'Creature', invalid), packet(keywords=claims))).select(
            Selector(0, 'mana-produced')
        )


def test_keyword_is_a_property_only_with_a_matching_citation():
    valid = keyword('deathtouch', 'Deathtouch')
    source = card('Source', 'Creature', 'Deathtouch, ward {2}')
    graph = deck((source, packet(keywords=[valid, keyword('ward', 'ward {2}')])))
    assert not graph.gaps and any(a.property_name == 'deathtouch' for a in graph.abilities)
    for invalid in ['Target creature gains deathtouch.', 'Deathtouch, creatures gain reach.', 'Flying']:
        wrong = deck((card('Wrong', 'Creature', invalid), packet(keywords=[valid])))
        assert not any(a.property_name == 'deathtouch' for a in wrong.abilities)
