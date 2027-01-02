"""Check the authored comparison through the direct graph, including both intervening-if windows."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    HASTE,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_selection import DAMAGE, PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_restrictions import facts
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from tools.whole_card_grading import verify_replays

LOSSES = 'if two or more players have lost the game'
PRINTED = 'event.players_lost >= 2'
UNTAP = Selector(0, 'untap', line=2)
SUSPECT = Selector(0, 'creature-suspected', line=1)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def pursuit(condition=PRINTED, *, clause=LOSSES, kind='players-lost', subject='affected'):
    source = card(
        'Hot Pursuit',
        'Enchantment',
        'When this enchantment enters, suspect target creature an opponent controls. '
        'As long as this enchantment remains on the battlefield, that creature is also goaded.\n'
        'At the beginning of combat on your turn, if two or more players have lost the game, '
        'gain control of all goaded and/or suspected creatures until end of turn. '
        'Untap them. They gain haste until end of turn.',
    )
    creature = dict(OBJ, zone='battlefield', fragment='t:creature')
    enter = dict(
        TRIGGER,
        triggers=[trigger('permanent-enters-battlefield', subject='self')],
        targets=[named(targeting=True, eligible=dict(creature, controller='opponent'))],
        effects=[dict(RESULT, event='creature-suspected', subject=ref('chosen'))],
    )
    eligible = dict(
        creature,
        controller='either',
        snapshot='resolution',
        guards=[guard('event.goaded || event.suspected')],
    )
    combat = dict(
        TRIGGER,
        line=2,
        conditions=[LOSSES],
        requires=[] if condition is None else [{'kind': kind, 'clause': clause, 'condition': condition}],
        triggers=[{'step': 'beginning-of-combat', 'player': 'you'}],
        targets=[named('affected', count={'kind': 'each'}, eligible=eligible)],
        effects=[dict(RESULT, event='untap', subject=ref(subject)), dict(HASTE, subject=ref('affected'))],
    )
    return deck((source, packet(enter, combat)))


@pytest.mark.parametrize(
    'condition', [PRINTED, '2 <= event.players_lost', 'event.players_lost > 1', '!(event.players_lost < 2)']
)
def test_intervening_if_checks_each_window_with_the_same_comparison(condition):
    graph = pursuit(condition)
    assert not graph.gaps
    (untap,) = graph.select(UNTAP)
    (haste,) = graph.select(Selector(0, 'ability-granted', line=2))
    for edge in untap, haste:
        for first, second, triggered, possible in (
            (1, 2, False, False),
            (2, 1, True, False),
            (2, 2, True, True),
            (None, 2, None, None),
            (2, None, True, None),
        ):
            check = graph.check_restrictions(edge, facts(edge, lost_at_trigger=first, lost_at_resolution=second))
            assert check.at_trigger is triggered and check.possible is possible


def test_wrong_legal_thresholds_invert_independent_benchmark_questions():
    checks = [
        {'id': 'at', 'source': 'Hot Pursuit', 'expect': 'compatible', 'witness': 'untap/2/2'},
        {'id': 'early', 'source': 'Hot Pursuit', 'expect': 'incompatible', 'witness': 'untap/1/2'},
        {'id': 'late', 'source': 'Hot Pursuit', 'expect': 'incompatible', 'witness': 'untap/2/1'},
    ]
    spec = {'version': 'expectations-v1', 'layer': 'graph', 'subjects': ['Hot Pursuit'], 'checks': checks}

    def trial(condition):
        graph = pursuit(condition)
        assert not graph.gaps
        (edge,) = graph.select(UNTAP)
        (sibling,) = graph.select(SUSPECT)
        assert graph.check_restrictions(sibling, facts(sibling)).possible is True
        rows = []
        for key, first, second in [('at', 2, 2), ('early', 1, 2), ('late', 2, 1)]:
            evidence = facts(edge, lost_at_trigger=first, lost_at_resolution=second)
            result = graph.check_restrictions(edge, evidence)
            assert result.possible is not None and edge.output
            rows.append(
                {
                    'id': key,
                    'source': edge.card,
                    'status': 'compatible' if result.possible else 'incompatible',
                    'proof': f'{edge.output.event}/{first}/{second}',
                }
            )
        return {
            'version': 'observations-v1',
            'layer': 'graph',
            'delivered': [edge.card],
            'observations': rows,
            'extras': [],
        }

    scores = verify_replays(
        {'spec': spec, 'lost': ['at'], 'invented': ['early', 'late']},
        {
            'original': trial(PRINTED),
            'equivalent': trial('!(event.players_lost < 2)'),
            'narrowed': trial('event.players_lost > 2'),
            'broadened': trial('event.players_lost >= 1'),
            'restored': trial(PRINTED),
        },
    )
    assert scores['narrowed']['missed'] == ['at']
    assert scores['broadened']['failed_exclusions'] == ['early', 'late']


@pytest.mark.parametrize(
    'change',
    [
        {'condition': None},
        {'condition': 'event.charge_counters >= 2'},
        {'condition': PRINTED + ' || (false && event.cast)'},
        {'kind': 'unspent-mana', 'condition': 'event.unspent_mana >= 2'},
        {'clause': 'if one or more players have lost the game'},
        {'subject': 'missing'},
    ],
)
def test_bad_evidence_cannot_enable_untap_or_remove_the_entry_trigger(change):
    graph = pursuit(**change)
    assert graph.gaps and not graph.select(UNTAP)
    assert graph.select(SUSPECT)


@pytest.mark.parametrize(
    'condition',
    ['true', 'event.players_lost >= "2"', 'event.players_lost == true', 'event.players_lost', 'event.missing > 0'],
)
def test_only_typed_boolean_conditions_reach_the_graph(condition):
    with pytest.raises(ValidationError):
        pursuit(condition)


def test_foreign_source_and_invalid_counts_cannot_supply_the_restriction():
    graph = pursuit()
    (edge,) = graph.select(UNTAP)
    (sibling,) = graph.select(SUSPECT)
    valid = facts(edge, lost_at_trigger=2, lost_at_resolution=2)
    for bad in (
        replace(valid, source=sibling.source_id),
        replace(valid, lost_at_resolution=True),
        replace(valid, lost_at_trigger=-1),
    ):
        with pytest.raises(ValueError):
            graph.check_restrictions(edge, bad)
    assert graph.check_restrictions(edge, valid).possible is True


def test_boolean_occurrence_cannot_impersonate_the_first_ability():
    graph = pursuit()
    (edge,) = graph.select(UNTAP)
    valid = facts(edge, lost_at_trigger=2, lost_at_resolution=2)
    with pytest.raises(ValueError):
        graph.check_restrictions(edge, replace(valid, source=edge.source_id._replace(occurrence=True)))


def electrodominance(condition):
    offer = 'You may cast a spell with mana value X or less from your hand without paying its mana cost.'
    source = card(
        'Electrodominance',
        'Instant',
        f'Electrodominance deals X damage to any target. {offer}',
        mana_cost='{X}{R}{R}',
    )
    spell = {'kind': 'spell', 'controller': 'you', 'zone': 'hand', 'fragment': '', 'guards': [guard(condition)]}
    cast = dict(RESULT, event='spell-cast', subject=spell, optional=True, conditions=[offer])
    recipient = named(targeting=True, eligible={'one_of': {'player': PLAYER, 'permanent': PERMANENT}})
    hit = dict(DAMAGE, recipient=ref('chosen'), amount=None)
    return deck((source, packet(dict(SPELL, targets=[recipient], effects=[hit, cast]))))


def test_cast_requires_its_own_action_and_resolution_snapshot():
    graph = electrodominance('candidate.resolution.mana_value <= action.effective_x')
    (edge,) = graph.select(Selector(0, 'spell-cast', line=1, origin='hand'))
    use = action_values(graph, edge, identity='cast', actor='you', chosen_x=3)
    values = {'object': 'candidate', 'cast_id': 'cast', 'actor': 'you', 'origin': 'hand', 'amount': 9}
    candidate = {'candidate': {'cmc': 3, 'type_line': 'Instant'}}
    pending = Observation('spell-cast', values, candidate, resolution=candidate, announcement=use)
    assert graph.bind_pending(edge, pending)[0] is True
    assert graph.bind_pending(edge, replace(pending, resolution=None))[0] is None
    assert graph.bind_pending(edge, replace(pending, facts=values | {'cast_id': 'other'}))[0] is None
    assert graph.bind_pending(edge, replace(pending, action=edge.source_id._replace(line=2)))[0] is False
    assert graph.bind_pending(edge, pending)[0] is True


def test_cast_eligibility_reads_the_action_even_when_damage_differs():
    def verdicts(condition):
        graph = electrodominance(condition)
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'spell-cast', line=1, origin='hand'))
        outcomes = []
        for x, damage in [(3, 1), (1, 3), (None, 3), (3, None)]:
            use = action_values(graph, edge, identity='cast', actor='you', chosen_x=x)
            values = {'object': 'candidate', 'cast_id': 'cast', 'actor': 'you', 'origin': 'hand', 'amount': damage}
            pending = Observation(
                'spell-cast', values, {'candidate': {'cmc': 3, 'type_line': 'Instant'}}, announcement=use
            )
            outcomes.append(graph.bind_pending(edge, pending)[0])
        return outcomes

    correct = 'candidate.objects.mana_value <= action.effective_x'
    assert verdicts(correct) == [True, False, None, True]
    assert verdicts('action.effective_x >= candidate.objects.mana_value') == [True, False, None, True]
    assert verdicts('candidate.objects.mana_value <= event.amount') == [False, True, True, None]
    assert verdicts(correct) == [True, False, None, True]


@pytest.mark.parametrize(
    'condition',
    [
        'event.source_ability == event.actor',
        'event.selected_object == event.object',
        'event.origin == "missing"',
        'announcement.X == 3',
        'action.effective_x >= "3"',
    ],
)
def test_selection_rejects_invalid_domains_and_unbound_references_in_dead_arms(condition):
    with pytest.raises(ValidationError):
        electrodominance(f'true || ({condition})')
