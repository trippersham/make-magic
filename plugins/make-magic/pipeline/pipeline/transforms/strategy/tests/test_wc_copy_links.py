"""Copy terms use the granted holder and the two distinct spell occurrences."""

from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy import provision_copies as copies
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_events import RuleResult
from pipeline.transforms.strategy.benchmark_continuity import participant_uses
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_wc_reversal import CHANGE, ORIGINAL, resolve, reversal_action, scenario

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical copy declarations')


@pytest.mark.parametrize(
    'case,field',
    [
        ('entry', 'shared_name'),
        ('spell', 'copy_targets'),
        ('selected', 'copy_targets'),
        ('selected', 'return_original'),
    ],
)
def test_only_the_dedicated_copy_term_can_reach_its_bound_rule(case, field):
    graph = scenario()[0] if case == 'selected' else candidate_graph(case)[0]
    assert not graph.gaps
    (bound,) = [b for b in graph.provisions if b.rule.kind == field.replace('_', '-')]
    result = bound.edge.printed_result
    assert isinstance(result, RuleResult) and bound.belongs_to(graph) and result.rule is bound.rule
    wire = result.model_dump(mode='json', by_alias=True)
    assert field in wire and 'provision' not in wire
    assert wire[field] == bound.rule.model_dump(mode='json', by_alias=True)
    if case == 'spell':
        assert ('provision/targets', 'target_1') in participant_uses(result)

    action = bound.declaration.model_dump(mode='json', by_alias=True)
    effect = action['effects'][bound.result_index]
    effect['provision'] = effect.pop(field)
    old = dict(EMPTY, abilities=[action])
    with pytest.raises(ValidationError):
        Extraction.model_validate(old)
    saved = deepcopy(old)
    migrated, _ = migration.migrate_evidence(old)
    assert saved == old and migrated['abilities'][0]['effects'][bound.result_index] == wire
    assert migration.migrate_evidence(migrated) == (migrated, ())
    effect[field] = wire[field]
    with pytest.raises(ValueError, match=f'/abilities/0/effects/{bound.result_index}'):
        migration.migrate_evidence(old)


def test_same_name_uses_the_granted_result_on_the_same_entrant():
    graph, _ = candidate_graph('entry')
    values, names = graph.provisions
    (copied,) = graph.select(Selector(0, 'creature-copied'))
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (goad,) = graph.select(Selector(0, 'creature-goaded'))
    assert names.edge.granted_by == goad.granted_by == grant.key
    entrant = Member('holder', 'object', 0, 'A', zone='battlefield')
    other = Member('other', 'object', 1, 'B', zone='battlefield')
    receipt = copies.copy_values(values, graph, copied, entrant=entrant, original=other, accept=True, actor='A')

    def applies(view, candidate=other, current=('Shared',), active: bool | None = True, proof=receipt):
        return copies.namesake(
            names, view, proof, candidate, holder_names=('One', 'Shared'), candidate_names=current, active=active
        )

    assert applies(graph) is True
    assert applies(graph, entrant) is False
    assert applies(graph, current=()) is False
    assert applies(graph, current=None) is None
    assert applies(graph, active=None) is None
    for missing in (grant, goad):
        reduced = replace(graph, abilities=tuple(e for e in graph.abilities if e is not missing))
        assert applies(reduced) is None
    wrong = replace(goad, granted_by=copied.key)
    crossed = replace(graph, abilities=tuple(wrong if e is goad else e for e in graph.abilities))
    assert applies(crossed) is None
    with pytest.raises(ValueError):
        applies(graph, proof=replace(receipt, copied=grant))
    assert applies(graph) is True


def test_self_copy_needs_its_own_success_even_for_an_action_reference():
    graph, document = candidate_graph('spell')
    raw = document.model_dump(mode='json', by_alias=True)
    effects = raw['abilities'][0]['effects']
    assert effects[2]['requires'] == [{'succeeded': 'duplicate'}]
    effects[2]['requires'] = []
    reduced = deck((graph.cards[0], Extraction.model_validate(raw)))
    assert reduced.gaps and not reduced.provisions
    assert reduced.select(Selector(0, 'spell-copied'))
    (choice,) = graph.provisions
    (copied,) = graph.select(Selector(0, 'spell-copied'))
    assert graph.dependency_roles(choice.edge)['after'] == (copied,)


def test_equal_copy_declarations_cannot_borrow_a_different_route():
    graph, _ = candidate_graph('spell')
    (choice,) = graph.provisions
    (copied,) = graph.select(Selector(0, 'spell-copied'))
    old = {'target_1': (Member('old', 'object', 1, 'A', zone='graveyard', token=False),)}
    other = replace(copied, route_index=1, branch='other')
    view = replace(graph, abilities=(*graph.abilities, other))

    def keep(edge):
        return copies.retarget(
            choice, view, edge, original_identity='spell', copy_identity='copy', old=old, new=None, actor='A'
        ).possible

    assert keep(copied) is True
    with pytest.raises(ValueError):
        keep(other)
    assert keep(copied) is True


def test_renamed_copy_keeps_its_original_even_if_the_choice_follows_the_move():
    from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

    raw = reversal_action()
    attempt, choice, move = raw['effects']
    attempt['result_id'] = 'another'
    choice['after'] = [ref('another', 'action')]
    choice['provision']['copied'] = ref('another', 'copy')
    move['after'] = []
    move['provision']['original'] = ref('another', 'original')
    raw['effects'] = [attempt, move, choice]
    case = scenario(document=declaration(raw))
    graph, copied, spell = case
    returned, retarget = graph.provisions
    assert not returned.edge.after and graph.dependency_roles(retarget.edge)['after'] == (copied,)
    assert returned.edge.source_id == retarget.edge.source_id == copied.source_id
    for remove, expected in [(None, ('selected', True)), (returned, (None, True)), (retarget, ('selected', False))]:
        view = replace(graph, abilities=tuple(e for e in graph.abilities if not remove or e is not remove.edge))
        result = resolve((view, copied, spell))
        assert (result.returned, result.targets_valid) == expected
    assert resolve(case).hand_owner == 'C'


def test_shared_name_without_a_grant_cannot_claim_a_copied_holder():
    _, document = candidate_graph('entry')
    raw = document.model_dump(mode='json', by_alias=True)
    definition = raw['abilities'].pop()
    source = card('Decoy', 'Creature', definition['source_clause'])
    definition.update(id=None, source_clause=None, occurrence=1)
    raw['abilities'] = [definition]
    graph = deck((source, Extraction.model_validate(raw)))
    assert graph.gaps and not graph.provisions
    assert not graph.select(Selector(0, 'creature-goaded'))


def test_target_controller_at_selection_is_independent_of_the_current_controller():
    case = scenario()
    current = replace(ORIGINAL, controller='D')
    result = resolve(case, selected=ORIGINAL, original=current)
    assert result.targets == CHANGE and result.hand_owner == 'C'
    assert result.copy and result.copy.controller == 'A'
    assert resolve(case, selected=replace(ORIGINAL, controller=None), original=current).targets_valid is None
    assert resolve(case, selected=current, original=current).targets_valid is False


def test_self_copy_keeps_an_unchanged_occurrence_even_after_it_moved():
    graph, _ = candidate_graph('spell')
    (choice,) = graph.provisions
    (copied,) = graph.select(Selector(0, 'spell-copied'))
    before = Member('old', 'object', 1, 'A', zone='graveyard', token=False)

    def retarget(member):
        return copies.retarget(
            choice,
            graph,
            copied,
            original_identity='spell',
            copy_identity='copy',
            actor='A',
            old={'target_1': (before,)},
            new={'target_1': (member,)},
        ).possible

    moved = replace(before, zone='battlefield')
    assert retarget(moved) is True
    assert retarget(replace(moved, identity='another')) is False
    assert retarget(replace(before, identity='another', controller=None)) is None
    assert retarget(replace(before, identity='another')) is True


def test_rejected_name_citation_cannot_leave_unconditional_goad():
    graph, document = candidate_graph('entry')
    raw = document.model_dump(mode='json', by_alias=True)
    raw['abilities'][1]['effects'][1]['shared_name']['clause'] = 'Unrelated evidence'
    reduced = deck((graph.cards[0], Extraction.model_validate(raw)))
    assert reduced.gaps and reduced.select(Selector(0, 'creature-copied'))
    assert not reduced.select(Selector(0, 'creature-goaded'))
    assert graph.select(Selector(0, 'creature-goaded'))


def test_an_unbound_spell_is_not_an_unsuccessful_copy_attempt():
    from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
    from pipeline.transforms.strategy.tests.test_wc_reversal import TEXT

    action = reversal_action()
    attempt, _, move = action['effects']
    move['after'] = []
    source = card("Narset's Reversal", 'Instant', TEXT)
    for target in ('chosen', 'missing', 'chosen'):
        attempt['original'] = ref(target)
        graph = deck((source, declaration(action)))
        assert bool(graph.gaps) == (target == 'missing')
        assert bool(graph.select(Selector(0, 'spell-copied'))) == (target == 'chosen')
        assert [b.rule.kind for b in graph.provisions] == (
            ['copy-targets', 'return-original'] if target == 'chosen' else []
        )


def test_self_copy_does_not_lose_a_target_when_one_slot_is_missing():
    graph, document = candidate_graph('spell')
    raw = document.model_dump(by_alias=True)
    action = raw['abilities'][0]
    slots = action['participants']
    slots.append(dict(slots[0], id='second'))
    effects = action['effects']
    effects.insert(1, dict(effects[0], subject=ref('second')))
    for names in (['second', 'target_1'], ['target_1'], ['target_1', 'second']):
        effects[-1]['copy_targets']['targets'] = names
        view = deck((graph.cards[0], Extraction.model_validate(raw)))
        assert view.select(Selector(0, 'spell-copied'))
        assert bool(view.gaps) == (len(names) == 1)
        assert bool(view.provisions) == (len(names) == 2)


@pytest.mark.parametrize('fault', [{'payment': 'absent'}, {'requires': [{'succeeded': 'missing'}]}])
def test_rejected_copy_exception_cannot_grant_the_quoted_definition(fault):
    graph, document = candidate_graph('entry')
    raw = document.model_dump(mode='json', by_alias=True)
    exception = raw['abilities'][0]['effects'][-1]
    assert exception['replace']['kind'] == 'copy-values'
    exception.update(fault)
    reduced = deck((graph.cards[0], Extraction.model_validate(raw)))
    assert reduced.gaps and reduced.select(Selector(0, 'creature-copied'))
    assert not reduced.select(Selector(0, 'creature-goaded'))
    assert not any(p.rule.kind in ('copy-values', 'shared-name') for p in reduced.provisions)
    assert graph.select(Selector(0, 'creature-goaded'))
