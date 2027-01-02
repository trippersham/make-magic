"""Local edge names can move. A consumer must still cite the same supplier on the same route."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ninjutsu
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests import test_wc_keyword_identity as keyword
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, SPELL, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER, GAIN, TEXT
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE, force
from pipeline.transforms.strategy.tests.test_wc_cleave import study
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def independent(pair, reverse):
    """Number the same two printed abilities in either order without moving their citations."""
    source, doc = pair
    text = source['oracle_text']
    tap = dict(ACT, line=len(text.splitlines()) + 1, cost=Cost(tap=True).model_dump(), effects=[DRAW])
    abilities = [*doc.abilities, tap]
    if reverse:
        abilities.reverse()
    return dict(source, oracle_text=text + '\n{T}: Draw a card.'), packet(*abilities, keywords=doc.keywords)


def unchanged(before, after):
    """Repeat the live comparison through saved JSON without mutating the evidence."""
    report = compare_graphs(before, after)
    saved = json.loads(json.dumps([snapshot(before), snapshot(after)]))
    original = deepcopy(saved)
    assert compare_graphs(*saved) == compare_graphs(*saved) == report
    assert saved == original
    for delta in (
        report.abilities,
        report.paths,
        report.assignments,
        report.unresolved,
        report.requirements,
        report.source_gaps,
    ):
        assert not delta.lost and not delta.gained
    assert not report.changed_evidence
    return report


def grants(reverse=False):
    first = keyword.grant()
    second = card('Tutor', 'Creature', first[0]['oracle_text']), first[1]
    graph = deck(independent(first, reverse), second, (card('Student', 'Creature'), packet()), keyword.listener())
    assert not graph.gaps
    a, b = graph.select(Selector(2, keyword.ENTRY))
    for position, entry in enumerate((a, b)):
        (issuer,) = graph.select(Selector(position, 'ability-granted'))
        assert entry.payment_id and entry.action_id
        assert entry.granted_by == entry.payment_id[0] == entry.action_id[0] == issuer.key
        query = observe(
            graph, Selector(2, 'ability-activated', grant=issuer.key), Selector(3, 'draw-a-card'), participant=2
        )
        query.verify()
        (witness,) = query.witnesses
        assert witness.source.granted_by == issuer.key
    events = keyword.observations(a, 'hand', '{2}{U}{B}')
    for cause, expected in ((a.source_id, True), (b.source_id, False), (None, None), (a.source_id, True)):
        events['reveal'].cause = cause
        assert ninjutsu.evidence(graph, a, **events).activated is expected
    return graph.traverse()


def test_each_granted_activation_keeps_its_issuer_and_recipient():
    before, after = grants(), grants(True)
    report = unchanged(before, after)
    assert len(report.paths.matched) == 4
    for left, right in report.paths.matched:
        old, new = before.paths[left], after.paths[right]
        assert old.source.granted_by and new.source.granted_by
        assert old.source.granted_by[0] == new.source.granted_by[0]
        assert old.participant == new.participant
    assert snapshot(before) == snapshot(grants())


@pytest.mark.parametrize('field', ['payment_id', 'action_id'])
def test_a_whole_price_moved_to_the_other_issuer_loses_only_that_activation(field):
    before = grants()
    wrong = snapshot(grants(True))
    student = [i for i, path in enumerate(before.paths) if path.source.position == 2]
    first, second = student
    own, foreign = (wrong['refs'][wrong['paths'][i]['source']]['granted_by'] for i in student)
    for edge in wrong['refs']:
        if edge['position'] == 2 and edge['granted_by'] == own:
            # Keep this group intact and distinct from the other grant's price.
            edge[field] = [foreign, 99]
    report = compare_graphs(before, wrong)
    assert report.paths.lost == report.paths.gained == (first,)
    assert report.changed_evidence == ((first, first),)
    assert (second, second) in report.paths.matched
    unchanged(before, grants())


def offer(reverse=False, name='offer'):
    effects = [dict(DRAW_OFFER, result_id=name), dict(GAIN, optional=ref(name, 'action'))]
    source = card('Offer', 'Sorcery', TEXT), packet(dict(SPELL, effects=effects))
    graph = deck(independent(source, reverse), watcher('lifegain', subject='player'))
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card', line=1))
    (gain,) = graph.select(Selector(0, 'lifegain'))
    assert graph.dependency_roles(gain) == {'choice': (draw,)}
    return graph.traverse()


def test_choice_requires_the_offered_draw_even_if_the_same_listener_fires():
    before = offer()
    after = offer(True, 'another')
    assert unchanged(before, after).paths.matched == ((0, 0),)
    other = next(e for e in after.abilities if e.line == 2 and e.output and e.output.event == 'draw-a-card')
    for substitute in (None, 'missing', other.branch):
        wrong = snapshot(after)
        wrong['refs'][wrong['paths'][0]['source']]['choice_from'] = substitute
        report = compare_graphs(before, wrong)
        assert report.paths.lost == (0,) and report.changed_evidence == ((0, 0),)
    assert unchanged(before, offer()).paths.matched == ((0, 0),)


def test_replacement_group_moves_together_and_still_cites_the_counter():
    source = card('Change destination', 'Instant', FORCE), packet(force())
    before, after = (deck(independent(source, reverse)).traverse() for reverse in (False, True))
    changes = [edge for edge in before.abilities if edge.replacement]
    assert [edge.replacement.role for edge in changes if edge.replacement] == ['cause', 'cause', 'replacement']
    assert all(edge.replacement and edge.replacement.source == changes[0].key for edge in changes)
    unchanged(before, after)
    renamed = snapshot(after)
    for edge in renamed['refs']:
        if edge['replacement']:
            edge['replacement']['group'][1] += 1
    assert not compare_graphs(before, renamed).abilities.lost
    outcome = next(i for i, e in enumerate(after.abilities) if e.output and e.output.event == 'card-exiled')
    for field in ('source', 'group'):
        broken = deepcopy(renamed)
        edge = broken['refs'][broken['abilities'][outcome]]
        evidence = edge['replacement']
        if field == 'source':
            evidence[field] = [0, edge['line'], edge['branch']]
        else:
            evidence[field][1] += 1
        assert before.abilities.index(changes[-1]) in compare_graphs(before, broken).abilities.lost
    unchanged(before, after)


def test_cleave_references_the_exact_search_and_reveal():
    before = deck(independent(study(), False)).traverse()
    after = deck(independent(study(name='other'), True)).traverse()
    (cleave,) = after.with_property('cleave', position=0)
    search, reveal = cleave.bracketed
    assert search != reveal
    unchanged(before, after)
    wrong = replace(cleave, bracketed=(search, search))
    broken = replace(after, abilities=tuple(wrong if a is cleave else a for a in after.abilities))
    assert compare_graphs(before, broken).abilities.gained == (after.abilities.index(cleave),)
    unchanged(before, after)


def test_damage_paths_retain_the_specific_dealer_and_recipient():
    from pipeline.transforms.strategy.tests.test_damage_roles import DAMAGE, spell

    body = card('Body', 'Creature'), packet()
    listener = watcher(DAMAGE, amount=None)
    before, after = (
        deck(independent(spell('second'), flip), body, body, listener).traverse() for flip in (False, True)
    )
    assert len(unchanged(before, after).paths.matched) == 4
    wrong = snapshot(after)
    path = wrong['paths'][0]
    path['producer']['dealer_from'] = wrong['refs'][path['source']]['from_results']
    assert compare_graphs(before, wrong).paths.lost == (0,)


def test_delayed_draw_keeps_both_owning_abilities_when_snapshot_offsets_move():
    from pipeline.transforms.strategy.delayed_draws import Upkeep
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_delayed_draws import scheduled

    graph = scheduled(watcher_side='either')
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    target = Member('stack-a', 'spell', controller='opponent', zone='stack')
    before = graph.traverse(upkeep=Upkeep(creator, 1, 1, True, target, True, stack_identity='creator'))
    after = replace(before, abilities=before.abilities[::-1])
    assert len(unchanged(before, after).paths.matched) == 3
    wrong = snapshot(after)
    receipt = wrong['paths'][0]['delayed_draw']
    receipt['upkeep']['creator'] = receipt['ability']
    assert compare_graphs(before, wrong).paths.lost == (0,)


def test_linked_entry_supplies_the_participant_and_owns_its_gap_across_renaming():
    from pipeline.transforms.strategy.conditional_edges import Gap
    from pipeline.transforms.strategy.meld_rules import resolve_meld
    from pipeline.transforms.strategy.tests.test_meld import setup

    graph, bound, facts, inputs = setup()
    result = resolve_meld(graph, bound, facts, **inputs)
    assert result.entry
    entry = result.entry
    before = replace(result.graph.traverse(), source_gaps=(Gap(0, 'unsupported', (1,), entry.key),))
    (path,) = before.paths
    assert path.participant == ('linked', entry.key)
    moved = replace(entry, branch='renamed')
    (held,) = [a for a in before.abilities if a.holder == entry.key]
    assert held.action_id and held.action_id[0] == entry.key
    linked = replace(held, holder=moved.key, action_id=(moved.key, held.action_id[1]))
    abilities = tuple(moved if a is entry else linked if a is held else a for a in before.abilities)
    after = replace(
        before,
        abilities=abilities,
        paths=(replace(path, source=moved, support=moved),),
        source_gaps=(replace(before.source_gaps[0], holder=moved.key),),
    )
    assert unchanged(before, after).paths.matched == ((0, 0),)
    wrong = snapshot(after)
    wrong['paths'][0]['participant'][1] = wrong['source_gaps'][0]['holder'] = list(bound.edge.key)
    report = compare_graphs(before, wrong)
    assert report.assignments.lost == report.paths.lost == report.source_gaps.lost == (0,)
