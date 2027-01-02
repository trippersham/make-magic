"""Regression checks over real deck assignments and hostile edits to their evidence."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.benchmark_contract import matches
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_benchmark_contract import DRAW, ENTRY, hunter_fixture
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read
from pipeline.transforms.strategy.tests.test_prior_events import history

CRAWLER = 'Psychosis Crawler'
LIGHTHOUSE = 'Desolate Lighthouse'


def crawler():
    return card(CRAWLER, 'Artifact Creature', 'Whenever you draw a card, each opponent loses 1 life.')


def listener():
    return action(
        end('life-loss-drain', 'player', actor='opponent'), trigger=end(DRAW, 'player'), kind='triggered', targets=False
    )


class Partial(Author):
    """An explicitly incomplete activation has no mana classification, including on its tap."""

    def synthesize(self, prompt):
        packet = json.loads(super().synthesize(prompt))
        if packet['instructions'][0].get('cost'):
            packet['unsupported'] = [1]
        return json.dumps(packet)


def lighthouse(path, *, discard=False, partial=False):
    source = card(LIGHTHOUSE, 'Land', '{1}{U}{R}, {T}: Draw a card, then discard a card.')
    paid = action(
        end(DRAW, 'player'),
        cost={'tap': True, 'mana': '{1}{U}{R}'},
        kind='activated',
        targets=False,
        moves_library=False,
    )
    if discard:
        # Reorder the declarations too. The draw then has a different local result number.
        paid['effects'].insert(0, {'output': end('discard', 'deck', origin='hand')})
    author = Partial if partial else Author
    return read(path, [source, crawler()], author(**{LIGHTHOUSE: [paid], CRAWLER: [listener()]}))


def test_new_sibling_and_learned_mana_status_keep_the_paid_draw(tmp_path):
    old = lighthouse(tmp_path / 'old', partial=True)
    new = lighthouse(tmp_path / 'new', discard=True)
    assert [(p.source.card, p.event, p.target.card) for p in old.paths] == [(LIGHTHOUSE, DRAW, CRAWLER)]
    assert old.paths[0].source.is_mana_ability is None and new.paths[0].source.is_mana_ability is False
    assert old.paths[0].source.branch != new.paths[0].source.branch
    report = compare_graphs(old, new)
    assert report.paths.matched == ((0, 0),)
    assert report.paths.lost == report.paths.gained == report.abilities.lost == ()
    assert report.abilities.gained == (1,)
    assert report.strengthened == ((0, 0), (1, 2))
    assert report.source_gaps.lost == (0,)
    saved = json.loads(json.dumps(snapshot(old)))
    frozen = deepcopy(saved)
    assert compare_graphs(saved, snapshot(new)) == report
    assert saved == frozen


@pytest.mark.parametrize('flag', [None, True])
def test_losing_or_contradicting_a_known_classification_loses_the_witness(tmp_path, flag):
    old = snapshot(lighthouse(tmp_path))
    new = deepcopy(old)
    new['refs'][new['paths'][0]['source']]['is_mana_ability'] = flag
    report = compare_graphs(old, new)
    assert report.paths.lost == report.paths.gained == (0,)
    assert not report.strengthened


@pytest.mark.parametrize('change', ['cost', 'payment_id', 'action_id', 'tap', 'restriction', 'occurrence'])
def test_unchanged_event_cannot_hide_a_broken_price_or_source(tmp_path, change):
    old = snapshot(lighthouse(tmp_path))
    new = deepcopy(old)
    draw = new['refs'][new['paths'][0]['source']]
    tap = new['refs'][new['abilities'][0]]
    if change == 'cost':
        draw['cost'].pop('mana')
    elif change == 'tap':
        new['abilities'].pop(0)
    elif change == 'restriction':
        tap['output']['actor'] = 'opponent'
    elif change == 'occurrence':
        draw['occurrence'] += 1
    else:
        draw[change] = [0, 77]
    assert compare_graphs(old, new).paths.lost == (0,)


def test_local_numbers_and_path_multiplicity(tmp_path):
    graph = lighthouse(tmp_path)
    before = snapshot(replace(graph, paths=graph.paths * 2))
    after = snapshot(graph)
    for i in after['abilities'][:2]:
        after['refs'][i].update(action_id=[0, 99], payment_id=[0, 55])
    delta = compare_graphs(before, after)
    assert delta.paths.matched == ((0, 0),)
    assert delta.paths.lost == (1,) and not delta.paths.gained
    assert compare_graphs(after, before).paths.gained == (1,)
    uncertain = compare_graphs(graph, replace(graph, paths=(), unresolved=graph.paths))
    assert uncertain.paths.lost == uncertain.unresolved.gained == (0,)


def hunter(path, **settings):
    cards, records = hunter_fixture(path, **settings)
    return compile_graph(cards, records, set(load_assets().events))


def test_real_exclusion_supplier_disappearance_and_restoration(tmp_path):
    cards, records = hunter_fixture(tmp_path)
    events = set(load_assets().events)
    before = compile_graph(cards, records, events)
    old = before.traverse()

    def query(deck, index):
        return observe(
            deck, Selector(0, ENTRY, line=2), Selector(index, DRAW, trigger_subject='self'), participant=index
        )

    assert matches(query(before, 1), 'supported')
    assert matches(query(before, 2), 'incompatible')
    (prior,) = [i for i, p in enumerate(old.paths) if p.source.line == 2 and p.target.card == 'Baleful Strix']
    changed = hunter(tmp_path / 'wrong-type', fragment='t:enchantment')
    assert matches(query(changed, 1), 'incompatible')
    assert matches(query(changed, 2), 'supported')
    assert prior in compare_graphs(old, changed.traverse()).paths.lost
    for name in ('Fiend Hunter', 'Baleful Strix'):
        remaining = {key: value for key, value in records.items() if key != name}
        missing = compile_graph(cards, remaining, events)
        assert query(missing, 1).status == 'missing'
        assert prior in compare_graphs(old, missing.traverse()).paths.lost
    restored = compile_graph(cards, records, events)
    assert matches(query(restored, 1), 'supported') and matches(query(restored, 2), 'incompatible')
    assert not compare_graphs(old, restored.traverse()).paths.lost


@pytest.mark.parametrize('edit', [{'references': ('chosen',)}, {'references': ()}, {'fragment': 't:artifact'}])
def test_another_proof_for_the_same_participant_cannot_rescue_the_old_exile(tmp_path, edit):
    old = hunter(tmp_path / 'old').traverse()
    (prior,) = [i for i, p in enumerate(old.paths) if p.source.line == 2 and p.target.card == 'Baleful Strix']
    after = hunter(tmp_path / 'edited', **edit).traverse()
    assert any(p.source.line == 2 and p.target.card == 'Baleful Strix' for p in after.paths)
    assert prior in compare_graphs(old, after).paths.lost
    sibling = hunter(tmp_path / 'extra', name='renamed', references=('renamed',), sibling=True).traverse()
    report = compare_graphs(old, sibling)
    assert not report.paths.lost and len(report.paths.gained) == 4


def test_prior_event_proof_is_separate_from_a_matching_trigger(tmp_path):
    def deck(actor):
        clause = 'if you gained life this turn'
        cards = [
            card('Gain', 'Sorcery', 'A player gains 1 life.'),
            card('Reader', 'Enchantment', f'At the beginning of each end step, {clause}, draw a card.'),
            crawler(),
        ]
        gain = action(end('lifegain', 'player', actor=actor), kind='spell')
        draw = action(end(DRAW, 'player'), kind='triggered', **history(end('lifegain', 'player'), clause))
        return read(tmp_path / actor, cards, Author(Gain=[gain], Reader=[draw], **{CRAWLER: [listener()]}))

    before, wrong = deck('you'), deck('opponent')
    assert len(before.requirements[0].witnesses) == 1 and not wrong.requirements[0].witnesses
    assert before.paths == wrong.paths and len(wrong.paths) == 1
    assert compare_graphs(before, wrong).paths.lost == (0,)
    assert compare_graphs(before, replace(before, requirements=())).paths.lost == (0,)
    assert not compare_graphs(wrong, before).paths.lost


def test_two_cited_activations_cannot_merge_their_tap_costs(tmp_path):
    source = card('Choice', 'Artifact', '{T}: Draw a card.\n{T}: You gain 1 life.')
    draw = action(end(DRAW, 'player'), cost={'tap': True})
    gain = action(end('lifegain', 'player'), line=2, cost={'tap': True})
    old = snapshot(read(tmp_path, [source, crawler()], Author(Choice=[draw, gain], **{CRAWLER: [listener()]})))
    new = deepcopy(old)
    assert len(old['paths']) == 1
    for i in new['abilities']:
        if new['refs'][i]['position'] == 0:
            new['refs'][i]['payment_id'] = [0, 1]
    assert compare_graphs(old, new).paths.lost == (0,)


def test_direct_shuffle_cannot_drop_its_search_gate(monkeypatch):
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck, packet, ref, search, watcher

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    observe_shuffle = watcher('library-shuffled', subject='player')
    land = card('Plains', 'Basic Land — Plains'), packet()
    old = deck(search([ref('search', 'subject')]), observe_shuffle, land).traverse()
    bypass = deck(search([]), observe_shuffle, land).traverse()
    assert len(old.paths) == len(bypass.paths) == 1
    assert old.paths[0].source.after and not bypass.paths[0].source.after
    assert compare_graphs(old, bypass).paths.lost == (0,)


def test_token_payment_follows_its_maker_when_local_branch_numbers_move(tmp_path):
    from pipeline.transforms.strategy.tests.test_shared_replay import replay

    original = replay(tmp_path, 'Bygone Bishop', 'Graf Mole')
    (proof,) = original.paths
    maker, listener, payment, draw = original.abilities
    assert proof.support == maker and payment.holder == maker.key
    moved = replace(maker, branch='instruction-1-effect-2')

    def held(ability):
        return replace(ability, holder=moved.key, action_id=(moved.key, 1), payment_id=(moved.key, 1))

    paid = held(payment)
    updated = replace(
        original, abilities=(moved, listener, paid, held(draw)), paths=(replace(proof, source=paid, support=moved),)
    )
    assert compare_graphs(original, updated).paths.matched == ((0, 0),)
    assert compare_graphs(original, replace(updated, abilities=updated.abilities[1:])).paths.lost == (0,)


@pytest.mark.parametrize('change', [{'sacrifice_token': False}, {'sacrifice': 't:land'}, {'mana': '{B}'}])
def test_contingent_price_does_not_gate_an_independent_draw(change):
    from pipeline.transforms.strategy.tests import test_contingent_payments as fixture

    draw_listener = fixture.watcher(DRAW, subject='player')
    _, gain_listener = fixture.watcher('lifegain', subject='player')
    doc = fixture.scheduled(fixture.DRAW, fixture.PAID, payments=[fixture.fee()])
    graph = fixture.graph(
        (card('Host', 'Enchantment', fixture.TEXT), doc),
        draw_listener,
        (card('Gain listener', 'Enchantment', 'Whenever you gain life, draw a card.'), gain_listener),
    )
    old = snapshot(graph)
    paths = {p.event: i for i, p in enumerate(graph.paths) if p.source.position == 0}
    assert set(paths) == {DRAW, 'lifegain'}
    new = deepcopy(old)
    for ref in new['refs']:
        if ref['payment_id']:
            ref['cost'].update(change)
    delta = compare_graphs(old, new)
    assert delta.paths.lost == (paths['lifegain'],)
    assert delta.paths.gained == (paths['lifegain'],)


def test_controller_witness_requires_its_original_selection(tmp_path, monkeypatch):
    from pipeline.transforms.strategy.tests.test_controller_results import BODY, ROCK, setup_graph, spell

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = setup_graph(tmp_path, spell(), BODY, ROCK).traverse()
    old = snapshot(graph)
    assert {(p.prior_object, p.player_role) for p in graph.paths} == {
        (('printed', 3), 'you'),
        (('printed', 3), 'opponent'),
    }
    wrong = deepcopy(old)
    wrong['paths'][0]['prior_object'] = ['printed', 4]
    assert compare_graphs(old, wrong).paths.lost == (0,)
    renamed = deepcopy(old)
    (choice,) = [a for a in renamed['refs'] if a['selection_id']]
    choice['selection_id'] = 'renamed'
    assert not compare_graphs(old, renamed).paths.lost
    choice['selection_id'] = None
    assert compare_graphs(old, renamed).paths.lost == (0, 1)


def test_same_answer_with_a_changed_payment_is_flagged_for_review(tmp_path):
    old = snapshot(lighthouse(tmp_path))
    new = deepcopy(old)
    draw = new['refs'][new['paths'][0]['source']]
    draw['cost'].pop('mana')
    report = compare_graphs(old, new)
    assert report.paths.lost == report.paths.gained == (0,)
    assert report.changed_evidence == ((0, 0),)
    assert not report.assignments.lost and not report.assignments.gained
    assert not report.paths.matched


@pytest.mark.parametrize('difference', ['participant', 'target', 'prior_object', 'linked', 'line'])
def test_a_different_assignment_cannot_pair_as_a_change_in_proof(tmp_path, difference):
    old = snapshot(lighthouse(tmp_path))
    new = deepcopy(old)
    row = new['paths'][0]
    if difference == 'target':
        new['refs'][row['target']]['output']['event'] = 'draw-a-card'
    elif difference == 'line':
        new['refs'][row['source']]['line'] += 1
    else:
        row[difference] = ['printed', 2]
    report = compare_graphs(old, new)
    assert report.assignments.lost == report.assignments.gained == (0,)
    assert not report.changed_evidence


def test_an_extra_sibling_cannot_claim_an_existing_witness_twice(tmp_path):
    old = snapshot(lighthouse(tmp_path))
    new = deepcopy(old)
    new['paths'].insert(0, dict(new['paths'][0], conditions=['alternate']))
    report = compare_graphs(old, new)
    assert report.paths.matched == ((0, 1),)
    assert report.assignments.gained == (0,)
    assert not report.changed_evidence


def test_empty_result_filters_are_neutral_in_saved_graphs(tmp_path):
    current = snapshot(lighthouse(tmp_path))
    earlier = deepcopy(current)
    for row in earlier['refs']:
        del row['after_filters']
    same = compare_graphs(earlier, current)
    assert not same.changed_evidence and not same.abilities.lost
    for row in current['refs']:
        row['after_filters'] = ['t:cave']
    assert compare_graphs(earlier, current).changed_evidence


def test_an_attack_listener_cannot_rename_the_same_creatures_native_entry(tmp_path):
    """A new supported attack can precede an existing entry in the traversal."""
    creature = card('Flyer', 'Creature')
    listener = card(
        'Watcher', 'Enchantment', 'Whenever a permanent enters, draw a card.\nWhenever a creature attacks, draw a card.'
    )

    def make(n, event):
        return action(end(DRAW, 'player'), kind='triggered', targets=False, trigger=end(event, 'any'), line=n)

    def observed(tag, *events):
        return read(tmp_path / tag, [creature, listener], Author(Watcher=[make(n, e) for n, e in events]))

    entry = (1, 'permanent-enters-battlefield')
    attack = (2, 'creature-attacks')
    both = observed('both', entry, attack)
    before = observed('one', entry)
    # Exercise first-seen order independently of the traversal's current ordering.
    reverse = replace(both, paths=tuple(sorted(both.paths, key=lambda p: p.event != 'creature-attacks')))
    assert any(p.source.line == 0 and p.event == 'creature-attacks' for p in reverse.paths)
    report = compare_graphs(before, reverse)
    assert report.paths.gained
    assert not report.changed_evidence and not report.paths.lost


def test_missing_optional_context_matches_only_an_empty_context(tmp_path):
    current = snapshot(lighthouse(tmp_path))
    old = deepcopy(current)
    for row in old['refs']:
        assert row.pop('replacement', None) is None
    for path in old['paths']:
        assert path.pop('trigger_observation', None) is None
        assert path.pop('resolution', None) is None
    assert compare_graphs(old, current).paths.matched == ((0, 0),)
    changed = deepcopy(current)
    changed['refs'][changed['paths'][0]['source']]['replacement'] = {'role': 'original'}
    assert compare_graphs(old, changed).paths.lost == (0,)
    for key in ('trigger_observation', 'resolution'):
        changed = deepcopy(current)
        changed['paths'][0][key] = {'object': 'another'}
        assert compare_graphs(old, changed).paths.lost == (0,)


def test_nested_token_operations_retain_their_exact_maker(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import graph, watcher
    from pipeline.transforms.strategy.tests.test_direct_tokens import direct
    from pipeline.transforms.strategy.tests.test_nested_token_creation import removal, saga

    direct(monkeypatch)
    graph_with_tokens = graph(saga(), removal(), saga('Other'), watcher('mana-produced', token=True))
    before = json.loads(json.dumps(snapshot(graph_with_tokens)))
    report = compare_graphs(before, graph_with_tokens)
    assert not report.abilities.lost and not report.paths.lost
    # Keep the identically named activation on the second maker. It cannot
    # supply the first maker's children, even when the printed text matches.
    creator = next(
        a
        for a in graph_with_tokens.abilities
        if a.position == 0 and a.holder and a.output and a.output.event == 'token-created'
    )
    remaining = tuple(a for a in graph_with_tokens.abilities if a is not creator)
    broken = compare_graphs(before, replace(graph_with_tokens, abilities=remaining))
    lost = [graph_with_tokens.abilities[i] for i in broken.abilities.lost]
    assert creator in lost
    assert {a.output.event for a in lost if a.holder == creator.key and a.output} == {
        'became-tapped',
        'permanent-sacrificed',
        'mana-produced',
    }
    assert not any(a.position == 2 for a in lost)


def test_granted_results_follow_the_exact_parent_across_scopes(monkeypatch):
    from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph, _ = candidate_graph('entry')
    granted = [a for a in graph.abilities if a.granted_by]
    assert granted
    parent = next(a for a in graph.abilities if a.key == granted[0].granted_by)
    for a in granted:
        assert graph.dependency_roles(a)['after'] == (parent,)
    before = graph.traverse()
    assert not compare_graphs(before, before).abilities.lost
    # A reference to the same branch string on a different line is insufficient.
    wrong = (parent.position, parent.line + 1, parent.branch)
    assert graph.dependency_roles(replace(granted[0], granted_by=wrong))['after'] == (None,)
    assert graph.dependency_roles(replace(granted[0], after=('missing',)))['after'] == (None,)
    after = replace(before, abilities=tuple(a for a in before.abilities if a.key != parent.key))
    missing = [before.abilities[i] for i in compare_graphs(before, after).abilities.lost]
    assert all(a in missing for a in granted)


def test_archived_paths_without_schedules_still_match_and_real_schedules_change_proof(tmp_path):
    current = snapshot(lighthouse(tmp_path))
    old = deepcopy(current)
    for row in old['refs']:
        assert row.pop('next_upkeep_from') is None
    for path in old['paths']:
        assert path.pop('delayed_draw') is None
    unchanged = compare_graphs(old, current)
    assert not unchanged.abilities.lost and not unchanged.paths.lost
    current['paths'][0]['delayed_draw'] = {'triggers': False}
    assert compare_graphs(old, current).paths.lost == (0,)
    current['refs'][current['paths'][0]['source']]['next_upkeep_from'] = 'another-action'
    assert compare_graphs(old, current).abilities.lost


def test_trigger_quantity_changes_proof_even_when_the_event_is_unchanged():
    from pipeline.transforms.strategy.tests.test_trigger_quantities import placement

    supplied = snapshot(placement().traverse())
    missing = snapshot(placement(None).traverse())
    assert compare_graphs(supplied, missing).abilities.lost


def test_absent_optional_identity_fields_are_not_new_witnesses(tmp_path):
    current = snapshot(lighthouse(tmp_path))
    old = deepcopy(current)
    for row in old['refs']:
        for key in ('linked_face', 'prevention_from', 'payment_component'):
            if not row.get(key):
                row.pop(key, None)
    assert not compare_graphs(old, current).paths.lost
    # A printed ability cannot become a linked face or gain a prevention supplier by accident.
    for key, value in (('linked_face', True), ('prevention_from', 1), ('payment_component', 2)):
        changed = deepcopy(current)
        changed['refs'][changed['paths'][0]['source']][key] = value
        assert compare_graphs(old, changed).paths.lost


def test_absent_gap_holder_is_compatible_only_with_an_unlinked_gap(tmp_path):
    new = snapshot(lighthouse(tmp_path, partial=True))
    old = deepcopy(new)
    del old['source_gaps'][0]['holder']
    assert not compare_graphs(old, new).source_gaps.lost
    new['source_gaps'][0]['holder'] = [0, 1, 'other']
    assert compare_graphs(old, new).source_gaps.lost
