"""A provision must follow its admitted supplier through renaming and branch renumbering."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.extraction_repair import review_evidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_foundry import offered, setup, stack_spell
from pipeline.transforms.strategy.tests.test_wc_canonical_owners import unchanged
from pipeline.transforms.strategy.tests.test_wc_linked_exile import ENTRY, OFFER, PRICE, declarations, issuer


@pytest.fixture
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def library(*, ability='seed', result='initial', payment='deposit', reorder=False, other=False, swap=False, top=3):
    """Two matching library Events on different printed lines. Only one supplies the offer."""
    source = card('Twin', 'Artifact', f'{ENTRY}\n{PRICE} If the player does, {OFFER}\n{ENTRY}')
    first, exchange = declarations(seed=ability, payment=payment)
    first['effects'][0]['result_id'] = result
    first['targets'][0]['count']['top'] = top
    second, _ = declarations(seed='another')
    second['line'] = 3
    second['effects'][0]['result_id'] = 'extra'
    link = exchange['effects'][1]['provision']['consequence']['binding']['library']
    link.update(result=result)
    if other:
        link.update(ability='another', result='extra')
    if swap:
        first['id'], second['id'] = second['id'], first['id']
        first['effects'][0]['result_id'], second['effects'][0]['result_id'] = 'extra', result

    actions = [second, first, exchange] if reorder else [first, exchange, second]
    return source, packet(*actions)


@pytest.mark.parametrize(
    'aliases',
    [
        {'result': 'start'},
        {'ability': 'deposit'},  # Same spelling as the local price, different owner.
        {'ability': 'enter', 'result': 'start', 'payment': 'price', 'reorder': True},
    ],
)
def test_aliases_keep_the_library_and_local_price_separate(direct, aliases):
    source, before = library()
    _, after = library(**aliases)
    old, new = (deck((source, doc)) for doc in (before, after))
    assert not old.gaps and not new.gaps
    report = unchanged(old.traverse(), new.traverse())
    assert len(report.abilities.matched) == len(report.paths.matched) == 4
    assert not review_evidence(card_input(source), before, after).review_required


@pytest.mark.parametrize(('change', 'lost'), [({'other': True}, (2,)), ({'swap': True}, (2,)), ({'top': 2}, (0, 2))])
def test_switching_the_library_or_its_selection_changes_the_offer_proof(direct, change, lost):
    source, before = library()
    _, after = library(**change)
    old, new = (deck((source, doc)).traverse() for doc in (before, after))
    assert not old.source_gaps and not new.source_gaps
    for candidate in (new, json.loads(json.dumps(snapshot(new)))):
        report = compare_graphs(old, candidate)
        assert report.abilities.lost == report.abilities.gained == lost
        assert report.paths.lost and report.changed_evidence
    review = review_evidence(card_input(source), before, after)
    assert review.lost_abilities == tuple(review.before.abilities[i] for i in lost)
    unchanged(old, deck(library()).traverse())


def test_a_foreign_library_does_not_fill_a_gap_and_previous_payments_survive(direct):
    source, before = issuer()
    entry, exchange = declarations()
    missing = packet(dict(entry, id='other'), exchange)
    foreign = issuer('Elsewhere')
    old = deck((source, before), foreign).traverse()
    new = deck((source, missing), foreign).traverse()
    assert not old.source_gaps and new.source_gaps
    assert compare_graphs(old, new).source_gaps.gained == (0,)
    assert compare_graphs(old, new).abilities.lost == (2,)
    unchanged(new, deck((source, missing), foreign).traverse())
    review = review_evidence(card_input(source), before, missing)
    assert review.new_gaps == {2}
    assert review.lost_abilities == (review.before.abilities[2],)
    unchanged(old, deck((source, before), foreign).traverse())


def test_a_supplier_with_a_different_holder_cannot_back_the_offer(direct):
    original = deck(issuer()).traverse()
    entry, price, offer = original.abilities
    foreign = replace(entry, holder=price.key)
    changed = replace(original, abilities=(foreign, price, offer), paths=())
    assert compare_graphs(replace(original, paths=()), changed).abilities.lost == (0, 2)


def foundry(*, action='producer', group='stored', offer_group=None, fragment=None):
    _, offer, applied, _ = offered()
    producer = applied.bound.declaration.model_dump(by_alias=True)
    activation = offer.declaration.model_dump(by_alias=True)
    text = f'{{T}}: Add {{U}}. {applied.bound.rule.clause}\n{{3}}{{U}}{{U}}, {{T}}: {offer.rule.clause}'
    source = card('Vault', 'Artifact', text)
    rule = producer['effects'][1]['provision']
    link = activation['effects'][0]['provision']
    producer['id'] = link['producer']['from'] = action
    rule['exile_group'] = group
    link['exile_group'] = offer_group or group
    if fragment:
        rule['spell']['fragment'] = fragment
    return source, packet(producer, activation)


@pytest.mark.parametrize('aliases', [{'action': 'install'}, {'group': 'vault'}, {'action': 'install', 'group': 'blue'}])
def test_paid_exile_follows_the_same_producer_and_group(direct, aliases):
    source, before = foundry()
    _, after = foundry(**aliases)
    old, new = (deck((source, doc)) for doc in (before, after))
    assert not old.gaps and not new.gaps
    # The receipt must follow the declaration. Neither a foreign group nor
    # a missing group establishes membership after a consistent rename.
    rules, _, mana, payment, move = setup()
    _, _, _, receipt = offered()
    for graph, group in ((old, 'stored'), (new, aliases.get('group', 'stored'))):
        producer, offer = graph.provisions
        applied = rules.payment_resolution(
            producer, source=mana, payment=payment, move=move, spell=stack_spell(), actor='p0'
        )
        for name, expected in ((group, True), ('foreign', False), (None, None)):
            decision = rules.cast_offer(
                offer,
                applied,
                replace(receipt, source_group=name),
                holder='source-occurrence',
                occurrence='exile-1',
                activated=True,
                resolving=True,
            )
            assert decision.possible is expected
    unchanged(old.traverse(), new.traverse())
    assert not review_evidence(card_input(source), before, after).review_required


def test_paid_offer_loses_a_changed_producer_or_a_broken_group(direct):
    source, before = foundry()
    original = deck((source, before))
    for changes in ({'fragment': 't:instant'}, {'offer_group': 'absent'}):
        _, after = foundry(**changes)
        changed = deck((source, after))
        assert bool(changed.gaps) == ('offer_group' in changes)
        report = compare_graphs(original.traverse(), changed.traverse())
        assert original.provisions[1].edge in [original.abilities[i] for i in report.abilities.lost]
        review = review_evidence(card_input(source), before, after)
        assert any(edge.line == 2 and edge.printed_result for edge in review.lost_abilities)
    unchanged(original.traverse(), deck(foundry()).traverse())


def test_a_foreign_deposit_is_rejected_before_looking_up_its_result(direct):
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import check, proposal

    graph = deck(issuer())
    original = proposal(graph)
    foreign = replace(original.deposit, edge=replace(original.deposit.edge, result_index=98))
    assert check(graph, replace(original, deposit=foreign)) is False
    assert check(graph, original) is True


def test_saved_offer_needs_the_producers_group_proof(direct):
    graph = deck(foundry()).traverse()
    saved = snapshot(graph)
    (definition,) = [row for row in saved['refs'] if 'exile_group' in row and 'provision_source' not in row]
    name = definition.pop('exile_group')
    assert compare_graphs(graph, saved).abilities.lost == (0, 1, 2, 3, 4)
    definition['exile_group'] = 'foreign'
    assert compare_graphs(graph, saved).abilities.lost == (3, 4)
    definition['exile_group'] = name
    assert not compare_graphs(graph, saved).abilities.lost
