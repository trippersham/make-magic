"""Supplied collection evidence on one pending damage modifier (ADR 0035)."""

import json
from dataclasses import replace
from typing import Annotated, Literal

import pytest
from pydantic import Field, ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_events import PendingReplacement
from pipeline.transforms.strategy.cel_program import compile_condition
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, OBJ, card, ref
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_damage_rules import damage, proposed
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect, spell
from pipeline.transforms.strategy.tribes import creature_subtypes
from pipeline.transforms.strategy.typed_guards import Closed

RIDE = (
    'Delirium — If a source you control would deal noncombat damage to a permanent or player while there are '
    'four or more card types among cards in your graveyard, it deals double that damage instead.'
)
COUNT = 'card_types.filter(t, graveyard.exists(c, t in c.types)).size()'
FOUR = COUNT + ' >= 4'
EACH = 'paid.all(p, candidate.exists(t, t in p))'
SHARED = 'candidate.exists(t, paid.all(p, t in p))'
PAIR = ('Artifact Creature — Golem', 'Instant')
DIRECT = pytest.mark.skipif(not CANONICAL, reason='Canonical damage disposition only')


def claim(condition=FOUR):
    guards = [guard('event.source_controller == "you"', slot='source'), guard('!event.combat')]
    return {
        'kind': 'pending',
        'match': damage(guards=guards),
        'clause': RIDE,
        'disposition': {'kind': 'multiply', 'factor': 2, 'condition': condition},
    }


def test_collection_syntax_is_local_to_canonical_damage():
    for source in (FOUR, EACH, SHARED):
        with pytest.raises(ValueError):
            compile_condition(source)
    if CANONICAL:
        assert PendingReplacement.model_validate(claim()).model_dump()['disposition']['condition'] == FOUR
    else:
        with pytest.raises(ValidationError):
            PendingReplacement.model_validate(claim())


def source(rule):
    action = dict(STATIC, effects=[effect(replace=rule)])
    raw = json.dumps(dict(EMPTY, abilities=[action])).encode()
    doc = Extraction.model_validate_json(checked_document(raw, Extraction.model_json_schema()))
    return card('The Rollercrusher Ride', 'Legendary Enchantment', RIDE), doc


def ride(condition=FOUR):
    graph = deck(source(claim(condition)))
    assert not graph.gaps and len(graph.modifiers) == 1
    return graph


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    return ride()


def pending(graph, lines=(*PAIR, 'Kindred Instant — Goblin'), *, complete=True, player=True, **facts):
    from pipeline.transforms.strategy.collection_evidence import Graveyard

    hit = proposed(player=player, **{'dealer': 'burn', 'occurrence': 'first', **facts})
    members = tuple(Member(f'g{i}', 'object', owner='you', zone='graveyard', token=False) for i in range(len(lines)))
    hit.objects = {f'g{i}': {'type_line': line} for i, line in enumerate(lines)}
    hit.objects.update(
        {
            '0': {'type_line': 'Legendary Enchantment'},
            'burn': {'type_line': 'Instant'},
            'body': {'type_line': 'Creature'},
        }
    )
    hit.graveyard = Graveyard(graph.modifiers[0], 'first', 'you', 'pending', CandidatePool(members, complete))
    return hit


def check(graph, hit, expected):
    outcome = graph.external_damage(hit, graph.modifiers)
    assert outcome.status == expected
    assert outcome.applied == ((graph.modifiers[0].key,) if expected == 'modified' else ())
    if expected == 'unknown':
        assert outcome.observed is None
    else:
        assert outcome.observed and outcome.observed.facts['amount'] == (6 if expected == 'modified' else 3)
        assert outcome.observed.facts['dealer'] == hit.facts['dealer']
        assert outcome.observed.facts['object'] == hit.facts['object']


@DIRECT
def test_generated_condition_and_semantically_wrong_threshold(graph):
    field = Extraction.model_json_schema()['$defs']['ConditionalMultiply']['properties']['condition']
    assert field['examples'] == [FOUR]
    check(graph, pending(graph), 'modified')
    wrong = ride(COUNT + ' >= 5')
    check(wrong, pending(wrong), 'unchanged')
    empty = ride(COUNT + ' < 1')
    check(empty, pending(empty, ()), 'modified')
    check(empty, pending(empty, (), complete=False), 'unknown')


@DIRECT
def test_distinct_types_and_decisive_partial_witnesses(graph):
    for complete in (True, False):
        for last in ('Enchantment — Aura', 'Kindred Instant — Goblin', 'Tribal Instant — Goblin'):
            check(graph, pending(graph, (*PAIR, last), complete=complete), 'modified')
        for lines in ((), PAIR, (*PAIR, 'Instant', 'Legendary Artifact Creature — Golem')):
            check(graph, pending(graph, lines, complete=complete), 'unchanged' if complete else 'unknown')
    check(graph, pending(graph, (*PAIR, None)), 'unknown')
    check(graph, pending(graph, (*PAIR, 'Enchantment', None)), 'modified')
    check(graph, replace(pending(graph), graveyard=None), 'unknown')


@DIRECT
def test_graveyard_cannot_supply_the_source_or_combat_role(graph):
    for player in (True, False):
        check(graph, pending(graph, player=player), 'modified')
        check(graph, pending(graph, player=player, dealer_controller='opponent'), 'unchanged')
        check(graph, pending(graph, player=player, combat=True), 'unchanged')
    check(graph, pending(graph, dealer_controller=None), 'unknown')
    check(graph, pending(graph, combat=None), 'unknown')
    check(graph, replace(pending(graph, combat=True), graveyard=None), 'unchanged')


@DIRECT
def test_wrong_supplier_window_and_members_cannot_authorize_damage(graph):
    hit = pending(graph)
    zone = hit.graveyard
    assert zone
    first, *rest = zone.pool.members
    for changes in (
        {'occurrence': 'second'},
        {'window': 'resolution'},
        {'owner': 'opponent'},
        {'edge': replace(zone.edge)},
    ):
        check(graph, replace(hit, graveyard=replace(zone, **changes)), 'unknown')
    for changes in ({'zone': 'hand'}, {'owner': 'opponent'}, {'token': True}, {'kind': 'player'}, {'identity': 'g1'}):
        pool = CandidatePool((replace(first, **changes), *rest), True)
        check(graph, replace(hit, graveyard=replace(zone, pool=pool)), 'unknown')
    check(graph, pending(graph, occurrence=None), 'unknown')
    check(graph, pending(graph, occurrence='other'), 'unknown')
    hit.objects['0']['controller'] = 'opponent'
    check(graph, hit, 'unchanged')
    check(graph, pending(graph), 'modified')


@DIRECT
def test_reject_wrong_property_type_scope_and_unbounded_work(graph):
    for source in (
        COUNT,
        EACH,
        FOUR.replace('c.types', 'c.names'),
        FOUR.replace('c.types', 'c.types[0]'),
        FOUR.replace('c.types', 'c["types"]'),
        FOUR.replace('t in', '"typo" in'),
        FOUR.replace('t in c.types', 'has(c.types)'),
        FOUR.replace('4', '"4"'),
        FOUR.replace('graveyard', 'library'),
        FOUR.replace('t in c.types', 'true'),
        'true || ' + FOUR.replace('c.types', 'c.wrong'),
        FOUR + ' || true',
        FOUR.replace('t in c.types', 'graveyard.exists(d, t in d.types)'),
        FOUR.replace('card_types', 'graveyard'),
        'card_types.size() >= 4',
        'graveyard.exists(c, "types" in c)',
        'graveyard.exists(c, c.types.size() + 1 > 4)',
        FOUR.replace('filter', 'map'),
        FOUR.replace('c.types', 'c.types.map(s, s)'),
        FOUR.replace('>= 4', '>= 4.0'),
    ):
        with pytest.raises(ValidationError, match='condition'):
            PendingReplacement.model_validate(claim(source))
    with pytest.raises(ValidationError, match='damage'):
        PendingReplacement.model_validate(dict(claim(), match=dict(damage(), event='damage-prevented')))
    with pytest.raises(ValueError, match='limit'):
        graph.external_damage(pending(graph, (*PAIR, 'Enchantment', *(['Instant'] * 256))), graph.modifiers)


_Types = Annotated[list[Literal['human', 'soldier', 'bird', 'elf']], Field(max_length=4)]


class Overlap(Closed):
    """Only a relationship. The two supplied type lists cannot establish a payment."""

    candidate: _Types
    paid: list[_Types] = Field(min_length=2, max_length=2)


def overlap(source, candidate, paid):
    from pipeline.transforms.strategy.cel_collections import evaluate_collection

    return evaluate_collection(source, Overlap, {'candidate': candidate, 'paid': paid})


def test_overlap_quantifier_scope_on_complete_type_lists():
    # Squire, Bird Maiden and Aven Envoy. This checks a relationship, never payment.
    def types(line):
        return [t.lower() for t in creature_subtypes({'type_line': 'Creature — ' + line})]

    paid = [types('Human Soldier'), types('Human Bird')]
    candidate = types('Bird Soldier')
    assert overlap(EACH, candidate, paid) is True
    assert overlap(SHARED, candidate, paid) is False
    assert overlap(SHARED, types('Human'), paid) is True
    assert overlap(EACH, types('Bird'), paid) is False
    for bad in ([], [paid[0]], [paid[0], ['typo']], [paid[0], ['human'] * 1000]):
        with pytest.raises(ValueError):
            overlap(EACH, candidate, bad)
    with pytest.raises(ValueError):
        overlap('paid.all(p, candidate.exists(t, t in p.unknown))', candidate, paid)


@DIRECT
def test_printed_scope_cannot_disappear_or_be_supplied_by_the_recipient(graph):
    for missing in ('dealer', 'combat'):
        rule = claim()
        del rule['match']['guards'][0 if missing == 'dealer' else 1]
        broken = deck(source(rule))
        assert broken.gaps and not broken.modifiers

    # An unconditional multiplier is structurally valid. The independent
    # low-count witness must expose the author's semantic omission.
    rule = claim()
    del rule['disposition']['condition']
    unguarded = deck(source(rule))
    assert not unguarded.gaps
    check(graph, pending(graph, PAIR), 'unchanged')
    check(unguarded, pending(unguarded, PAIR), 'modified')


@DIRECT
def test_producer_and_external_hit_require_the_same_window(graph):
    creature = dict(OBJ, zone='battlefield', fragment='t:creature', controller='either')
    hit = effect(event='damage-dealt', source=ref('self'), recipient=creature, amount=3)
    document = Extraction.model_validate(dict(EMPTY, abilities=[spell([], hit)]))
    suns = card('Sweltering Suns', 'Sorcery', 'Sweltering Suns deals 3 damage to each creature.')
    paired = deck((suns, document), source(claim()))
    assert not paired.gaps
    (producer,) = paired.select(Selector(0, 'damage-dealt'))
    (modifier,) = paired.modifiers
    for lines, expected in [(PAIR, False), ((*PAIR, 'Enchantment'), True), ((*PAIR, None), None)]:
        attempt = pending(paired, lines, player=False, dealer='0')
        attempt.objects['0'] = {'type_line': 'Sorcery'}
        assert paired.matches_replacement(modifier, producer, attempt) is expected
        result = paired.replace_pending(producer, attempt, [modifier])
        if expected is None:
            assert result.status == 'unknown' and not result.observed
        else:
            assert result.observed and result.observed.facts['amount'] == (6 if expected else 3)
            assert result.observed.cause == producer.source_id
            assert result.observed.producer_key == producer.key
    other = pending(graph)
    assert paired.matches_replacement(modifier, producer, replace(attempt, graveyard=other.graveyard)) is None


@DIRECT
def test_conflicting_object_snapshots_and_partial_negative(graph):
    for key, facts in (
        ('0', {'zone': 'hand'}),
        ('burn', {'controller': 'opponent'}),
        ('g2', {'zone': 'library'}),
        ('g2', {'token': True}),
        ('g2', {'owner': 'opponent'}),
        ('g2', {'card_faces': [{}]}),
    ):
        hit = pending(graph)
        hit.objects[key].update(facts)
        check(graph, hit, 'unknown')
    check(graph, pending(graph, (*PAIR, 'Creature — Enchantment')), 'unchanged')
    check(graph, pending(graph, (*PAIR, 'Token Enchantment')), 'unknown')
    check(graph, pending(graph, (*PAIR, 'Instant // Sorcery')), 'unknown')
    check(graph, pending(graph, (*PAIR, *(['Instant'] * 253), 'Land')), 'modified')
    few = ride(COUNT + ' <= 3')
    check(few, pending(few, complete=False), 'unchanged')
    check(few, pending(few, PAIR, complete=False), 'unknown')


def test_quantifier_cannot_shadow_supplied_role():
    with pytest.raises(ValueError):
        overlap('paid.all(candidate, candidate.exists(t, t in candidate))', [], [['elf'], ['human']])


@DIRECT
@pytest.mark.parametrize(
    'predicate',
    [
        '4 <= ' + COUNT,
        'card_types.filter(t, graveyard.filter(c, t in c.types).size() >= 1).size() >= 4',
        '3 < size(card_types.filter(k, 0 < size(graveyard.filter(row, k in row.types))))',
    ],
)
def test_equivalent_lower_bounds_use_the_same_consumer(graph, predicate):
    candidate = ride(predicate)
    check(candidate, pending(candidate, complete=False), 'modified')
    check(candidate, pending(candidate, PAIR, complete=False), 'unknown')
    check(candidate, pending(candidate, PAIR), 'unchanged')


@DIRECT
def test_partial_proofs_follow_operators_and_scope(graph):
    exact = ride('graveyard.size() == 0')
    check(exact, pending(exact, ()), 'modified')
    check(exact, pending(exact, (), complete=False), 'unknown')
    check(exact, pending(exact, PAIR), 'unchanged')
    universal = ride('graveyard.all(c, c.types.size() >= 2)')
    check(universal, pending(universal, PAIR, complete=False), 'unchanged')
    check(universal, pending(universal, PAIR[:1], complete=False), 'unknown')
    any_dual = ride('graveyard.exists(c, c.types.size() >= 2)')
    check(any_dual, pending(any_dual, PAIR, complete=False), 'modified')
    check(any_dual, pending(any_dual, ('Instant',), complete=False), 'unknown')


def test_work_depends_on_bounds_of_every_iteration():
    from pipeline.transforms.strategy.cel_collections import compile_collection

    class Large(Closed):
        candidate: Annotated[list[Literal['elf']], Field(max_length=1024)]
        paid: list[Annotated[list[Literal['elf']], Field(max_length=1024)]] = Field(max_length=1024)

    for predicate in (EACH, SHARED):
        compile_collection(predicate, Overlap)
        with pytest.raises(ValueError, match='work'):
            compile_collection(predicate, Large)


@DIRECT
def test_bound_membership_literals_and_mixed_directions(graph):
    has_kind = ride('graveyard.exists(row, "kindred" in row.types)')
    check(has_kind, pending(has_kind, complete=False), 'modified')
    check(has_kind, pending(has_kind, PAIR), 'unchanged')
    check(has_kind, pending(has_kind, PAIR, complete=False), 'unknown')
    for name in ('tribal', 'typo', 'kindred\\x00bad'):
        with pytest.raises(ValidationError, match='condition'):
            PendingReplacement.model_validate(claim(f'graveyard.exists(row, "{name}" in row.types)'))
    # Both sides can grow. A comparison that holds on a prefix does not establish the result.
    mixed = ride(COUNT + ' > graveyard.size()')
    check(mixed, pending(mixed, PAIR), 'modified')
    check(mixed, pending(mixed, PAIR, complete=False), 'unknown')
    check(mixed, pending(mixed, (*PAIR, 'Instant', 'Instant')), 'unchanged')


def test_each_list_needs_its_own_maximum():
    from pipeline.transforms.strategy.cel_collections import compile_collection

    class Unbounded(Closed):
        rows: list[list[Literal['land']]] = Field(max_length=2)

    with pytest.raises(ValueError, match='limit'):
        compile_collection('rows.exists(row, row.size() > 2)', Unbounded)


@DIRECT
def test_pending_collection_cannot_use_a_resolution_snapshot():
    row = claim()
    row['match']['snapshot'] = 'resolution'
    with pytest.raises(ValidationError, match='pending'):
        PendingReplacement.model_validate(row)


@DIRECT
def test_relative_opponents_do_not_establish_a_shared_graveyard(graph):
    hit = pending(graph, dealer_controller='opponent')
    hit.objects['0']['controller'] = 'opponent'
    zone = hit.graveyard
    assert zone
    cards = tuple(replace(member, owner='opponent') for member in zone.pool.members)
    hit.graveyard = replace(zone, owner='opponent', pool=CandidatePool(cards, True))
    check(graph, hit, 'unknown')


@DIRECT
def test_one_unknown_member_cannot_erase_independent_known_types(graph):
    hit = pending(graph)
    zone = hit.graveyard
    assert zone
    extra = Member('unknown', 'object', owner=None, zone='graveyard', token=False)
    for known, expected in [(zone.pool.members, 'modified'), (zone.pool.members[:2], 'unknown')]:
        pool = CandidatePool((*known, extra), False)
        check(graph, replace(hit, graveyard=replace(zone, pool=pool)), expected)
