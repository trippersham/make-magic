"""Typed changes and joint operations through the canonical graph consumer."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.joint_selection import SHARED_PERMANENT_TYPE
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, EMPTY, OBJ, RESULT, SPELL, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_characteristics import creature, query, rule
from pipeline.transforms.strategy.tests.test_wc_entry_bindings import issue
from pipeline.transforms.strategy.tests.test_wc_exchange import CAN, PAIR, exchange, run
from pipeline.transforms.strategy.tests.test_wc_joint_selection import slots

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Direct author contract')


def migrated(action, key):
    raw = dict(EMPTY, abilities=[action])
    original = deepcopy(raw)
    wire = issue(raw)
    assert original == raw and migration.migrate_evidence(wire) == (wire, ())
    (effect,) = wire['abilities'][0]['effects']
    assert key in effect and 'provision' not in effect
    model = Extraction.model_validate(wire)
    from pipeline.transforms.strategy.ability_events import RuleResult

    result = model.abilities[0].effects[0]
    assert isinstance(result, RuleResult) and getattr(result, key) is result.rule
    saved = effect.pop(key)
    effect['provision'] = saved
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)
    effect[key] = saved
    with pytest.raises(ValueError, match='Duplicate'):
        migration.migrate_evidence(wire)
    return Extraction.model_validate_json(model.model_dump_json(by_alias=True))


def test_sludge_monster_change_keeps_both_setters_and_the_same_eligibility():
    line = 'Non-Horror creatures with slime counters on them lose all abilities and have base power and toughness 2/2.'
    guard = {
        'fragment': '',
        'slot': 'object',
        'snapshot': 'resolution',
        'condition': 'event.counter_kind == "slime" && event.counters >= 1',
    }
    value = rule(
        clause='lose all abilities and have base power and toughness 2/2',
        subject=dict(OBJ, fragment='t:creature -t:horror', zone='battlefield', snapshot='resolution', guards=[guard]),
        changes=[{'kind': 'lose-all-abilities'}, {'kind': 'base-power-toughness', 'power': 2, 'toughness': 2}],
    )
    effect = dict(RESULT, provision=value.model_dump(by_alias=True))
    doc = migrated(dict(ACTION, kind='static', modifies=None, effects=[effect]), 'change')
    graph = deck(
        (card('Sludge Monster', 'Creature — Horror', line), doc),
        (card('Foundry Inspector', 'Artifact Creature — Construct'), Extraction.model_validate(EMPTY)),
    )
    assert not graph.gaps
    (bound,) = graph.provisions
    assert query(graph, bound, creature(facts={})).possible is None
    assert query(graph, bound, creature(resolution={'type_line': 'Creature — Horror'})).possible is False
    from pipeline.transforms.strategy.provision_characteristics import project
    from pipeline.transforms.strategy.tests.test_provision_characteristics import source

    assert project(graph, bound, creature(), source=source(zone='graveyard'), actor='p0').possible is False
    projected = query(graph, bound, creature())
    assert projected.possible and projected.delta and projected.delta.abilities_removed
    assert projected.delta.base_power == projected.delta.base_toughness == 2


def test_role_reversal_never_exchanges_just_one_eligible_participant():
    doc = migrated(
        dict(SPELL, targets=slots(SHARED_PERMANENT_TYPE, 't:permanent'), effects=[exchange(PAIR)]), 'operation'
    )
    empty = Extraction.model_validate(EMPTY)
    graph = deck(
        (card('Role Reversal', 'Sorcery', PAIR), doc),
        (card('Sol Ring', 'Artifact'), empty),
        (card('Foundry Inspector', 'Artifact Creature — Construct'), empty),
    )
    # A single target cannot certify this joint restriction. The pair can.
    assert [gap.lines for gap in graph.gaps] == [(1,)]
    assert len(graph.provisions) == 1
    from pipeline.transforms.strategy.benchmark_continuity import participant_uses

    result = doc.abilities[0].effects[0]
    assert set(participant_uses(result)) == {('provision/left', 'anchor'), ('provision/right', 'peer')}
    for key in CAN:
        partial = run(graph, can={other: True for other in CAN if key != other})
        assert partial.exchanged is None and partial.controllers is None
        blocked = run(graph, can=CAN | {key: False})
        assert blocked.exchanged is False and blocked.controllers is None
        assert run(graph).controllers == (('first', 'C'), ('second', 'B'))


@pytest.mark.parametrize('field', ['fallback', 'library'])
def test_offer_diagnostic_locates_the_missing_link_in_the_submitted_document(field):
    from pipeline.transforms.strategy.card_extraction import card_input
    from pipeline.transforms.strategy.direct_graph import compile_card
    from pipeline.transforms.strategy.tests import test_wc_immediate_exile as search
    from pipeline.transforms.strategy.tests import test_wc_linked_exile as linked

    if field == 'fallback':
        owner, action = search.search_action()
        raw = dict(EMPTY, abilities=[action], keywords=[search.KEYWORD])
        ai, ei = 0, 3
    else:
        owner = card('Knowledge Pool', 'Artifact', f'{linked.ENTRY}\n{linked.PRICE} If the player does, {linked.OFFER}')
        raw = dict(EMPTY, abilities=list(linked.declarations()))
        ai, ei = 1, 1
    data = card_input(owner)
    doc = issue(raw)
    binding = doc['abilities'][ai]['effects'][ei]['regulate']['disposition']['binding']

    def diagnostics():
        return compile_card(Extraction.model_validate(doc), data['lines'], data, 0).diagnostics

    assert not diagnostics()
    saved = binding[field]
    binding[field] = 'absent' if field == 'fallback' else dict(saved, ability='absent')
    issues = diagnostics()
    pointer = f'/abilities/{ai}/effects/{ei}/regulate/disposition/binding/{field}'
    assert pointer in {d.pointer for d in issues}
    binding[field] = saved
    assert not diagnostics()


def test_identical_ban_cannot_multiply_the_grant_or_hide_an_independent_operation():
    from pipeline.transforms.strategy.tests.test_wc_action_permissions import MYREL, archive, migrate

    first = {'clause': MYREL, 'kind': 'cast-prohibition', 'during': 'controller-turn'}
    second = dict(first, kind='activation-prohibition', source_types=['artifact', 'creature', 'enchantment'])
    document = archive(first)
    results = document['abilities'][0]['effects']
    results.append(dict(RESULT, provision=second))

    def check():
        model = Extraction.model_validate(migrate(document))
        return deck((card('Myrel, Shield of Argive', 'Legendary Creature — Human Soldier', MYREL), model))

    def operations(g):
        return sorted(r.rule.operation for r in g.regulations)

    expected = ['activate', 'cast']
    original = check()
    assert not original.gaps and operations(original) == expected
    results.append(dict(results[0], line=1))
    repeated = check()
    assert repeated.gaps and operations(repeated) == expected
    results.pop()
    assert operations(check()) == expected


def test_author_can_apply_the_land_and_exchange_guidance_verbatim():
    import json

    from pipeline.transforms.strategy import card_extraction as ce
    from pipeline.transforms.strategy.provision_land import LandRule

    prompt = ce.ability_prompt(ce.card_input(card('Role Reversal', 'Sorcery', PAIR)))
    scope = json.loads(prompt.split('Scoped rules: ')[1].splitlines()[0])
    assert any(r.get('via') == ['operation.exchange-control', 'operation.exchange-life'] for r in scope)
    assert 'subject.controller null' not in prompt
    for example in LandRule.model_json_schema()['examples']:
        rule = LandRule.model_validate(example)
        rule.check_selector()
        assert rule.model_dump_json() in prompt
