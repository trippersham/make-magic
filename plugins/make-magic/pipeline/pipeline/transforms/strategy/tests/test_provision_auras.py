"""Hostile controls for source-linked Aura mechanics, independent of card names."""

from dataclasses import replace
from functools import partial
from typing import Literal

import pytest

from pipeline.transforms.strategy import ability_participants as participant
from pipeline.transforms.strategy import provision_auras as a
from pipeline.transforms.strategy.ability_contract import TriggeredAbility
from pipeline.transforms.strategy.ability_events import ProvisionResult
from pipeline.transforms.strategy.ability_provisions import BoundProvision
from pipeline.transforms.strategy.event_evidence import Ability as Edge
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    RESULT,
    TRIGGER,
    ref,
    trigger,
)

query = partial(a.evaluate, result_eligible=True)


def owner():
    return TriggeredAbility.model_validate(
        dict(
            TRIGGER,
            id='entry',
            triggers=[trigger('permanent-enters-battlefield', subject='self')],
            effects=[
                dict(
                    RESULT,
                    event='recursion-from-graveyard',
                    subject=ref('self', via='enchanted'),
                    destination='battlefield',
                    tapped=None,
                    result_id='returned',
                )
            ],
        )
    )


def bound(rule):
    declaration = owner().model_copy(update={'effects': [ProvisionResult.model_validate(dict(RESULT, provision=rule))]})
    edge = Edge('Aura source', 0, 1, 'aura-rule', rule.clause, None, declaration=declaration, result_index=0)
    return BoundProvision(0, declaration, 0, 1, rule, edge)


def test_source_recheck_requires_same_occurrence_at_both_boundaries():
    b = bound(
        a.AuraSourceRecheck(
            kind='aura-source-recheck',
            clause='if it is on the battlefield',
            source=participant.DirectRef.model_validate(ref('self')),
            zone='battlefield',
            boundaries=['trigger', 'resolution'],
        )
    )
    w = a.AuraSourceWitness('source-1', 'source-1', True, True, source_position=0)
    for invalid in (replace(b, rule=b.rule.model_copy()), replace(b, declaration=b.declaration.model_copy())):
        with pytest.raises(ValueError):
            query(invalid, w)
    assert query(b, w).possible is True
    assert query(b, replace(w, at_trigger=False)).possible is False
    assert query(b, replace(w, at_resolution=False)).possible is False
    assert query(b, replace(w, at_resolution=None)).possible is None
    assert query(b, replace(w, observed_source='reentered-source')).possible is False
    assert query(b, replace(w, observed_source=None)).possible is None


def linked():
    return a.AuraLinkedEnchant(
        kind='aura-linked-enchant',
        clause='enchant creature returned with this source',
        source=participant.DirectRef.model_validate(ref('self')),
        returned=participant.Operation[Literal['subject']].model_validate(ref('returned', role='subject')),
        grant=participant.Operation[Literal['action']].model_validate(ref('enchant', role='action')),
    )


def test_linked_enchant_rejects_equal_printed_card_from_another_source_or_result():
    b = bound(linked())
    w = a.AuraReturnWitness(
        'source-1',
        'source-1',
        'entry',
        'returned',
        'creature-1',
        'creature-1',
        True,
        source_position=0,
        candidate_type_line='Creature — Bear',
        candidate_zone='battlefield',
        at_trigger=True,
        at_resolution=True,
    )
    assert query(b, w).possible is True
    for changes in [
        {'returning_source': 'source-2'},
        {'returning_ability': 'other'},
        {'return_result': 'other'},
        {'candidate': 'creature-2'},
        {'return_succeeded': False},
    ]:
        assert query(b, replace(w, **changes)).possible is False
    assert query(b, replace(w, return_succeeded=None)).possible is None
    assert query(b, replace(w, returned=None)).possible is None
    assert query(b, w).bound is b


@pytest.mark.parametrize(
    ('priority', 'main', 'empty', 'expected'),
    [
        (True, True, True, False),
        (False, True, True, True),
        (True, False, True, True),
        (True, True, False, True),
        (None, True, True, None),
        (None, False, None, True),
    ],
)
def test_delay_uses_actual_cast_timing_independently_of_permission(priority, main, empty, expected):
    rule = a.AuraOffTimingCleanup(
        kind='aura-off-timing-cleanup',
        clause='If cast outside sorcery timing',
        sacrifice=participant.Operation[Literal['action']].model_validate(ref('sacrifice', role='action')),
        schedule='next-cleanup',
        baseline='sorcery',
        identifies='permanent-that-spell-became',
    )
    b = bound(rule)
    w = a.AuraCastWitness(
        'spell-1',
        'spell-1',
        'permanent-1',
        'permanent-1',
        True,
        True,
        priority,
        main,
        empty,
        source_position=0,
        cast_by_you=True,
    )
    assert query(b, w).possible is expected
    assert query(b, replace(w, observed_spell='other-spell')).possible is False
    assert query(b, replace(w, source_permanent='reentered-permanent')).possible is False
    assert query(b, replace(w, was_cast=False)).possible is False
    assert query(b, replace(w, present=False)).possible is False


def test_validation_rejects_wrong_scope_and_dangling_mechanical_links():
    rule = linked()
    with pytest.raises(ValueError):
        a.validate(rule, owner(), 0, ('enchant creature returned with this source',))
    bad = a.AuraSourceRecheck(
        kind='aura-source-recheck',
        clause='if it is on the battlefield',
        source=participant.DirectRef.model_validate(ref('you')),
        zone='battlefield',
        boundaries=['trigger', 'resolution'],
    )
    with pytest.raises(ValueError):
        a.validate(bad, owner(), 0, ('if it is on the battlefield',))


def test_subtype_setting_replaces_only_enchantment_subtypes():
    b = bound(
        a.AuraSubtypeSetting(
            kind='aura-subtype-setting',
            clause='becomes an Aura',
            grant=participant.Operation[Literal['action']].model_validate(ref('aura_type', role='action')),
            subtype='Aura',
            operation='set-enchantment-subtypes',
            preserve_other_types=True,
        )
    )
    result = a.set_subtypes(
        b,
        ('Enchantment', 'Creature'),
        ('Curse', 'Wizard'),
        enchantment_subtypes=('Curse',),
    )
    assert result == (('Enchantment', 'Creature'), ('Wizard', 'Aura'))


def test_original_enchant_loss_does_not_wait_for_successful_return():
    old = {
        'kind': 'object',
        'fragment': 't:creature',
        'controller': None,
        'token': False,
        'zone': 'graveyard',
        'destination': None,
        'guards': [],
        'snapshot': 'objects',
    }
    b = bound(
        a.AuraEnchantLoss(
            kind='aura-enchant-loss',
            clause='loses enchant',
            source=participant.DirectRef.model_validate(ref('self')),
            removed=participant.Object.model_validate(old),
        )
    )
    from pipeline.transforms.strategy.ability_participants import Object

    original = Object.model_validate(old)
    other = original.model_copy(update={'fragment': 't:artifact'})
    assert a.remaining_enchants(b, (original, other)) == (other,)
    assert a.remaining_enchants(b, (other,)) == (other,)


def test_linked_enchant_requires_creature_on_battlefield_and_source_recheck():
    b = bound(linked())
    w = a.AuraReturnWitness(
        'source-1',
        'source-1',
        'entry',
        'returned',
        'creature-1',
        'creature-1',
        True,
        source_position=0,
        candidate_type_line='Creature — Bear',
        candidate_zone='battlefield',
        at_trigger=True,
        at_resolution=True,
    )
    assert query(b, replace(w, candidate_type_line='Artifact')).possible is False
    assert query(b, replace(w, candidate_zone='graveyard')).possible is False
    assert query(b, replace(w, candidate_type_line=None)).possible is None
    assert query(b, replace(w, at_resolution=False)).possible is False
    assert query(b, replace(w, source_position=1)).possible is False


def test_aura_query_rejects_a_rule_borrowed_from_another_effect():
    b = bound(linked())
    assert isinstance(b.rule, a.AuraLinkedEnchant)
    forged = replace(
        b, rule=b.rule.model_copy(update={'returned': b.rule.returned.model_copy(update={'origin': 'other'})})
    )
    w = a.AuraReturnWitness(
        's',
        's',
        'entry',
        'other',
        'c',
        'c',
        True,
        source_position=0,
        candidate_type_line='Creature',
        candidate_zone='battlefield',
        at_trigger=True,
        at_resolution=True,
    )
    with pytest.raises(ValueError):
        query(forged, w)


def transition_fixture(*, starts_as_aura):
    """Portable, anonymized source forms adapted from the two reviewed Aura cases."""
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ

    text = (
        'When this enchantment enters, if it is on the battlefield, '
        + (
            'it loses "enchant creature card in a graveyard" and gains '
            if starts_as_aura
            else 'it becomes an Aura with '
        )
        + '"enchant creature put onto the battlefield with this enchantment." '
        + (
            'Return enchanted creature card to the battlefield under your control'
            if starts_as_aura
            else 'Put target creature card from a graveyard onto the battlefield under your control'
        )
        + (
            ' and attach this enchantment to it. When this enchantment leaves the '
            "battlefield, that creature's controller sacrifices it."
        )
    )
    grant = dict(
        RESULT,
        event='ability-granted',
        subject=ref('self'),
        granted_keyword='enchant',
        grant_amount=None,
        granted_ability=None,
        inherit=None,
        until=None,
        result_id='enchant',
    )
    returned = dict(
        RESULT,
        event='recursion-from-graveyard',
        subject=ref('self', via='enchanted') if starts_as_aura else ref('target_1'),
        destination='battlefield',
        tapped=None,
        result_id='returned',
        conditions=['under your control'],
    )
    attach = dict(RESULT, event='permanent-attached', source=ref('self'), recipient=ref('returned'))
    if starts_as_aura:
        first = dict(
            RESULT,
            provision={
                'kind': 'aura-enchant-loss',
                'clause': 'it loses "enchant creature card in a graveyard"',
                'source': ref('self'),
                'removed': dict(OBJ, fragment='t:creature', zone='graveyard', token=False),
            },
        )
    else:
        first = dict(RESULT, event='type-granted', subject=ref('self'), granted_type='aura', result_id='aura_type')
    effects = [first, grant, returned, attach]
    if not starts_as_aura:
        effects.append(
            dict(
                RESULT,
                provision={
                    'kind': 'aura-subtype-setting',
                    'clause': 'it becomes an Aura',
                    'grant': ref('aura_type', 'action'),
                    'subtype': 'Aura',
                    'operation': 'set-enchantment-subtypes',
                    'preserve_other_types': True,
                },
            )
        )
    effects.extend(
        [
            dict(
                RESULT,
                provision={
                    'kind': 'aura-source-recheck',
                    'clause': 'if it is on the battlefield',
                    'source': ref('self'),
                    'zone': 'battlefield',
                    'boundaries': ['trigger', 'resolution'],
                },
            ),
            dict(
                RESULT,
                provision={
                    'kind': 'aura-linked-enchant',
                    'clause': 'enchant creature put onto the battlefield with this enchantment.',
                    'source': ref('self'),
                    'returned': ref('returned', 'subject'),
                    'grant': ref('enchant', 'action'),
                },
            ),
        ]
    )
    targets = (
        []
        if starts_as_aura
        else [
            {
                'id': 'target_1',
                'eligible': dict(OBJ, fragment='t:creature', zone='graveyard', token=False, controller='either'),
                'count': {'kind': 'exact', 'amount': 1},
                'group_by': None,
                'distinct_from': [],
                'mode': None,
                'targeting': True,
            }
        ]
    )
    entry = dict(
        TRIGGER,
        id='entry',
        triggers=[trigger('permanent-enters-battlefield', subject='self')],
        targets=targets,
        effects=effects,
        moves_library=False,
    )
    departure = dict(
        TRIGGER,
        created_by=ref('entry', 'action'),
        triggers=[trigger('permanent-leaves-battlefield', subject='self', actor='either')],
        effects=[
            dict(
                RESULT,
                event='permanent-sacrificed',
                subject=ref('returned'),
                conditions=["that creature's controller sacrifices it."],
            )
        ],
        source_clause="When this enchantment leaves the battlefield, that creature's controller sacrifices it.",
        occurrence=2,
        moves_library=False,
    )
    doc = {'abilities': [entry, departure], 'keywords': [], 'tokens': [], 'ignored': [], 'unsupported': []}
    return text, doc


@pytest.mark.parametrize('starts_as_aura', [True, False])
def test_compile_graph_preserves_original_return_then_attachment_and_departure(starts_as_aura, monkeypatch):
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text, doc = transition_fixture(starts_as_aura=starts_as_aura)
    graph = deck(
        (
            card('Binding', 'Enchantment — Aura' if starts_as_aura else 'Enchantment', text),
            Extraction.model_validate(doc),
        )
    )
    assert not graph.gaps, graph.gaps
    assert {b.rule.kind for b in graph.provisions} >= {'aura-source-recheck', 'aura-linked-enchant'}
    returns = [e for e in graph.abilities if e.output and e.output.event == 'recursion-from-graveyard']
    attachments = [e for e in graph.abilities if e.output and e.output.event == 'permanent-attached']
    departures = [e for e in graph.abilities if e.output and e.output.event == 'permanent-sacrificed']
    assert len(returns) == len(attachments) == len(departures) == 1
    assert returns[0].output and returns[0].output.origin == 'graveyard'
    assert attachments[0].from_results == (returns[0].branch,)
    assert departures[0].after == (returns[0].branch,)
    assert departures[0].output and departures[0].output.actor == 'either'
    linked_rule = next(b for b in graph.provisions if isinstance(b.rule, a.AuraLinkedEnchant))
    witness = a.AuraReturnWitness(
        'source',
        'source',
        'entry',
        'returned',
        'returned-permanent',
        'returned-permanent',
        True,
        source_position=0,
        candidate_type_line='Creature — Bear',
        candidate_zone='battlefield',
        at_trigger=True,
        at_resolution=True,
    )
    assert query(linked_rule, witness).possible is True
    assert query(linked_rule, replace(witness, returning_source='other-source')).possible is False
    assert query(linked_rule, replace(witness, at_resolution=None)).possible is None


def test_compiler_cannot_use_target_inside_quoted_enchant(monkeypatch):
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text, doc = transition_fixture(starts_as_aura=False)
    text = text.replace('Put target creature card', 'Put a creature card').replace(
        'enchant creature put', 'enchant target creature put'
    )
    doc['abilities'][0]['effects'][-1]['provision']['clause'] = (
        'enchant target creature put onto the battlefield with this enchantment.'
    )
    graph = deck((card('False quote', 'Enchantment', text), Extraction.model_validate(doc)))
    assert graph.gaps
    assert not any(e.output and e.output.event == 'recursion-from-graveyard' for e in graph.abilities)


def test_compiler_cannot_apply_aura_quote_exception_without_its_typed_links(monkeypatch):
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text, doc = transition_fixture(starts_as_aura=False)
    doc['abilities'][0]['effects'] = doc['abilities'][0]['effects'][:4]
    graph = deck((card('No relation', 'Enchantment', text), Extraction.model_validate(doc)))
    assert graph.gaps
    assert not any(e.output and e.output.event == 'recursion-from-graveyard' for e in graph.abilities)


def test_actual_cast_cleanup_requires_typed_rule_and_exact_schedule(monkeypatch):
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    clause = (
        "If you cast it any time a sorcery couldn't have been cast, sacrifice it at the "
        'beginning of the next cleanup step.'
    )
    text = 'You may cast this spell as though it had flash. ' + clause
    rule = {
        'kind': 'aura-off-timing-cleanup',
        'clause': "If you cast it any time a sorcery couldn't have been cast",
        'sacrifice': ref('cleanup_sacrifice', 'action'),
        'baseline': 'sorcery',
        'schedule': 'next-cleanup',
        'identifies': 'permanent-that-spell-became',
    }
    delayed: dict = dict(
        TRIGGER,
        triggers=[{'step': 'cleanup', 'player': 'either'}],
        source_clause=clause,
        occurrence=2,
        conditions=["If you cast it any time a sorcery couldn't have been cast"],
        effects=[
            dict(RESULT, event='permanent-sacrificed', subject=ref('self'), result_id='cleanup_sacrifice'),
            dict(RESULT, provision=rule),
        ],
    )
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION

    permission = dict(
        ACTION,
        kind='static',
        id='permission',
        modifies=None,
        effects=[
            dict(
                RESULT,
                provision={
                    'kind': 'casting-as-flash',
                    'clause': 'You may cast this spell as though it had flash.',
                    'scope': 'self',
                    'until': 'while-source-applies',
                },
            )
        ],
    )

    def build(action):
        return deck(
            (
                card('Conditional cleanup', 'Enchantment', text),
                Extraction.model_validate(
                    {'abilities': [permission, action], 'keywords': [], 'tokens': [], 'ignored': [], 'unsupported': []}
                ),
            )
        )

    graph = build(delayed)
    assert not graph.gaps
    assert {b.rule.kind for b in graph.provisions} == {'casting-as-flash', 'aura-off-timing-cleanup'}
    from copy import deepcopy

    wrong = dict(deepcopy(delayed))
    wrong['effects'] = wrong['effects'][:1]
    assert build(wrong).gaps
    wrong = dict(deepcopy(delayed))
    wrong['triggers'][0]['step'] = 'end-step'
    assert build(wrong).gaps
    wrong = dict(deepcopy(delayed))
    wrong['created_by'] = ref('permission', 'action')
    assert build(wrong).gaps


@pytest.mark.parametrize(
    'problem',
    [
        'missing-return',
        'foreign-return',
        'wrong-creator',
        'different-sacrifice',
        'missing-recheck',
        'missing-enchant-loss',
        'malformed-quote',
    ],
)
def test_aura_compiler_rejects_incomplete_or_unrelated_routes(problem, monkeypatch):
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text, doc = transition_fixture(starts_as_aura=True)
    if problem == 'missing-return':
        doc['abilities'][0]['effects'].pop(2)
    elif problem == 'foreign-return':
        doc['abilities'][1]['effects'][0]['subject']['from'] = 'foreign'
    elif problem == 'wrong-creator':
        doc['abilities'][1]['created_by']['from'] = 'foreign'
    elif problem == 'different-sacrifice':
        doc['abilities'][1]['effects'][0]['subject']['from'] = 'self'
    elif problem == 'missing-recheck':
        doc['abilities'][0]['effects'] = [
            e for e in doc['abilities'][0]['effects'] if e.get('provision', {}).get('kind') != 'aura-source-recheck'
        ]
    elif problem == 'missing-enchant-loss':
        doc['abilities'][0]['effects'].pop(0)
    else:
        text = text.replace('"enchant creature card in a graveyard"', '"enchant creature card in a graveyard', 1)
    graph = deck((card('Incomplete binding', 'Enchantment — Aura', text), Extraction.model_validate(doc)))
    assert graph.gaps


def test_common_result_proof_is_required_independently_of_source_facts():
    b = bound(
        a.AuraSourceRecheck(
            kind='aura-source-recheck',
            clause='if present',
            source=participant.DirectRef.model_validate(ref('self')),
            zone='battlefield',
            boundaries=['trigger', 'resolution'],
        )
    )
    w = a.AuraSourceWitness('s', 's', True, True, source_position=0)
    assert query(b, w, result_eligible=None).possible is None
    assert query(b, w, result_eligible=False).possible is False
    assert query(b, w, result_eligible=True).possible is True


def test_subtype_projection_cannot_preserve_an_old_enchantment_subtype():
    b = bound(
        a.AuraSubtypeSetting(
            kind='aura-subtype-setting',
            clause='becomes an Aura',
            grant=participant.Operation[Literal['action']].model_validate(ref('aura_type', 'action')),
            subtype='Aura',
            operation='set-enchantment-subtypes',
            preserve_other_types=True,
        )
    )
    with pytest.raises(ValueError):
        a.set_subtypes(b, ('Enchantment',), ('Curse',), enchantment_subtypes=())
    with pytest.raises(ValueError):
        a.set_subtypes(b, ('Creature',), ('Wizard',), enchantment_subtypes=())
