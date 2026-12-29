"""Conditional properties and recurring activations keep their printed holder."""

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    BASE,
    HASTE,
    MAKE,
    RESULT,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    graph,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_tokens import direct
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def use_direct(monkeypatch):
    direct(monkeypatch)


def face(line=3, condition='Back face up'):
    return packet(
        ignored=[1, 2] if line == 3 else [2, 3],
        keywords=[
            dict(
                BASE,
                line=line,
                conditions=[condition],
                occurrence=n,
                keyword={'name': text.lower(), 'clause': text, 'mana': None, 'land_type': None, 'value': None},
            )
            for n, text in enumerate(('Flying', 'vigilance'), 1)
        ],
    )


def test_face_property_keeps_its_list_member_and_condition():
    source = card('A // B', 'Creature', 'Flying\n//\nFlying, vigilance')
    result = graph((source, face()))
    assert not result.incomplete
    assert [(a.property_name, a.source_id.line, a.occurrence, a.conditions) for a in result.abilities] == [
        ('flying', 3, 1, ('Back face up',)),
        ('vigilance', 3, 2, ('Back face up',)),
    ]
    for choice in ('A', 'B'):
        selected = dict(source, selected_face=choice, type_line='Creature // Creature')
        current = graph((selected, face()))
        assert not current.incomplete
        assert len(current.with_property('vigilance')) == int(choice == 'B')


@pytest.mark.parametrize(('line', 'condition'), [(1, 'Back face up'), (3, 'Front face up'), (3, 'While tapped')])
def test_face_rejects_wrong_side_or_unverified_condition(line, condition):
    source = card('A // B', 'Creature', 'Flying, vigilance\n//\nFlying, vigilance')
    result = graph((source, face(line, condition)))
    assert result.incomplete and not result.abilities


def chapter(*, token=False) -> tuple[dict, dict, dict, list[dict]]:
    text = 'This token gets +1/+1 for each creature you control.'
    clause = f"{{3}}, {{T}}: Create a 1/1 colorless Spirit creature token with '{text}'" if token else '{T}: Add {U}.'
    chapter = 'III' if token else 'II'
    source = card('Chronicle', 'Enchantment — Saga', f'{chapter} — This Saga gains "{clause}"')
    placement = trigger(
        'counter-placed', subject='self', actor='either', guards=[guard('event.counter_kind == "lore"')]
    )
    grant = dict(HASTE, subject=ref('self'), granted_keyword=None, granted_ability='use', until=None)
    n = 3 if token else 2
    crossing = f'Its lore count went from less than {n} to at least {n}.'
    issuer = dict(TRIGGER, triggers=[placement], effects=[grant], conditions=[chapter, crossing])
    if token:
        change = dict(RESULT, event='power-toughness-changed', subject=ref('self'), conditions=[text])
        modifier = dict(ACTION, kind='static', modifies=None, effects=[change])
        tokens = [{'definition': 'spirit', 'token': dict(SPIRIT, lines=[text], abilities=[modifier])}]
        result = dict(MAKE, quantity=1, subject=dict(TOKEN, controller='you'))
    else:
        tokens = []
        result = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='U', spell_filter=None, quantity=1)
    use = dict(
        ACT,
        id='use',
        occurrence=2,
        source_clause=clause,
        conditions=[f'This Saga has gained this ability from chapter {chapter}.'],
        cost=Cost(tap=True, mana='{3}' if token else None).model_dump(),
        effects=[result],
    )
    return source, issuer, use, tokens


@pytest.mark.parametrize('token', [True, False])
def test_chapter_grants_a_separate_paid_action_and_keeps_its_holder(token):
    source, issuer, use, tokens = chapter(token=token)
    doc = packet(issuer, use, tokens=tokens)
    event = 'token-created' if token else 'mana-produced'
    result = graph((source, doc), watcher(event))
    assert not result.incomplete
    grant, tap, action = [a for a in result.abilities if a.position == 0 and not a.holder]
    assert grant.output and tap.output and action.output
    assert grant.trigger and grant.output.event == 'ability-granted' and grant.conditions == tuple(issuer['conditions'])
    assert not grant.payment_id and not grant.mana
    assert tap.output.event == 'became-tapped' and action.output.event == event
    assert tap.payment_id == action.payment_id and tap.payment_id != grant.action_id
    assert action.is_mana_ability is (not token)
    for edge in (tap, action):
        assert edge.granted_by == edge.source_id.grant == grant.key
        assert edge.after == (grant.branch,)
        assert edge.source_clause == use['source_clause'] and edge.occurrence == 2
        assert not edge.trigger and edge.cost == Cost(tap=True, mana='{3}' if token else None)
    assert any(p.source.key == action.key for p in result.paths)
    if token:
        (child,) = [a for a in result.abilities if a.holder]
        assert child.output and child.holder == action.key and child.output.event == 'power-toughness-changed'
        assert child.output.subject == 'self' and not child.granted_by


@pytest.mark.parametrize('fault', ['absent', 'holder', 'chapter', 'guard', 'price', 'detached', 'symbol'])
def test_chapter_cannot_borrow_a_missing_or_different_grant(fault):
    source, issuer, use, _ = chapter()
    if fault == 'holder':
        issuer['effects'][0]['subject'] = ref('self', via='equipped')
    elif fault == 'chapter':
        issuer['conditions'][0] = 'I'
    elif fault == 'guard':
        issuer['triggers'][0]['match']['guards'] = [guard('event.counter_kind == "charge"')]
    elif fault == 'price':
        use['cost']['mana'] = '{1}'
    elif fault == 'detached':
        use['id'] = 'other'
    elif fault == 'symbol':
        use['effects'][0]['symbol'] = 'G'
    doc = packet(use) if fault == 'absent' else packet(issuer, use)
    result = graph((source, doc))
    assert result.incomplete and not any(a.kind == 'activated' for a in result.abilities)


def test_face_missing_condition_cannot_supply_an_unconditional_property():
    source = card('A // B', 'Creature', 'Flying\n//\nFlying, vigilance')
    doc = face()
    doc.keywords[1].conditions.clear()
    result = graph((source, doc))
    assert result.incomplete and not result.with_property('vigilance')
    assert len(result.with_property('flying')) == 1


@pytest.mark.parametrize('fault', ['crossing', 'use', 'line', 'duplicate'])
def test_chapter_rejects_contradictory_evidence(fault):
    source, issuer, use, _ = chapter()
    if fault == 'crossing':
        issuer['conditions'][1] = issuer['conditions'][1].replace('2', '3')
    elif fault == 'use':
        use['conditions'] = ['This Saga has gained this ability from chapter III.']
    elif fault == 'line':
        source['oracle_text'] += '\n' + source['oracle_text'].replace('II —', 'III —')
        use['line'] = 2
    result = graph((source, packet(issuer, issuer, use) if fault == 'duplicate' else packet(issuer, use)))
    assert result.incomplete and not result.paths and not any(a.kind == 'activated' for a in result.abilities)


def test_chapter_rejects_another_tokens_modifier():
    source, issuer, use, tokens = chapter(token=True)
    tokens[0]['token']['abilities'][0]['effects'][0]['subject'] = ref('self', via='enchanted')
    result = graph((source, packet(issuer, use, tokens=tokens)))
    assert result.incomplete and not result.tokens and not any(a.holder for a in result.abilities)


@pytest.mark.parametrize('fault', ['threshold', 'different-threshold', 'token-type', 'token-body', 'token-power'])
def test_chapter_requires_the_cited_crossing_and_created_holder(fault):
    source, issuer, use, tokens = chapter(token=True)
    if fault == 'threshold':
        issuer['conditions'][1] = 'Has 3 lore counters.'
    elif fault == 'different-threshold':
        issuer['conditions'][1] = 'Its lore count went from less than 3 to at least 30.'
    elif fault == 'token-type':
        tokens[0]['token']['type_line'] = 'Creature — Bird'
    elif fault == 'token-power':
        tokens[0]['token']['power'] = 2
    else:
        tokens[0]['token']['abilities'] = []
        tokens[0]['token']['lines'] = []
    result = graph((source, packet(issuer, use, tokens=tokens)))
    assert result.incomplete and not result.tokens and not any(a.kind == 'activated' for a in result.abilities)


@pytest.mark.parametrize('token,threshold', [(False, 2), (True, 3)])
def test_printed_chapter_supplies_its_own_crossing(token, threshold):
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    source, issuer, use, tokens = chapter(token=token)
    # The numeral, lore placement and linked grant are the entire evidence.
    issuer['conditions'] = issuer['conditions'][:1]
    use['conditions'] = []
    snapshot = deck((source, packet(issuer, use, tokens=tokens)))
    assert not snapshot.gaps
    (grant,) = snapshot.select(Selector(0, 'ability-granted'))
    (operation,) = snapshot.select(Selector(0, 'token-created' if token else 'mana-produced'))
    assert snapshot.requires(operation) == (grant,)

    def crossing(before, after, holder=grant.object_id):
        facts = RestrictionFacts(grant.source_id, holder, lore_before=before, lore_after=after)
        check = snapshot.check_restrictions(grant, facts)
        assert check.at_trigger is check.possible
        return check.possible

    assert crossing(0, threshold + 1) is True
    assert crossing(threshold, threshold + 1) is False
    assert crossing(0, threshold - 1) is False
    assert crossing(0, threshold, 'other') is False
    assert crossing(None, threshold) is None
    assert crossing(threshold - 1, None) is None
    assert crossing(threshold - 1, threshold) is True
    with pytest.raises(ValueError):
        crossing(False, threshold)
