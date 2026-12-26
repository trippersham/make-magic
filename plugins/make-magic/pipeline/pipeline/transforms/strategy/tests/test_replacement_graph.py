"""Replacement controls use real direct builds and source clauses from the bake-off.

The fixtures are hand-authored mechanical evidence, not generated gold answers.
"""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.direct_graph import build_card
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    OBJ,
    RESULT,
    SLOT,
    SPELL,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_replacement_contract import local
from pipeline.transforms.strategy.token_rules import Cost

FORCE = (
    'Counter target noncreature spell. If that spell is countered this way, '
    "exile it instead of putting it into its owner's graveyard."
)


def force(*, replacement=True, cause='countered', outcome='exiled', clause=None) -> dict:
    slot = dict(SLOT, id='target', kind='spell', zone='stack', controller='either', fragment='-t:creature', guards=[])
    counter = dict(RESULT, event='spell-countered', subject=ref('target'), unrestricted=True, result_id='countered')
    exile = dict(
        RESULT,
        event='card-exiled',
        subject=ref('countered', 'subject'),
        result_id='exiled',
        after=[ref('countered', 'action')],
    )
    effects = [counter, exile]
    if replacement:
        change = local(cause, outcome)
        if clause is not None:
            change['replace']['clause'] = clause
        effects.append(change)
    return dict(SPELL, targets=[slot], effects=effects)


def built(source, action, monkeypatch, **kw):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    doc = packet(action, **kw)
    return build_card(doc, [source['oracle_text']], source, 0)


def test_direct_counter_replacement_preserves_success_and_displaces_only_its_move(monkeypatch):
    source = card('Force', 'Instant', FORCE)
    edges, gaps = built(source, force(), monkeypatch)
    assert not gaps
    counter = next(e for e in edges if e.output and e.output.event == 'spell-countered')
    exile = next(e for e in edges if e.output and e.output.event == 'card-exiled')
    assert counter.replacement and exile.replacement
    assert counter.replacement.role == 'cause'
    assert exile.replacement.role == 'replacement'
    assert exile.replacement.source == counter.key
    assert counter.branch in exile.after
    from pipeline.transforms.strategy.replacement_rules import expand

    events = {e.output.event for e in expand(counter) if e.output}
    assert events == {'spell-countered', 'spell-or-ability-countered'}
    ordinary = replace(counter, replacement=None)
    assert 'card-enters-graveyard' in {e.output.event for e in expand(ordinary) if e.output}
    assert all(e.replacement is None for e in expand(ordinary))


@pytest.mark.parametrize('edit', [{'cause': 'missing'}, {'outcome': 'missing'}, {'clause': 'unprinted replacement'}])
def test_missing_or_wrong_local_evidence_never_leaves_an_independent_exile(monkeypatch, edit):
    source = card('Force', 'Instant', FORCE)
    edges, gaps = built(source, force(**edit), monkeypatch)
    assert gaps == {1}
    assert not any(e.output and e.output.event == 'card-exiled' for e in edges)


def guard(fact, op, value):
    return {
        'fragment': '',
        'bind': [{'fact': fact, 'op': op, 'value': value}],
        'slot': 'object',
        'snapshot': 'resolution',
        'mv_above': None,
    }


@pytest.mark.parametrize('holder', ['this land', 'Caverns', 'another land', None])
def test_local_mana_alternatives_keep_same_activation_and_native_source_condition(monkeypatch, holder):
    text = '{T}: Add {C}. If this land has a luck counter on it, instead add one mana of any color.'
    text = text.replace('this land', holder or 'this land')
    source = card('Caverns', 'Land', text)
    normal = dict(
        RESULT,
        event='mana-produced',
        subject=ref('self'),
        result_id='ordinary',
        symbol='C',
        quantity=1,
        spell_filter=None,
    )
    lucky: dict = dict(normal, result_id='lucky', symbol='any-color')
    if holder:
        clause = f'If {holder} has a luck counter on it'
        requirement = {
            'clause': clause,
            'window': 'on-holder',
            'endpoint': {
                'event': 'counter-placed',
                'subject': 'self',
                'actor': 'either',
                'fragment': '',
                'guards': [dict(guard('counter_kind', 'eq', 'luck'), snapshot='objects')],
            },
        }
        lucky.update(conditions=[clause], requires=[requirement])
    change = dict(
        RESULT,
        guards=[guard('luck_counter', 'min', 1)],
        replace={
            'kind': 'local',
            'pending': ref('ordinary', 'action'),
            'consequence': 'result',
            'outcome': 'lucky',
            'optional': False,
            'clause': text.partition('. ')[2],
        },
    )
    edges, gaps = built(
        source, dict(ACT, cost=Cost(tap=True).model_dump(), effects=[normal, lucky, change]), monkeypatch
    )
    if holder == 'another land':
        assert gaps and not any(e.production for e in edges)
        return
    assert not gaps
    mana = [e for e in edges if e.production]
    if holder:
        assert not mana[0].requires and mana[1].requires[0].window == 'on-holder'
    assert len(mana) == 2
    assert [e.production.symbol for e in mana if e.production] == ['C', 'any-color']
    assert mana[0].payment_id == mana[1].payment_id
    from pipeline.transforms.strategy.replacement_rules import compatible, enabled

    assert not compatible(*mana)
    for count, expected in [(0, [True, False]), (1, [False, True])]:
        observed = Observation('mana-produced', {'object': '0', 'luck_counter': count}, {'0': source})
        assert [enabled(e, observed) for e in mana] == expected
    missing = Observation('mana-produced', {'object': '0'}, {'0': source})
    assert [enabled(e, missing) for e in mana] == [None, None]
    other = Observation('mana-produced', {'object': '1', 'luck_counter': 1}, {'1': source})
    assert [enabled(e, other) for e in mana] == [False, False]


def modifier(source, payload, monkeypatch):
    action = dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=payload)])
    edges, gaps = built(source, action, monkeypatch)
    assert not gaps
    (edge,) = edges
    assert edge.trigger is edge.output is edge.production is None
    assert edge.replacement and edge.replacement.role == 'modifier'
    return edge


def test_token_multiplier_modifies_only_eligible_creation_once_preserving_producer(monkeypatch):
    text = (
        'If one or more tokens would be created under your control, '
        'twice that many of those tokens are created instead.'
    )
    source = card('Doubler', 'Creature', text)
    change = modifier(
        source,
        {'kind': 'multiply-tokens', 'match': trigger('token-created')['match'], 'factor': 2, 'clause': text},
        monkeypatch,
    )
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.replacement_rules import apply_modifier

    producer = Ability(
        'Maker',
        1,
        1,
        'make',
        'Create a token.',
        'maker',
        output=Endpoint(
            event='token-created', subject='created', actor='you', fragment='', token_type='Creature — Spirit'
        ),
        quantity=3,
    )
    seen = Observation('token-created', {'object': 'new', 'actor': 'you'}, {'new': {'type_line': 'Creature — Spirit'}})
    changed = apply_modifier(change, producer, seen)
    assert changed and changed.producer is producer
    assert changed.result.quantity == 6
    assert changed.result.output is producer.output
    assert changed.result.action_id == producer.action_id
    assert changed.applied == (change.key,)
    assert apply_modifier(change, changed.result, seen, applied=changed.applied) is None
    opponent = Observation('token-created', {'object': 'new', 'actor': 'opponent'}, seen.objects)
    assert apply_modifier(change, producer, opponent) is None
    missing = Observation('token-created', {'object': 'new'}, seen.objects)
    assert apply_modifier(change, producer, missing) is None
    assert apply_modifier(change, replace(producer, output=None), seen) is None


def test_mana_retention_preserves_packet_and_amount_without_production(monkeypatch):
    text = 'If you would lose unspent mana, that mana becomes red instead.'
    change = modifier(
        card('Retainer', 'Creature', text),
        {'kind': 'retain-mana', 'actor': 'you', 'color': 'R', 'clause': text},
        monkeypatch,
    )
    from pipeline.transforms.strategy.replacement_rules import ManaPacket, retain_mana

    packet = ManaPacket('packet-1', 'you', ('C', 'U', 'G'), 'unspent-mana-loss')
    retained = retain_mana(change, packet)
    assert retained and retained.id == packet.id and retained.units == ('R', 'R', 'R')
    assert retained.operation == 'retained'
    assert retain_mana(change, replace(packet, actor='opponent')) is None
    assert retain_mana(change, replace(packet, operation='spend')) is None
    assert retain_mana(change, replace(packet, operation='produce')) is None


def test_optional_entry_copy_decline_keeps_intrinsic_entrant(monkeypatch):
    text = (
        'You may have this creature enter as a copy of a creature an opponent controls, '
        'except it has "Other creatures are goaded."'
    )
    source = card('Doppelganger', 'Creature', text)
    change = modifier(
        source,
        {
            'kind': 'copy-entry',
            'match': trigger('creature-enters-battlefield', subject='self')['match'],
            'original': dict(OBJ, controller='opponent', fragment='t:creature', zone='battlefield'),
            'optional': True,
            'added_ability': 'Other creatures are goaded.',
            'clause': text,
        },
        monkeypatch,
    )
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.replacement_rules import copy_entry

    entrant = Ability(
        'Doppelganger',
        0,
        0,
        'entry',
        '',
        'entry',
        output=Endpoint(event='creature-enters-battlefield', subject='self', actor='you', fragment=''),
    )
    observed = Observation('creature-enters-battlefield', {'object': '0', 'source': '0', 'actor': 'you'}, {'0': source})
    declined = copy_entry(change, entrant, observed, original=None, accept=False)
    assert declined and declined.result is entrant and declined.copied is None and declined.added_ability is None
    assert copy_entry(change, entrant, observed, original=None, accept=True) is None
    wrong = {'type_line': 'Creature', 'controller': 'you'}
    assert copy_entry(change, entrant, observed, original=wrong, accept=True) is None


def test_static_modifier_cannot_account_for_an_unrelated_missing_command(monkeypatch):
    clause = 'If you would lose unspent mana, that mana becomes red instead.'
    source = card('Retainer', 'Creature', clause + ' Draw a card.')
    action = dict(
        ACTION,
        kind='static',
        modifies=None,
        effects=[dict(RESULT, replace={'kind': 'retain-mana', 'actor': 'you', 'color': 'R', 'clause': clause})],
    )
    _, gaps = built(source, action, monkeypatch)
    assert gaps == {1}


def test_multiplier_does_not_accept_an_observation_for_a_different_producer(monkeypatch):
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.replacement_rules import apply_modifier

    text = (
        'If one or more tokens would be created under your control, '
        'twice that many of those tokens are created instead.'
    )
    change = modifier(
        card('Doubler', 'Creature', text),
        {'kind': 'multiply-tokens', 'match': trigger('token-created')['match'], 'factor': 2, 'clause': text},
        monkeypatch,
    )
    maker = Ability(
        'Opponent maker',
        1,
        1,
        'make',
        '',
        'maker',
        output=Endpoint(event='token-created', subject='created', actor='opponent', fragment='', token_type='Creature'),
        quantity=1,
    )
    incorrect = Observation('token-created', {'object': 'new', 'actor': 'you'}, {'new': {'type_line': 'Creature'}})
    assert apply_modifier(change, maker, incorrect) is None


def test_scute_exclusive_copy_uses_intrinsic_source_lineage(monkeypatch):
    from pipeline.transforms.strategy.replacement_rules import compatible
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, TRIGGER

    text = (
        'Whenever a land you control enters, create a 1/1 green Insect creature token. '
        'If you control six or more lands, create a token that is a copy of this creature instead.'
    )
    source = card('Scute', 'Creature — Insect', text)
    source.update(cmc=3, power='1', toughness='1', colors=['G'])
    insect = dict(SPIRIT, type_line='Creature — Insect', colors=['G'])
    ordinary = dict(MAKE, definition='insect', result_id='insect', quantity=1)
    copied = dict(MAKE, subject=ref('self'), rule='copy', definition=None, result_id='copy', quantity=1)
    clause = 'If you control six or more lands, create a token that is a copy of this creature instead.'
    change = dict(
        RESULT,
        guards=[guard('lands_controlled', 'min', 6)],
        replace={
            'kind': 'local',
            'pending': ref('insect', 'action'),
            'consequence': 'result',
            'outcome': 'copy',
            'optional': False,
            'clause': clause,
        },
    )
    action = dict(TRIGGER, triggers=[trigger('land-enters-battlefield')], effects=[ordinary, copied, change])
    edges, gaps = built(source, action, monkeypatch, tokens=[{'definition': 'insect', 'token': insect}])
    assert not gaps
    original, changed = [e for e in edges if e.output and e.output.event == 'token-created']
    assert original.output and changed.output
    assert original.replacement and changed.replacement
    assert original.output.token_type == changed.output.token_type == 'Creature — Insect'
    assert original.replacement.role == 'original' and changed.replacement.role == 'replacement'
    assert not compatible(original, changed)
    from pipeline.transforms.strategy.replacement_rules import copied_source

    assert copied_source(original) is None
    assert copied_source(changed) == 0
    assert changed.action_id == original.action_id and not changed.from_results


def test_reader_rejects_whole_ability_with_replacement_evidence(monkeypatch):
    from pipeline.transforms.strategy.ability_compiler import compile_abilities

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    source = packet(force())
    compiled = compile_abilities(source, [FORCE], source_name='Force')
    assert compiled.diagnostics
    assert not compiled.compile().branches


def test_replacement_cannot_lower_as_an_independent_reader_event():
    from pipeline.transforms.strategy.ability_lowering import lower
    from pipeline.transforms.strategy.ability_resolution import route_scope

    value = packet(dict(SPELL, effects=[local()])).abilities[0].effects[0]
    with pytest.raises(ValueError, match='direct'):
        lower(value, route_scope({}, 'spell', None), {}, {}, {}, text=FORCE, kind='spell')


def test_modifier_guard_reads_the_checked_holder_not_the_event_producer(monkeypatch):
    from pipeline.transforms.strategy.replacement_rules import match_modifier

    clause = 'If tokens would be created under your control, twice that many tokens are created instead.'
    source = card('Modifier', 'Creature', clause)
    source['power'] = '1'
    comparison = {
        'left': {'from': 'candidate', 'property': 'mana_value', 'snapshot': 'objects'},
        'op': 'lt',
        'right': {'from': 'source', 'property': 'power', 'snapshot': 'objects'},
    }
    predicate = {'fragment': '', 'bind': [comparison], 'slot': 'object', 'snapshot': 'objects', 'mv_above': None}
    action = dict(
        ACTION,
        kind='static',
        modifies=None,
        effects=[
            dict(
                RESULT,
                guards=[predicate],
                replace={
                    'kind': 'multiply-tokens',
                    'match': trigger('token-created')['match'],
                    'factor': 2,
                    'clause': clause,
                },
            )
        ],
    )
    (change,), gaps = built(source, action, monkeypatch)
    assert not gaps
    observed = Observation(
        'token-created',
        {'object': 'new', 'source': 'maker', 'actor': 'you'},
        {'0': source, 'new': {'cmc': 2}, 'maker': {'power': '99'}},
    )
    assert match_modifier(change, observed) is False
    source['power'] = '3'
    assert match_modifier(change, observed) is True
    del observed.objects['0']
    assert match_modifier(change, observed) is None


def test_bad_local_replacement_preserves_independent_sibling(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW

    action = force(cause='missing')
    action['effects'].append(DRAW)
    edges, gaps = built(card('Counter and draw', 'Instant', FORCE + ' Draw a card.'), action, monkeypatch)
    assert gaps == {1}
    assert [e.output.event for e in edges if e.output] == ['draw-a-card']


def test_entry_copy_rejects_unrelated_producer_and_known_wrong_zone(monkeypatch):
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.replacement_rules import copy_entry

    text = 'You may have this creature enter as a copy of a creature an opponent controls.'
    source = card('Doppelganger', 'Creature', text)
    change = modifier(
        source,
        {
            'kind': 'copy-entry',
            'match': trigger('creature-enters-battlefield', subject='self')['match'],
            'original': dict(OBJ, controller='opponent', fragment='t:creature', zone='battlefield'),
            'optional': True,
            'added_ability': None,
            'clause': text,
        },
        monkeypatch,
    )
    entrant = Ability(
        'Doppelganger',
        0,
        0,
        'entry',
        '',
        'entry',
        output=Endpoint(event='creature-enters-battlefield', subject='self', actor='you', fragment=''),
    )
    observed = Observation('creature-enters-battlefield', {'object': '0', 'source': '0', 'actor': 'you'}, {'0': source})
    original = {'type_line': 'Creature — Beast', 'controller': 'opponent'}
    accepted = copy_entry(change, entrant, observed, original=original, accept=True)
    assert accepted and accepted.copied is original
    unrelated = replace(entrant, output=None, position=1)
    assert copy_entry(change, unrelated, observed, original=original, accept=True) is None
    assert copy_entry(change, unrelated, observed, original=None, accept=False) is None
    for zone in ('graveyard', 'hand', 'exile'):
        assert copy_entry(change, entrant, observed, original={**original, 'zone': zone}, accept=True) is None


@pytest.mark.parametrize('text', ['Draw a card.', 'Create two tokens.', 'If a token is created, draw a card instead.'])
def test_nonreplacement_source_cannot_authorize_token_multiplication(monkeypatch, text):
    action = dict(
        ACTION,
        kind='static',
        modifies=None,
        effects=[
            dict(
                RESULT,
                replace={
                    'kind': 'multiply-tokens',
                    'match': trigger('token-created')['match'],
                    'factor': 2,
                    'clause': text,
                },
            )
        ],
    )
    edges, gaps = built(card('Unrelated source', 'Enchantment', text), action, monkeypatch)
    assert gaps == {1}
    assert not edges
