"""Identity and negative controls at the consumer of persisted instructions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import semantic_verification as verify
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read
from pipeline.transforms.strategy.tests.test_shared_replay import ROXANNE, replay

DRAW = end('draw-a-card', 'player')
DISCARD = end('discard', 'deck', origin='hand')
MANA = {'mana': '{2}{U}{R}'}


def test_alternative_triggers_are_one_ability_with_two_routes_and_separate_holders(tmp_path):
    g = replay(tmp_path, ROXANNE)
    routes = [b for b in g.abilities if not b.holder and b.line == 1]
    assert len(routes) == 2
    assert len({b.source_id for b in routes}) == 1
    assert len({b.action_id for b in routes}) == 2
    assert {b.trigger.event if b.trigger else None for b in routes} == {
        'creature-attacks',
        'creature-enters-battlefield',
    }
    taps = [b for b in g.abilities if b.holder and b.output and b.output.event == 'became-tapped']
    assert len(taps) == 2 and len({b.source_id for b in taps}) == 2
    for tap in taps:
        assert len(g.action_branches(tap)) == 2
        assert all(b.holder == tap.holder for b in g.action_branches(tap))


def test_one_cast_can_cite_separate_abilities(tmp_path):
    g = replay(tmp_path, 'Harrow')
    price, result = g.abilities
    assert price.source_id != result.source_id
    assert price.action_id == result.action_id == result.payment_id
    assert g.action_branches(price) == (price, result)


def test_unflagged_split_is_blocked_and_equal_costs_can_still_be_separate(tmp_path):
    two = [action(out, kind='activated', cost=MANA) for out in (DRAW, DISCARD)]
    bodies = ['{2}{U}{R}: Draw a card.', '{2}{U}{R}: Discard a card.']
    with pytest.raises(ValueError, match='activation'):
        read(tmp_path, [card('Broken', 'Creature', '{2}{U}{R}: Draw a card, then discard a card.')], Author(Broken=two))
    two[1]['line'] = 2
    g = read(tmp_path, [card('Separate', 'Creature', '\n'.join(bodies))], Author(Separate=two))
    a, b = g.abilities
    assert a.source_id != b.source_id and a.payment_id != b.payment_id
    expected = [[(1, 'draw-a-card')], [(2, 'discard')]]
    assert not verify.verify_payments(g, 0, expected)
    merged = replace(g, abilities=(a, replace(b, payment_id=a.payment_id)))
    assert verify.verify_payments(merged, 0, expected)[0].kind == 'contradiction'


def test_same_outputs_wrong_payments_fails_independent_expectation(tmp_path):
    paid = action(DRAW, kind='activated', cost=MANA)
    paid['effects'].append({'output': DISCARD})
    g = read(
        tmp_path, [card('Source', 'Creature', '{2}{U}{R}: Draw a card, then discard a card.')], Author(Source=[paid])
    )
    expected = [[(1, 'draw-a-card'), (1, 'discard')]]
    assert not verify.verify_payments(g, 0, expected)
    draw, discard = g.abilities
    for wrong in ((0, 2), None):
        altered = replace(g, abilities=(draw, replace(discard, payment_id=wrong)))
        assert verify.verify_payments(altered, 0, expected)
    assert verify.verify_payments(replace(g, abilities=(draw,)), 0, expected)


@pytest.mark.parametrize('first', [True, False])
@pytest.mark.parametrize('shared', [[], ['Activate only if you control a Wizard.']])
def test_activation_listener_only_inherits_shared_conditions(first, shared):
    from pipeline.transforms.strategy.tests import test_ability_compiler as typed
    from pipeline.transforms.strategy.tests.test_provision_prices import price

    local = 'If you control a Desert'
    gain = dict(typed.RESULT, event='lifegain', subject=typed.ref('you'), quantity=1, conditions=[local])
    effects = [gain, typed.DRAW] if first else [typed.DRAW, gain]
    clause = f'{local}, you gain 1 life.'
    text = ' '.join([clause, 'Draw a card.', *shared] if first else ['Draw a card.', clause, *shared])
    source = card('Engine', 'Artifact', '{2}: ' + text)
    paid = dict(typed.ACT, moves_library=True, cost=price(mana='{2}').model_dump(), conditions=shared, effects=effects)
    guard = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': '!event.mana_ability'}
    listener = typed.watcher('ability-activated', fragment='t:artifact', guards=[guard])
    result = typed.graph((source, typed.archived_packet(paid)), listener)
    assert not result.incomplete and not result.unresolved
    (activation,) = result.paths
    (life,) = [a for a in result.abilities if a.output and a.output.event == 'lifegain']
    assert activation.source.payment_id == life.payment_id == (0, 1)
    assert life.conditions == (*shared, local)
    assert activation.conditions == tuple(shared)
    assert activation.source.output is None
    assert activation.source.source_id == life.source_id
    assert not verify.verify_payments(result, 0, [[(1, 'lifegain'), (1, 'draw-a-card')]])


def test_a_single_conditional_result_cannot_restrict_the_archived_activation(tmp_path):
    local = 'If you control a Wizard'
    paid = action(DRAW, kind='activated', cost={'mana': '{2}'})
    paid['effects'][0]['conditions'] = [local]
    source = card('Engine', 'Artifact', '{2}: If you control a Wizard, draw a card.')
    watcher = card('Watch', 'Creature', 'Whenever you activate an ability, you gain 1 life.')
    hear = action(end('lifegain', 'player'), trigger=end('ability-activated', 'any'))
    graph = read(tmp_path, [source, watcher], Author(Engine=[paid], Watch=[hear]))
    (activation,) = graph.paths
    assert activation.conditions == ()
    assert activation.source.cost and activation.source.cost.mana == '{2}'
    (draw,) = [a for a in graph.abilities if a.output and a.output.event == 'draw-a-card']
    assert draw.conditions == (local,) and draw.payment_id == activation.source.payment_id


def test_synthetic_witness_for_activation_separate_from_effect(tmp_path):
    activation = action(end('ability-activated', 'self'), kind='activated', cost={'mana': '{1}'})
    watcher = action(DRAW, trigger=end('ability-activated', 'any'))
    g = read(
        tmp_path,
        [
            card('Pump', 'Creature', '{1}: This creature gets +1/+1 until end of turn.'),
            card('Watch', 'Artifact', 'Whenever you activate an ability, draw a card.'),
        ],
        Author(Pump=[activation], Watch=[watcher]),
    )
    assert [(p.event, p.source.position) for p in g.paths] == [('ability-activated', 0)]
    assert g.paths[0].source.output is None
    assert g.paths[0].source.cost and g.paths[0].source.cost.mana == '{1}'


def test_missing_alternative_preserves_only_the_cited_trigger(tmp_path):
    import json

    text = 'Whenever this creature attacks or dies, choose one —\n• Draw a card.\n• You gain 1 life.'

    class Missing(Author):
        def synthesize(self, prompt):
            return json.dumps({**json.loads(super().synthesize(prompt)), 'unsupported': [1]})

    trigger = {
        'line': 1,
        'kind': 'triggered',
        'trigger': end('creature-attacks', 'self'),
        'missing_trigger': 'dies',
        'effects': [
            {'line': 2, 'mode': 'draw', 'output': DRAW},
            {'line': 3, 'mode': 'life', 'output': end('lifegain', 'player')},
        ],
    }
    cards = [card('Source', 'Creature', text)]
    g = read(tmp_path, cards, Missing(Source=[trigger]))
    assert g.incomplete == (0,)
    assert len(g.abilities) == 2 and all(a.trigger and a.trigger.event == 'creature-attacks' for a in g.abilities)
    with pytest.raises(ValueError):
        read(tmp_path / 'bad', cards, Missing(Source=[dict(trigger, missing_trigger='untaps')]))
    g = read(
        tmp_path / 'unclear', cards, Missing(Source=[{k: v for k, v in trigger.items() if k != 'missing_trigger'}])
    )
    assert not g.abilities


@pytest.mark.parametrize('explicit', [True, False])
def test_distinct_quoted_activation_on_same_line(tmp_path, explicit):
    quote = '{0}: Draw a card.'
    text = '{1}: This creature gains "' + quote + '" until end of turn.'
    inner = action(DRAW, kind='activated', cost={'mana': '{0}'}, conditions=['If granted'])
    if explicit:
        inner['source_clause'] = quote
    outer = action(end('ability-activated', 'self'), kind='activated', cost={'mana': '{1}'})
    cards = [card('Source', 'Creature', text)]
    author = Author(Source=[outer, inner])
    g = read(tmp_path, cards, author)
    assert read(tmp_path, cards, author) == g
    a, b = g.abilities
    assert a.source_id != b.source_id and a.action_id != b.action_id
    assert b.source_clause == quote
    with pytest.raises(ValueError):
        read(tmp_path / 'wrong', cards, Author(Source=[outer, dict(inner, source_clause=quote, cost={'mana': '{1}'})]))


def test_untyped_activation_cannot_bypass_shared_payment(tmp_path):
    split = [action(result, cost=MANA) for result in (DRAW, DISCARD)]
    with pytest.raises(ValueError, match='activation'):
        read(
            tmp_path, [card('Source', 'Creature', '{2}{U}{R}: Draw a card, then discard a card.')], Author(Source=split)
        )


@pytest.mark.parametrize('cost', [None, {'mana': '{4}'}, {'mana': '{3}', 'sacrifice_self': True}])
def test_roll_cannot_escape_common_activation_price(tmp_path, cost):
    source = card('Paid', 'Artifact', '{4}, Sacrifice this artifact: Roll a d6.\n1—6 | Draw a card.')
    row = {'line': 1, 'effects': [{'line': 2, 'output': DRAW}]}
    if cost:
        row.update(kind='activated', cost=cost)
    with pytest.raises(ValueError):
        read(tmp_path, [source], Author(Paid=[row]))


def test_same_identity_does_not_hide_a_changed_price(tmp_path):
    row = action(DRAW, kind='activated', cost=MANA)
    row['effects'].append({'output': DISCARD})
    graph = read(
        tmp_path, [card('Paid', 'Artifact', '{2}{U}{R}: Draw a card, then discard a card.')], Author(Paid=[row])
    )
    a, b = graph.abilities
    assert b.cost
    altered = replace(graph, abilities=(a, replace(b, cost=b.cost.model_copy(update={'mana': '{1}'}))))
    assert verify.verify_payments(altered, 0, [[(1, 'draw-a-card'), (1, 'discard')]])


@pytest.mark.parametrize('paid', [True, False])
def test_inherited_entry_has_a_separate_action_on_its_own_holder(tmp_path, paid):
    from pipeline.transforms.strategy.engine_report import identify_engines

    text = 'you may pay {1}. If you do, draw a card.' if paid else 'draw a card.'
    cards = [
        card('Creator', 'Creature', 'Whenever another creature dies, create a token copy of it.'),
        card('Source', 'Creature', f'When this creature enters, {text}'),
    ]
    copy = action(
        end('token-created', 'created', token_type='Creature'),
        kind='triggered',
        trigger=end('permanent-dies', 'other', 't:creature', 'either'),
    )
    copy['effects'][0]['rule'] = 'copy'
    entry = action(
        DRAW,
        kind='triggered',
        trigger=end('creature-enters-battlefield', 'self'),
        cost={'mana': '{1}'} if paid else None,
    )
    read(tmp_path, cards, Author(Creator=[copy], Source=[entry]))
    graph = identify_engines({'cards': cards, 'death': {'victim': 1, 'actor': 'you'}}, store_dir=tmp_path).conditional
    rows = [a for a in graph.abilities if a.position == 1]
    (original,) = [a for a in rows if not a.holder]
    (inherited,) = [a for a in rows if a.holder]
    assert original.source_id != inherited.source_id
    assert graph.action_branches(original) == (original,)
    assert graph.action_branches(inherited) == (inherited,)
    assert original.action_id == (1, 1) and inherited.action_id == (inherited.holder, 1)
    if paid:
        assert inherited.payment_id == inherited.action_id and original.payment_id == original.action_id
        assert not verify.verify_payments(graph, 1, [[(1, 'draw-a-card')]], holder=inherited.holder)
    else:
        assert inherited.payment_id is original.payment_id is None
