"""Check effects of a single cost through real admission, persistence and traversal."""

import json
from pathlib import Path

import pytest

from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end


class Author:
    def __init__(self, **answers):
        self.answers = answers
        self.calls = 0

    def synthesize(self, prompt: str) -> str:
        self.calls += 1
        return json.dumps(
            {
                'instructions': self.answers[json.loads(prompt.splitlines()[-1])['name']],
                'unsupported': [],
                'ignored': [],
            }
        )


def action(output, *, line=1, **fields):
    return {'line': line, 'effects': [{'output': output}], **fields}


def read(tmp_path: Path, cards: list, author: Author):
    replay_card_edges(cards, backend=author, model_id='one-pass', store_dir=tmp_path)
    return identify_engines({'cards': cards}, store_dir=tmp_path).conditional


def test_one_payment_multiple_results_and_a_death(tmp_path):
    cards = [
        card('Source', 'Artifact', '{T}, Sacrifice a creature: Draw a card and gain 1 life.'),
        card('Listener', 'Enchantment', 'Whenever a creature you control dies, draw a card.'),
        card('Body', 'Creature', ''),
        card('Rock', 'Artifact', ''),
    ]
    paid = action(end('draw-a-card', 'player'), cost={'tap': True, 'sacrifice': 't:creature'})
    paid['effects'].append({'output': end('lifegain', 'player')})
    listener = action(end('draw-a-card', 'player'), trigger=end('permanent-dies', 'any', 't:creature'))
    author = Author(Source=[paid], Listener=[listener])
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    assert sorted(b.output.event for b in g.abilities if b.output and b.position == 0) == [
        'became-tapped',
        'draw-a-card',
        'lifegain',
        'permanent-sacrificed',
    ]
    assert [(p.subject, p.event) for p in g.paths if p.source.position == 0] == [('Body', 'permanent-dies')]
    assert read(tmp_path, cards, author) == g and author.calls == 2
    without = read(tmp_path, cards[1:], author)
    assert not without.paths and author.calls == 2


@pytest.mark.parametrize(
    'cost,events',
    [
        ({'tap': True}, ['became-tapped']),
        ({'life': 1, 'sacrifice_self': True}, ['life-loss-drain', 'permanent-sacrificed']),
        ({'mana': '{3}'}, []),
    ],
)
def test_payment_controls(tmp_path, cost, events):
    payment = ''.join(
        [
            '{T}' if cost.get('tap') else '',
            'Pay 1 life, Sacrifice this artifact' if cost.get('life') else '',
            cost.get('mana', ''),
        ]
    )
    g = read(
        tmp_path,
        [card('Source', 'Artifact', payment + ': Draw a card.')],
        Author(Source=[action(end('draw-a-card', 'player'), cost=cost)]),
    )
    assert sorted(b.output.event for b in g.abilities if b.output) == sorted([*events, 'draw-a-card'])


def test_grant_must_say_what_it_grants(tmp_path):
    cards = [
        card(
            'Grant',
            'Creature',
            'Sacrifice this creature: Legendary permanents you control gain indestructible until end of turn.',
        )
    ]
    grant = action(end('ability-granted', 'deck', 't:legendary'), cost={'sacrifice_self': True})
    with pytest.raises(ValueError, match='keyword'):
        read(tmp_path, cards, Author(Grant=[grant]))
    grant['effects'][0]['output']['granted_keyword'] = 'indestructible'
    g = read(tmp_path, cards, Author(Grant=[grant]))
    assert any(b.output and b.output.granted_keyword == 'indestructible' for b in g.abilities)


def test_draw_path_needs_a_discard_instruction_but_no_play_history(tmp_path):
    cards = [
        card('Study', 'Creature', 'When this creature enters, you may discard a card. If you do, draw a card.'),
        card('Listener', 'Enchantment', 'Whenever you draw a card, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Study=[
                action(
                    end('draw-a-card', 'player'),
                    cost={'discard': True},
                    trigger=end('creature-enters-battlefield', 'self'),
                )
            ],
            Listener=[action(end('lifegain', 'player'), trigger=end('draw-a-card', 'player'))],
        ),
    )
    assert [(p.source.position, p.target.position) for p in g.paths if p.event == 'draw-a-card'] == [(0, 1)]
    discard, draw = [a for a in g.abilities if a.position == 0]
    assert discard.output and draw.output and draw.cost
    assert discard.output.event == 'discard' and discard.output.origin == 'hand'
    assert draw.output.event == 'draw-a-card'
    assert draw.cost.discard and discard.cost == draw.cost
    assert not g.unresolved


def test_printed_amount_is_evidence_not_a_second_event(tmp_path):
    cards = [card('Rest', 'Instant', 'You gain 3 life.')]
    gain = action(end('lifegain', 'player'))
    gain['effects'][0]['quantity'] = 3
    g = read(tmp_path, cards, Author(Rest=[gain]))
    assert [(b.output.event, b.quantity) for b in g.abilities if b.output] == [('lifegain', 3)]
    assert not g.tokens


def test_cache_has_one_authoritative_source_for_payments(tmp_path):
    c = card('Crank', 'Artifact', '{T}: Draw a card.')
    author = Author(Crank=[action(end('draw-a-card', 'player'), cost={'tap': True})])
    g = read(tmp_path, [c], author)
    (path,) = (tmp_path / 'cards').glob('*.json')
    packet = json.loads(path.read_text())
    assert packet['extraction']['instructions'][0]['cost']['tap']
    assert 'branches' not in packet['extraction']
    assert read(tmp_path, [c], author) == g and author.calls == 1
    packet['extraction']['instructions'] = []
    path.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match='unaccounted'):
        read(tmp_path, [c], author)


def test_same_cost_on_two_actions_does_not_share_payment(tmp_path):
    cards = [card('Choice', 'Artifact', '{T}: Draw a card.\n{T}: You gain 1 life.')]
    g = read(
        tmp_path,
        cards,
        Author(
            Choice=[
                action(end('draw-a-card', 'player'), cost={'tap': True}),
                action(end('lifegain', 'player'), line=2, cost={'tap': True}),
            ]
        ),
    )
    a, b, c, d = g.abilities
    assert a.payment_id is not None and a.payment_id == b.payment_id
    assert c.payment_id is not None and c.payment_id == d.payment_id
    assert a.payment_id != c.payment_id


def test_noncombat_damage_is_not_combat_damage_or_a_predicted_kill(tmp_path):
    cards = [
        card('Launcher', 'Artifact', '{T}, Sacrifice a creature: This artifact deals 3 damage to target creature.'),
        card('Body', 'Creature', 'Whenever this creature is dealt damage, draw a card.'),
        card('Other', 'Creature', 'Whenever this creature is dealt combat damage, draw a card.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Launcher=[
                action(
                    end('damage-dealt', 'deck', 't:creature', actor='either', amount=3),
                    cost={'tap': True, 'sacrifice': 't:creature'},
                )
            ],
            Body=[action(end('draw-a-card', 'player'), trigger=end('damage-dealt', 'self'))],
            Other=[action(end('draw-a-card', 'player'), trigger=end('combat-damage-dealt', 'self'))],
        ),
    )
    assert [(p.subject, p.target.position, p.producer.amount) for p in g.paths if p.source.position == 0] == [
        ('Body', 1, 3)
    ]
    assert not any(a.output and a.output.event == 'permanent-dies' for a in g.abilities)


@pytest.mark.parametrize(
    ('event', 'origin'),
    [
        ('permanent-dies', 'battlefield'),
        ('permanent-sacrificed', 'battlefield'),
        ('discard', 'hand'),
    ],
)
def test_origin_implied_by_the_operation_is_not_a_board_state_question(event, origin):
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Observation

    listener = Endpoint(**end(event, 'any', origin=origin))
    occurrence = Observation(event, {'actor': 'you'}, {})
    assert occurrence.check(listener, holder='0') is True
    assert 'origin' not in occurrence.facts
    contradiction = Observation(event, {'actor': 'you', 'origin': 'library'}, {})
    assert contradiction.check(listener, holder='0') is False
    assert contradiction.check(listener.model_copy(update={'origin': None}), holder='0') is False


def test_self_entry_keeps_a_single_witness_and_foreign_entries_stay_broad(tmp_path):
    cards = [
        card(
            'Relic',
            'Artifact',
            'When this artifact enters, draw a card.\nWhenever another permanent enters, you gain 1 life.',
        ),
        card('Body', 'Creature'),
        card('Place', 'Sorcery', 'Put an artifact from your hand onto the battlefield.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Place=[action(end('permanent-enters-battlefield', 'deck', 't:artifact', origin='hand'))],
            Relic=[
                action(end('draw-a-card', 'player'), trigger=end('permanent-enters-battlefield', 'self')),
                action(end('lifegain', 'player'), line=2, trigger=end('permanent-enters-battlefield', 'other')),
            ],
        ),
    )
    assert [(a.line, a.trigger.event) for a in g.abilities if a.trigger] == [
        (1, 'artifact-enters'),
        (2, 'permanent-enters-battlefield'),
    ]
    assert {p.source.card for p in g.paths if p.target.line == 1} == {'Relic', 'Place'}
    assert any(p.subject == 'Body' and p.target.line == 2 for p in g.paths)


def test_named_grant_with_an_unrelated_unrepresented_clause_keeps_its_gap(tmp_path):
    c = card('Veil', 'Enchantment', "Creatures you control have flying and can't be blocked.")

    class Partial(Author):
        def synthesize(self, prompt):
            return json.dumps(
                {
                    'instructions': [action(end('ability-granted', 'deck', 't:creature', granted_keyword='flying'))],
                    'unsupported': [1],
                }
            )

    g = read(tmp_path, [c], Partial())
    assert g.incomplete == (0,)
    assert [a.output.granted_keyword for a in g.abilities if a.output] == ['flying']


@pytest.mark.parametrize('mana', [None, '{2}'])
def test_modal_header_with_no_independent_event(tmp_path, mana):
    action_cost = {'mana': mana} if mana else None
    modes = [
        {'line': 2, 'mode': 'draw', 'output': end('draw-a-card', 'player')},
        {'line': 3, 'mode': 'gain', 'output': end('lifegain', 'player')},
    ]
    c = card(
        'Modes',
        'Artifact' if mana else 'Instant',
        ('{2}: ' if mana else '') + 'Choose one —\n• Draw a card.\n• You gain 1 life.',
    )
    g = read(tmp_path, [c], Author(Modes=[{'line': 1, 'cost': action_cost, 'effects': modes}]))
    assert not g.incomplete
    assert [a.ability_line for a in g.abilities] == [1, 1]


@pytest.mark.parametrize('restricted', [False, True])
def test_modal_sacrifice_filter_only_qualifies_its_result(tmp_path, restricted):
    from pipeline.transforms.strategy.semantic_verification import Obligation, Probe, verify, verify_payments

    text = (
        'Sacrifice a permanent: Choose one —\n'
        '• If the sacrificed permanent was an artifact, draw a card.\n• You gain 1 life.'
    )
    draw = {'line': 2, 'mode': 'draw', 'output': end('draw-a-card', 'player')}
    if restricted:
        draw['sacrifice_filter'] = 't:artifact'
    gain = {'line': 3, 'mode': 'gain', 'output': end('lifegain', 'player')}
    row = {'line': 1, 'kind': 'activated', 'cost': {'sacrifice': ''}, 'effects': [draw, gain]}
    graph = read(tmp_path, [card('Modes', 'Artifact', text)], Author(Modes=[row]))
    group = [(1, 'permanent-sacrificed'), (2, 'draw-a-card'), (3, 'lifegain')]
    assert not verify_payments(graph, 0, [group])
    for line, event in group:
        tests = [
            Probe(port='sacrifice', want=want, facts={'object': 'paid'}, objects={'paid': {'type_line': kind}})
            for kind, want in [('Land', line != 2 or not restricted), ('Artifact', True)]
        ]
        claim = Obligation(
            id=event, why='Only the draw requires an artifact', line=line, match={'output': event}, tests=tests
        )
        assert not verify(graph, 0, claim)


def test_local_filter_cannot_escape_the_shared_sacrifice_type(tmp_path):
    text = 'Sacrifice a creature: Choose one —\n• Draw a card.\n• You gain 1 life.'
    draw = {
        'line': 2,
        'mode': 'draw',
        'output': end('draw-a-card', 'player'),
        'sacrifice_filter': 't:artifact) or (t:land',
    }
    gain = {'line': 3, 'mode': 'gain', 'output': end('lifegain', 'player')}
    row = {'line': 1, 'kind': 'activated', 'cost': {'sacrifice': 't:creature'}, 'effects': [draw, gain]}
    with pytest.raises(ValueError, match='fragment'):
        read(tmp_path, [card('Modes', 'Artifact', text)], Author(Modes=[row]))


def test_tap_and_discard_need_distinct_objects(tmp_path):
    cards = [
        card('Key', 'Artifact', '{T}, Discard a card: Draw a card.'),
        card('Rock', 'Artifact'),
        card('Ear', 'Enchantment', 'Whenever you discard an artifact card, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Key=[action(end('draw-a-card', 'player'), cost={'tap': True, 'discard': True})],
            Ear=[action(end('lifegain', 'player'), trigger=end('discard', 'any', 't:artifact'))],
        ),
    )
    assert [p.subject for p in g.paths if p.event == 'discard'] == ['Rock']


def test_multiple_cards_are_one_payment_and_a_later_discard_is_a_result(tmp_path):
    c = card('Study', 'Artifact', 'Discard two cards: Draw three cards, then discard a card.')
    both = action(end('draw-a-card', 'player'), cost={'discard': 2})
    both['effects'].append({'output': end('discard', 'deck', origin='hand')})
    g = read(tmp_path, [c], Author(Study=[both]))
    assert [a.cost.discard for a in g.abilities if a.cost and a.output and a.output.event == 'discard'] == [2, 2]


@pytest.mark.parametrize('symbol', ['{T}', '{BANANA}'])
def test_nonmana_symbols_cannot_mask_a_payment(tmp_path, symbol):
    c = card('Study', 'Artifact', '{T}: Draw a card.')
    with pytest.raises(ValueError):
        read(tmp_path, [c], Author(Study=[action(end('draw-a-card', 'player'), cost={'mana': symbol})]))


@pytest.mark.parametrize(
    'token,kind,want,failure',
    [
        (True, 'Creature', False, None),
        (False, 'Creature', True, None),
        (None, 'Creature', False, 'unknown'),
        (None, 'Land', False, None),
    ],
)
def test_sacrifice_probe_checks_token_status(tmp_path, token, kind, want, failure):
    from pipeline.transforms.strategy.semantic_verification import Obligation, Probe, verify

    source = card('Outlet', 'Artifact', 'Sacrifice a nontoken creature: Draw a card.')
    draw = action(end('draw-a-card', 'player'), cost={'sacrifice': 't:creature'}, sacrifice_token=False)
    graph = read(tmp_path, [source], Author(Outlet=[draw]))
    facts = {'object': 'paid'}
    if token is not None:
        facts['token'] = token
    probe = Probe(port='sacrifice', want=want, facts=facts, objects={'paid': {'type_line': kind}})
    claim = Obligation(id='draw', why='Nontoken only', line=1, match={'output': 'draw-a-card'}, tests=[probe])
    assert [f.kind for f in verify(graph, 0, claim)] == ([failure] if failure else [])


def test_payment_restriction_reaches_both_listeners_and_token_consumers(tmp_path):
    cards = [
        card('Maker', 'Sorcery', 'Create a 1/1 white Soldier creature token.'),
        card('Outlet', 'Artifact', 'Sacrifice a nontoken creature: Draw a card.'),
        card('Watcher', 'Enchantment', 'Whenever you sacrifice a creature, you gain 1 life.'),
    ]
    maker = action(
        end(
            'token-created',
            'created',
            token_type='Creature — Soldier',
            token_power=1,
            token_toughness=1,
            token_colors=['W'],
        )
    )
    g = read(
        tmp_path,
        cards,
        Author(
            Maker=[maker],
            Outlet=[action(end('draw-a-card', 'player'), cost={'sacrifice': 't:creature'}, sacrifice_token=False)],
            Watcher=[action(end('lifegain', 'player'), trigger=end('permanent-sacrificed', 'any', 't:creature'))],
        ),
    )
    result = next(a for a in g.abilities if a.output and a.output.event == 'draw-a-card')
    assert g.tokens[0].can_pay_sacrifice(result) is False
    assert not any(p.event == 'permanent-sacrificed' for p in g.paths)


@pytest.mark.parametrize(
    ('fault', 'kind'),
    [('extra', 'contradiction'), ('missing', 'missing'), ('wrong-actor', 'contradiction'), ('prose', None)],
)
def test_closed_inventory_detects_edits_that_a_sibling_could_hide(tmp_path, fault, kind):
    from pipeline.transforms.strategy.semantic_verification import verify_inventory

    row = action(end('draw-a-card', 'player'), cost={'tap': True, 'life': 1})
    c = card('Study', 'Artifact', '{T}, Pay 1 life: Draw a card.')
    if fault == 'extra':
        row['effects'].append({'output': end('extra-turn', 'player')})
    if fault == 'missing':
        del row['cost']['life']
    if fault == 'wrong-actor':
        row['effects'][0]['output']['actor'] = 'opponent'
    if fault == 'prose':
        row['conditions'] = ['An untapped source is available.']
    g = read(tmp_path, [c], Author(Study=[row]))
    expected = [
        ('became-tapped', 'self', 'you'),
        ('life-loss-drain', 'player', 'you'),
        ('draw-a-card', 'player', 'you'),
    ]
    assert [f.kind for f in verify_inventory(g, 0, 1, expected)] == ([kind] if kind else [])


def test_parameterized_grant_does_not_imply_token_creation(tmp_path):
    cards = [card('Banner', 'Artifact', 'Creatures you control have ward {2}.'), card('Body', 'Creature')]
    ward = end('ability-granted', 'deck', 't:creature', granted_keyword='ward', grant_amount=2)
    g = read(tmp_path, cards, Author(Banner=[action(ward)]))
    assert [a.output.grant_amount for a in g.abilities if a.output] == [2]
    assert not g.tokens


@pytest.mark.parametrize('destination,tapped', [('battlefield', True), ('battlefield', False), ('hand', True)])
def test_return_status_is_bound_to_the_entry(tmp_path, destination, tapped):
    source = card(
        'Return',
        'Instant',
        'Return target creature card from your graveyard to '
        + (
            'the battlefield' + (' tapped.' if tapped else ' untapped.')
            if destination == 'battlefield'
            else 'your hand.'
        ),
    )
    body = card('Body', 'Creature', 'Whenever a permanent enters tapped, draw a card.')
    ret = action(end('recursion-from-graveyard', 'deck', 't:creature', origin='graveyard', destination=destination))
    ret['effects'][0]['tapped'] = tapped
    draw = action(
        end('draw-a-card', 'player'),
        trigger=end('permanent-enters-battlefield', 'any', guards=[{'bind': {'tapped': True}}]),
    )
    backend = Author(Return=[ret], Body=[draw])
    if destination == 'hand':
        with pytest.raises(ValueError):
            read(tmp_path, [source, body], backend)
        return
    g = read(tmp_path, [source, body], backend)
    assert [p.subject for p in g.paths if p.source.position == 0] == (['Body'] if tapped else [])
    assert not any(p.source.position == 0 for p in g.unresolved)


@pytest.mark.parametrize(
    ('clause', 'expected'),
    [
        ('to the battlefield tapped.', True),
        ('to the battlefield untapped.', False),
        ('to the battlefield.', None),
        ('to the battlefield. Put a land card onto the battlefield tapped.', None),
    ],
)
def test_printed_entry_status_only_qualifies_a_single_unambiguous_move(tmp_path, clause, expected):
    c = card('Move', 'Sorcery', 'Return target creature card from your graveyard ' + clause)
    row = action(end('recursion-from-graveyard', 'deck', 't:creature', origin='graveyard', destination='battlefield'))
    g = read(tmp_path, [c], Author(Move=[row]))
    assert g.abilities[0].tapped is expected


def test_optional_payment_applies_only_to_its_own_result(tmp_path):
    c = card('Study', 'Sorcery', 'You gain 2 life. You may discard two cards. If you do, draw three cards.')
    graph = read(
        tmp_path,
        [c],
        Author(Study=[action(end('lifegain', 'player')), action(end('draw-a-card', 'player'), cost={'discard': 2})]),
    )
    gain, discard, draw = graph.abilities
    assert gain.payment_id is None and gain.cost is None
    assert discard.payment_id == draw.payment_id and draw.payment_id is not None
    assert discard.cost and discard.cost.discard == 2 and discard.cost == draw.cost


def test_disjoint_damage_targets_do_not_imply_combat_or_planeswalker_damage_to_a_player(tmp_path):
    from pipeline.transforms.strategy.event_evidence import Observation

    c = card('Arrow', 'Instant', 'This spell deals 3 damage to target player or planeswalker.')
    arrow = action(end('damage-dealt', 'player', actor='either', amount=3))
    arrow['effects'].append({'output': end('damage-dealt', 'deck', 't:planeswalker', actor='either', amount=3)})
    graph = read(tmp_path, [c], Author(Arrow=[arrow]))
    for kind, combat, expected in [
        ('player', False, 1),
        ('planeswalker', False, 1),
        ('creature', False, 0),
        ('player', True, 0),
    ]:
        obs = Observation(
            'damage-dealt',
            {'object': '1', 'actor': 'opponent', 'victim_type': kind, 'combat': combat},
            {'1': {'type_line': kind.title()}},
        )
        results = [obs.check(a.output, holder='0', producer=True) for a in graph.abilities if a.output]
        assert None not in results and results.count(True) == expected


def test_a_counter_transfer_keeps_both_participants_and_the_printed_kind(tmp_path):
    from pipeline.transforms.strategy.event_evidence import Observation

    c = card(
        'Move', 'Instant', 'Move a +1/+1 counter from target creature onto another creature with the same controller.'
    )
    transfer = end(
        'counter-placed',
        'deck',
        't:creature',
        actor='either',
        guards=[
            {
                'slot': 'counter_source',
                'fragment': 't:creature',
                'bind': {'counter_source_controller': '$actor', 'object': {'ne': '$counter_source'}},
            }
        ],
    )
    graph = read(tmp_path, [c], Author(Move=[action(transfer)]))
    (move,) = graph.abilities
    assert move.output and move.counter_kind == '+1/+1'
    for donor, actor, expected in [
        ('2', 'you', True),
        ('1', 'you', False),
        ('2', 'opponent', False),
        ('3', 'you', False),
        ('4', 'you', None),
    ]:
        obs = Observation(
            'counter-placed',
            {'actor': 'you', 'object': '1', 'counter_source': donor, 'counter_source_controller': actor},
            {'1': {'type_line': 'Creature'}, '2': {'type_line': 'Creature'}, '3': {'type_line': 'Land'}},
        )
        assert obs.check(move.output, holder='0', producer=True) is expected


def test_archive_replay_cannot_overwrite_a_live_record(tmp_path):
    from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, hydrate

    c = card('Voice', 'Artifact', '{T}: Draw a card.')
    backend = Author(Voice=[action(end('draw-a-card', 'player'), cost={'tap': True})])
    original = read(tmp_path, [c], backend)
    with pytest.raises(ValueError, match='isolated'):
        hydrate(tmp_path, [c], Recorded(Voice=[]), force=True)
    assert read(tmp_path, [c], backend) == original and backend.calls == 1


def test_mode_reference_cannot_supply_an_omitted_tap_payment(tmp_path):
    c = card('Modes', 'Artifact', '{T}: Choose one —\n• Draw a card.\n• You gain 1 life.')
    modes = [
        {'line': 2, 'mode': 'draw', 'output': end('draw-a-card', 'player')},
        {'line': 3, 'mode': 'gain', 'output': end('lifegain', 'player')},
    ]
    with pytest.raises(ValueError, match='tap payment'):
        read(tmp_path, [c], Author(Modes=[{'line': 1, 'effects': modes}]))


@pytest.mark.parametrize(
    'payment,price,expected',
    [
        ({'discard': 1}, 'Discard a creature card', 't:creature'),
        ({'tap_permanent': 't:artifact'}, 'Tap two untapped artifacts you control', 't:artifact'),
        ({'sacrifice': 't:clue'}, 'Sacrifice X Clues', 't:clue'),
    ],
)
def test_archive_rebinds_restricted_prices_before_preserving_a_partial_line(payment, price, expected):
    from pipeline.transforms.strategy.instructions import Instructions

    lines = [price + ': Draw a card.']

    def restored(condition):
        row = action(end('draw-a-card', 'player'), kind='activated', cost=payment, conditions=[condition])
        doc = Instructions.model_validate({'instructions': [row], 'unsupported': [1], 'ignored': []})
        return doc.compile(lines).supported_branches(lines, independent_effects=True)

    assert not restored('Different price')
    payment_edge, draw = restored(price + '.')
    assert payment_edge.output and payment_edge.output.fragment == expected
    assert payment_edge.payment == draw.payment
    if 'discard' not in payment:
        assert payment_edge.output.guards
