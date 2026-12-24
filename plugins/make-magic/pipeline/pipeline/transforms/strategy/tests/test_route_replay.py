"""First-answer replays. Expectations come from printed lines and CR 111.10, not the replies."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from pipeline.transforms.strategy.semantic_verification import Obligation, Probe, verify_token_action
from pipeline.transforms.strategy.tests.instruction_replay import verify_v8_prompt
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read
from pipeline.transforms.strategy.tests.test_shared_replay import PANEL

EXTRA = json.loads((Path(__file__).parent / 'fixtures/semantic/investigate-v8.json').read_bytes())
REPLIES = {**PANEL, **{r['card']['name']: r for r in EXTRA}}
MYSTERIES = 'Ulvenwald Mysteries'
MOLE = 'Graf Mole'
LOOT = 'Pitiless Plunderer'
OVEN = "Witch's Oven"
PEST = 'Pest Infestation'
# Reviewed creation lines, fixed count (None for a conditional quantity)
# and input Event. Inspect receipts only after specifying the desired route.
CLUES = {
    'Follow the Bodies': {2: (1, None)},
    'Serene Sleuth': {1: (1, 'creature-enters-battlefield'), 2: (None, None)},
    'Erdwal Illuminator': {},
    'Piper Wright, Publick Reporter': {1: (None, 'combat-damage-dealt')},
    'Armed with Proof': {1: (2, 'permanent-enters-battlefield')},
    'Sophia, Dogged Detective': {3: (1, 'combat-damage-dealt')},
    'Innocuous Researcher': {1: (None, 'creature-attacks')},
    'Search the Premises': {1: (1, 'creature-attacks')},
    'Ongoing Investigation': {1: (1, 'combat-damage-dealt')},
    'Disorder in the Court': {1: (None, None)},
    'Magnifying Glass': {2: (1, None)},
    'Wavesifter': {2: (2, 'creature-enters-battlefield')},
    'Merchant of Truth': {2: (1, 'permanent-dies')},
    'Confirm Suspicions': {2: (3, None)},
    'Morska, Undersea Sleuth': {2: (1, None)},
    'Lonis, Cryptozoologist': {1: (1, 'creature-enters-battlefield')},
    MYSTERIES: {1: (1, 'permanent-dies')},
    'Tireless Tracker': {1: (1, 'land-enters-battlefield')},
    'Bygone Bishop': {2: (1, 'spell-cast')},
    'Ethereal Investigator': {2: (None, 'creature-enters-battlefield')},
}
INVESTIGATE = {name: sorted(lines) for name, lines in CLUES.items()}
# These commands exist in the source but cannot be credited in these replies.
# One lacks the Investigate trigger, the other lacks an exile payment.
UNRESOLVED = {'Erdwal Illuminator': 2, 'Ongoing Investigation': 2}


def capture(tmp_path, names, edit=None):
    calls = set()

    class Answers(Author):
        def synthesize(self, prompt):
            name = json.loads(prompt.splitlines()[-1])['name']
            assert name not in calls
            calls.add(name)
            row = REPLIES[name]
            verify_v8_prompt(prompt, row)
            reply = deepcopy(row['reply'])
            if edit and name == names[0]:
                edit(reply['instructions'])
            return json.dumps(reply)

    author = Answers()
    cards = [REPLIES[n]['card'] for n in names]
    g = read(tmp_path, cards, author)
    assert g == read(tmp_path, cards, author)
    assert calls == set(names)
    return g


def test_conditional_route_survives_sibling_gap(tmp_path):
    g = capture(tmp_path, ['Serene Sleuth', MOLE])
    assert g.incomplete == (0,)
    assert sorted(a.line for a in g.abilities if not a.holder and a.rule == 'clue') == [1, 2]
    assert all(a.conditions for a in g.abilities if a.position == 0 and a.line == 2 and not a.holder)


def test_missing_cost_blocks_each_dependent_result(tmp_path):
    g = capture(tmp_path, ['Ongoing Investigation', MOLE])
    assert g.incomplete == (0,)
    assert [a.line for a in g.abilities if a.position == 0 and not a.holder] == [1]
    assert any(a.holder and a.output and a.output.event == 'draw-a-card' for a in g.abilities)


def findings(g, name, pos=0):
    """Check reviewed maker/holder actions. Other cards serve as neighbors or have separate tests."""
    failed = []
    cases = []
    if name in INVESTIGATE:
        cases.extend((line, 'clue', qty, 'draw-a-card') for line, (qty, _) in CLUES[name].items())
    if name in (LOOT, 'Big Score', 'Unexpected Windfall'):
        cases.append((1 if name == LOOT else 2, 'treasure', 1 if name == LOOT else 2, 'mana-produced'))
    if name == OVEN:
        cases.extend((1, 'food', count, 'lifegain') for count in (1, 2))
    if name == PEST:
        cases.append((1, None, None, 'lifegain'))
    for line, rule, count, output in cases:
        probes = []
        if name == OVEN:
            probes = [
                Probe(
                    port='sacrifice',
                    want=(value >= 4) == (count == 2),
                    facts={'object': 'body'},
                    objects={'body': {'type_line': 'Creature', 'toughness': str(value)}},
                )
                for value in (3, 4, 5)
            ]
        claim = Obligation(
            id=name,
            why='Printed creation and token-local action',
            line=line,
            match={'rule': rule, 'output': 'token-created'},
            tests=probes,
        )
        claim.match['quantity'] = count
        if rule == 'clue':
            claim.match['trigger'] = CLUES[name][line][1]
        if name == OVEN:
            claim.expect['cost.tap'] = True
        if name == 'Magnifying Glass':
            claim.expect.update({'cost.tap': True, 'cost.mana': '{4}'})
        if name == MYSTERIES:
            claim.expect.update({'trigger.actor': 'you', 'trigger.token': False})
        if name == LOOT:
            claim.match['trigger'] = 'permanent-dies'
        if name in ('Big Score', 'Unexpected Windfall'):
            claim.expect['cost.discard'] = True
        failed.extend(
            verify_token_action(
                g,
                pos,
                claim,
                output=output,
                trigger='permanent-dies' if name == PEST else None,
                payments=()
                if name == PEST
                else ('permanent-sacrificed',)
                if rule == 'clue'
                else ('became-tapped', 'permanent-sacrificed'),
                mana='{2}' if rule in ('clue', 'food') else None,
            )
        )
    return failed


def test_all_investigate_routes(tmp_path):
    assert len(REPLIES) == 46 and len(INVESTIGATE) == 20
    g = capture(tmp_path, list(REPLIES))
    for pos, name in enumerate(REPLIES):
        assert not findings(g, name, pos), name
        if name not in INVESTIGATE:
            continue
        lines = INVESTIGATE[name]
        makers = {a.key: a.line for a in g.abilities if a.position == pos and not a.holder and a.rule == 'clue'}
        assert sorted(makers.values()) == lines, name
        draws = {
            a.payment_id for a in g.abilities if a.holder in makers and a.output and a.output.event == 'draw-a-card'
        }
        paid = [
            p.source
            for p in g.paths
            if p.event == 'permanent-sacrificed' and p.source.holder in makers and p.target.card == MOLE
        ]
        assert sorted(makers[a.holder] for a in paid if a.holder and a.payment_id in draws) == lines, name
        if name in UNRESOLVED:
            assert pos in g.incomplete
            assert not any(
                a.position == pos
                and not a.holder
                and a.line == UNRESOLVED[name]
                and a.output
                and a.output.event == 'token-created'
                for a in g.abilities
            )


def change_listener(ins):
    ins[1]['trigger']['fragment'] = 't:treasure'


@pytest.mark.parametrize(
    ('name', 'edit'),
    [
        (PEST, lambda ins: ins[0]['effects'][1].pop('token_card')),
        (OVEN, lambda ins: ins[0]['effects'].pop()),
        (MYSTERIES, change_listener),
        (LOOT, lambda ins: ins[0]['effects'][0].pop('rule')),
        ('Big Score', lambda ins: ins[0]['effects'][1].pop('rule')),
        (MYSTERIES, lambda ins: ins[0]['effects'][0].pop('rule')),
        ('Big Score', lambda ins: ins[0]['effects'].pop()),
    ],
)
def test_changed_route(tmp_path, name, edit):
    names = [name, LOOT, MOLE] if edit is change_listener else [name]
    ok = capture(tmp_path / 'actual', names)
    bad = capture(tmp_path / 'mutated', names, edit)
    assert not findings(ok, name)
    if edit is change_listener:

        def sources(g):
            return {p.source.card for p in g.paths if p.event == 'permanent-sacrificed' and p.target.position == 0}

        assert len(ok.paths) == len(bad.paths) == 2
        assert sources(ok) == {MYSTERIES}
        assert sources(bad) == {LOOT}
    else:
        assert findings(bad, name)
    reordered = capture(tmp_path / 'reordered', names, lambda ins: ins[0]['effects'].reverse())
    assert not findings(reordered, name)


def test_identical_topology_wrong_threshold(tmp_path):
    def move_boundary(ins):
        ins[0]['effects'][1]['sacrifice_filter'] = 'tou>=5'

    graphs = [capture(tmp_path / str(i), [OVEN], edit) for i, edit in enumerate((None, move_boundary))]
    assert [a.key for a in graphs[0].abilities] == [a.key for a in graphs[1].abilities]
    assert graphs[0].paths == graphs[1].paths
    assert not findings(graphs[0], OVEN)
    assert findings(graphs[1], OVEN)


@pytest.mark.parametrize(
    'edit',
    [
        lambda ins: ins[1].pop('kind'),
        lambda ins: ins[1]['cost'].update(exile_self_from_hand=True),
        lambda ins: ins[1].pop('conditions'),
    ],
)
def test_incomplete_price_never_pays_for_life(tmp_path, edit):
    g = capture(tmp_path, ['Ongoing Investigation', 'Ajani, Strength of the Pride'], edit)
    assert not any(a.position == 0 and a.line == 2 and not a.holder for a in g.abilities)
    assert not any(p.source.position == 0 and p.event == 'lifegain' for p in g.paths)


def test_missing_rule_does_not_turn_a_listener_into_a_free_token(tmp_path):
    g = capture(
        tmp_path, ['Erdwal Illuminator', 'Sophia, Dogged Detective', MOLE], lambda ins: ins[0]['effects'][0].pop('rule')
    )
    assert 0 in g.incomplete
    assert not any(a.position == 0 and a.output and a.output.event == 'token-created' for a in g.abilities)
    assert not any(p.support and p.support.position == 0 for p in g.paths)


def test_schedule_alone_does_not_establish_a_free_result(tmp_path):

    phased = deepcopy(REPLIES['Serene Sleuth']['reply']['instructions'][1])
    phased.update(line=1, conditions=['At the beginning of your upkeep'])
    phased['effects'][0].update(conditions=[], quantity=1)

    class Partial(Author):
        def synthesize(self, prompt):
            return json.dumps({'instructions': [phased], 'unsupported': [1]})

    c = card('Upkeep', 'Enchantment', 'At the beginning of your upkeep, you may pay {2}. If you do, investigate.')
    g = read(tmp_path, [c], Partial())
    assert g.incomplete == (0,)
    assert not g.tokens


@pytest.mark.parametrize(
    ('name', 'edit'),
    [
        ('Serene Sleuth', lambda ins: ins[1]['effects'][0].update(conditions=[], quantity=1)),
        ('Magnifying Glass', lambda ins: ins[1]['cost'].pop('tap')),
        ('Wavesifter', lambda ins: ins[0]['effects'][0].update(quantity=1)),
        (MYSTERIES, lambda ins: ins[0].update(kind='spell', trigger=None)),
        ('Big Score', lambda ins: ins[0]['effects'][1].update(quantity=1)),
        (PEST, lambda ins: ins[0]['effects'][1]['token_card']['instructions'][0]['trigger'].update(subject='other')),
        (OVEN, lambda ins: ins[0]['cost'].pop('tap')),
    ],
)
def test_maker_and_holder_requirements(tmp_path, name, edit):
    assert not findings(capture(tmp_path / 'original', [name]), name)
    assert findings(capture(tmp_path / 'mutation', [name], edit), name)


def test_payment_does_not_count_as_its_own_result(tmp_path):
    g = capture(tmp_path, [MYSTERIES])
    claim = Obligation(id='clue', line=1, why='Clue', match={'rule': 'clue'})
    assert verify_token_action(
        g, 0, claim, output='permanent-sacrificed', payments=('permanent-sacrificed',), mana='{2}'
    )


@pytest.mark.parametrize(
    ('kind', 'passes'), [('owner', True), ('selected', False), ('extra', False), ('split', False), ('reverse', False)]
)
def test_one_holder_must_supply_the_whole_action(tmp_path, kind, passes):

    text = '{2}, {T}, Sacrifice this token: Draw a card.'
    src = card(
        'Split',
        'Artifact',
        'Sacrifice a creature: If its toughness was 4 or greater, create a Shard artifact token. '
        f'If its toughness was 2, create a Shard artifact token with "{text}"',
    )
    large = {
        'output': end('token-created', 'created', token_type='Artifact — Shard'),
        'quantity': 1,
        'relation': 'independent',
        'sacrifice_filter': 'tou>=4',
    }
    cost = {'mana': '{2}', 'tap': True, 'sacrifice_self': True}
    if kind == 'selected':
        cost = {'mana': '{2}', 'tap_permanent': 't:creature', 'sacrifice': 't:creature'}
    if kind == 'extra':
        cost['remove_counter'] = 'charge'
    act = action(end('draw-a-card', 'player'), cost=cost, kind='activated', targets=False, moves_library=True)
    small = dict(large, sacrifice_filter='tou=2', token_card={'lines': [text], 'instructions': [act]})
    effects = [small, large] if kind == 'reverse' else [large, small]
    ins = {'line': 1, 'kind': 'activated', 'cost': {'sacrifice': 't:creature'}, 'effects': effects}
    g = read(tmp_path, [src], Author(Split=[ins]))
    probe = Probe(
        port='sacrifice',
        want=True,
        facts={'object': 'b'},
        objects={'b': {'type_line': 'Creature', 'toughness': '4' if kind in ('split', 'reverse') else '2'}},
    )
    claim = Obligation(
        id='shard', why='One maker supplies a paid draw', line=1, match={'output': 'token-created'}, tests=[probe]
    )
    issues = verify_token_action(
        g, 0, claim, output='draw-a-card', payments=('became-tapped', 'permanent-sacrificed'), mana='{2}'
    )
    assert (not issues) == passes


def test_independent_listener_does_not_borrow_activation_cost(tmp_path):

    src = card('Store', 'Artifact', '{T}: Add {U}. When you spend this mana to cast a spell, draw a card.')
    trigger = end('spell-cast', 'other', 't:instant')

    class Partial(Author):
        def synthesize(self, prompt):
            return json.dumps(
                {
                    'instructions': [
                        action(
                            end('draw-a-card', 'player'),
                            trigger=trigger,
                            conditions=['Only when spending the mana produced here.'],
                        )
                    ],
                    'unsupported': [1],
                }
            )

    g = read(tmp_path, [src], Partial())
    assert g.incomplete == (0,)
    assert [a.trigger.event for a in g.abilities if a.trigger] == ['spell-cast']


def test_partial_activation_keeps_corresponding_sacrifice(tmp_path):

    src = card('Dunes', 'Land', '{1}{G}{G}, {T}, Sacrifice a Desert: Draw a card. Then goad target creature.')

    class Partial(Author):
        def synthesize(self, prompt):
            ins = action(
                end('draw-a-card', 'player'),
                kind='activated',
                targets=True,
                moves_library=True,
                cost={'mana': '{1}{G}{G}', 'tap': True, 'sacrifice': 't:desert'},
            )
            return json.dumps({'instructions': [ins], 'unsupported': [1]})

    g = read(tmp_path, [src], Partial())
    assert g.incomplete == (0,)
    assert {a.output.event for a in g.abilities if a.output and a.payment_id} == {
        'draw-a-card',
        'became-tapped',
        'permanent-sacrificed',
    }


def test_partial_bullet_can_use_the_supported_header_payment(tmp_path):
    g = capture(tmp_path, ['Ransom Note'])
    assert g.incomplete == (0,)
    paid = {a.payment_id for a in g.abilities if a.output and a.output.event == 'permanent-sacrificed'}
    assert len(paid) == 1 and None not in paid
    modes = {a.line: a.output.event for a in g.abilities if a.output and a.payment_id in paid and a.ability_line == 2}
    assert modes == {3: 'creature-enters-battlefield', 5: 'draw-a-card'}
