"""Exercise attachment and ongoing restrictions through printed ability excerpts."""

import pytest

from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read

ATTACHED = [{'bind': {'attached_to': '$object'}}]
EQUIPMENT = {'slot': 'attachment', 'fragment': 't:equipment'}
GEAR = 'Artifact — Equipment'
KILO = card(
    'Kilo, Apogee Mind', 'Legendary Artifact Creature — Robot Artificer', 'Whenever Kilo becomes tapped, proliferate.'
)
GROW = action(end('proliferate', 'player'), trigger=end('became-tapped', 'self'))
BEAR = card('Runeclaw Bear', 'Creature — Bear')


def enchanted_creature(event, mana, line=2):
    output = end(event, 'deck', 't:creature', 'either', guards=ATTACHED)
    return action(output, line=line, kind='activated', cost={'mana': mana})


def draw_on(trigger, line=1):
    return action(end('draw-a-card', 'player'), kind='triggered', trigger=trigger, line=line)


def test_freed_taps_the_same_creature_that_proliferates(tmp_path):
    freed = card(
        'Freed from the Real',
        'Enchantment — Aura',
        'Enchant creature\n{U}: Tap enchanted creature.\n{U}: Untap enchanted creature.',
    )
    instructions = [
        keyword('enchant', 'Enchant creature'),
        enchanted_creature('became-tapped', '{U}'),
        enchanted_creature('untap', '{U}', 3),
    ]
    graph = read(tmp_path, [freed, BEAR, KILO], Author(**{freed['name']: instructions, KILO['name']: [GROW]}))
    assert not graph.incomplete
    (tap,) = graph.paths
    assert (tap.event, tap.source.position, tap.source.line) == ('became-tapped', 0, 2)
    assert tap.position == tap.target.position == 2
    assert tap.target.output and tap.target.output.event == 'proliferate'
    assert [(a.position, a.line, a.property_name) for a in tap.attachment_routes] == [(0, 1, 'enchant')]
    assert not graph.unresolved
    (reuse,) = [e for e in graph.enablements if e.kind == 'untap-reuse']
    assert (reuse.source.position, reuse.source.line, reuse.target) == (0, 3, tap.source)
    assert (reuse.tap_role, reuse.position, reuse.tap_path) == ('effect', 2, tap)


@pytest.mark.parametrize('missing', [None, 'Burden of Guilt', 'Spirit Shackle'])
def test_both_auras_need_their_own_enchant_evidence(tmp_path, missing):
    """A tap can trigger a second Aura on that creature. Neither Aura supplies the other's restriction."""
    burden = card(
        'Burden of Guilt', 'Enchantment — Aura', 'Enchant creature\n{1}: Tap enchanted creature.', colors=['W']
    )
    shackle = card(
        'Spirit Shackle',
        'Enchantment — Aura',
        'Enchant creature\nWhenever enchanted creature becomes tapped, put a -0/-2 counter on it.',
        colors=['B'],
    )
    # Protection excludes one Aura on each Knight, even if the other Aura lacks evidence.
    black = card('Black Knight', 'Creature — Human Knight', 'Protection from white')
    white = card('White Knight', 'Creature — Human Knight', 'Protection from black')
    tapped = end('became-tapped', 'any', 't:creature', 'either', guards=ATTACHED)
    counter = action(end('counter-placed', 'deck', 't:creature', 'either'), line=2, trigger=tapped)
    counter['effects'][0]['relation'] = 'same'
    instructions = {
        burden['name']: [keyword('enchant', 'Enchant creature'), enchanted_creature('became-tapped', '{1}')],
        shackle['name']: [keyword('enchant', 'Enchant creature'), counter],
        black['name']: [keyword('protection', 'Protection from white')],
        white['name']: [keyword('protection', 'Protection from black')],
    }
    if missing:
        del instructions[missing][0]
    graph = read(tmp_path, [burden, shackle, BEAR, black, white], Author(**instructions))
    expected = [('became-tapped', 0, 2, 1)]
    admitted = [(p.event, p.source.position, p.position, p.target.position) for p in graph.paths]
    unresolved = [(p.event, p.source.position, p.position, p.target.position) for p in graph.unresolved]
    assert (admitted, unresolved) == (([], expected) if missing else (expected, []))


def test_only_the_blade_that_attaches_taps_its_recipient(tmp_path):
    blade = card(
        'Enormous Energy Blade',
        'Artifact — Equipment',
        'Whenever this Equipment becomes attached to a creature, tap that creature.\nEquip {2}',
    )
    guard = {'slot': 'attachment', 'fragment': 't:equipment', 'bind': {'attachment': '$listener'}}
    attached = end('permanent-attached', 'any', 't:creature', 'either', guards=[guard])
    tap = action(end('became-tapped', 'deck', 't:creature', 'either'), trigger=attached)
    tap['effects'][0]['relation'] = 'same'
    author = Author(**{blade['name']: [tap, keyword('equip', 'Equip {2}', 2)], KILO['name']: [GROW]})
    graph = read(tmp_path, [blade, blade, BEAR, KILO], author)
    assert not graph.incomplete
    paths = [p for p in graph.paths if p.event == 'permanent-attached']
    assert sorted((p.source.position, p.position) for p in paths) == [(0, 2), (0, 3), (1, 2), (1, 3)]
    assert not graph.unresolved
    for path in paths:
        assert path.target.position == path.source.position
        assert path.source.keyword_rule == 'equip'
        assert [p.target.position for p in graph.downstream(path)] == ([3] if path.position == 3 else [])


def test_aura_listeners_check_both_ends_of_the_attachment(tmp_path):
    bramble = card(
        'Bramble Elemental',
        'Creature — Elemental',
        'Whenever an Aura becomes attached to this creature, create two 1/1 green Saproling creature tokens.',
    )
    siona = card(
        'Siona, Captain of the Pyleas',
        'Legendary Creature — Human Soldier',
        'Whenever an Aura you control becomes attached to a creature you control, '
        'create a 1/1 white Human Soldier creature token.',
    )
    aura = {'slot': 'attachment', 'fragment': 't:aura'}
    own = {**aura, 'bind': {'attachment_controller': 'you'}}
    creature = {'slot': 'recipient', 'fragment': 't:creature', 'bind': {'recipient': '$object'}}
    token = end('token-created', 'created', token_power=1, token_toughness=1)
    saproling = {**token, 'token_type': 'Creature — Saproling', 'token_colors': ['G']}
    soldier = {**token, 'token_type': 'Creature — Human Soldier', 'token_colors': ['W']}
    sprout = action(saproling, trigger=end('permanent-attached', 'self', guards=[aura]))
    sprout['effects'][0]['quantity'] = 2
    recruit = action(soldier, trigger=end('permanent-attached', 'any', guards=[own, creature]))
    cards = [
        card('Rancor', 'Enchantment — Aura', 'Enchant creature'),
        card('Hardlight Containment', 'Enchantment — Aura', 'Enchant artifact you control'),
        card('Shuko', 'Artifact — Equipment', 'Equip {0}'),
        bramble,
        siona,
        KILO,
    ]
    author = Author(
        **{
            'Rancor': [keyword('enchant', 'Enchant creature')],
            'Hardlight Containment': [keyword('enchant', 'Enchant artifact you control')],
            'Shuko': [keyword('equip', 'Equip {0}')],
            bramble['name']: [sprout],
            siona['name']: [recruit],
            KILO['name']: [GROW],
        }
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    paths = [p for p in graph.paths if p.event == 'permanent-attached']
    assert sorted((p.source.card, p.subject, p.target.card) for p in paths) == [
        ('Hardlight Containment', KILO['name'], siona['name']),
        ('Rancor', bramble['name'], bramble['name']),
        ('Rancor', bramble['name'], siona['name']),
        ('Rancor', soldier['token_type'], siona['name']),
        ('Rancor', saproling['token_type'], siona['name']),
        ('Rancor', KILO['name'], siona['name']),
        ('Rancor', siona['name'], siona['name']),
    ]
    assert not graph.unresolved


@pytest.mark.parametrize('controller', ['you', 'opponent'])
def test_generated_equip_uses_maker_frame(tmp_path, controller):
    verb = 'Create' if controller == 'you' else 'Target opponent creates'
    maker = card('Maker', 'Sorcery', f'{verb} an Equipment artifact token with "Equip {{1}}".')
    create = action(end('token-created', 'created', actor=controller, token_type=GEAR), kind='spell')
    create['effects'][0]['token_card'] = {'lines': ['Equip {1}'], 'instructions': [keyword('equip', 'Equip {1}')]}
    cards = [maker, BEAR]
    listeners = {}
    for side, clause in [('you', 'you control'), ('opponent', 'an opponent controls')]:
        text = f'Whenever an Equipment {clause} becomes attached to a creature, draw a card.'
        cards.append(card(side, 'Enchantment', text))
        guard = {**EQUIPMENT, 'bind': {'attachment_controller': side}}
        listeners[side] = [draw_on(end('permanent-attached', 'any', 't:creature', 'either', guards=[guard]))]
    graph = read(tmp_path, cards, Author(Maker=[create], **listeners))
    assert not graph.incomplete and not graph.unresolved
    (path,) = graph.paths
    (token,) = graph.tokens
    assert path.source.payment_id and path.source.payment_id[0] == path.source.holder == token.maker
    assert path.linked and path.linked.object_id == path.source.object_id
    assert (path.producer.actor, path.linked.controller, path.target.card) == (controller, controller, controller)


def test_equip_generated_selection_token(tmp_path):
    maker = card('Maker', 'Sorcery', 'Create a 1/1 white Soldier creature token.')
    gear = card('Sword', GEAR, 'Equip {2}')
    watch = card(
        'Watch', 'Enchantment', 'Whenever an Equipment becomes attached to a creature token you control, draw a card.'
    )
    token = end(
        'token-created',
        'created',
        token_type='Creature — Soldier',
        token_power=1,
        token_toughness=1,
        token_colors=['W'],
    )
    need = end('permanent-attached', 'any', 't:creature', token=True, guards=[EQUIPMENT])
    author = Author(Maker=[action(token, kind='spell')], Sword=[keyword('equip', 'Equip {2}')], Watch=[draw_on(need)])
    graph = read(tmp_path, [maker, gear, watch, BEAR], author)
    assert not graph.incomplete and not graph.unresolved
    (route,) = graph.tokens
    assert [(p.source.keyword_rule, p.participant) for p in graph.paths] == [('equip', ('token', route.maker))]


def test_shroud_blocks_targeted_equip(tmp_path):
    text = 'Whenever an Equipment becomes attached to this creature, draw a card.'
    gear = card('Gear', GEAR, 'Equip {1}')
    hidden = card('Hidden', 'Creature', f'Shroud\n{text}')
    open_body = card('Open', 'Creature', text)
    need = end('permanent-attached', 'self', guards=[EQUIPMENT])
    author = Author(
        Gear=[keyword('equip', 'Equip {1}')],
        Hidden=[keyword('shroud', 'Shroud'), draw_on(need, 2)],
        Open=[draw_on(need)],
    )
    graph = read(tmp_path, [gear, hidden, open_body], author)
    assert not graph.incomplete and graph.with_property('shroud', 1)
    assert [(p.subject, p.target.card) for p in graph.paths] == [('Open', 'Open')]
    assert not graph.unresolved


@pytest.mark.parametrize('side', ['you', 'opponent'])
def test_opposing_aura_cannot_be_moved_to_my_body(tmp_path, side):
    clause = 'you control' if side == 'you' else 'an opponent controls'
    move = card('Mover', 'Instant', f'Attach target Aura an opponent controls to target creature {clause}.')
    aura = card('Aura', 'Enchantment — Aura', 'Enchant creature you control')
    watch = card(
        'Watch', 'Enchantment', 'Whenever an Aura an opponent controls becomes attached to a creature, draw a card.'
    )
    guard = {'slot': 'attachment', 'fragment': 't:aura', 'bind': {'attachment_controller': 'opponent'}}
    out = end('permanent-attached', 'deck', 't:creature', side, guards=[guard])
    need = end('permanent-attached', 'any', 't:creature', 'either', guards=[guard])
    author = Author(
        Mover=[action(out, kind='spell')],
        Aura=[keyword('enchant', 'Enchant creature you control')],
        Watch=[draw_on(need)],
    )
    graph = read(tmp_path, [move, aura, BEAR, watch], author)
    assert not graph.incomplete
    # Two opponent roles can refer to the same player, but the roles alone cannot prove it.
    candidates = [(p.source.card, p.subject) for p in graph.paths + graph.unresolved]
    assert candidates == ([('Mover', BEAR['name'])] if side == 'opponent' else [])


@pytest.mark.parametrize('move', [False, True])
def test_third_party_can_supply_an_ongoing_equipment(tmp_path, move):
    """Only the Equip activation requires a legendary creature here."""
    gear = card('Sword', GEAR, 'Equip legendary creature {2}\nWhenever equipped creature becomes tapped, draw a card.')
    body = card('Body', 'Creature', '{T}: You gain 1 life.')
    mover = card('Mover', 'Instant', 'Attach target Equipment to target creature you control.')
    watch = card(
        'Watch', 'Enchantment', 'Whenever an Equipment becomes attached to a creature you control, draw a card.'
    )
    out = end('permanent-attached', 'deck', 't:creature', guards=[EQUIPMENT])
    tapped = end('became-tapped', 'any', 't:creature', 'either', guards=ATTACHED)
    author = Author(
        Sword=[keyword('equip', 'Equip legendary creature {2}'), draw_on(tapped, 2)],
        Mover=[action(out, kind='spell')],
        Body=[action(end('lifegain', 'player'), kind='activated', cost={'tap': True})],
        Watch=[draw_on({**out, 'subject': 'any'})],
    )
    graph = read(tmp_path, [gear, body, watch] + ([mover] if move else []), author)
    assert not graph.incomplete and not graph.unresolved
    paths = sorted((p.event, p.source.card, p.target.card) for p in graph.paths)
    assert paths == ([('became-tapped', 'Body', 'Sword'), ('permanent-attached', 'Mover', 'Watch')] if move else [])


def targeted_move(gear_guard):
    gear = end('became-target', 'deck', 't:equipment', origin='battlefield', guards=[{'bind': gear_guard}])
    body = end(
        'became-target', 'deck', 't:creature', origin='battlefield', guards=[{'bind': {'object_controller': 'you'}}]
    )
    attach = end('permanent-attached', 'deck', 't:creature', guards=[EQUIPMENT])
    move = action(gear, kind='spell', targets=True)
    move['effects'].extend([{'output': body}, {'output': attach}])
    return move


@pytest.mark.parametrize('selected', [1, 2])
def test_move_checks_the_targeted_equipment_at_its_own_listener(tmp_path, selected):
    mover = card('Mover', 'Instant', 'Attach target Equipment to target creature you control.')
    gear = card('Blade', GEAR, 'Whenever this Equipment becomes attached to a creature, draw a card.')
    guard = {**EQUIPMENT, 'bind': {'attachment': '$listener'}}
    listen = draw_on(end('permanent-attached', 'any', 't:creature', 'either', guards=[guard]))
    author = Author(Mover=[targeted_move({'object': str(selected)})], Blade=[listen])
    graph = read(tmp_path, [mover, gear, gear, BEAR], author)
    assert not graph.incomplete and not graph.unresolved
    assert [(p.position, p.target.position) for p in graph.paths] == [(3, selected)]


@pytest.mark.parametrize(
    'colors,selected,expected',
    [(['U'], '0', False), (['R'], '0', True), (None, '0', None), (None, '3', False)],
)
def test_targeted_move_must_reach_the_tapper_before_supplying_equipment(tmp_path, colors, selected, expected):
    gear = card(
        'Sword',
        GEAR,
        'Equip legendary creature {2}\nWhenever equipped creature becomes tapped, draw a card.',
        colors=[],
    )
    body = card('Body', 'Creature', 'Protection from blue\n{T}: You gain 1 life.')
    mover = card(
        'Mover', 'Instant', 'Attach target Equipment you control to target creature you control.', colors=colors
    )
    tapped = end('became-tapped', 'any', 't:creature', 'either', guards=ATTACHED)
    author = Author(
        Sword=[keyword('equip', 'Equip legendary creature {2}'), draw_on(tapped, 2)],
        Mover=[targeted_move({'object_controller': 'you', 'object': selected})],
        Body=[
            keyword('protection', 'Protection from blue'),
            action(end('lifegain', 'player'), line=2, kind='activated', cost={'tap': True}),
        ],
    )
    graph = read(tmp_path, [gear, body, mover, card('Other', GEAR)], author)
    assert not graph.incomplete
    assert [(p.event, p.target.card) for p in graph.paths] == ([('became-tapped', 'Sword')] if expected else [])
    assert [(p.event, p.target.card) for p in graph.unresolved] == (
        [('became-tapped', 'Sword')] if expected is None else []
    )


def test_one_aura_one_recipient(tmp_path):
    aura = card(
        'Aura',
        'Enchantment — Aura',
        'Enchant creature\n{T}: Enchanted creature deals 1 damage to another target creature.\n'
        'Whenever enchanted creature is dealt damage, draw a card.',
    )
    dealer = {
        'slot': 'dealer',
        'fragment': 't:creature',
        'bind': {'attached_to': '$dealer', 'object': {'ne': '$dealer'}},
    }
    hit = end('damage-dealt', 'deck', 't:creature', 'either', guards=[dealer], amount=1)
    watch = end('damage-dealt', 'any', 't:creature', 'either', guards=ATTACHED)
    elf = card('Elf', 'Creature — Elf', 'Whenever this creature is dealt damage, draw a card.')
    author = Author(
        Elf=[draw_on(end('damage-dealt', 'self'))],
        Aura=[
            keyword('enchant', 'Enchant creature'),
            action(hit, line=2, kind='activated', cost={'tap': True}),
            draw_on(watch, 3),
        ],
    )
    graph = read(tmp_path, [aura, BEAR, elf], author)
    assert not graph.incomplete and not graph.unresolved
    # The Bear can damage the Elf. The same Aura cannot enchant both participants.
    assert [(p.subject, p.target.card) for p in graph.paths] == [('Elf', 'Elf')]
