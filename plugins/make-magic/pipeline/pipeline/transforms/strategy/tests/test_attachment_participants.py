"""A condition on a second object must have an independent supplier."""

import pytest

from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def test_enchanted_dealer_is_neither_the_spell_nor_the_victim(tmp_path):
    cards = [
        card(
            'Ignition',
            'Sorcery',
            'Target creature you control deals damage equal to its power to each other creature and each opponent.',
        ),
        card(
            'Link',
            'Enchantment — Aura',
            'Enchant creature\nWhenever enchanted creature deals damage, you gain that much life.',
        ),
        card('First', 'Creature'),
        card('Second', 'Creature'),
        card('Bolt', 'Instant', 'This spell deals 3 damage to target creature.'),
    ]

    def hit(subject, actor, fragment, **bindings):
        guard = {'slot': 'dealer', 'fragment': 't:creature', 'bind': {'dealer_controller': 'you', **bindings}}
        return end('damage-dealt', subject, fragment, actor, guards=[guard])

    cast = action(hit('deck', 'either', 't:creature', object={'ne': '$dealer'}), kind='spell')
    cast['effects'].append({'output': hit('player', 'opponent', '')})
    listener = end(
        'damage-dealt',
        'any',
        '',
        'either',
        guards=[{'slot': 'dealer', 'fragment': 't:creature', 'bind': {'attached_to': '$dealer'}}],
    )
    g = read(
        tmp_path,
        cards,
        Author(
            Ignition=[cast],
            Link=[
                keyword('enchant', 'Enchant creature'),
                action(end('lifegain', 'player'), line=2, kind='triggered', trigger=listener),
            ],
            Bolt=[action(end('damage-dealt', 'deck', 't:creature', 'either'), kind='spell')],
        ),
    )
    assert not g.incomplete
    # Neither an unrelated creature nor the receiving creature can fill in for an unrecorded dealer.
    assert not any(p.source.card == 'Bolt' for p in g.paths)
    assert any(p.source.card == 'Bolt' for p in g.unresolved)
    paths = [p for p in g.paths if p.target.card == 'Link']
    assert len(paths) == 4
    assert {(p.subject, p.linked.card) for p in paths if p.linked and p.linked.role == 'dealer'} == {
        ('First', 'Second'),
        ('Second', 'First'),
        ('opponent', 'First'),
        ('opponent', 'Second'),
    }
    assert all(any(p.linked and p.linked.card in c for c in p.conditions) for p in paths)


def test_move_equipment_binds_the_selected_item_and_cannot_invent_one(tmp_path):
    cards = [
        card('Move', 'Instant', 'Attach target Equipment to target creature.'),
        card('Sword', 'Artifact — Equipment'),
        card('Other', 'Artifact — Equipment'),
        card('Body', 'Creature'),
        card('Listener', 'Creature', 'Whenever an Equipment becomes attached to this creature, draw a card.'),
        card('Unknown', 'Instant', 'Attach target Equipment to target creature.'),
    ]
    move = end('permanent-attached', 'deck', 't:creature', 'either')
    listener = end('permanent-attached', 'self', '', 'you', guards=[{'slot': 'attachment', 'fragment': 't:equipment'}])
    author = Author(
        Move=[action({**move, 'guards': [{'slot': 'attachment', 'fragment': 't:equipment'}]}, kind='spell')],
        Unknown=[action(move, kind='spell')],
        Listener=[action(end('draw-a-card', 'player'), kind='triggered', trigger=listener)],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    assert [(p.source.card, p.subject, p.linked.card if p.linked else None) for p in g.paths] == [
        ('Move', 'Listener', 'Sword'),
        ('Move', 'Listener', 'Other'),
    ]
    assert [p.source.card for p in g.unresolved] == ['Unknown']
    empty = read(tmp_path, [cards[i] for i in (0, 3, 4)], author)
    assert not empty.paths


def test_author_gets_the_role_contract_as_part_of_one_extraction():
    from pipeline.transforms.strategy.card_extraction import card_input, extraction_prompt

    text = extraction_prompt(card_input(card('Move', 'Instant', 'Attach target Equipment to target creature.')))
    assert all(
        marker in text
        for marker in (
            '"slot":"attachment"',
            '"attachment":"$source"',
            '"attachment":"$listener"',
            '"attached_to":"$object"',
            '"attached_to":"$dealer"',
            '"dealer":"$source"',
        )
    )


def test_one_creature_cannot_have_two_controllers_for_the_same_damage(tmp_path):
    cards = [
        card(
            'Rebuke',
            'Sorcery',
            'Target creature you control deals damage equal to its power to target creature an opponent controls.',
        ),
        card(
            'Own',
            'Sorcery',
            'Target creature you control deals damage equal to its power to target creature you control.',
        ),
        card(
            'Link',
            'Enchantment — Aura',
            'Enchant creature\nWhenever enchanted creature deals damage, you gain that much life.',
        ),
        card('First', 'Creature'),
        card('Second', 'Creature'),
    ]

    def deal(controller):
        dealer = {'slot': 'dealer', 'fragment': 't:creature', 'bind': {'dealer_controller': 'you'}}
        return action(end('damage-dealt', 'deck', 't:creature', controller, guards=[dealer]), kind='spell')

    trigger = end('damage-dealt', 'any', '', 'either', guards=[{'bind': {'attached_to': '$dealer'}}])
    g = read(
        tmp_path,
        cards,
        Author(
            Rebuke=[deal('opponent')],
            Own=[deal('you')],
            Link=[keyword('enchant', 'Enchant creature'), action(end('lifegain', 'player'), line=2, trigger=trigger)],
        ),
    )
    assert not g.incomplete

    def choices(name):
        return {(p.linked.card, p.subject) for p in g.paths if p.source.card == name and p.linked}

    cross = {('First', 'Second'), ('Second', 'First')}
    assert choices('Rebuke') == cross
    assert choices('Own') == cross | {('First', 'First'), ('Second', 'Second')}


@pytest.mark.parametrize('explicit', [False, True])
def test_equal_guard_spelling(tmp_path, explicit):
    aura = card('Aura', 'Enchantment — Aura', 'Enchant creature\n{U}: Tap enchanted creature.')
    body = card('Body', 'Creature', 'Whenever this creature becomes tapped, draw a card.')
    role = {'eq': '$object'} if explicit else '$object'
    tap = end('became-tapped', 'deck', 't:creature', 'either', guards=[{'bind': {'attached_to': role}}])
    g = read(
        tmp_path,
        [aura, body],
        Author(
            Aura=[keyword('enchant', 'Enchant creature'), action(tap, line=2, kind='activated', cost={'mana': '{U}'})],
            Body=[action(end('draw-a-card', 'player'), kind='triggered', trigger=end('became-tapped', 'self'))],
        ),
    )
    assert not g.incomplete
    assert [p.position for p in g.paths] == [1]


def test_infect_checks_dealer(tmp_path):
    source = card('Source', 'Creature', 'Infect\n{T}: Target Elf you control deals 1 damage to target opponent.')
    elf = card('Elf', 'Creature — Elf')
    infectious = card('Toxic', 'Creature — Elf', 'Infect')
    dealer = {'slot': 'dealer', 'fragment': 't:creature t:elf', 'bind': {'dealer_controller': 'you'}}
    hit = end('damage-dealt', 'player', '', 'opponent', guards=[dealer], amount=1)
    g = read(
        tmp_path,
        [source, elf, infectious],
        Author(
            Source=[keyword('infect', 'Infect'), action(hit, line=2, kind='activated', cost={'tap': True})],
            Toxic=[keyword('infect', 'Infect')],
        ),
    )
    assert not g.incomplete
    assert {(p.linked.card, p.target.card) for p in g.paths if p.linked and p.target.keyword_rule == 'infect'} == {
        ('Toxic', 'Toxic')
    }


def test_followup_on_equipment_is_not_on_recipient(tmp_path):
    carrier = card(
        'Carrier', 'Creature', 'Whenever an Equipment becomes attached to this creature, untap that Equipment.'
    )
    watch = card('Watch', 'Enchantment', 'Whenever an artifact becomes untapped, draw a card.')
    need = end('permanent-attached', 'self', guards=[{'slot': 'attachment', 'fragment': 't:equipment'}])
    reset = end('untap', 'deck', 't:equipment', 'either', guards=[{'bind': {'object': '$attachment'}}])
    untapped = end('untap', 'any', 't:artifact', 'either')
    gear = [card(name, 'Artifact — Equipment', 'Equip {1}') for name in ['A', 'B']]
    g = read(
        tmp_path,
        [carrier, watch, *gear],
        Author(
            A=[keyword('equip', 'Equip {1}')],
            B=[keyword('equip', 'Equip {1}')],
            Carrier=[action(reset, trigger=need, kind='triggered')],
            Watch=[action(end('draw-a-card', 'player'), trigger=untapped, kind='triggered')],
        ),
    )
    assert not g.incomplete
    first = [p for p in g.paths if p.target.card == 'Carrier']
    assert len(first) == 2
    assert {(p.linked.card, q.subject) for p in first if p.linked for q in g.downstream(p)} == {('A', 'A'), ('B', 'B')}


@pytest.mark.parametrize('omit', [False, True])
def test_two_enchant_restrictions_one_missing(tmp_path, omit):
    aura = card('Aura', 'Enchantment — Aura', 'Enchant creature\nEnchant artifact you control')
    body = card('Body', 'Creature', 'Whenever an Aura becomes attached to this creature, draw a card.')
    need = end('permanent-attached', 'self', guards=[{'slot': 'attachment', 'fragment': 't:aura'}])
    clauses = [keyword('enchant', 'Enchant creature'), keyword('enchant', 'Enchant artifact you control', 2)]
    g = read(
        tmp_path,
        [aura, body],
        Author(Aura=clauses[:1] if omit else clauses, Body=[action(end('draw-a-card', 'player'), trigger=need)]),
    )
    assert g.incomplete == ((0,) if omit else ())
    assert not g.paths


def test_dealer_controlled_by_the_damaged_player_follows_that_player(tmp_path):
    caster = card('Caster', 'Instant', 'Target creature deals 1 damage to its controller.')
    body = card('Body', 'Creature')
    watcher = card('Watcher', 'Enchantment', 'Whenever a creature deals damage to you, draw a card.')
    cause = {'slot': 'dealer', 'fragment': 't:creature', 'bind': {'dealer_controller': '$actor'}}
    hit = end('damage-dealt', 'player', '', 'either', guards=[cause])
    need = end('damage-dealt', 'player', guards=[{'slot': 'dealer', 'fragment': 't:creature'}])
    graph = read(
        tmp_path,
        [caster, body, watcher],
        Author(Caster=[action(hit, kind='spell')], Watcher=[action(end('draw-a-card', 'player'), trigger=need)]),
    )
    (path,) = graph.paths
    assert path.linked and (path.linked.card, path.linked.controller) == ('Body', 'you')
    assert not graph.unresolved


@pytest.mark.parametrize('recipient', [False, True])
def test_aura_return_requires_evidence_of_its_own_recipient(tmp_path, recipient):
    """Two co-occurring results cannot by themselves identify which Aura attached."""
    cards = [
        card('Return', 'Sorcery', 'Return target Aura card from exile to the battlefield attached to target creature.'),
        card('Curse', 'Enchantment — Aura', 'Enchant player'),
        card('Blessing', 'Enchantment — Aura', 'Enchant creature'),
        card('Body', 'Creature'),
        card('Watch', 'Enchantment', 'Whenever an enchantment you control enters, draw a card.'),
    ]
    guards = [{'slot': 'recipient', 'fragment': 't:creature'}] if recipient else []
    enter = end('permanent-enters-battlefield', 'deck', 't:aura', 'either', origin='exile', guards=guards)
    move = end('permanent-attached', 'deck', 't:creature', 'either')
    cast = action(enter, kind='spell')
    cast['effects'].append({'output': move})
    listen = end('permanent-enters-battlefield', 'any', 't:enchantment')
    g = read(
        tmp_path,
        cards,
        Author(
            Return=[cast],
            Curse=[keyword('enchant', 'Enchant player')],
            Blessing=[keyword('enchant', 'Enchant creature')],
            Watch=[action(end('draw-a-card', 'player'), trigger=listen)],
        ),
    )
    assert not g.incomplete
    # Both Auras can enter normally. Only one can take the specified route.
    assert {p.source.card for p in g.paths if not p.source.line} == {'Curse', 'Blessing', 'Watch'}
    returned = [p for p in g.paths if p.source.card == 'Return']
    if recipient:
        assert [(p.subject, p.linked.card if p.linked else None) for p in returned] == [('Blessing', 'Body')]
        assert not g.unresolved
    else:
        assert not returned
        assert {p.subject for p in g.unresolved} == {'Curse', 'Blessing'}
