"""Check possible attachment using the same bound keyword branches as the deck walk."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

AURA = 'Enchantment — Aura'
GEAR = 'Artifact — Equipment'


def printed(tmp_path, kind, *clauses):
    """Bind the actual rule expansion for each printed line."""
    source = card('Source', kind, '\n'.join(clauses))
    instructions = [keyword(text.split()[0].lower(), text, i) for i, text in enumerate(clauses, 1)]
    graph = read(tmp_path, [source], Author(Source=instructions))
    assert not graph.incomplete
    return source, graph.abilities


def check(
    abilities,
    holder,
    source,
    recipient: str | None = 'Creature',
    *,
    actor: str | None = 'you',
    recipient_id='1',
    token=False,
):
    return AttachmentRules(iter(abilities)).eligible(
        holder, source, {'type_line': recipient}, recipient_id=recipient_id, actor=actor, token=token
    )


def test_enchant_property_itself_requires_every_clause(tmp_path):
    source, abilities = printed(tmp_path, AURA, 'Enchant creature', 'Enchant artifact you control')
    for holder in abilities:
        assert check(abilities, holder, source, 'Artifact Creature') is True
        assert check(abilities, holder, source, 'Artifact') is False
        assert check(abilities, holder, source) is False
        assert check(abilities, holder, source, 'Artifact Creature', actor='opponent') is False
        assert check(abilities, holder, source, 'Artifact Creature', actor=None) is None
        assert check(abilities, holder, source, 'Artifact Creature', recipient_id='0') is False


@pytest.mark.parametrize(
    'clause,expected',
    [
        ('Enchant creature', True),
        ('Enchant creature with another Aura attached to it', None),
        ('Enchant player', False),
        ('Enchant creature card in a graveyard', False),
    ],
)
def test_enchant_uses_only_known_battlefield_facts(tmp_path, clause, expected):
    source, abilities = printed(tmp_path, AURA, clause)
    assert check(abilities, abilities[0], source, token=True, actor=None) is expected


def test_equip_checks_the_actual_action_and_permits_alternatives(tmp_path):
    source, abilities = printed(tmp_path, GEAR, 'Equip legendary creature {1}', 'Equip {3}')
    restricted = [a for a in abilities if a.line == 1]
    holder = restricted[0]
    assert check(restricted, holder, source, 'Legendary Creature') is True
    assert check(restricted, holder, source) is False
    assert check(abilities, holder, source) is True
    assert check(abilities, holder, source, 'Legendary Artifact') is False
    assert check(abilities, holder, source, actor='opponent') is False
    assert check(abilities, holder, source, actor=None) is None
    assert check(abilities, holder, source, recipient_id='0') is False
    assert check(abilities, holder, source, None) is None
    assert check(abilities, holder, {}) is None


def test_listener_cannot_borrow_another_equip_or_infer_one_from_its_guard(tmp_path):
    text = 'Whenever equipped creature attacks, you gain 1 life.'
    trigger = end('creature-attacks', 'any', guards=[{'bind': {'attached_to': '$object'}}])
    gain = action(end('lifegain', 'player'), trigger=trigger)
    cards = [card('First', GEAR, text), card('Second', GEAR, text + '\nEquip {2}')]
    graph = read(tmp_path, cards, Author(First=[gain], Second=[gain, keyword('equip', 'Equip {2}', 2)]))
    first, second = [a for a in graph.abilities if a.trigger]
    assert check(graph.abilities, first, cards[0], recipient_id='2') is None
    assert check(graph.abilities, second, cards[1], recipient_id='2') is True


def test_opaque_attachment_action_does_not_grant_general_permission(tmp_path):
    source = card('Gear', GEAR, 'Equip legendary creature {1}\n{2}: Attach this Equipment to target Scout.')
    attach = action(end('permanent-attached', 'deck', 't:scout'), line=2, kind='activated', cost={'mana': '{2}'})
    graph = read(tmp_path, [source], Author(Gear=[keyword('equip', 'Equip legendary creature {1}'), attach]))
    holder = graph.abilities[0]
    assert check(graph.abilities, holder, source, 'Creature — Scout') is None
    assert check(graph.abilities, holder, source, 'Legendary Creature') is True
    assert check(graph.abilities, holder, source, 'Land') is False


def test_protection_checks_the_attachment_on_the_actual_recipient(tmp_path):
    aura = card('Aura', AURA, 'Enchant creature', colors=['R'])
    gear = card('Gear', GEAR, 'Equip {1}', colors=[])
    target = card('Target', 'Creature', 'Protection from artifacts\nProtection from red')
    graph = read(
        tmp_path,
        [aura, gear, target],
        Author(
            Aura=[keyword('enchant', 'Enchant creature')],
            Gear=[keyword('equip', 'Equip {1}')],
            Target=[
                keyword('protection', 'Protection from artifacts'),
                keyword('protection', 'Protection from red', 2),
            ],
        ),
    )
    aura_holder, gear_holder = [a for a in graph.abilities if a.keyword_rule in ('enchant', 'equip')]
    assert check(graph.abilities, aura_holder, aura, recipient_id='2') is False
    assert check(graph.abilities, gear_holder, gear, recipient_id='2') is False
    assert check(graph.abilities, aura_holder, {**aura, 'colors': ['U']}, recipient_id='2') is True
    assert check(graph.abilities, aura_holder, {'type_line': AURA}, recipient_id='2') is None
    assert check(graph.abilities, aura_holder, {'colors': ['R']}, recipient_id='2') is False
    assert check(graph.abilities, aura_holder, aura, recipient_id='3') is True


def legal(abilities, attachment, recipient: str | None = 'Creature', *, actor: str | None = 'you', recipient_id='1'):
    target = {'type_line': recipient} if recipient is not None else None
    return AttachmentRules(abilities).legal(
        '0', attachment, target, recipient_id=recipient_id, actor=actor, token=False
    )


def test_equip_restriction_belongs_only_to_that_action(tmp_path):
    source, abilities = printed(tmp_path, GEAR, 'Equip legendary creature {1}')
    assert legal(abilities, source, actor='opponent') is True
    assert legal([], source, actor=None) is True
    assert legal(abilities, source, 'Land') is False
    assert legal(abilities, source, None) is False
    assert legal(abilities, source, recipient_id='0') is False
    assert legal(abilities, source, recipient_id='') is None
    assert check(abilities, abilities[0], source, actor='opponent') is False
    assert check([], abilities[0], source) is None


def test_only_player_enchant_can_select_a_player(tmp_path):
    source, abilities = printed(tmp_path, AURA, 'Enchant player')
    assert legal(abilities, source, None, recipient_id='opponent') is True
    assert legal(abilities, source, 'Creature') is False
    assert legal([], source, None, recipient_id='opponent') is None
    assert legal([], source, 'Creature') is None


@pytest.mark.parametrize(
    'source,expected',
    [
        ({}, None),
        ({'type_line': 'Artifact // Enchantment — Aura'}, None),
        ({'type_line': 'Artifact'}, False),
        ({'type_line': 'Artifact — Fortification'}, None),
        ({'type_line': 'Enchantment Creature — Aura'}, False),
        ({'type_line': 'Artifact Creature — Equipment', 'keywords': []}, False),
        ({'type_line': 'Artifact Creature — Equipment', 'keywords': ['Reconfigure']}, None),
    ],
)
def test_illegal_and_unresolved_attachment_types_stay_distinct(source, expected):
    assert legal([], source) is expected


def test_protection_applies_even_when_a_different_action_moves_equipment(tmp_path):
    target = card('Target', 'Creature', 'Protection from artifacts')
    graph = read(
        tmp_path,
        [card('Gear', GEAR), target],
        Author(Target=[keyword('protection', 'Protection from artifacts')]),
    )
    assert legal(graph.abilities, {'type_line': GEAR}, actor='opponent') is False


def test_token_equip_uses_the_recipients_controller_relative_to_the_equipment(tmp_path):
    source = card('Gift', 'Sorcery', 'Target opponent creates an Equipment artifact token with "Equip {1}"')
    create = action(end('token-created', 'created', actor='opponent', token_type=GEAR))
    create['effects'][0]['token_card'] = {'lines': ['Equip {1}'], 'instructions': [keyword('equip', 'Equip {1}')]}
    graph = read(tmp_path, [source], Author(Gift=[create]))
    (holder,) = [a for a in graph.abilities if a.holder]
    attachment = graph.token_cards[0].subject()
    assert check(graph.abilities, holder, attachment, actor='you') is True
    assert check(graph.abilities, holder, attachment, actor='opponent') is False
    assert check(graph.abilities, holder, attachment, recipient_id=holder.object_id) is False


@pytest.mark.parametrize('clause', [None, 'Enchant attacking creature'])
def test_opaque_enchant_preserves_other_known_restrictions(tmp_path, clause):
    source, abilities = printed(tmp_path, AURA, 'Enchant creature', 'Enchant artifact you control')
    first, second = abilities
    incomplete = [first, replace(second, source_clause=clause)]
    assert legal(incomplete, source) is None
    assert legal(incomplete, source, 'Land') is False


def test_uncited_protection_does_not_silently_allow_the_attachment(tmp_path):
    _, abilities = printed(tmp_path, 'Creature', 'Protection from artifacts')
    protected = replace(abilities[0], position=1, source_clause=None)
    assert legal([protected], {'type_line': GEAR}) is None


@pytest.mark.parametrize('kind,clause', [(GEAR, 'Equip {1}'), (AURA, 'Enchant creature')])
def test_shroud_blocks_targeting_without_making_attachment_illegal(tmp_path, kind, clause):
    source = card('Source', kind, clause)
    target = card('Body', 'Creature', 'Shroud')
    graph = read(
        tmp_path,
        [source, target],
        Author(Source=[keyword(clause.split()[0].lower(), clause)], Body=[keyword('shroud', 'Shroud')]),
    )
    rules = AttachmentRules(graph.abilities)
    assert legal(graph.abilities, source) is True
    assert check(graph.abilities, graph.abilities[0], source) is False
    assert not rules.targeted_allowed('1')
    assert rules.targeted_allowed('0')


def test_explicit_mover_supplies_only_the_selected_pair_and_keeps_its_action(tmp_path):
    source = card('Gear', GEAR, 'Equip legendary creature {1}')
    move = card('Move', 'Instant', 'Attach target Equipment you control to target nontoken Scout you control.')
    guard = {'slot': 'attachment', 'fragment': 't:equipment', 'bind': {'attachment_controller': 'you'}}
    port = end('permanent-attached', 'deck', 't:scout', guards=[guard], token=False)
    graph = read(
        tmp_path,
        [source, move],
        Author(
            Gear=[keyword('equip', 'Equip legendary creature {1}')],
            Move=[action(port, kind='spell')],
        ),
    )
    equip, mover = graph.abilities
    scout = 'Creature — Scout'
    assert check(graph.abilities, equip, source, scout, recipient_id='2') is True
    assert check(graph.abilities, equip, source, scout, recipient_id='2', actor='opponent') is False
    assert check(graph.abilities, equip, source, scout, recipient_id='2', token=True) is False
    assert check(graph.abilities, equip, source, recipient_id='2') is False
    assert check(graph.abilities, equip, source, scout, recipient_id='2', actor=None) is None
    rules = AttachmentRules(graph.abilities)
    assert rules.routes(equip, source, {'type_line': scout}, recipient_id='2', actor='you', token=False) == (
        True,
        (mover,),
    )
    verdict, routes = rules.routes(
        equip, source, {'type_line': 'Legendary Creature — Scout'}, recipient_id='2', actor='you', token=False
    )
    assert verdict is True and routes == (equip, mover)


@pytest.mark.parametrize(
    'guards',
    [
        [],
        [{'slot': 'attachment', 'fragment': 't:aura'}],
        [{'slot': 'attachment', 'fragment': 't:equipment', 'bind': {'attachment_controller': 'opponent'}}],
        [{'slot': 'attachment', 'fragment': 't:equipment', 'bind': {'attachment': '$source'}}],
    ],
)
def test_unselected_equipment_cannot_borrow_a_movement(tmp_path, guards):
    source = card('Gear', GEAR, 'Equip legendary creature {1}')
    move = card('Move', 'Instant', 'Attach target permanent to target creature.')
    port = end('permanent-attached', 'deck', 't:creature', guards=guards)
    graph = read(
        tmp_path,
        [source, move],
        Author(
            Gear=[keyword('equip', 'Equip legendary creature {1}')],
            Move=[action(port, kind='spell')],
        ),
    )
    assert check(graph.abilities, graph.abilities[0], source, recipient_id='2') is False


@pytest.mark.parametrize('kind,clause', [(GEAR, 'Equip {1}'), (AURA, 'Enchant creature')])
def test_unrelated_movement_cannot_change_the_shroud_result(tmp_path, kind, clause):
    source = card('Source', kind, clause)
    target = card('Body', 'Creature', 'Shroud')
    move = card('Move', 'Instant', 'Attach target Equipment to target Scout.')
    port = end('permanent-attached', 'deck', 't:scout', guards=[{'slot': 'attachment', 'fragment': 't:equipment'}])
    graph = read(
        tmp_path,
        [source, target, move],
        Author(
            Source=[keyword(clause.split()[0].lower(), clause)],
            Body=[keyword('shroud', 'Shroud')],
            Move=[action(port, kind='spell')],
        ),
    )
    assert check(graph.abilities, graph.abilities[0], source) is False


def test_recipient_can_activate_a_separate_movement_to_itself(tmp_path):
    gear = card('Gear', GEAR, 'Equip legendary creature {1}')
    body = card('Body', 'Creature', '{2}: Attach target Equipment you control to this creature.')
    selector = {'slot': 'attachment', 'fragment': 't:equipment', 'bind': {'attachment_controller': 'you'}}
    move = action(end('permanent-attached', 'self', guards=[selector]), kind='activated', cost={'mana': '{2}'})
    graph = read(tmp_path, [gear, body], Author(Gear=[keyword('equip', 'Equip legendary creature {1}')], Body=[move]))
    equip, activated = graph.abilities
    assert check(graph.abilities, equip, gear) is True
    assert check(graph.abilities, equip, gear, recipient_id='2') is False
    assert activated.payment_id == (1, 1)
    assert AttachmentRules(graph.abilities).routes(equip, gear, body, recipient_id='1', actor='you', token=False) == (
        True,
        (activated,),
    )
