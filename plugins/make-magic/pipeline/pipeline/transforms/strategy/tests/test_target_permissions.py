"""Exercise target restrictions using properties admitted by the production graph."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.instructions import Instruction, Instructions
from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


@pytest.mark.parametrize(
    'recipient_id,source,controller,expected',
    [
        ('0', {'type_line': 'Instant', 'colors': ['R']}, 'you', False),
        ('0', {'type_line': 'Instant', 'colors': ['R']}, 'opponent', False),
        ('0', {'type_line': 'Instant', 'colors': ['U']}, 'opponent', True),
        ('0', {'type_line': 'Instant', 'colors': []}, 'opponent', True),
        ('0', {'type_line': 'Instant'}, 'opponent', None),
        ('0', None, 'opponent', None),
        ('1', None, 'opponent', False),
        ('1', {'type_line': 'Instant', 'colors': ['U']}, 'you', False),
        ('2', None, 'opponent', True),
        ('', None, 'you', None),
    ],
)
def test_targeting_checks_the_action_source_and_the_admitted_holder(
    tmp_path, recipient_id, source, controller, expected
):
    knight = card('Silver Knight', 'Creature — Human Knight', 'First strike\nProtection from red')
    insect = card('Deadly Insect', 'Creature — Insect', 'Shroud')
    ordinary = card('Runeclaw Bear', 'Creature — Bear')
    graph = read(
        tmp_path,
        [knight, insect, ordinary],
        Author(
            **{
                knight['name']: [keyword('protection', 'Protection from red', 2)],
                insect['name']: [keyword('shroud', 'Shroud')],
            }
        ),
    )
    assert [a.object_id for a in graph.with_property('protection')] == ['0']
    assert [a.object_id for a in graph.with_property('shroud')] == ['1']
    assert (
        AttachmentRules(graph.abilities).target_legal(
            recipient_id, source=source, controller=controller, object_controller='you'
        )
        is expected
    )


def test_token_shroud_stays_on_the_admitted_holder(tmp_path):
    text = 'Create a 1/1 Insect creature token with shroud.'
    maker = card('Maker', 'Sorcery', text)
    create = action(end('token-created', 'created', token_type='Creature — Insect'))
    create['effects'][0]['token_card'] = {'lines': ['shroud'], 'instructions': [keyword('shroud', 'shroud')]}
    graph = read(tmp_path, [maker], Author(Maker=[create]))
    (shroud,) = graph.with_property('shroud')
    assert shroud.holder and shroud.object_id != '0'
    rules = AttachmentRules(graph.abilities)
    assert rules.target_legal(shroud.object_id, source=None, controller='you', object_controller='you') is False
    assert rules.target_legal('0', source=None, controller='you', object_controller='you') is True


def test_known_protection_contradiction_wins_over_a_missing_characteristic(tmp_path):
    text = 'Protection from artifacts and from red'
    target = card('Protected', 'Creature', text)
    graph = read(tmp_path, [target], Author(Protected=[keyword('protection', text)]))
    assert graph.with_property('protection')
    rules = AttachmentRules(graph.abilities)
    assert rules.target_legal('0', source={'colors': ['R']}, controller='you', object_controller='you') is False
    assert rules.target_legal('0', source={'colors': ['U']}, controller='you', object_controller='you') is None


def test_target_check_consumes_admitted_unconditional_hexproof(tmp_path):
    holder = card('Gladecover Scout', 'Creature — Elf Scout', 'Hexproof')
    graph = read(tmp_path, [holder], Author(**{holder['name']: [keyword('hexproof', 'Hexproof')]}))
    (hexproof,) = graph.with_property('hexproof')
    assert (hexproof.object_id, hexproof.line, hexproof.source_clause) == ('0', 1, 'Hexproof')
    rules = AttachmentRules(graph.abilities)
    assert rules.target_legal('0', source=None, controller='opponent', object_controller='you') is False
    assert rules.target_legal('0', source=None, controller='you', object_controller='opponent') is False
    assert rules.target_legal('0', source=None, controller='opponent', object_controller='opponent') is True
    assert rules.target_legal('0', source=None, controller='either', object_controller='you') is None
    qualified = replace(hexproof, source_clause='Hexproof from red')
    conditional = replace(hexproof, conditions=('This creature is monstrous.',))
    assert (
        AttachmentRules([qualified, conditional]).target_legal(
            '0', source=None, controller='opponent', object_controller='you'
        )
        is None
    )


def test_only_plain_printed_hexproof_can_supply_the_property():
    receipt = Instruction.model_validate(keyword('hexproof', 'Hexproof'))
    neighbor = Instruction.model_validate(keyword('hexproof', 'hexproof'))
    [branch] = neighbor.expand(1, ['Flying, hexproof'])
    assert branch.property_name == 'hexproof'
    skipped = Instructions(instructions=[], ignored=[1], unsupported=[])
    assert skipped.compile(['Hexproof']).unsupported == [1]
    assert skipped.compile(['Flying, hexproof']).unsupported == [1]
    for text in ('Hexproof from white', 'Target creature gains hexproof until end of turn.'):
        assert not skipped.compile([text]).branches
        with pytest.raises(ValueError):
            receipt.expand(1, [text])
        with pytest.raises(ValueError):
            Instruction.model_validate(keyword('hexproof', text)).expand(1, [text])


def test_hexproof_restricts_the_selected_target_in_the_production_graph(tmp_path):
    bolt = card('Lightning Bolt', 'Instant', 'Lightning Bolt deals 3 damage to any target.', colors=['R'])
    scout = card('Gladecover Scout', 'Creature — Elf Scout', 'Hexproof')
    bear = card('Runeclaw Bear', 'Creature — Bear')
    dive = card('Dive Down', 'Instant', 'Target creature you control gets +0/+3 and gains hexproof until end of turn.')
    horobi = card(
        "Horobi, Death's Wail",
        'Legendary Creature — Spirit',
        'Whenever a creature becomes the target of a spell or ability, destroy that creature.',
    )
    creature = end('became-target', 'deck', 't:creature', origin='battlefield')
    cast = action({**creature, 'fragment': 't:creature or t:planeswalker or t:battle'}, kind='spell', targets=True)
    cast['effects'].extend(
        [
            {'output': end('damage-dealt', 'player', actor='either', amount=3)},
            {'output': end('damage-dealt', 'deck', 't:creature or t:planeswalker or t:battle', 'either', amount=3)},
        ]
    )
    grant = action({**creature, 'guards': [{'bind': {'object_controller': 'you'}}]}, kind='spell', targets=True)
    grant['effects'].append(
        {
            'output': end('ability-granted', 'deck', 't:creature', granted_keyword='hexproof'),
            'conditions': ['Until end of turn.'],
        }
    )
    listen = action(
        end('permanent-dies', 'deck', 't:creature', 'either', origin='battlefield'),
        kind='triggered',
        trigger=end('became-target', 'any', 't:creature', 'either'),
    )
    listen['effects'][0]['relation'] = 'same'
    graph = read(
        tmp_path,
        [bolt, scout, bear, dive, horobi],
        Author(
            **{
                bolt['name']: [cast],
                scout['name']: [keyword('hexproof', 'Hexproof')],
                dive['name']: [grant],
                horobi['name']: [listen],
            }
        ),
    )
    assert [(a.position, a.line) for a in graph.with_property('hexproof')] == [(1, 1)]
    (grant_branch,) = [a for a in graph.abilities if a.output and a.output.granted_keyword == 'hexproof']
    assert grant_branch.position == 3
    assert {
        (p.position, p.targeting.controller, p.targeting.object_controller)
        for p in graph.paths
        if p.source.position == 0 and p.target.position == 4 and p.targeting
    } == {(1, 'you', 'you'), (2, 'you', 'you'), (2, 'you', 'opponent'), (4, 'you', 'you')}
    assert not [p for p in graph.unresolved if p.source.position == 0 and p.event == 'became-target']
