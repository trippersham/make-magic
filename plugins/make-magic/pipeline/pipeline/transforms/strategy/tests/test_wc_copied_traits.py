"""Only copiable printed facts survive a death-copy type exception."""

from dataclasses import replace

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.token_derivation import Death, expand_tokens


def copied(victim, *abilities):
    trigger = Endpoint(event='permanent-dies', subject='other', actor='either', fragment='t:creature')
    output = Endpoint(event='token-created', subject='created', actor='you', fragment='', token_type='Artifact — Food')
    maker = Ability('Maker', 0, 1, 'make', '', None, trigger=trigger, output=output, rule='copy', added_ability='food')
    death = Death(victim=1, actor='opponent').observe([{}, victim])
    actions, tokens, gaps = expand_tokens([maker, *abilities], [{}, victim], death)
    assert not gaps
    (token,) = tokens
    assert token.life and token.original == 1
    return token, actions


def test_card_type_exception_retains_supertypes_and_exact_cost():
    chip = {
        'name': 'The Reality Chip',
        'type_line': 'Legendary Artifact Creature — Equipment Jellyfish',
        'mana_cost': '{1}{U}',
        'cmc': 2,
        'tapped': True,
        'counters': 3,
    }
    for line, expected in [(chip['type_line'], True), ('Artifact Creature — Equipment Jellyfish', False)]:
        token, actions = copied(dict(chip, type_line=line))
        result = token.subject()
        assert compile_fragment('t:legendary')(result) is expected
        assert compile_fragment('t:food t:artifact -t:creature -t:equipment -t:jellyfish')(result)
        assert actions[0].output and actions[0].output.token_type == result['type_line']
        assert result['mana_cost'] == '{1}{U}' and result['cmc'] == 2
        assert 'counters' not in result and 'tapped' not in result
    assert copied({'type_line': 'Creature', 'cmc': 2})[0].subject().get('mana_cost') is None


def test_keyword_comes_from_the_victims_intrinsic_property_only():
    body: dict = {
        'name': 'Vampire Nighthawk',
        'type_line': 'Creature — Vampire Shaman',
        'keywords': ['Deathtouch', 'Ward'],
    }
    prop = Ability(body['name'], 1, 1, 'property', '', None, property_name='deathtouch', keyword_rule='deathtouch')
    for ref in (
        replace(prop, position=0),
        replace(prop, granted_by=(0, 1, 'other')),
        replace(prop, holder=(0, 1, 'other')),
    ):
        assert not copied(body, ref)[0].keywords
    assert copied(body, prop)[0].keywords == ('deathtouch',)


def test_self_tap_mana_copy_keeps_its_payment_and_rejects_partial_actions():
    from pipeline.transforms.strategy.graph_builder import CANONICAL
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
    from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana

    if not CANONICAL:
        import pytest

        pytest.skip('Canonical direct author')
    elf = card('Llanowar Elves', 'Creature — Elf Druid', '{T}: Add {G}.')
    action = dict(ACTIVATE, participants=[], effects=[mana('G', 1)])
    graph = deck((card('Issuer', 'Artifact'), packet()), (elf, packet(action)))
    (output,) = [a for a in graph.abilities if a.production]
    (price,) = graph.payment_components
    for omitted in [(price,), (output,), (price, replace(output, granted_by=(0, 1, 'grant')))]:
        assert not [a for a in copied(elf, *omitted)[1] if a.holder]
    token, actions = copied(elf, price, output)
    tap, mana_edge = [a for a in actions if a.holder == token.maker]
    assert tap.payment_id == mana_edge.payment_id and tap.payment_id not in (price.payment_id, (token.maker, 1))
    assert mana_edge.production == output.production and mana_edge.quantity == 1
    assert tap.payment_component == 1 and tap.object_id == mana_edge.object_id != price.object_id
