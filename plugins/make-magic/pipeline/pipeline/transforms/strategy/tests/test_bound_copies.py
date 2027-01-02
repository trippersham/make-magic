"""Copiable actions retain their own prices across two independently selected holders."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.conditional_edges import compile_graph
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    BASE,
    DRAW,
    EMPTY,
    MAKE,
    OBJ,
    RESULT,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_death_copy import declaration
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.tests.test_wc_action_permissions import migrate
from pipeline.transforms.strategy.token_derivation import Death
from pipeline.transforms.strategy.token_rules import Cost

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Direct copy holders')


def document(*rows, **extra):
    raw = migration.migrate_costs(dict(EMPTY, abilities=list(rows), **extra))
    return Extraction.model_validate(migrate(raw))


def steel(*other):
    text = 'You may have this artifact enter as a copy of any artifact on the battlefield.'
    term = {
        'kind': 'copy-entry',
        'match': trigger('permanent-enters-battlefield', subject='self')['match'],
        'original': dict(OBJ, fragment='t:artifact', zone='battlefield', controller='either'),
        'optional': True,
        'added_ability': None,
        'clause': text,
    }
    row = dict(ACTION, line=len(other) + 1, kind='static', modifies=None, effects=[dict(RESULT, replace=term)])
    source = card('Mirror' if other else 'Sculpting Steel', 'Artifact', '\n'.join([*(t for t, _ in other), text]))
    return source, document(*(action for _, action in other), row)


SACRIFICE = Cost(sacrifice_self=True)


def meal(
    price=SACRIFICE, name="Alchemist's Apprentice", fee='Sacrifice this creature', *, victim=None, extra=(), **change
):
    text, row, token = declaration('Spider', 'Food')
    creator = card('Shelob, Child of Ungoliant', 'Legendary Creature — Spider Demon', text)
    donor = card(name, 'Creature', f'{fee}: Draw a card.', colors=['U'])
    use = dict(ACT, cost=price.model_dump(), moves_library=True, effects=[dict(DRAW, optional=False)])
    cards = [
        (creator, document(row, tokens=[{'definition': 'meal', 'token': token}])),
        victim or (donor, document(use)),
        steel(),
        *extra,
    ]
    death = {'victim': 1, 'damaged': 1, 'dealer': 0, 'dealer_controller': 'you', 'this_turn': True, 'actor': 'you'}
    result = compile_graph(
        [c for c, _ in cards],
        {c['oracle_id']: record(c, r) for c, r in cards},
        set(load_assets().events),
        death=Death(**(death | change)),
    )
    assert not result.gaps
    return result


def test_two_payments_on_a_copy():
    g = meal()
    (token,) = g.tokens
    who = f'token:{token.maker}'
    ports = [a.output.event for a in g.abilities if a.object_id == who and a.output]
    assert 'draw-a-card' in ports and 'lifegain' in ports
    assert ports.count('permanent-sacrificed') == 2


def test_selected_tap_price_is_derived_only_from_the_crew_keyword():
    from pipeline.transforms.strategy.ability_costs import Cost as AuthorPrice

    assert 'crew_power' not in AuthorPrice.model_json_schema()['properties']
    old = {'mana': '{2}', 'events': [], 'loyalty': None, 'additional': None, 'crew_power': None}
    with pytest.raises(ValueError):
        AuthorPrice.model_validate(old)
    saved = dict(EMPTY, abilities=[dict(ACT, moves_library=True, cost=old, effects=[dict(DRAW, optional=False)])])
    migrated = migration.migrate_costs(saved)
    assert 'crew_power' in old and 'crew_power' not in migrated['abilities'][0]['cost']
    with pytest.raises(ValueError):
        migration.migrate_costs(dict(EMPTY, abilities=[dict(ACT, cost=dict(old, crew_power=2))]))


def test_steel_uses_the_bound_food_and_keeps_its_own_deck_position():
    g = meal()
    (maker,) = g.tokens
    (modifier,) = [e for e in g.abilities if e.replacement]
    who = f'token:{maker.maker}'
    food = Member(who, 'object', zone='battlefield', controller='you', token=True)

    def attempt(member: Member | None = food, graph=g, accept=True):
        return graph.copy_entry(modifier, member, actor='you', accept=accept)

    assert attempt(None).possible is None
    assert attempt(None, accept=False).graph is g
    assert attempt(replace(food, token=False)).possible is False
    assert attempt(replace(food, identity='other')).possible is not True
    assert attempt(Member('1', 'object', 1, zone='battlefield')).possible is False
    assert attempt(replace(food, zone='graveyard')).possible is False
    chosen = attempt()
    assert chosen.possible is True and chosen.graph is not None
    s = chosen.graph
    assert len(s.cards) == 3 and s.cards[2]['type_line'] == 'Artifact — Food'
    assert g.cards[2]['type_line'] == 'Artifact' and s.card_at_rest(2) == g.cards[2]
    assert s.cards[2]['name'] == g.cards[1]['name']
    assert not s.is_token_identity('2')
    assert s.copies['2'].original == who
    assert s.copies[who].original == '1'
    assert [e.output.event for e in s.abilities if e.object_id == '2' and e.output].count('permanent-sacrificed') == 2
    for stale in (replace(g, _subjects={}), replace(g, tokens=()), replace(g, _makers={}), replace(g, _observed=None)):
        assert attempt(graph=stale).possible is not True


def choose(graph):
    (modifier,) = [a for a in graph.abilities if a.replacement]
    token = Member(f'token:{graph.tokens[0].maker}', 'object', zone='battlefield', controller='you', token=True)
    return graph.copy_entry(modifier, token, actor='you', accept=True)


def activation(g, who, effect, *, cross=False, omit=False, mana=None):
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.casting_payments import assess_activation
    from pipeline.transforms.strategy.event_evidence import Observation

    (edge,) = [e for e in g.abilities if e.object_id == who and e.output and e.output.event == effect]
    parts = [p for p in g.payment_components if p.object_id == who]
    terms = {'actor': 'you', 'object': who, 'activation_id': 'test'}
    subject = edge.subject(g.cards, g._subjects)
    payments = []
    for p in parts:
        if p.payment_id != edge.payment_id:
            continue
        event = p.output.event
        key = p.key
        if event == 'discard':
            facts = dict(terms, object='hand', origin='hand', object_owner='you', token=False, amount=1)
        else:
            facts = dict(
                terms, origin='battlefield', object_controller='you', token=g.is_token_identity(who), tapped=False
            )
            if cross and (effect == 'draw-a-card' or event == 'permanent-sacrificed'):
                (other,) = [e for e in parts if e.payment_id != p.payment_id and e.output.event == event]
                key = other.key
        objects = {who: subject, 'hand': card('Forest', 'Basic Land — Forest')}
        payments.append(Observation(event, facts, objects, producer_key=key))
    units = 2 if effect == 'lifegain' else 0
    return assess_activation(
        g,
        edge,
        Observation('ability-activated', terms, {}, action=edge.source_id),
        ('C',) * (units if mana is None else mana),
        payments=payments[:-1] if omit else payments,
        window=RestrictionFacts(edge.source_id, who, controller='you', priority='you'),
    )


@pytest.mark.parametrize(
    'name,price,fee',
    [
        ("Alchemist's Apprentice", SACRIFICE, 'Sacrifice this creature'),
        ('Archivist', Cost(tap=True), '{T}'),
        ('Rummaging Goblin', Cost(tap=True, discard=1), '{T}, Discard a card'),
    ],
)
def test_prices_are_scoped_to_the_owning_action_on_both_holders(name, price, fee):
    s = choose(meal(price, name, fee)).graph
    assert s is not None
    for who in s.copies:
        assert activation(s, who, 'draw-a-card') is True
        assert activation(s, who, 'draw-a-card', cross=True) is False
        assert activation(s, who, 'draw-a-card', omit=True) is False
        assert activation(s, who, 'lifegain') is True
        assert activation(s, who, 'lifegain', mana=0) is False
        if price.sacrifice_self:
            assert activation(s, who, 'lifegain', cross=True) is False


def test_incomplete_or_removed_evidence_cannot_enable_a_holder():
    for g in (meal(dealer=None), meal(this_turn=None), meal(damaged=None)):
        assert not g.copies and choose(g).possible is None
        assert activation(g, f'token:{g.tokens[0].maker}', 'lifegain') is not True

    s = choose(meal()).graph
    assert s and activation(s, '2', 'draw-a-card') is True
    (copied,) = [a for a in s.abilities if a.output and a.output.event == 'creature-copied']
    for view in (
        replace(s, _observed=None),
        replace(s, copies={}),
        replace(s, copies={'2': s.copies['2']}),
        replace(s, _withheld=frozenset({copied.key})),
        replace(s, abilities=tuple(a for a in s.abilities if a is not copied)),
        replace(s, payments=tuple(p for p in s.payments if p.position != 1)),
    ):
        assert activation(view, '2', 'draw-a-card') is not True


def test_accepting_entry_replaces_the_recipients_printed_activation():
    tap = dict(ACT, cost=Cost(tap=True).model_dump(), moves_library=True, effects=[dict(DRAW, optional=False)])
    sacrifice = dict(tap, cost=SACRIFICE.model_dump())
    relic = card('Relic', 'Artifact', 'Sacrifice this artifact: Draw a card.')
    g = deck(steel(('{T}: Draw a card.', tap)), (relic, document(sacrifice)))
    assert not g.gaps
    (modifier,) = [e for e in g.abilities if e.replacement]
    original = Member('1', 'object', 1, zone='battlefield', controller='you', token=False)
    assert g.copy_entry(modifier, original, actor='you', accept=False).graph is g
    copied = g.copy_entry(modifier, original, actor='you', accept=True).graph
    assert copied and activation(g, '0', 'draw-a-card') is True
    assert not any(e.object_id == '0' and p.event == 'became-tapped' for e, p in copied.supplies)
    assert activation(copied, '0', 'draw-a-card') is True
    assert activation(copied, '1', 'draw-a-card') is True


@pytest.mark.parametrize('keyword', ['Shroud', 'Hexproof'])
def test_entry_copy_inherits_the_originals_targeting_restriction(keyword):
    from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card, selection

    g = deck(steel(), property_card('Guard', keyword, 'Artifact Creature'), selection())
    assert not g.gaps
    (modifier,) = [e for e in g.abilities if e.replacement]
    original = Member('1', 'object', 1, zone='battlefield', controller='B', token=False)
    copied = g.copy_entry(modifier, original, actor='A', accept=True).graph
    assert copied
    (spell,) = [e for e in g.abilities if e.output and e.output.event == 'card-exiled']
    recipient = replace(original, identity='0', position=0)
    for target in (original, recipient):
        for actor, legal in [('A', False), ('B', keyword == 'Hexproof')]:
            assert copied.participants(spell, {'chosen': (target,)}, actor=actor).possible is legal
    stale = replace(copied, abilities=tuple(e for e in copied.abilities if e.position != 1))
    assert stale.participants(spell, {'chosen': (recipient,)}, actor='A').possible is None


def test_entry_copy_uses_the_ordinary_token_and_its_own_price():
    from pipeline.transforms.strategy.tests.test_wc_mana_quantity import check_units
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

    source = card('Strike It Rich', 'Sorcery', 'Create a Treasure token.', mana_cost='{R}')
    create = effect(MAKE, definition=None, rule='treasure', quantity=1, subject=dict(OBJ, token=True, controller='you'))
    maker = source, packet(spell([], create))
    g = deck(steel(), maker, maker)
    assert not g.gaps
    token, other = g.tokens
    (modifier,) = [e for e in g.abilities if e.replacement]
    original = Member(f'token:{token.maker}', 'object', zone='battlefield', controller='you', token=True)
    copied = g.copy_entry(modifier, original, actor='you', accept=True).graph
    assert copied and copied.cards[0]['type_line'] == 'Artifact — Treasure'
    for who in ('0', original.identity):
        assert activation(copied, who, 'mana-produced') is True
        (mana,) = [e for e in copied.abilities if e.object_id == who and e.output and e.output.event == 'mana-produced']
        check_units(copied, mana, 1)
    for missing in (
        {'_makers': {other.maker: g._makers[other.maker]}},
        {'_makers': {token.maker: g._makers[other.maker]}},
        {'_subjects': {}},
        {'tokens': (other,)},
        {'token_cards': ()},
        {'_withheld': frozenset({token.maker})},
    ):
        assert replace(g, **missing).copy_entry(modifier, original, actor='you', accept=True).possible is None
        assert activation(replace(copied, **missing), '0', 'mana-produced') is not True
    assert activation(copied, '0', 'mana-produced') is True


def test_copy_of_a_nested_treasure_still_requires_its_makers_holder():
    from pipeline.transforms.strategy.tests.test_rule_departures import saga

    graph = deck(steel(), saga())
    (modifier,) = [e for e in graph.abilities if e.replacement]
    (treasure,) = [t for t in graph.tokens if t.quantity == 14]
    parent = graph._makers[treasure.maker].holder
    assert parent
    item = Member(f'token:{treasure.maker}', 'object', zone='battlefield', controller='you', token=True)
    chosen = graph.copy_entry(modifier, item, actor='you', accept=True)
    assert chosen.graph and activation(chosen.graph, '0', 'mana-produced') is True
    partial = replace(chosen.graph, _withheld=frozenset({parent}))
    assert activation(partial, '0', 'mana-produced') is not True


def test_a_copy_cannot_supply_its_own_original():
    g = deck(steel(), steel())
    first, second = g.abilities
    child = g.copy_entry(first, Member('1', 'object', 1, zone='battlefield'), actor='you', accept=True).graph
    assert child is not None
    assert (
        child.copy_entry(second, Member('0', 'object', 0, zone='battlefield'), actor='you', accept=True).possible
        is False
    )


def test_linked_grant_and_copy_must_survive_on_the_same_route():
    from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph

    g, _ = candidate_graph('entry')
    maker = g.provisions[0].edge
    item = Member('1', 'object', 1, 'B', zone='battlefield')
    (grant,) = [a for a in g.abilities if a.output and a.output.event == 'ability-granted']
    (copied,) = [a for a in g.abilities if a.output and a.output.event == 'creature-copied']
    result = g.copy_entry(maker, item, actor='A', accept=True)
    assert result.graph and result.linked and result.values
    assert result.linked.ability in {a.id for a in result.values.abilities}
    for edge in (grant, copied):
        for changed in (
            replace(g, _withheld=frozenset({edge.key})),
            replace(g, abilities=tuple(replace(e, route_index=2) if e is edge else e for e in g.abilities)),
        ):
            assert changed.copy_entry(maker, item, actor='A', accept=True).possible is not True
        stale = replace(result.graph, abilities=tuple(a for a in result.graph.abilities if a is not edge))
        assert not stale.copies['0'].supported(stale)


def test_public_response_uses_the_original_selector_against_each_actual_holder():
    from pipeline.transforms.strategy.tests.test_ability_compiler import archived_packet
    from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, leveler
    from pipeline.transforms.strategy.tests.test_wc_response_shapes import DIRECTED, SOURCE, responding
    from pipeline.transforms.strategy.tests.test_wc_target_eligibility import selection

    level = leveler(CREATOR)
    level.update(
        ignored=[],
        unsupported=[],
        keywords=[
            dict(BASE, line=1, keyword={'name': 'trample', 'clause': 'Trample'}),
            dict(BASE, line=3, keyword={'name': 'unearth', 'clause': 'Unearth {8}'}),
        ],
    )
    extra = (selection(), (LEVELER, archived_packet(*level.pop('abilities'), **level)))
    g = meal(victim=(SOURCE, packet(responding(DIRECTED))), extra=extra)
    s = choose(g).graph
    assert s
    who = f'token:{s.tokens[0].maker}'
    food = Member(who, 'object', controller='you', token=True)
    view = s.traverse()
    responses = {e.object_id: e for e in s.abilities if e.response}
    incoming = [e for e in s.abilities if e.position in (3, 4) and e.output and e.output.event == 'became-target']
    assert [a.position for a in incoming] == [3, 4, 4]
    for action in incoming:
        assert view.response(responses['1'], action, target=0, replacement=1).possible is True
        for holder, offer in ((who, food), ('2', 2)):
            assert view.response(responses[holder], action, target=0, replacement=offer).possible is (
                action.position == 4
            )


def test_copy_artifact_keeps_the_added_type_when_copied_again():
    from pipeline.transforms.strategy.tests.test_copy_values import changes, face

    source = face('Copy Artifact')
    _, template = steel()
    wire = template.model_dump(by_alias=True)
    claim = wire['abilities'][0]['effects'][0]['replace']
    claim.update(
        clause=source['oracle_text'],
        changes=changes(types={'operation': 'add', 'card_types': ['Enchantment'], 'subtypes': []}).model_dump(
            exclude={'grants'}
        ),
    )
    extraction = Extraction.model_validate_json(Extraction.model_validate(wire).model_dump_json(by_alias=True))
    g = deck((source, extraction), (card('Darksteel Relic', 'Artifact'), document()), steel())
    assert not g.gaps
    first, second = [e for e in g.abilities if e.replacement]
    one = g.copy_entry(first, Member('1', 'object', 1, zone='battlefield'), actor='you', accept=True)
    assert one.graph and one.values and one.values.face['type_line'] == 'Artifact Enchantment'
    two = one.graph.copy_entry(second, Member('0', 'object', 0, zone='battlefield'), actor='you', accept=True)
    assert two.graph and two.values and two.values.face == one.values.face
    assert two.graph.cards[1] == g.cards[1] and len(two.values.route) == 2


def test_a_standalone_modifier_cannot_invent_a_grant():
    from pipeline.transforms.strategy.ability_events import EntryCopy

    fields = EntryCopy.model_json_schema()['$defs']['EntryChanges']['properties']
    assert 'grants' not in fields
    _, template = steel()
    claim = template.model_dump(by_alias=True)['abilities'][0]['effects'][0]['replace']
    assert 'added_ability' not in claim
    with pytest.raises(ValueError):
        EntryCopy.model_validate(dict(claim, added_ability='Unlinked prose'))


def test_the_same_copiable_projection_is_used_by_the_creating_and_entry_routes():
    from pipeline.transforms.strategy.tests.test_wc_response_shapes import DIRECTED, SOURCE, responding

    face = dict(SOURCE, power='0', toughness='4', tapped=True, counters=2)
    selected = choose(meal(victim=(face, packet(responding(DIRECTED)))))
    assert selected.graph and selected.values
    parent = selected.graph.copies[selected.graph.copies['2'].original]
    assert selected.values.abilities == parent.values.abilities
    assert len(parent.values.abilities) == 2
    for values in (parent.values, selected.values):
        assert (values.face['power'], values.face['toughness']) == ('0', '4')
        assert 'tapped' not in values.face and 'counters' not in values.face
        assert values.face['type_line'] == 'Artifact — Food'


def test_author_guidance_roundtrips_through_the_same_entry_schema():
    import json

    from pipeline.transforms.strategy.ability_events import EntryCopy
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input

    source, template = steel()
    prompt = ability_prompt(card_input(source))
    raw = template.model_dump(by_alias=True)['abilities'][0]['effects'][0]['replace']
    for name in ('changes', 'entry'):
        examples = EntryCopy.model_fields[name].examples
        assert examples
        for example in examples:
            assert json.dumps(example, separators=(',', ':')) in prompt
            EntryCopy.model_validate(raw | {name: example})
