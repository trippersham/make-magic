"""One cited copy effect at a time, conditional on its graph prerequisites.

The fixture holds the relevant Scryfall face fields. The tests supply the
interpretations and admitted ability references independently of Oracle text.
"""

import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.copy_values import (
    CopyChanges,
    CopyRule,
    CopyTypes,
    Entry,
    Reference,
    printed,
    project,
)
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.provision_characteristics import CharacteristicsBase, CharacteristicsColors

FACES = json.loads((Path(__file__).parent / 'fixtures' / 'copy_values.json').read_text())
DOG = 'Isamaru, Hound of Konda'
SHELOB = 'Shelob, Child of Ungoliant'


def face(name):
    return dict(name=name, **FACES[name])


def ref(name, ability, **fields):
    return Reference(FACES[name]['oracle_id'], ability, **fields)


def original(name, *abilities):
    return printed(name, face(name), abilities)


def changes(**fields):
    wire = {
        'types': None,
        'add_supertypes': [],
        'nonlegendary': False,
        'base': None,
        'colors': None,
        'name': None,
        'grants': [],
    }
    value = CopyChanges.model_validate(wire | fields)
    assert CopyChanges.model_validate_json(value.model_dump_json()) == value
    return value


def stats(p, t):
    return CharacteristicsBase(kind='base-power-toughness', power=p, toughness=t)


def counters(counter='+1/+1', amount: int | Literal['X'] = 1, fragment=''):
    return Entry(event='counter-placed', counter=counter, amount=amount, fragment=fragment)


def cite(name, change=None, *, line=1, fragment='t:creature', **fields):
    issuer = FACES[name]
    return CopyRule(issuer['oracle_id'], line, issuer['oracle_text'].splitlines()[line - 1], fragment, change, **fields)


def choose(name, source, change=None, *, holder=None, grants=None, selection=None, **fields):
    rule = cite(name, change, **fields)
    yes, child = project(source, holder or name, face(name), rule, face(name), grants=grants, selection=selection)
    assert yes is True and child is not None
    return child


def food(source):
    kind = CopyTypes(operation='set', card_types=['Artifact'], subtypes=['Food'])
    return choose(
        SHELOB,
        source,
        changes(types=kind, grants=['grant']),
        holder='meal',
        line=3,
        grants={'grant': ref(SHELOB, 'eat')},
    )


def artifact(source):
    kind = CopyTypes(operation='add', card_types=['Enchantment'], subtypes=[])
    return choose('Copy Artifact', source, changes(types=kind), fragment='t:artifact')


def test_same_original_different_exceptions_and_selection_view():
    source = original('Spellskite', ref('Spellskite', 'redirect'))
    both, meal = artifact(source), food(source)
    assert both.face['type_line'] == 'Artifact Creature Enchantment — Phyrexian Horror'
    assert choose('Clone', both).abilities == both.abilities == source.abilities
    assert meal.face['type_line'] == 'Artifact — Food'
    assert meal.abilities == (*source.abilities, ref(SHELOB, 'eat'))

    prior = artifact(meal)
    assert prior.face['type_line'] == 'Artifact Enchantment — Food'
    clone = face('Clone')
    args = prior, 'child', clone, cite('Clone'), clone
    assert project(*args) == (False, None)
    animated = dict(prior.face, type_line='Artifact Enchantment Creature — Food', counters=3, tapped=True, power='9')
    assert project(*args, selection=('wrong', animated)) == (False, None)
    assert project(*args, selection=(prior.holder, {})) == (None, None)
    child = choose('Clone', prior, selection=(prior.holder, animated))
    assert child.face == prior.face and child.abilities == meal.abilities
    assert child.route == (
        (FACES[SHELOB]['oracle_id'], 3, 'Spellskite', 'meal'),
        (FACES['Copy Artifact']['oracle_id'], 1, 'meal', 'Copy Artifact'),
        (clone['oracle_id'], 1, 'Copy Artifact', 'Clone'),
    )
    assert source.face['type_line'] == 'Artifact Creature — Phyrexian Horror'


def test_base_replaces_only_the_defining_ability():
    size = ref('Tarmogoyf', 'size', defines='power-toughness')
    source = original('Tarmogoyf', size)
    plain = choose('Clone', source)
    assert plain.abilities == (size,) and plain.face['power'] == '*'
    fixed = choose('Quicksilver Gargantuan', source, changes(base=stats(7, 7)))
    assert (fixed.face['power'], fixed.face['toughness']) == ('7', '7')
    assert not fixed.abilities and not choose('Clone', fixed).abilities


def test_type_addition_preserves_changeling_and_replacement_keeps_unrelated_abilities():
    name = 'Amoeboid Changeling'
    source = original(name, ref(name, 'changeling', defines='types'), ref(name, 'add'), ref(name, 'remove'))
    types = CopyTypes(operation='add', card_types=[], subtypes=['Shapeshifter', 'Rogue'])
    added = choose('Glasspool Mimic', source, changes(types=types))
    assert added.abilities == source.abilities
    assert added.face['type_line'] == 'Creature — Shapeshifter Rogue'
    assert food(added).abilities == (*source.abilities[1:], ref(SHELOB, 'eat'))


def test_status_and_raw_indexes_cannot_confer_abilities_or_leak_to_a_child():
    card = face(DOG)
    status = {
        'counters': 3,
        'tapped': True,
        'controller': 'A',
        'attacking': True,
        'abilities': ['other'],
        'token': True,
    }
    source = printed('original', card | status)
    assert source.face.keys().isdisjoint(status)
    assert source.face.keys().isdisjoint({'keywords', 'oracle_text'})
    meal = food(source)
    assert meal.face['type_line'] == 'Legendary Artifact — Food' and meal.abilities == (ref(SHELOB, 'eat'),)
    meal.face['colors'].clear()
    assert card['colors'] == source.face['colors'] == ['W']


@pytest.mark.parametrize('source,creature', [('Grizzly Bears', True), ('Forest', False)])
def test_moritte_checks_the_projected_face_and_entry_does_not_transfer(source, creature):
    name = 'Moritte of the Frost'
    original_face = original(source)
    view = (source, dict(original_face.face, type_line='Land Creature — Forest')) if not creature else None
    grant = ref(name, 'changeling', defines='types')
    entry = counters(amount=2, fragment='t:creature')
    result = choose(
        name,
        original_face,
        changes(add_supertypes=['Legendary', 'Snow']),
        line=2,
        fragment='t:permanent',
        creature_changes=changes(grants=['add_type']),
        grants={'add_type': grant},
        entry=(entry,),
        selection=view,
    )
    if creature:
        assert result.face['type_line'] == 'Legendary Snow Creature — Bear'
        assert result.abilities == (grant,) and result.entry == (entry,)
        again = choose('Clone', result)
        assert again.abilities == (grant,) and not again.entry
    else:
        assert result.face['type_line'] == 'Legendary Snow Basic Land — Forest'
        assert not result.abilities and not result.entry


def test_only_the_terminal_choice_supplies_entry_actions():
    # CR 707.9e. Two alternative terminal results on the same entrant.
    ego = choose('Altered Ego', original('Protean Raider'), line=2, entry=(counters(amount='X'),))
    other = choose('Protean Raider', original('Grizzly Bears'), holder=ego.holder)
    assert ego.entry[0].amount == 'X' and other.holder == ego.holder
    assert not other.entry and not choose('Clone', ego).entry


@pytest.mark.parametrize(
    'source,kind,counter', [(DOG, 'Creature — Dog', '+1/+1'), ('Jace Beleren', 'Planeswalker — Jace', 'loyalty')]
)
def test_spark_double(source, kind, counter):
    spark = choose(
        'Spark Double',
        original(source),
        changes(nonlegendary=True),
        fragment='(t:creature or t:planeswalker)',
        entry=(counters(fragment='t:creature'), counters('loyalty', fragment='t:planeswalker')),
    )
    assert [e.counter for e in spark.entry] == [counter]
    again = choose('Clever Impersonator', spark, fragment='-t:land')
    assert not again.entry and again.face['type_line'] == kind


def test_retain_color_and_set_name_preserve_grant_sources():
    first, second = 'Vesuvan Doppelganger', 'Sakashima the Impostor'
    source = original('Grizzly Bears')
    blue = choose(first, source, changes(colors='retain', grants=['ability']), grants={'ability': ref(first, 'upkeep')})
    named = choose(
        second,
        blue,
        changes(name=second, add_supertypes=['Legendary'], grants=['ability']),
        grants={'ability': ref(second, 'return')},
    )
    result = choose('Clone', named)
    assert result.face['name'] == second and result.face['colors'] == ['U']
    assert (
        result.face['mana_cost'] == source.face['mana_cost'] and result.face['type_line'] == 'Legendary Creature — Bear'
    )
    assert result.abilities == (ref(first, 'upkeep'), ref(second, 'return'))


def test_color_exceptions_distinguish_missing_and_colorless():
    name = 'Transguild Courier'
    source = original(name, ref(name, 'all', defines='color'))
    rule = cite('Vesuvan Doppelganger', changes(colors='retain'))
    issuer = face('Vesuvan Doppelganger')
    assert project(source, 'copy', {}, rule, issuer) == (None, None)
    with pytest.raises(ValueError):
        project(source, 'copy', {'colors': ['unknown']}, rule, issuer)
    ok, result = project(source, 'copy', {'colors': []}, rule, issuer)
    assert ok and result and result.face['colors'] == [] and not result.abilities
    # Synthetic setter exercises the same dimension with an explicit color set.
    red = changes(colors=CharacteristicsColors(kind='colors', colors=['R']))
    assert not choose('Clone', source, red).abilities
    replaced = choose('Clone', original('Dryad Arbor'), red)
    assert replaced.face['colors'] == ['R'] and 'color_indicator' not in replaced.face


def test_linked_choice_belongs_to_each_new_holder():
    name = 'Quirion Elves'
    source = original(name, ref(name, 'color'), ref(name, 'green'), ref(name, 'chosen', requires_choice='color'))
    granted = ref('Unstable Shapeshifter', 'copy')
    changed = choose('Unstable Shapeshifter', source, changes(grants=['keep']), grants={'keep': granted})
    later = choose('Clone', changed)
    assert later.abilities == (*source.abilities, granted)

    def link(values):
        (consumer,) = [a for a in values.abilities if a.requires_choice]
        assert any(a.id == consumer.requires_choice and a.source == consumer.source for a in values.abilities)
        return values.holder, consumer.source, consumer.requires_choice

    assert len({link(source), link(changed), link(later)}) == 3


def test_mindlink_mech_preserves_inherited_types_and_granted_ability():
    name = 'Veteran Motorist'
    source = original(name, ref(name, 'scry'), ref(name, 'crew_bonus'))
    flying = ref('Mindlink Mech', 'flying')
    types = CopyTypes(operation='add', card_types=['Artifact'], subtypes=['Vehicle'])
    mech = choose(
        'Mindlink Mech',
        source,
        changes(base=stats(4, 3), types=types, grants=['wings']),
        line=2,
        fragment='t:creature -t:legendary',
        grants={'wings': flying},
    )
    assert compile_fragment('t:artifact t:creature t:vehicle t:dwarf')(mech.face)
    assert choose('Clone', mech).abilities == (*source.abilities, flying)
    assert (mech.face['power'], mech.face['toughness']) == ('4', '3')


@pytest.mark.parametrize(
    'name,line,operation,suffix,abilities,expected',
    [
        ('Myrkul, Lord of Bones', 2, 'set', ('Enchantment',), (), 'Legendary Enchantment'),
        ("Machine God's Effigy", 1, 'set', ('Artifact',), ('mana',), 'Legendary Artifact'),
        ('Imposter Mech', 1, 'set', ('Artifact', 'Vehicle'), ('crew_3',), 'Legendary Artifact — Vehicle'),
        ('Phyrexian Metamorph', 2, 'add', ('Artifact',), (), 'Legendary Creature Artifact — Dog'),
        ('Phantasmal Image', 1, 'add', ('Illusion',), ('sacrifice',), 'Legendary Creature — Dog Illusion'),
        ('Visage Bandit', 1, 'add', ('Shapeshifter', 'Rogue'), (), 'Legendary Creature — Dog Shapeshifter Rogue'),
        ('Cursed Mirror', 2, None, (), ('haste',), 'Legendary Creature — Dog'),
        ("Dack's Duplicate", 1, None, (), ('haste', 'dethrone'), 'Legendary Creature — Dog'),
        ('Progenitor Mimic', 1, None, (), ('upkeep',), 'Legendary Creature — Dog'),
        ('Helm of the Host', 1, 'remove-legendary', (), (), 'Creature — Dog'),
    ],
)
def test_creature_transfer(name, line, operation, suffix, abilities, expected):
    head = [t for t in suffix if t in ('Artifact', 'Enchantment')]
    types = (
        CopyTypes(operation=operation, card_types=head, subtypes=[s for s in suffix if s not in head])
        if suffix
        else None
    )
    grants = {key: ref(name, key) for key in abilities}
    exception = changes(types=types, nonlegendary=operation == 'remove-legendary', grants=list(grants))
    child = choose(name, original(DOG), exception, line=line, grants=grants)
    assert child.face['type_line'] == expected and child.face['name'] == DOG
    assert child.abilities == tuple(grants.values())
    again = choose('Clever Impersonator', child, fragment='-t:land')
    assert again.face == child.face and again.abilities == child.abilities


@pytest.mark.parametrize(
    'name,head,tail,expected',
    [
        ('Copy Land', ['Enchantment'], [], 'Basic Land Enchantment — Forest'),
        ('Echoing Deeps', [], ['Cave'], 'Basic Land — Forest Cave'),
    ],
)
def test_land_transfer(name, head, tail, expected):
    types = CopyTypes(operation='add', card_types=head, subtypes=tail)
    land = choose(name, original('Forest'), changes(types=types), fragment='t:land')
    assert land.face['type_line'] == expected and 'tapped' not in land.face
    assert compile_fragment('t:land t:forest')(land.face)


def test_volrath_transfer():
    name = 'Volrath, the Shapestealer'
    source = original('Tarmogoyf', ref('Tarmogoyf', 'size', defines='power-toughness'))
    copy = ref(name, 'copy')
    copied = choose(name, source, changes(base=stats(7, 5), grants=['keep']), line=2, grants={'keep': copy})
    assert (copied.face['power'], copied.face['toughness']) == ('7', '5')
    assert copied.abilities == (copy,)


def test_identity_and_citation_are_required():
    source = original('Spellskite')
    issuer = face('Sculpting Steel')
    rule = cite('Sculpting Steel', fragment='t:artifact')
    assert project(source, source.holder, issuer, rule, issuer) == (False, None)
    assert project(source, '', issuer, rule, issuer) == (None, None)
    assert project(replace(source, holder=''), 'copy', issuer, rule, issuer) == (None, None)
    assert project(source, 'copy', issuer, rule, issuer, selection=('', source.face)) == (None, None)
    with pytest.raises(ValueError):
        project(source, 'copy', issuer, rule, face('Clone'))
    for stale in (replace(rule, line=0), replace(rule, line=2), replace(rule, clause='Unrelated.')):
        with pytest.raises(ValueError):
            project(source, 'copy', issuer, stale, issuer)


def test_grants_must_resolve_to_this_issuer_including_inactive_branches():
    issuer = face('Sculpting Steel')
    source = original('Spellskite')
    forged = changes(grants=['absent'])
    rule = cite('Sculpting Steel', forged, fragment='t:artifact')
    for bindings in (None, {'other': ref('Sculpting Steel', 'other')}, {'absent': ref('Clone', 'ability')}):
        with pytest.raises(ValueError, match='grant'):
            project(source, 'copy', issuer, rule, issuer, grants=bindings)
    with pytest.raises(ValueError, match='grant'):
        choose('Moritte of the Frost', original('Forest'), line=2, fragment='t:land', creature_changes=forged)
    with pytest.raises(ValueError, match='grant'):
        choose(
            'Moritte of the Frost',
            source,
            forged,
            line=2,
            creature_changes=forged,
            grants={'absent': ref('Moritte of the Frost', 'changeling')},
        )


def test_unknown_copiable_type_cannot_be_inferred_from_selection():
    source = printed('object', {'name': 'Incomplete'})
    issuer = face('Clone')
    selection = ('object', face(DOG))
    for rule in (
        cite('Clone', changes(nonlegendary=True)),
        cite('Clone', creature_changes=changes(base=stats(2, 2))),
        cite('Clone', entry=(counters(fragment='t:creature'),)),
    ):
        assert project(source, 'copy', issuer, rule, issuer, selection=selection) == (None, None)


def test_closed_required_wire_and_invalid_changes():
    for model in (CopyChanges, Entry):
        schema = model.model_json_schema()
        for shape in (schema, *schema.get('$defs', {}).values()):
            if shape.get('type') == 'object':
                assert shape['additionalProperties'] is False
                assert shape['required'] == list(shape['properties'])
    with pytest.raises(ValidationError):
        CopyChanges.model_validate({})
    for bad in (
        {'tapped': True},
        {'name': ' '},
        {'grants': ['same', 'same']},
        {'grants': ['no spaces']},
        {'grants': [{'source': 'issuer', 'id': 'phantom'}]},
        {'add_supertypes': ['Creature']},
        {'add_supertypes': ['Snow', 'Snow']},
        {'add_supertypes': ['Legendary'], 'nonlegendary': True},
    ):
        with pytest.raises(ValidationError):
            changes(**bad)
    for operation, head, tail in (
        ('set', [], ['Food']),
        ('add', [], []),
        ('set', ['Food'], []),
        ('add', ['Legendary'], []),
        ('add', ['Artifact', 'artifact'], []),
        ('add', [], ['Creature']),
        ('add', [], ['Food — Treasure']),
    ):
        with pytest.raises(ValidationError):
            CopyTypes.model_validate({'operation': operation, 'card_types': head, 'subtypes': tail})
    for amount in (-1, True, '2'):
        with pytest.raises(ValidationError):
            Entry.model_validate(counters().model_dump() | {'amount': amount})


def test_cite_exact_clause_inside_the_owning_line_only():
    name = 'Myrkul, Lord of Bones'
    issuer = face(name)
    source = original(DOG)
    rule = cite(name, changes(types=CopyTypes(operation='set', card_types=['Enchantment'], subtypes=[])), line=2)
    clause = rule.clause.split('. ')[1]
    bound = replace(rule, clause=clause)
    yes, result = project(source, 'token', {}, bound, issuer)
    assert yes and result and result.face['type_line'] == 'Legendary Enchantment'
    for stale in (
        replace(bound, line=1),
        replace(bound, clause=clause.lower()),
        replace(bound, clause=' '),
        replace(bound, clause=issuer['oracle_text']),
    ):
        with pytest.raises(ValueError):
            project(source, 'token', {}, stale, issuer)


def test_branch_conditions_use_the_result_of_the_unconditional_change():
    # Synthetic combinations isolate evaluation order from issuer-specific behavior.
    same = changes(add_supertypes=['Snow'])
    source = original('Forest')
    result = choose('Moritte of the Frost', source, same, line=2, fragment='t:land', creature_changes=same)
    assert result.face['type_line'] == 'Snow Basic Land — Forest'
    made_creature = changes(types=CopyTypes(operation='add', card_types=['Creature'], subtypes=[]))
    result = choose('Moritte of the Frost', source, made_creature, line=2, fragment='t:land', creature_changes=same)
    assert result.face['type_line'] == 'Snow Basic Land Creature — Forest'


def test_token_marker_and_status_are_not_copiable():
    source = printed('food', {'type_line': 'Token Artifact — Food', 'token': True, 'tapped': True})
    child = choose('Sculpting Steel', source, fragment='t:artifact')
    assert child.face == {'type_line': 'Artifact — Food'}
