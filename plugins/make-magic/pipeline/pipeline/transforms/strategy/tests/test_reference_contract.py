"""Exercise the generated author contract at the same boundary as the provider."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, EMPTY, SPELL, TRIGGER, packet, ref, trigger


def test_event_and_ability_discriminators_lead_every_provider_shape():
    schema = ac.Extraction.model_json_schema()
    shapes = {k: v for k, v in schema['$defs'].items() if 'event' in v.get('properties', {})}
    assert {'DamageMatch', 'DamageResult', 'PlayerPrior', 'HolderEndpoint', 'MoveMatch'} <= shapes.keys()
    for name, shape in shapes.items():
        keys = list(shape['properties'])
        assert keys[0] == 'event', name
        assert shape['required'] == keys, name
    for name in ('ActivatedAbility', 'TriggeredAbility', 'SpellAbility', 'StaticAbility'):
        keys = list(schema['$defs'][name]['properties'])
        assert keys[0] == 'kind' and keys[-1] == 'effects'
    for a in shapes.values():
        for b in shapes.values():
            left, right = a['properties'], b['properties']
            assert [k for k in left if k in right] == [k for k in right if k in left]


def test_order_changes_invalidate_author_identity(monkeypatch):
    before = machine_vocab.author_contract()
    schema = ac.Extraction.model_json_schema()
    fields = schema['$defs']['DamageMatch']['properties']
    fields['event'] = fields.pop('event')
    monkeypatch.setattr(ac.Extraction, 'model_json_schema', lambda: schema)
    machine_vocab.author_contract.cache_clear()
    try:
        assert machine_vocab.author_contract() != before
    finally:
        machine_vocab.author_contract.cache_clear()


@pytest.mark.parametrize(
    'bad',
    [
        [ref('search', via='owner')],
        [ref('search', via='equipped')],
        [ref(['first', 'second'])],
        [ref('first'), ref('second')],
    ],
)
def test_prerequisite_has_one_operation_and_no_participant_transform(bad):
    doc = dict(EMPTY, abilities=[dict(SPELL, effects=[dict(DRAW, after=bad)])])
    assert not Draft202012Validator(ac.Extraction.model_json_schema()).is_valid(doc)
    with pytest.raises(ValidationError):
        ac.Extraction.model_validate_json(json.dumps(doc))


def test_compiled_model_and_author_agree_on_key_order():
    entry = trigger('creature-attacks')
    document = packet(dict(TRIGGER, triggers=[entry], effects=[DRAW]))
    ability = json.loads(ac.Extraction.model_validate(document).model_dump_json())['abilities'][0]
    assert next(iter(ability)) == 'kind'
    assert next(iter(ability['triggers'][0]['match'])) == next(iter(ability['effects'][0])) == 'event'


def test_every_result_role_requires_an_available_compatible_supplier():
    """Mutate one port at a time, keeping every other assignment valid.

    This checks resolution before source verification. A valid reference
    still needs a printed ability and a compatible deck witness.
    """
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_lowering import lower
    from pipeline.transforms.strategy.ability_resolution import Supply, route_scope
    from pipeline.transforms.strategy.tests.test_ability_contract import catalog_results

    scope = route_scope({}, 'spell', None)
    scope.put('skill', [Supply('ability', {'actor': 'you', 'subject': 'deck', 'fragment': ''})])
    obj = {'actor': 'either', 'subject': 'deck', 'fragment': ''}
    scope.put('pick', [Supply('object', obj)])
    scope.put('top', [Supply('object', dict(obj, origin='library', destination='hand'), selection=True)])
    scope.put('exiled', [Supply('object', dict(obj, origin='exile', destination='hand'))])

    # These declarations require independent joint assignments or a
    # shared rule. A bare name must never stand in for that evidence.
    gaps = {
        'combat-damage-dealt',
        'creature-copied',
        'creature-exploited',
        'creature-fought',
        'equipment-unattached',
        'spell-copied',
        'token-created',
        'investigate',
        'card-cycled',
    }

    def bind(result):
        value = packet(dict(SPELL, effects=[result])).abilities[0].effects[0]
        return lower(value, scope, {}, {}, {}, text='', kind='spell')[0]

    for event, _, result in catalog_results():
        if event == 'became-target':
            continue  # Produced only by selection, never authored.
        value = packet(dict(SPELL, effects=[result])).abilities[0].effects[0]
        subject = 'pick'
        if isinstance(value, (ev.CountedResult, ev.PlayerResult, ev.LifeTotalResult, ev.SearchResult, ev.VoteResult)):
            subject = 'you'
        elif isinstance(value, (ev.ActivationResult, ev.CounterAbility)):
            subject = 'skill'
        elif isinstance(value, (ev.SpellResult, ev.CounterSpell, ev.CounterEither)):
            subject = 'action'
        elif event == 'card-put-into-hand':
            subject = 'top'
        elif event == 'card-moved-from-exile':
            subject = 'exiled'
        elif event == 'mana-produced':
            subject = 'self'
        if isinstance(value, ev.PlayResult):
            result.update(attribute=None, additional_plays=None)
        if isinstance(value, ev.RevealResult):
            result.update(from_top=None)
        if isinstance(value, ev.VoteResult):
            result.update(choice=None)
        names = {'source': 'self', 'placer': 'you', 'library_owner': 'you', 'subject': subject}
        fields = {k: ref(names.get(k, 'pick')) for k, v in result.items() if isinstance(v, dict) and 'from' in v}
        if event in gaps:
            with pytest.raises(ValueError):
                bind(result | fields)
            continue
        assert fields
        output = bind(result | fields).output
        assert output is not None and output.event == event
        for position in fields:
            for invalid in (ref('missing'), ref('self', 'destination')):
                with pytest.raises(ValueError):
                    bind(result | fields | {position: invalid})


def test_each_reference_position_has_a_reviewed_relationship_domain():
    """Discover reference sites by shape. New fields and transformations require a decision."""
    schema = ac.Extraction.model_json_schema()
    defs = schema['$defs']

    # Value operands have a closed origin domain of their own. They cannot
    # inherit player/attachment transformations from participant references.
    operands = {
        'AbilityIdentity',
        'ActorIdentity',
        'Characteristic',
        'NumericLiteral',
        'ObjectIdentity',
        'PlayerRelationship',
    }

    # Inspect the permitted pairs, independent of generic class names in $defs.
    def domain(field):
        if 'anyOf' in field:
            (field,) = field['anyOf']
        if '$ref' in field:
            return field['$ref'].split('/')[-1]
        return tuple(field['enum']) if 'enum' in field else field['const']

    values = {}
    for name, definition in defs.items():
        fields = definition.get('properties', {})
        if 'from' not in fields or 'via' in fields or name in operands:
            continue
        assert set(fields) in ({'from', 'property'}, {'from', 'property', 'plus'})
        key = (domain(fields['from']), domain(fields['property']), 'plus' in fields)
        assert key not in values
        values[key] = name
    (power,) = [k for k in values if k[1] == 'power']
    assert set(values) == {
        ('trigger', 'amount', False),
        ('trigger', ('amount', 'mana-spent'), False),
        ('SelectionName', 'count', False),
        ('SelectionName', 'mana_value', False),
        power,
        # Price consumes the chosen X. A result may consume a different value after modifiers.
        ('action', 'chosen_x', False),
        ('action', 'effective_x', False),
        ('action', ('chosen_x', 'effective_x'), True),
        *((('announcement', 'result', 'payment'), 'ScalarName', plus) for plus in (True, False)),
    }

    def sites(node):
        # Follow only inline alternatives. The referenced definition has
        # its own properties and is counted once, even when used repeatedly.
        if isinstance(node, list):
            for child in node:
                yield from sites(child)
        elif isinstance(node, dict):
            if '$ref' in node:
                target = defs[node['$ref'].split('/')[-1]]
                if 'from' in target.get('properties', {}) and 'via' in target['properties']:
                    yield target
            else:
                for child in node.values():
                    yield from sites(child)

    direct = {None}
    attached = direct | {'equipped', 'enchanted'}
    player = direct | {'owner', 'controller', 'controller-before-move', 'enchanted'}
    either = attached | player
    # The role a field may receive is independent of a particular card's
    # ability to supply it. For example, a player can be enchanted.
    by_field = {
        'attacking': direct,
        'chosen': direct,
        'source_exile': direct,
        'partner_exile': direct,
        'after': direct,
        'optional': direct,
        'pending': direct,
        'created_by': direct,
        'action': direct,
        'replacement': direct,
        'controller': player,
        'library_owner': player,
        'placer': player,
        'exploiter': attached,
        'sacrificed': attached,
        'first': attached,
        'second': attached,
        'same_as': attached,
        'binding': either,
        'returned': direct,
        'grant': direct,
        'sacrifice': direct,
        'copied': direct,
        'entry': direct,
        'placement': direct,
        'producer': direct,
        'player': direct,
        'mana': direct,
        'card': attached,
        'consequence': direct,
        'relative_to': direct,
        'choice': either,
        'participant': either,
    }
    by_owner = {
        'from': {values[power]: attached},
        'owner': {'LibraryCount': {'controller-before-move'}},
        'copy': {'SpellCopy': direct, 'CreatureCopy': attached},
        'original': {'SpellCopy': direct, 'CreatureCopy': attached, 'ReturnOriginal': direct},
        'source': {
            'InheritedGrant': either,
            'AuraSourceRecheck': direct,
            'AuraLinkedEnchant': direct,
            'AuraEnchantLoss': direct,
            'DamageResult': attached,
            'CombatDamageResult': attached,
            'AttachmentResult': attached,
            'DetachmentResult': attached,
        },
        'recipient': {
            'DamageResult': either,
            'CombatDamageResult': either,
            'AttachmentResult': either,
            'DetachmentResult': attached,
        },
        'subject': {
            **dict.fromkeys(
                ('TapSymbol', 'RemoveCounter', 'PlaceCounter', 'SacrificeSelf', 'ExileSelf', 'PayLife', 'PayEnergy'),
                direct,
            ),
            'ReplacementPlacement': direct,
            'ShuffleInto': player,
            'BlockingProhibition': direct,
            'ParticipantChange': direct,
            **dict.fromkeys(
                (
                    'ActivationResult',
                    'SpellResult',
                    'CounterAbility',
                    'CounterSpell',
                    'CounterUnlessPaid',
                    'CounterEither',
                    'DiscardResult',
                ),
                direct,
            ),
            **dict.fromkeys(
                (
                    'EntryResult',
                    'AttackingEntryResult',
                    'ManaResult',
                    'ObjectResult',
                    'StatChangeResult',
                    'PlayResult',
                    'ControlledReturnToPlay',
                    'ReturnToPlay',
                    'ReturnToZone',
                    'RevealResult',
                    'TokenResult',
                    'TypeGrantResult',
                ),
                attached,
            ),
            **dict.fromkeys(('CountedResult', 'PlayerResult', 'LifeTotalResult', 'SearchResult', 'VoteResult'), player),
            **dict.fromkeys(('GrantResult', 'PlacementResult'), either),
        },
    }
    observed = set()
    validator = Draft202012Validator(schema)
    for owner, shape in defs.items():
        for field, node in shape.get('properties', {}).items():
            for target in sites(node):
                observed.add(field)
                expected = by_field[field] if field in by_field else by_owner[field][owner]
                via = validator.evolve(schema=target['properties']['via'])
                assert {v for v in [*either, 'invalid'] if via.is_valid(v)} == expected, (owner, field)
    assert observed == by_field.keys() | by_owner.keys()


@pytest.mark.parametrize('field', ['original', 'copied'])
def test_selected_copy_references_one_specific_role(field):
    from pipeline.transforms.strategy.provision_copies import CopyTargets, ReturnOriginal

    model = ReturnOriginal if field == 'original' else CopyTargets
    schema = model.model_json_schema()
    valid = Draft202012Validator(schema)
    example = schema['examples'][0]
    assert valid.is_valid(example)
    model.model_validate(example)
    crossed = 'copy' if field == 'original' else 'original'
    for wrong in (
        ref('duplicate', crossed),
        ref('duplicate', 'recipient'),
        ref('duplicate'),
        ref(['one', 'two'], example[field]['role']),
    ):
        changed = {**example, field: wrong}
        assert not valid.is_valid(changed)
        with pytest.raises(ValidationError):
            model.model_validate(changed)
