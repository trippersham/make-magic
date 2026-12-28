"""The public extraction contract accepts checked CEL against bound evidence."""

import json

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_participants import Guard
from pipeline.transforms.strategy.event_evidence import Endpoint, Observation, SourceAbilityId


def authored(source):
    return Guard.model_validate({'condition': source, 'slot': 'object', 'fragment': '', 'snapshot': 'objects'})


def test_schema_exposes_only_the_expression_and_subject():
    wire = Extraction.model_json_schema()
    assert set(wire['$defs']['Guard']['properties']) == {'condition', 'slot', 'snapshot', 'fragment'}
    assert (
        not {
            'NumericComparison',
            'Threshold',
            'ObjectComparison',
            'Membership',
            'Comparison',
            'CauseComparison',
            'PlayerComparison',
        }
        & wire['$defs'].keys()
    )
    with pytest.raises(ValidationError):
        Guard.model_validate({'bind': [], 'mv_above': None, 'fragment': '', 'slot': 'object', 'snapshot': 'objects'})


@pytest.mark.parametrize(
    'bad',
    [
        'true || event.invented',
        'event.token == 1',
        'candidate.power < 1',
        'candidate.resolution.power',
        'candidate.resolution.power < "3"',
        '1 == 1',
        'actor.identity == candidate.identity',
        'event.source_ability < action.source_ability',
        'event["token"]',
        'dyn(event.token) == 1',
        'has(event.token)',
        'event.token || has(event.cast)',
        'event.token &&',
        'event.token && [1,2].exists(x, x == 1)',
        'event.actor == "x\\u0000y"',
        'event.token\0 || true',
        'event.token || ' * 600 + 'event.cast',
    ],
)
def test_unknown_unbound_and_mistyped_conditions_are_admission_errors(bad):
    with pytest.raises(ValidationError):
        authored(bad)


def test_cel_distinguishes_incomplete_evidence_from_a_decisive_result():
    guard = authored('!event.token && (event.cast || event.actor == "you")').as_guard()
    assert guard.check({'token': False, 'actor': 'you'}, {}) is True
    assert guard.check({'actor': 'you'}, {}) is None
    assert guard.check({'token': True}, {}) is False
    assert guard.check({'token': False, 'actor': 'opponent'}, {}) is None
    assert guard.check({'token': False, 'actor': 'opponent', 'cast': False}, {}) is False
    assert guard.check({'token': 0, 'actor': 'you'}, {}) is None


def test_whir_guard_uses_the_proposed_cast_and_the_resolution_snapshot():
    from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT
    from pipeline.transforms.strategy.typed_guards import AnnouncedValue

    condition = 'candidate.resolution.mana_value <= announcement.X'
    with pytest.raises(ValidationError):
        authored(condition)
    guard = Guard.model_validate(
        {'condition': condition, 'slot': 'object', 'fragment': '', 'snapshot': 'objects'},
        context=HISTORICAL_INPUT,
    )
    assert json.loads(guard.model_dump_json())['condition'] == condition
    port = Endpoint(
        event='search-library',
        subject='deck',
        actor='you',
        fragment='t:artifact',
        snapshot='resolution',
        guards=[guard.as_guard()],
    )
    source = SourceAbilityId(0, None, None, 1, None)

    def ask(mv, x, *, claim=source, cast='a', card_type='Artifact'):
        evidence = AnnouncedValue(claim, cast, x)
        facts = {'object': 'member', 'actor': 'you', 'cast_id': 'a', 'mana_value': 0, 'announced_x': 99}
        printed = {'member': {'type_line': 'Artifact', 'cmc': 0}}
        snapshot = {'member': {'type_line': card_type, 'cmc': mv}}
        obs = Observation(port.event, facts, printed, snapshot, action=source, announcement=evidence)
        return obs.check(port, holder='issuer', producer=True)

    assert ask(5, 4) is False
    assert ask(5, 5) is True
    assert ask(5, 5, card_type='Land') is False
    assert ask(5, None) is None
    assert ask(None, 5) is None
    assert ask(0, 0) is True
    assert ask(1, 0) is False
    assert ask(5, 5, cast='b') is None
    assert ask(5, 5, claim=source._replace(occurrence=2)) is None
    assert ask(5, 5) is True


def test_fractional_values_and_constants_keep_exact_order():
    guard = authored('candidate.objects.power < 3 && event.count > 9007199254740992').as_guard()
    facts = {'count': 2**53 + 1, 'object': 'a'}
    assert guard.check(facts, {'a': {'power': 2.5}}) is True
    assert guard.check(facts, {'a': {'power': 3}}) is False
    assert guard.check({**facts, 'count': 2**53}, {'a': {'power': 2.5}}) is False
    assert guard.check(facts, {'a': {'power': 2.5}}) is True


def test_mandatory_evidence_survives_only_if_every_alternative_requires_it():
    same = 'event.source_ability == action.source_ability'

    def proves(source):
        program = authored(source).as_guard().program
        assert program is not None
        return program.requires_same('action.source_ability', 'event.source_ability')

    assert proves(same)
    assert proves(f'({same} && event.cast) || ({same} && event.token)')
    assert not proves(f'{same} || event.cast')
    assert not proves(f'!({same})')
    assert not proves('event.source_ability == event.source_ability')
    assert not proves('event.object_name == "event.source_ability == action.source_ability"')


def test_out_of_range_counts_keep_exact_order_against_constants_and_each_other():
    guard = authored('event.count > 1 && event.count < event.amount').as_guard()
    assert guard.check({'count': 2**100, 'amount': 2**100 + 1}, {}) is True
    assert guard.check({'count': 2**100, 'amount': 2**100}, {}) is False


@pytest.mark.parametrize(
    'bad',
    [
        'event.attached_to < event.attack_target',
        'event.selected_controller == event.actor',
        'event.selected_object == event.object',
        'event.actor in ["you", 7]',
        'event.count in ["7"]',
    ],
)
def test_unscoped_selections_or_incompatible_domains_fail_admission(bad):
    with pytest.raises(ValidationError):
        authored(bad)


def test_reversed_role_equality_proves_a_link_but_a_literal_does_not():
    link = authored('event.source == event.dealer').as_guard()
    assert link.links('dealer', 'source')
    assert not authored('event.dealer == "$source"').as_guard().links('dealer', 'source')
    assert not authored('event.source == event.dealer || event.token').as_guard().links('dealer', 'source')


def test_searching_does_not_discard_the_source_guard_with_the_card_filter():
    from pipeline.transforms.strategy.conditional_edges import _searcher

    selected = Endpoint(
        event='search-library',
        subject='deck',
        origin='library',
        actor='you',
        fragment='t:land',
        guards=[
            authored('event.source_ability == action.source_ability').as_guard(),
            authored('candidate.resolution.mana_value <= action.effective_x').as_guard(),
        ],
    )
    search = _searcher(selected)
    source = SourceAbilityId(0, None, None, 2, None)

    def check(cause):
        obs = Observation(
            search.event, {'actor': 'you', 'origin': 'library', 'object': 'me'}, {}, cause=cause, action=source
        )
        return obs.check(search, holder=None, producer=True)

    assert check(source) is True
    assert check(source._replace(position=1)) is False
    assert check(None) is None


@pytest.mark.parametrize(
    'condition',
    [
        'event.dealer == event.trigger_dealer',
        'event.trigger_dealer == event.dealer',
        'event.token || event.trigger_dealer == event.dealer',
    ],
)
def test_flat_trigger_claim_cannot_supply_the_incoming_dealer(condition):
    guard = authored(condition).as_guard()
    assert guard.check({'dealer': 'x', 'trigger_dealer': 'x', 'token': False}, {}) is None


@pytest.mark.parametrize(
    'source',
    [
        'event.origin == "libary"',
        'event.targeting_kind == "permanent"',
        'event.destination in ["battlefield", "graveryard"]',
        'event.token < true',
        'event.origin == event.targeting_kind',
        'event.actor == ""',
    ],
)
def test_restrictions_reject_unbound_domain_values(source):
    with pytest.raises(ValidationError):
        authored(source)


def test_enumerated_fields_keep_their_declared_domains():
    guard = authored('event.origin in ["library", "graveyard"] && event.targeting_kind == "ability"').as_guard()
    assert guard.check({'origin': 'library', 'targeting_kind': 'ability'}, {}) is True
    assert guard.check({'origin': 'hand', 'targeting_kind': 'ability'}, {}) is False
    assert guard.check({'origin': 'libary', 'targeting_kind': 'ability'}, {}) is None


def test_json_guards_are_confined_to_explicit_replay_boundaries():
    from pipeline.transforms.strategy.bindings import Guard as CompiledGuard

    with pytest.raises(ValidationError):
        CompiledGuard.model_validate({'bind': {'cast': True}})
