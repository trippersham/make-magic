"""Exercise the CEL guidance from the live request through the direct graph."""

import json
import re

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy import typed_guards
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_participants import Guard
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, MANA


def test_guard_operands_match_live_admission_even_in_unreachable_arms():
    prompt = author.ability_prompt(author.card_input(SOURCE))
    fields = typed_guards.guidance()
    assert prompt.count(fields) == 1
    admitted = {}
    for name, domain in typed_guards.domains(replay=True).items():
        try:
            Guard(fragment='', slot='object', snapshot='objects', condition=f'false && {name} == {name}')
        except ValidationError:
            assert (
                name == 'announcement.X'
                or (CANONICAL and name == 'event.charge_counters')
                or name.startswith('history.')
                or name in {'event.selected_object', 'event.selected_controller'}
            )
            assert name not in prompt
        else:
            admitted[name] = domain
    assert set(admitted) == typed_guards.types().keys() - {'event.selected_object', 'event.selected_controller'}
    rows = re.findall(r'^- Guard \(([^)]+)\) — (.+)$', fields, re.M)
    assert {name: domain for domain, names in rows for name in names.split(', ')} == admitted


def test_action_windows_only_teach_the_operands_the_graph_supplies():
    prompt = author.ability_prompt(author.card_input(SOURCE))
    rows = re.findall(r'^- ActionRestriction \(([^)]+)\) — (.+)$', prompt, re.M)
    assert {kind: set(names.split(', ')) for kind, names in rows} == {
        'sorcery-timing': {'event.priority', 'event.own_main_phase', 'event.empty_stack'},
        'players-lost': {'event.players_lost'},
        'unspent-mana': {'event.unspent_mana'},
        'charge-counters': {'holder.counters["charge"]' if CANONICAL else 'event.charge_counters'},
        **(
            {
                'own-turn': {'event.own_turn'},
                'opponent-turn': {'event.opponent_turn'},
                'actor-off-turn': {'event.actor', 'event.turn_player'},
                'trigger-limit': {'event.prior_triggers'},
            }
            if CANONICAL
            else {}
        ),
    }


def test_guard_examples_come_from_the_author_schema():
    prompt = author.ability_prompt(author.card_input(SOURCE))
    pattern = r'`(!?event\.[^`]+)`'
    inline = re.findall(pattern, prompt)
    definitions = Extraction.model_json_schema()['$defs']
    examples = definitions['Guard']['properties']['condition'].get('examples')
    pending = re.findall(pattern, definitions['PendingReplacement']['description'])
    assert examples and set(inline) == set(examples + pending)
    for expression in inline:
        Guard(fragment='', slot='object', snapshot='objects', condition=expression)
    assert '{{' not in prompt


def test_whole_example_distinguishes_two_activations_on_the_same_holder(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    prompt = author.ability_prompt(author.card_input(SOURCE))
    (raw,) = [line for line in prompt.splitlines() if line.startswith('{"abilities":')]
    checked_document(raw.encode(), Extraction.model_json_schema())
    doc = Extraction.model_validate_json(raw)
    assert doc.model_dump(mode='json', by_alias=True) == json.loads(raw)
    text = 'Whenever you activate a nonmana ability, draw a card.'
    assert text in prompt
    listener = card('Listener', 'Enchantment', text)
    supplier = card('Supplier', 'Artifact', '{T}: Draw a card.\n' + ADD)
    if CANONICAL:
        from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
        from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
        from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

        price = dict(BASE, events=[TAP])
        draw = activate(price)
        mana = dict(activate(price, effect(MANA)), line=2)
    else:
        draw = dict(ACTIVATE, moves_library=True, effects=[DRAW])
        mana = dict(ACTIVATE, line=2, effects=[MANA])
    graph = deck((listener, doc), (supplier, packet(draw, mana)))
    assert not graph.gaps
    target = Selector(0, 'draw-a-card', line=1, trigger='ability-activated')
    for line, expected in ((1, 'supported'), (2, 'incompatible'), (1, 'supported')):
        source = Selector(1, 'ability-activated', line=line)
        assert observe(graph, source, target, participant=1).status == expected
    bad = json.loads(raw)
    guard = bad['abilities'][0]['triggers'][0]['match']['guards'][0]
    original = guard['condition']
    guard['condition'] = None
    unguarded = deck((listener, Extraction.model_validate(bad)), (supplier, packet(draw, mana)))
    assert not unguarded.gaps
    assert observe(unguarded, Selector(1, 'ability-activated', line=2), target, participant=1).status == 'supported'
    guard['condition'] = original + ' || (false && event.selected_controller == event.actor)'
    with pytest.raises(ValidationError):
        Extraction.model_validate(bad)


def test_pair_binding_examples_are_supplied_to_the_author():
    from pipeline.transforms.strategy.joint_selection import JointParticipant

    prompt = author.ability_prompt(author.card_input(SOURCE))
    examples = JointParticipant.model_fields['joint_condition'].examples
    assert examples and 'joint_with' in prompt
    for condition in examples:
        assert json.dumps(condition) in prompt


def test_specialized_examples_round_trip_through_the_real_prompt():
    from pipeline.transforms.strategy import provision_copies, provision_exchange

    prompt = author.ability_prompt(author.card_input(SOURCE))
    for model in (provision_copies.CopyTargets, provision_copies.ReturnOriginal, provision_exchange.ExchangeControl):
        examples = model.model_json_schema().get('examples')
        assert examples, model
        for raw in examples:
            canonical = model.model_validate(raw).model_dump_json(by_alias=True)
            assert canonical in prompt
            assert json.loads(canonical) == raw


def test_printed_keyword_and_resolution_terms_are_taught_from_provider_types():
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import provision_regulation as rules

    prompt = author.ability_prompt(author.card_input(SOURCE))
    schema = ac.Extraction.model_json_schema()
    for model in (ac.CompanionKeyword, rules.AllowImmediate):
        examples = schema['$defs'][model.__name__].get('examples')
        assert examples, model
        for raw in examples:
            canonical = model.model_validate(raw).model_dump_json(by_alias=True)
            assert canonical in prompt and json.loads(canonical) == raw
    description = ac.PrintedKeyword.model_fields['clause'].description
    assert description and description in prompt
    assert 'For every other standalone shared rule' not in prompt


@pytest.mark.skipif(not CANONICAL, reason='Canonical bound evidence')
def test_bound_occurrences_and_intrinsic_choices_are_taught_at_their_owning_fields():
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy import ability_participants as participant
    from pipeline.transforms.strategy import provision_move, provision_permissions, provision_prices

    prompt = author.ability_prompt(author.card_input(SOURCE))
    for model in (provision_move.CounterMove, provision_prices.ManaCostWaiver, provision_permissions.UntapProhibition):
        for sample in model.model_json_schema()['examples']:
            assert model.model_validate(sample).model_dump_json(by_alias=True) in prompt
    for model, field in (
        (ac.CollectionTrigger, 'role'),
        (ac.InterveningStep, 'intervening_if'),
        (ev.ConditionalMultiply, 'condition'),
        (ev.PlacementResult, 'quantity'),
        (participant.BoundChange, 'condition'),
    ):
        info = model.model_fields[field]
        assert info.description and info.description in prompt
        for sample in info.examples or ():
            assert json.dumps(sample, separators=(',', ':')) in prompt
    assert 'frequency' not in Extraction.model_json_schema()['$defs']['CollectionTrigger']['properties']


@pytest.mark.skipif(not CANONICAL, reason='Canonical collection role')
def test_arrival_guidance_distinguishes_the_owner_from_the_actor():
    from pipeline.transforms.strategy.ability_contract import CollectionTrigger, Trigger

    prompt = author.ability_prompt(author.card_input(SOURCE))
    role = CollectionTrigger.model_fields['role'].description
    assert role and role in prompt
    (arrival,) = [
        row['match']
        for row in Trigger.model_json_schema()['examples']
        if row['match']['event'] == 'card-enters-graveyard'
    ]
    (guard,) = arrival['guards']
    assert arrival['actor'] == 'either' and guard['condition'] == 'event.object_owner == "you"'
    assert guard['condition'] in role and 'either' in role
