"""An untrusted response must meet the whole contract before source admission."""

import json
from typing import Any

import pytest

from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.structured_author import GenerationError

SOURCE = {'name': 'Study', 'oracle_id': 'fixture', 'type_line': 'Sorcery', 'oracle_text': 'Draw two cards.'}
EFFECT = {
    'conditions': [],
    'requires': [],
    'line': 1,
    'result_id': None,
    'mode': None,
    'payment': None,
    'guards': [],
    'after': [],
    'optional': None,
    'check': [],
    'event': 'draw-a-card',
    'subject': {'kind': 'player', 'player': 'you', 'guards': []},
    'quantity': 2,
}
SPELL = {
    'conditions': [],
    'requires': [],
    'line': 1,
    'source_clause': None,
    'occurrence': 1,
    'id': None,
    'effects': [EFFECT],
    'payments': [],
    'choices': None,
    'moves_library': None,
    'targets': [],
    'kind': 'spell',
    'additional': None,
}
REPLY = {'abilities': [SPELL], 'keywords': [], 'tokens': [], 'unsupported': [], 'ignored': []}


class Author:
    def __init__(self, result):
        self.calls = 0
        self.result = result

    def generate(self, prompt, *, schema):
        self.calls += 1
        assert schema == Extraction.model_json_schema()
        assert json.loads(prompt.splitlines()[-1]) == author.card_input(SOURCE)
        return json.dumps(self.result)


def test_structured_response_is_required_at_generation_and_intake():
    data = author.card_input(SOURCE)
    with pytest.raises(GenerationError, match='structured'):
        author.author_card(data, object())
    result = author.author_card(data, Author(REPLY))
    assert result.model_dump(mode='json', by_alias=True) == REPLY
    for packet in (
        {'instructions': [], 'unsupported': []},
        {**REPLY, 'rogue': 1},
        {**REPLY, 'abilities': [SPELL, {**SPELL, 'effects': [{**EFFECT, 'amount': 9}]}]},
    ):
        with pytest.raises(GenerationError, match='schema'):
            author.author_card(data, Author(packet))


def test_complete_source_warm_reload_and_failed_correction(tmp_path):
    from pipeline.transforms.strategy.engine_report import identify_engines
    from pipeline.transforms.strategy.machine_vocab import load_store

    backend = Author(REPLY)

    def read(*, force=False):
        return author.materialize_card_edges(
            [SOURCE],
            model_id='test',
            backend=backend,
            store_dir=tmp_path,
            force=force,
        )[SOURCE['oracle_id']]

    first = read()
    assert first == read()
    assert backend.calls == 1
    cached = load_store(tmp_path).cards[SOURCE['oracle_id']]
    assert cached == first and isinstance(cached.packet, Extraction)
    graph = identify_engines({'cards': [SOURCE]}, store_dir=tmp_path).conditional
    assert [a.output.event for a in graph.abilities if a.output] == ['draw-a-card']
    backend.result = {**REPLY, 'abilities': [SPELL, {'invalid': True}]}
    with pytest.raises(GenerationError):
        read(force=True)
    backend.result = {**REPLY, 'abilities': [], 'unsupported': [{'line': 1, 'reason': 'unknown'}]}
    with pytest.raises(ValueError, match='replace'):
        read(force=True)
    assert first == read() and backend.calls == 3


@pytest.fixture
def reader(tmp_path, monkeypatch):
    """Use the default graph and supply no provider reply on a warm read."""
    from pipeline.transforms.strategy.tests.test_wc_validation import Replies

    monkeypatch.delenv('MAKE_MAGIC_GRAPH_BUILDER', raising=False)

    def read(source, *answers, force=False):
        backend = Replies(*(json.dumps(answer) for answer in answers))
        return author.materialize_card_edges(
            [source], model_id='test', backend=backend, store_dir=tmp_path, force=force
        )[source['oracle_id']]

    return read


@pytest.mark.parametrize('quantity', [None, 1], ids=['omitted', 'changed'])
def test_reader_refresh_preserves_each_result_on_a_covered_line(tmp_path, reader, quantity):
    from pipeline.transforms.strategy.engine_report import identify_engines
    from pipeline.transforms.strategy.machine_vocab import card_record_path

    source = dict(SOURCE, oracle_text='Draw a card. You gain 3 life.')

    def answer(amount):
        effects: list[dict] = [dict(EFFECT, quantity=1)]
        if amount is not None:
            effects.append(dict(EFFECT, event='lifegain', quantity=amount))
        return dict(REPLY, abilities=[dict(SPELL, effects=effects)])

    reader(source, answer(None))
    complete = reader(source, answer(3), force=True)
    path = card_record_path(tmp_path, source['oracle_id'])
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Evidence loss'):
        reader(source, answer(quantity), force=True)
    assert path.read_bytes() == before
    assert reader(source) == complete
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert not graph.incomplete
    assert [(a.output.event, a.quantity) for a in graph.abilities if a.output] == [('draw-a-card', 1), ('lifegain', 3)]


def test_reader_refresh_keeps_non_elf_attackers_out_of_the_draw_trigger(tmp_path, reader):
    from pipeline.transforms.strategy.engine_report import identify_engines
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, trigger

    source = card('Listener', 'Enchantment', 'Whenever an Elf you control attacks, draw a card.')
    attackers = [card('Archer', 'Creature — Elf'), card('Soldier', 'Creature — Human')]
    for creature in attackers:
        reader(creature)

    def answer(fragment):
        attack = trigger('creature-attacks', fragment=fragment)
        return dict(REPLY, abilities=[dict(TRIGGER, triggers=[attack], effects=[DRAW])])

    original = reader(source, answer('t:elf'))
    assert reader(source, answer('t:elf'), force=True) == original
    with pytest.raises(ValueError, match='trigger'):
        reader(source, answer(''), force=True)
    graph = identify_engines({'cards': [source, *attackers]}, store_dir=tmp_path).conditional
    assert not graph.incomplete
    assert [p.subject for p in graph.paths if p.event == 'creature-attacks'] == ['Archer']


@pytest.mark.parametrize(
    'stamp,force', [('author_contract', True), ('extraction_version', True), ('extraction_version', False)]
)
def test_reader_refresh_rejects_incomplete_replacement_for_a_stale_record(tmp_path, reader, stamp, force):
    from pipeline.transforms.strategy.machine_vocab import card_record_path

    complete = reader(SOURCE, REPLY)
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    old = json.loads(path.read_bytes())
    old[stamp] = old[stamp] - 1 if stamp == 'extraction_version' else '0' * 64
    path.write_text(json.dumps(old))
    before = path.read_bytes()
    incomplete = dict(REPLY, abilities=[], unsupported=[{'line': 1, 'reason': 'unknown'}])
    with pytest.raises(ValueError, match='Incomplete evidence'):
        reader(SOURCE, incomplete, force=force)
    assert path.read_bytes() == before
    assert reader(SOURCE, REPLY, force=force) == complete


def test_reader_refresh_can_resolve_a_gap_on_reminder_text(reader):
    source = dict(SOURCE, oracle_text='Draw two cards.\n(Reminder text.)')
    first = reader(source, dict(REPLY, unsupported=[{'line': 2, 'reason': 'unknown'}])).extraction
    assert first.unsupported == [2]
    fixed = reader(source, dict(REPLY, ignored=[2]), force=True).extraction
    assert fixed == reader(source).extraction and fixed.branches == first.branches
    assert fixed.ignored == [2] and not fixed.unsupported


def test_plain_text_author_cannot_author_new_extractions(tmp_path):
    class Legacy:
        def synthesize(self, prompt):
            pytest.fail('must fail before dispatch')

    # Exercise an untyped plugin that bypasses the editor's protocol check.
    backend: Any = Legacy()
    with pytest.raises(GenerationError, match='structured'):
        author.materialize_card_edges([SOURCE], model_id='bad', backend=backend, store_dir=tmp_path)


def test_force_never_replaces_a_structured_record_with_an_archived_reply(tmp_path):
    from pipeline.transforms.strategy.machine_vocab import card_record_path

    class Replay:
        def synthesize(self, prompt):
            pytest.fail('must isolate the historical store before replay')

    author.materialize_card_edges([SOURCE], backend=Author(REPLY), model_id='candidate', store_dir=tmp_path)
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    previous = path.read_bytes()
    for force in (False, True):
        with pytest.raises(ValueError, match='isolated'):
            author.replay_card_edges([SOURCE], backend=Replay(), model_id='archive', store_dir=tmp_path, force=force)
    assert path.read_bytes() == previous


def test_wire_and_store_reject_the_same_ambiguous_document(tmp_path):
    from pipeline.transforms.strategy.machine_vocab import card_record_path, load_store

    backend = Author(REPLY)
    author.materialize_card_edges([SOURCE], model_id='test', backend=backend, store_dir=tmp_path)
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    original = path.read_bytes()
    corrupt = original.replace(b'"quantity":2', b'"quantity":1,"quantity":2')
    assert original != corrupt
    path.write_bytes(corrupt)
    with pytest.raises(ValueError, match='Duplicate'):
        load_store(tmp_path)
    with pytest.raises(ValueError, match='Duplicate'):
        author.materialize_card_edges([SOURCE], model_id='test', backend=backend, store_dir=tmp_path, force=True)
    assert backend.calls == 1 and path.read_bytes() == corrupt


def test_reader_incompatible_contract_requires_explicit_refresh_and_preserves_rollback(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    from pipeline.transforms.strategy.machine_vocab import card_record_path, load_store

    backend = Author(REPLY)

    def read(force=False):
        return author.materialize_card_edges(
            [SOURCE], model_id='test', backend=backend, store_dir=tmp_path, force=force
        )

    current = read()
    path = card_record_path(tmp_path, SOURCE['oracle_id'])
    old = json.loads(path.read_bytes())
    old.pop('author_contract', None)
    old['extraction']['abilities'][0]['old_field'] = {}
    saved = json.dumps(old).encode()
    path.write_bytes(saved)
    with pytest.raises(ValueError, match='incompatible'):
        load_store(tmp_path)
    with pytest.raises(ValueError, match='incompatible'):
        read()
    assert backend.calls == 1
    backend.result = {}
    with pytest.raises(GenerationError):
        read(force=True)
    assert path.read_bytes() == saved
    backend.result = REPLY
    assert read(force=True) == current == read()
    assert backend.calls == 3
    assert [p.read_bytes() for p in (path.parent / 'superseded').iterdir()] == [saved]
    assert load_store(tmp_path).cards == current


def test_prompt_exemplars_distinguish_the_recipient_from_its_controller():
    """Every embedded participant example must remain executable by the current contract."""
    from pipeline.transforms.strategy import ability_participants as participants
    from pipeline.transforms.strategy.fragments import compile_fragment

    prompt = author.ability_prompt(author.card_input(SOURCE))
    examples = [json.loads(row) for row in prompt.splitlines() if row.startswith('{"kind":"object"')]
    assert examples
    subject = participants.Object.model_validate(examples[0])
    assert subject.controller == 'you' and subject.zone == 'battlefield'
    select = compile_fragment(subject.fragment)
    assert select({'type_line': 'Artifact Creature — Construct'}) is True
    assert select({'type_line': 'Artifact'}) is False


def test_wire_selects_participant_kind_before_the_fields_specific_to_it():
    from pipeline.transforms.strategy.ability_contract import Extraction

    definitions = Extraction.model_json_schema()['$defs']
    participants = {
        name: list(spec['properties'])
        for name, spec in definitions.items()
        if spec.get('properties', {}).get('kind', {}).get('const') in {'player', 'object', 'spell', 'ability'}
    }
    assert {
        'Player',
        'Object',
        'Spell',
        'AbilityParticipant',
        'DiscardObject',
    } <= participants.keys()
    assert 'ObjectSelection' not in definitions
    for declaration in ('NamedParticipant', 'LibraryParticipant'):
        named = definitions[declaration]['properties']
        assert set(named) == {'id', 'eligible', 'count', 'targeting', 'group_by', 'distinct_from', 'mode'}
    assert all(keys[0] == 'kind' for keys in participants.values()), participants


def test_prompt_cost_example_is_one_complete_executable_payment():
    from pipeline.transforms.strategy.ability_contract import Cost
    from pipeline.transforms.strategy.casting_costs import mana_symbols

    prompt = author.ability_prompt(author.card_input(SOURCE))
    (example,) = [json.loads(row) for row in prompt.splitlines() if row.startswith('{"mana":')]
    cost = Cost.model_validate(example).as_cost()
    assert cost.mana and mana_symbols(cost.mana) == ['2', 'W/P']
    assert cost.tap and cost.additional is None


def test_reflexive_prompt_names_both_the_action_and_its_result(monkeypatch):
    """A creator alone must not authorize reactions to a different sacrifice."""
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, TRIGGER, card, packet, ref, trigger
    from pipeline.transforms.strategy.tests.test_trigger_links import record

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    clause = 'When you do, draw a card.'
    land = card('Source', 'Land', f'When this land enters, sacrifice it. {clause}')
    prompt = author.ability_prompt(author.card_input(land))
    (links,) = [json.loads(row) for row in prompt.splitlines() if row.startswith('{"created_by":')]
    sacrifice = dict(RESULT, event='permanent-sacrificed', subject=ref('self'), result_id='paid')
    first = dict(
        TRIGGER, id='entry', triggers=[trigger('land-enters-battlefield', subject='self')], effects=[sacrifice]
    )
    second = dict(TRIGGER, occurrence=2, source_clause=clause, effects=[EFFECT], **links)

    def inspect(action):
        return inspect_card(land, record(land, packet(first, action)), set(load_assets().events))

    graph = inspect(second)
    (prior,) = graph.select(Selector(0, 'permanent-sacrificed'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.dependency_roles(draw) == {'trigger': (prior,)}
    wrong = dict(second, triggers=[dict(links['triggers'][0], same_as=ref('entry'))])
    assert not inspect(wrong).select(Selector(0, 'draw-a-card'))


@pytest.mark.parametrize(
    'price, selector',
    [
        ('{T}, Remove an age counter from this artifact and return it', 't:artifact'),
        ('{2}, Return a land you control', 't:land'),
        ('Return another creature you control', 't:creature'),
        ('{T}, Return this Aura', 't:aura'),
        ('Return this permanent', ''),
        ('Return it', None),
        ('Return two creatures you control', None),
    ],
)
def test_return_price_grounding_is_the_filter_accepted_by_the_price_checker(price, selector):
    from pipeline.transforms.strategy.card_rules import payment_bindings
    from pipeline.transforms.strategy.token_rules import Cost

    price += " to its owner's hand"
    source = dict(SOURCE, oracle_text='Flying\n' + price + ': Draw a card.')
    prompt = author.ability_prompt(author.card_input(source))
    hints = [line for line in prompt.splitlines() if line.startswith('Return filters by activation line: ')]
    if selector is None:
        assert not hints
        return
    (line,) = hints
    assert json.loads(line.split(': ', 1)[1]) == {'2': selector}
    cost = Cost(
        tap='{T}' in price,
        mana='{2}' if '{2}' in price else None,
        remove_counter='age' if 'Remove' in price else None,
        return_permanent=selector,
    )
    assert payment_bindings(price, cost)
    assert not payment_bindings(price, cost.model_copy(update={'return_permanent': 't:swamp'}))


def test_return_effect_cannot_supply_grounding_for_an_activation_price():
    data = author.card_input(dict(SOURCE, oracle_text="{T}: Return this creature to its owner's hand."))
    assert 'Return filters by activation line' not in author.ability_prompt(data)


def test_new_author_examples_are_closed_and_executable():
    from pipeline.transforms.strategy.ability_events import LocalReplacement
    from pipeline.transforms.strategy.ability_participants import Guard, LibraryParticipant, NamedParticipant

    lines = author.ability_prompt(author.card_input(SOURCE)).splitlines()
    for prefix, model in (
        ('{"id":"chosen"', NamedParticipant),
        ('{"id":"target_1"', NamedParticipant),
        ('{"id":"selected"', LibraryParticipant),
        ('{"kind":"local"', LocalReplacement),
        ('{"fragment":"","condition":"candidate.resolution.mana_value <= trigger.', Guard),
    ):
        (raw,) = [line for line in lines if line.startswith(prefix)]
        assert model.model_validate_json(raw).model_dump(by_alias=True) == json.loads(raw)
