"""End-to-end authoring, reference integrity and replay for linked printed results."""

import json
from copy import deepcopy

import pytest

from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.instruction_recovery import Envelope
from pipeline.transforms.strategy.instructions import CardRecord, Instructions
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end

SOURCE = card('Link', 'Enchantment', 'Exile target creature.\nReturn the exiled card to the battlefield.')
EXILE = {
    'line': 1,
    'effects': [{'result_id': 'exiled', 'output': end('card-exiled', 'deck', 't:creature', origin='battlefield')}],
}
RETURN = {
    'line': 2,
    'effects': [
        {'relation': {'from': ['exiled']}, 'output': end('creature-enters-battlefield', 'deck', origin='exile')}
    ],
}
DRAW = {'line': 3, 'effects': [{'output': end('draw-a-card', 'player')}]}


def packet(*items) -> dict:
    return {'instructions': deepcopy(list(items)), 'unsupported': []}


def test_full_schema_is_the_author_contract_and_is_in_the_live_prompt():
    from jsonschema import Draft202012Validator

    schema = author.extraction_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    prompt = author.extraction_prompt(author.card_input(SOURCE))
    assert json.loads(prompt.split('Response JSON Schema: ')[1].splitlines()[0]) == schema
    assert 'Response JSON Schema:' not in author.extraction_prompt(author.card_input(SOURCE), replay_branches=True)
    assert set(schema['properties']) == {'instructions', 'unsupported', 'ignored'}
    assert 'RejectedGroup' not in schema['$defs']
    assert {'Instruction', 'Effect', 'Endpoint', 'Guard', 'Cost', 'RequiredEvent', 'TokenSpec', 'KeywordUse'} <= schema[
        '$defs'
    ].keys()
    doc = packet(EXILE, RETURN)
    validator.validate(doc)
    for path, value in [
        ([], {'rejected': []}),
        (['instructions', 0], {'bad': 1}),
        (['instructions', 0], {'cost': {'unknown': 1}}),
        (['instructions', 0, 'effects', 0, 'output'], {'event': 'imagined'}),
        (['instructions', 1, 'effects', 0], {'relation': {'from': ['exiled', 'exiled']}}),
        (['instructions', 0, 'effects', 0, 'output'], {'guards': [{'bind': {'bad role': True}}]}),
    ]:
        raw = deepcopy(doc)
        current = raw
        for key in path:
            current = current[key]
        current.update(value)
        assert not validator.is_valid(raw), path


def test_named_sources_survive_cache_replay_and_new_siblings(tmp_path):
    class Backend:
        def synthesize(self, prompt):
            return json.dumps(packet(EXILE, RETURN))

    store = author.replay_card_edges([SOURCE], store_dir=tmp_path, backend=Backend(), model_id='local')
    rec = store[SOURCE['oracle_id']]
    cached = CardRecord.model_validate_json(rec.model_dump_json(by_alias=True))
    assert cached.extraction.branches[-1].from_results == ('instruction-1-effect-1',)
    edited = packet(EXILE, RETURN)
    edited['instructions'][0]['effects'].insert(0, {'output': end('lifegain', 'player')})
    assert Instructions.model_validate(edited).compile().branches[-1].from_results == ('instruction-1-effect-2',)


@pytest.mark.parametrize(
    'case', ['forward', 'absent', 'duplicate', 'self', 'repeated', 'wrong-role', 'empty', 'cross-mode']
)
def test_malformed_dependencies_cannot_become_independent(case):
    doc = packet(EXILE, RETURN)
    a, b = doc['instructions']
    x, y = a['effects'][0], b['effects'][0]
    if case == 'forward':
        doc['instructions'].reverse()
    elif case == 'absent':
        del x['result_id']
    elif case == 'duplicate':
        a['effects'].append(deepcopy(x))
    elif case == 'self':
        y['result_id'] = x.pop('result_id')
    elif case == 'repeated':
        y['relation']['from'] *= 2
    elif case == 'wrong-role':
        x['output'] = end('draw-a-card', 'player')
    elif case == 'empty':
        x['output'] = None
    else:
        x['mode'] = 'one'
        y['mode'] = 'two'
        a['effects'].append(y)
        doc['instructions'] = [a]
    with pytest.raises(ValueError):
        Instructions.model_validate(doc).compile()


def test_invalid_producer_quarantines_dependent_lines_only(tmp_path):
    raw = packet(EXILE, RETURN, DRAW)
    raw['instructions'][0]['effects'][0]['output']['event'] = 'absent-event'
    data = author.card_input(SOURCE)
    data['lines'].append('Draw a card.')
    found = author._admit_response(data, Envelope.model_validate(raw), tmp_path / 'unused')
    assert isinstance(found, Instructions)
    assert set(found.unsupported) == {1, 2}
    assert [b.branch for b in found.compile(data['lines']).branches] == ['instruction-3-effect-1']


def test_token_instructions_and_binding_operators_are_strict_in_the_schema():
    from jsonschema import Draft202012Validator

    check = Draft202012Validator(author.extraction_schema())
    token: dict = {'instructions': [{'line': 1, 'effects': [{'output': end('draw-a-card', 'player')}]}]}
    doc = packet(EXILE)
    doc['instructions'][0]['effects'][0]['token_card'] = token
    check.validate(doc)
    effect = token['instructions'][0]['effects'][0]
    for field in [{'unknown': 1}, {'token_card': {}}, {'output': {'event': 'invented'}}]:
        assert not check.is_valid(
            packet(
                {
                    **EXILE,
                    'effects': [
                        {
                            'output': None,
                            'token_card': {'instructions': [{'line': 1, 'effects': [{**effect, **field}]}]},
                        }
                    ],
                }
            )
        )
    doc = packet(EXILE)
    guards: list[dict] = [{'condition': 'event.object != event.source'}]
    doc['instructions'][0]['effects'][0]['output']['guards'] = guards
    check.validate(doc)
    for invalid in ({}, {'eq': 2, 'ne': 3}, {'in': []}, {'eq': [1]}, {'min': True}, {'typo': 1}):
        guards[0] = {'bind': {'object': invalid}}
        assert not check.is_valid(doc)
        guards[0] = {'condition': invalid}
        assert not check.is_valid(doc)
    for invalid in (
        'event.object == 2',
        'event.object in []',
        'event.amount >= true',
        'event.typo == 1',
        'event.bad role',
    ):
        guards[0] = {'condition': invalid}
        with pytest.raises(ValueError):
            Instructions.model_validate(doc)
    guards[0] = {'condition': 'event.object != event.source'}
    check.validate(doc)
    Instructions.model_validate(doc)


def test_a_named_result_cannot_cross_two_outcomes_of_one_roll():
    lines = [
        '{T}: Roll a d20.',
        '1-10 | Exile a card from your hand. You may play it.',
        '11-20 | Draw a card.',
    ]
    source = {'line': 2, 'output': end('card-exiled', 'deck', origin='hand'), 'result_id': 'out'}
    use = {'line': 2, 'output': end('card-played', 'deck', origin='exile'), 'relation': {'from': ['out']}}
    doc = packet(
        {
            'line': 1,
            'kind': 'activated',
            'cost': {'tap': True},
            'effects': [
                source,
                use,
                {'line': 3, 'output': end('draw-a-card', 'player')},
            ],
        }
    )
    assert Instructions.model_validate(doc).compile(lines).branches[-2].from_results == ('instruction-1-effect-1',)
    doc['instructions'][0]['effects'][1]['line'] = 3
    with pytest.raises(ValueError, match='roll'):
        Instructions.model_validate(doc).compile(lines)


def test_linked_move_must_supply_the_explicit_origin_on_this_action():
    moved = {
        'result_id': 'returned',
        'output': end('card-moved-from-exile', 'deck', origin='exile', destination='hand'),
    }
    use = {'output': end('card-revealed', 'deck', origin='hand'), 'relation': {'from': ['returned']}}
    doc = packet({'line': 1, 'effects': [moved, use]})
    assert Instructions.model_validate(doc).compile().branches[-1].from_results
    doc['instructions'][0]['effects'][1]['output']['origin'] = 'library'
    with pytest.raises(ValueError, match='destination'):
        Instructions.model_validate(doc).compile()


def test_archived_branches_cannot_bypass_source_validation():
    raw = Instructions.model_validate(packet(EXILE, RETURN)).compile().model_dump(mode='json')
    for branch in raw['branches']:
        branch['action'] = None
    record = {
        'oracle_id': 'source',
        'fingerprint': 'v1',
        'extraction_version': 1,
        'model_id': 'archive',
        'lines': author.card_input(SOURCE)['lines'],
        'extraction': raw,
        'replayed_branches': True,
    }
    with pytest.raises(ValueError, match='Archived branches'):
        CardRecord.model_validate_json(json.dumps(record))
    raw['branches'][-1]['from_results'] = []
    CardRecord.model_validate_json(json.dumps(record))


def test_reader_omission_cannot_overwrite_a_complete_extraction(tmp_path):
    from pipeline.transforms.strategy.tests.test_instructions import Author, action

    source = card('Lesson', 'Sorcery', 'Earthbend 4. Draw a card.')
    full = action(end('draw-a-card', 'player'), kind='spell')
    full['effects'].insert(0, {'output': None, 'earthbend': True})
    initial = author.replay_card_edges([source], backend=Author(Lesson=[full]), model_id='all', store_dir=tmp_path)
    incomplete = Author(Lesson=[action(end('draw-a-card', 'player'), kind='spell')])
    with pytest.raises(ValueError):
        author.replay_card_edges([source], backend=incomplete, model_id='one', store_dir=tmp_path, force=True)
    assert initial == author.replay_card_edges([source], backend=Author(), model_id='cached', store_dir=tmp_path)


@pytest.mark.parametrize(
    'control, expected', [("its owner's", {'Mine'}), ('your', {'Mine'}), ("an opponent's", {'Theirs'})]
)
def test_return_preserves_its_own_controller_qualification(tmp_path, control, expected):
    from pipeline.transforms.strategy.tests.test_instructions import Author, action, read

    text = f'Exile a creature. Return it to the battlefield under {control} control.'
    cards = [
        card('Blink', 'Instant', text),
        card('Body', 'Creature'),
        card('Mine', 'Artifact', 'Whenever a creature enters under your control, draw a card.'),
        card('Theirs', 'Artifact', "Whenever a creature enters under an opponent's control, draw a card."),
    ]
    exile = action(end('card-exiled', 'deck', 't:creature', 'either', origin='battlefield'), kind='spell')
    exile['effects'][0]['result_id'] = 'out'
    actor = 'either' if control == "its owner's" else 'you' if control == 'your' else 'opponent'
    exile['effects'].append(
        {
            'output': end('creature-enters-battlefield', 'deck', actor=actor, origin='exile'),
            'relation': {'from': ['out']},
        }
    )

    def watch(actor):
        return action(
            end('draw-a-card', 'player'),
            kind='triggered',
            trigger=end('creature-enters-battlefield', 'any', actor=actor),
        )

    graph = read(tmp_path, cards, Author(Blink=[exile], Mine=[watch('you')], Theirs=[watch('opponent')]))
    assert {p.target.card for p in graph.paths if p.subject == 'Body' and p.source.card == 'Blink'} == expected


def test_splitting_one_header_cannot_bridge_two_different_modes():
    first = {**EXILE['effects'][0], 'line': 2, 'mode': 'choose'}
    second = {**RETURN['effects'][0], 'line': 3, 'mode': 'restore'}
    doc = packet({'line': 1, 'effects': [first]}, {'line': 1, 'effects': [second]})
    with pytest.raises(ValueError, match='mode'):
        Instructions.model_validate(doc).compile(
            ['Choose one —', '• Exile a creature.', '• Return an exiled creature.']
        )


def test_exile_already_identifies_the_destination():
    action = packet(EXILE)
    action['instructions'][0]['effects'].append(
        {'output': end('spell-cast', 'deck', origin='hand'), 'relation': {'from': ['exiled']}}
    )
    with pytest.raises(ValueError, match='destination'):
        Instructions.model_validate(action).compile()


def test_pawprints_are_mode_delimiters_with_no_mana_payment():
    lines = ['Choose up to five {P} worth of modes.', '{P} — Draw a card.', '{P}{P} — You gain 1 life.']
    modes = packet(
        {
            'line': 1,
            'kind': 'spell',
            'effects': [
                {'line': 2, 'mode': 'cards', 'output': end('draw-a-card', 'player')},
                {'line': 3, 'mode': 'life', 'output': end('lifegain', 'player')},
            ],
        }
    )
    raw = Instructions.model_validate(modes).compile(lines)
    assert [(b.mode, b.cost) for b in raw.branches] == [('cards', None), ('life', None)]
    assert not raw.model_copy(update={'unsupported': [1]}).supported_branches(lines)
    with pytest.raises(ValueError, match='bullet'):
        Instructions.model_validate(modes).compile([lines[0], 'Draw a card.', lines[2]])


@pytest.mark.parametrize('modifier', ['', 'tapped '])
def test_a_different_control_clause_does_not_change_the_owner_of_the_return(modifier):
    doc = packet(EXILE, RETURN)
    line = f"Return it to the battlefield {modifier}under its owner's control. If it is under your control, scry 1."
    entry = Instructions.model_validate(doc).compile(['Exile a creature.', line]).branches[-1].output
    assert entry and any(g.condition == 'event.object_owner == event.actor' for g in entry.guards)


def test_a_search_can_reveal_the_found_card_before_putting_it_in_hand():
    search = {'result_id': 'found', 'output': end('search-library', 'deck', origin='library', destination='hand')}
    reveal = {'relation': {'from': ['found']}, 'output': end('card-revealed', 'deck', origin='library')}
    doc = packet({'line': 1, 'effects': [search, reveal]})
    assert Instructions.model_validate(doc).compile().branches[-1].from_results == ('instruction-1-effect-1',)
    doc['instructions'][0]['effects'][1]['output']['origin'] = 'exile'
    with pytest.raises(ValueError, match='destination'):
        Instructions.model_validate(doc).compile()


@pytest.mark.parametrize('event', ['lifegain', 'life-loss-drain'])
def test_fixed_life_amount_preserves_one_quantity_without_losing_related_results(event):
    life = {'output': end(event, 'player', amount=3)}
    doc = packet({'line': 1, 'effects': [*EXILE['effects'], *RETURN['effects'], life]})
    raw = Instructions.model_validate(doc)
    result = raw.compile()
    assert result.branches[1].from_results == ('instruction-1-effect-1',)
    assert result.branches[2].quantity == 3
    assert raw == Instructions.model_validate_json(raw.model_dump_json(by_alias=True))
    doc['instructions'][0]['effects'][2]['quantity'] = 2
    with pytest.raises(ValueError):
        Instructions.model_validate(doc)
