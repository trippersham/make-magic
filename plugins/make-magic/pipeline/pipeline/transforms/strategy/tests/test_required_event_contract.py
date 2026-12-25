"""Prior Event receipts survive compilation and storage separately from the actual trigger."""

import pytest

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.conditional_edges import conditional_graph
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.instructions import CardRecord, Instructions
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.tests.branch_fixtures import branches as branch_fixture
from pipeline.transforms.strategy.tests.test_instruction_recovery import admit
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end

STEP = 'At the beginning of each end step'
MADE = 'if you created a token this turn'
GAINED = 'if you gained life this turn'
TOKEN = end('token-created', 'any')
LIFE = end('lifegain', 'player')
DRAW = end('draw-a-card', 'player')


def receipt(clause=MADE, port=TOKEN):
    return {'endpoint': port, 'window': 'this-turn', 'clause': clause}


def scheduled(clause=MADE, port=TOKEN):
    return action(DRAW, kind='triggered', conditions=[STEP, clause.capitalize()], requires=receipt(clause, port))


def compile_row(row, *lines):
    return Instructions.model_validate({'instructions': [row], 'unsupported': []}).compile(list(lines))


@pytest.mark.parametrize(
    'clause,port',
    [
        (MADE, TOKEN),
        (GAINED, LIFE),
        (
            'if another Human entered under your control this turn',
            end('creature-enters-battlefield', 'other', 't:human'),
        ),
        ('if an artifact entered this turn', end('permanent-enters-battlefield', 'any', 't:artifact', 'either')),
        ('if a creature died this turn', end('permanent-dies', 'any', 't:creature', 'either', origin='battlefield')),
        ('if an opponent cast an instant spell this turn', end('spell-cast', 'any', 't:instant', 'opponent')),
    ],
)
def test_saved_requirement_keeps_the_schedule_and_input(tmp_path, clause, port):
    line = f'{STEP}, {clause}, draw a card.'
    row = scheduled(clause, port)
    source = card('Source', 'Enchantment', line)
    author = Author(Source=[row])
    stored = admit(tmp_path, source, author)
    assert admit(tmp_path, source, author) == stored and author.calls == 1
    cached = load_store(tmp_path).cards['Source']
    assert isinstance(cached.raw, Instructions)
    assert cached.raw == stored.raw
    (branch,) = branch_fixture(cached.extraction).branches
    assert branch == compile_row(row, line).branches[0]
    assert (branch.line, branch.action, branch.branch) == (1, 1, 'instruction-1-effect-1')
    assert branch.trigger is None and branch.conditions == [STEP, clause.capitalize()]
    assert branch.output and branch.output.event == 'draw-a-card'
    (requirement,) = branch.requires
    assert requirement.model_dump(exclude_defaults=True) == receipt(clause, port)
    with pytest.raises(ValueError):
        cached.extraction.validate_source([line], {'draw-a-card'})
    # Remove other compiler evidence to isolate the archive bypass.
    archived = branch.model_copy(update={'action': None, 'kind': None})
    raw = branch_fixture(cached.extraction).model_copy(update={'branches': [archived]})
    with pytest.raises(ValueError, match='Archived branches'):
        CardRecord.model_validate({**stored.model_dump(by_alias=True), 'extraction': raw})


def test_local_condition_stays_on_its_own_result_and_does_not_replace_the_trigger():
    line = 'When this creature enters, draw a card. If you gained life this turn, scry 1.'
    row = action(DRAW, trigger=end('creature-enters-battlefield', 'self'))
    row['effects'].append({'output': end('scry', 'player'), 'conditions': [GAINED], 'requires': receipt(GAINED, LIFE)})
    draw, scry = compile_row(row, line).branches
    assert draw.trigger == scry.trigger and scry.trigger and scry.trigger.event == 'creature-enters-battlefield'
    assert draw.action == scry.action and draw.branch != scry.branch
    assert not draw.requires and not draw.conditions
    assert scry.requires[0].endpoint.event == 'lifegain' and scry.conditions == [GAINED]


def test_shared_activation_requirement_also_gates_the_payment():
    line = '{T}: Draw a card. If you gained life this turn, scry 1. Activate only if you created a token this turn.'
    row = action(DRAW, kind='activated', cost={'tap': True}, conditions=[MADE], requires=receipt())
    row['effects'].append({'output': end('scry', 'player'), 'conditions': [GAINED], 'requires': receipt(GAINED, LIFE)})
    pay, draw, scry = compile_row(row, line).branches
    assert pay.payment == draw.payment == scry.payment == 1
    assert pay.requires == draw.requires
    assert [r.clause for r in draw.requires] == [MADE]
    assert [r.clause for r in scry.requires] == [MADE, GAINED]


def test_candidate_needs_one_matching_subject_and_an_earlier_occurrence():
    clause = 'if you cast a red instant spell this turn'
    row = scheduled(clause, end('spell-cast', 'any', 't:instant c:r'))
    (need,) = compile_row(row, f'{STEP}, {clause}, draw a card.').branches[0].requires
    cast = Observation('spell-cast', {'object': '1', 'actor': 'you'}, {'1': {'type_line': 'Instant', 'colors': ['R']}})
    assert need.compatible(cast, earlier_this_turn=True) is True
    assert need.compatible(cast) is None
    assert need.compatible(cast, earlier_this_turn=False) is False
    cast.facts['actor'] = 'opponent'
    assert need.compatible(cast) is False
    del cast.facts['actor']
    assert need.compatible(cast, earlier_this_turn=True) is None
    cast.objects['1']['colors'] = ['G']
    assert need.compatible(cast) is False


def test_other_uses_the_listener_identity_and_requires_a_concrete_controller():
    clause = 'if another Human entered under your control this turn'
    row = scheduled(clause, end('creature-enters-battlefield', 'other', 't:human'))
    (need,) = compile_row(row, f'{STEP}, {clause}, draw a card.').branches[0].requires
    entry = Observation(need.endpoint.event, {'object': '1', 'actor': 'you'}, {'1': {'type_line': 'Creature — Human'}})
    assert need.compatible(entry, holder='1', earlier_this_turn=True) is False
    assert need.compatible(entry, holder='2', earlier_this_turn=True) is True
    assert need.compatible(entry, earlier_this_turn=True) is None
    entry.facts['actor'] = 'either'
    assert need.compatible(entry, holder='2', earlier_this_turn=True) is None
    assert entry.facts['actor'] == 'either'


@pytest.mark.parametrize(
    'bad',
    [
        {'window': 'last-turn'},
        {'count': 2},
        {'clause': 'this turn'},
        {'clause': GAINED},
        *(
            {'endpoint': dict(TOKEN, **fields)}
            for fields in [
                {'event': 'made-up'},
                {'subject': 'deck'},
                {'actor': 'owner'},
                {'origin': 'hand'},
                {'ordinal': 2},
                {'fragment': 'controller:you'},
                {'guards': [{'slot': 'invented'}]},
            ]
        ),
    ],
)
def test_invalid_input_never_becomes_an_unrestricted_draw(bad):
    row = scheduled()
    row['requires'].update(bad)
    with pytest.raises(ValueError):
        compile_row(row, f'{STEP}, {MADE}, draw a card.')


def test_citation_cannot_cross_lines_quotes_scopes_or_replace_the_schedule():
    line = f'{STEP}, {MADE}, draw a card.'
    for source in ([], [f'{STEP}, draw a card.', line], [f'This creature has "{line}"']):
        with pytest.raises(ValueError):
            compile_row(scheduled(), *source)
    for changes in ({'conditions': [STEP]}, {'conditions': [MADE]}, {'trigger': TOKEN}):
        with pytest.raises(ValueError):
            compile_row(dict(scheduled(), **changes), line)
    row = scheduled()
    row['effects'][0]['requires'] = row.pop('requires')
    with pytest.raises(ValueError):
        compile_row(row, line)


def test_failed_requirement_quarantines_dependents_and_preserves_independent_ids(tmp_path):
    source = card('Source', 'Artifact', f'{STEP}, {GAINED}, draw a card.\n{{T}}: Draw a card.')
    author = Author(Source=[scheduled(), action(DRAW), action(DRAW, line=2, cost={'tap': True})])
    saved = admit(tmp_path, source, author)
    cached = load_store(tmp_path).cards['Source']
    assert cached == saved and isinstance(cached.raw, Instructions)
    assert cached.raw.rejected[0].positions == [1, 2]
    assert cached.extraction.unsupported == [1]
    assert [b.branch for b in branch_fixture(cached.extraction).branches] == [
        'instruction-3-pay-1',
        'instruction-3-effect-1',
    ]


def test_activation_clause_cannot_be_borrowed_by_the_enclosing_ability():
    clause = 'Activate only if you created a token this turn.'
    quote = f'{{T}}: Draw a card. {clause}'
    line = f'{{1}}: This creature gains "{quote}" until end of turn.'
    inner = action(
        DRAW, kind='activated', cost={'tap': True}, source_clause=quote, conditions=[clause], requires=receipt(clause)
    )
    pay, draw = compile_row(inner, line).branches
    assert pay.requires == draw.requires and draw.source_clause == quote and draw.requires[0].clause == clause
    with pytest.raises(ValueError):
        compile_row(dict(inner, cost={'mana': '{1}'}, source_clause=None), line)


def test_modal_sibling_cannot_supply_a_local_citation():
    lines = ['Choose one —', '• Draw a card.', '• If you gained life this turn, scry 1.']
    row = {
        'line': 1,
        'kind': 'spell',
        'effects': [
            {'line': 2, 'mode': 'draw', 'output': DRAW},
            {
                'line': 3,
                'mode': 'look',
                'output': end('scry', 'player'),
                'conditions': [GAINED],
                'requires': receipt(GAINED, LIFE),
            },
        ],
    }
    draw, look = compile_row(row, *lines).branches
    assert not draw.requires and look.requires and look.ability_line == draw.ability_line == 1
    row['effects'][0].update(conditions=[GAINED], requires=receipt(GAINED, LIFE))
    with pytest.raises(ValueError):
        compile_row(row, *lines)


def test_incomplete_citation_and_contradictory_facts_are_rejected():
    for clause, port in [('token this turn', TOKEN), (MADE, dict(TOKEN, token=False))]:
        with pytest.raises(ValueError):
            compile_row(scheduled(clause, port), f'{STEP}, {MADE}, draw a card.')


def test_a_condition_alone_cannot_replace_a_structured_trigger():
    row = action(DRAW, conditions=[MADE], requires=receipt())
    with pytest.raises(ValueError):
        compile_row(row, f'Whenever this creature attacks, {MADE}, draw a card.')


def test_continuous_grant_keeps_its_prior_event_alongside_enchant_and_buff():
    """The whole Aura must retain its targeting, conditional grant and independent bonus."""
    clause = 'As long as this Aura entered this turn'
    source = card(
        "Shardmage's Rescue",
        'Enchantment — Aura',
        f'Flash\nEnchant creature you control\n{clause}, enchanted creature has hexproof.\n'
        'Enchanted creature gets +1/+1.',
    )
    attached = [{'bind': {'attached_to': '$object'}}]
    grant = action(
        end('ability-granted', 'deck', 't:creature', granted_keyword='hexproof', guards=attached),
        line=3,
        requires=receipt(clause, end('permanent-enters-battlefield', 'self', actor='either')),
        conditions=[clause],
    )
    bonus = action(end('power-toughness-changed', 'deck', 't:creature', guards=attached), line=4)
    rows = [{'line': 2, 'keyword': {'name': 'enchant', 'clause': 'Enchant creature you control'}}, grant, bonus]
    packet = {'instructions': rows, 'unsupported': [], 'ignored': [1]}
    raw = Instructions.model_validate(packet)
    cached = CardRecord(
        oracle_id=source['oracle_id'],
        fingerprint=fingerprint(card_input(source)),
        model_id='replay',
        extraction_version=machine_vocab.EXTRACTION_VERSION,
        source_name=source['name'],
        lines=source['oracle_text'].splitlines(),
        extraction=raw,
    )
    record = CardRecord.model_validate_json(cached.model_dump_json(by_alias=True))
    graph = conditional_graph([source], {record.oracle_id: record}, set(load_assets().events))
    results = {b.output.event: b for b in graph.abilities if b.output}
    assert any(a.property_name == 'enchant' for a in graph.abilities)
    assert not results['power-toughness-changed'].requires
    ability = results['ability-granted']
    assert ability.output and ability.output.granted_keyword == 'hexproof'
    assert ability.requires[0].endpoint.subject == 'self' and ability.requires[0].clause == clause
    short = 'Aura entered this turn'
    grant['requires']['clause'] = short
    grant['conditions'] = [short]
    with pytest.raises(ValueError, match='printed prior Event'):
        Instructions.model_validate(packet).compile(cached.lines)
