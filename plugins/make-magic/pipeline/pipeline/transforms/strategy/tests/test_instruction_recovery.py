"""Exercise fresh instruction isolation through durable admission and graph replay."""

import json

import pytest

from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.instructions import Instructions
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action

DRAW = end('draw-a-card', 'player')
GAIN = end('lifegain', 'player')


def admit(path, source, author, *, force=False):
    records = materialize_card_edges([source], backend=author, store_dir=path, model_id='offline', force=force)
    return records[source['oracle_id']]


@pytest.mark.parametrize('detail', [[], ['Avoid sacrificing this creature']])
def test_cost_only_placeholder_keeps_the_payment_and_other_instructions(tmp_path, detail):
    """The upkeep sacrifice has no result. The alternate sacrifice shares its line."""
    source = card(
        'Keeper',
        'Creature',
        'At the beginning of your upkeep, sacrifice this creature unless you sacrifice a land.\n'
        'You may play an additional land on each of your turns.\n'
        'Whenever one or more land cards are put into your graveyard from anywhere, draw a card.',
    )
    author = Author(
        Keeper=[
            {
                'line': 1,
                'conditions': ['At the beginning of your upkeep'],
                'cost': {'sacrifice': 't:land'},
                'effects': [{'output': None, 'conditions': detail}],
            },
            action(end('permanent-sacrificed', 'self'), conditions=['If you do not sacrifice a land']),
            action(end('land-enters-battlefield', 'deck', 't:land'), line=2),
            action(DRAW, line=3, trigger=end('card-enters-graveyard', 'any', 't:land', token=False)),
        ]
    )
    record = admit(tmp_path, source, author)
    assert admit(tmp_path, source, author) == record
    graph = identify_engines({'cards': [source, card('Forest', 'Basic Land — Forest')]}, store_dir=tmp_path).conditional
    assert [(a.branch, a.output.event) for a in graph.abilities if a.output] == [
        ('instruction-1-pay-1', 'permanent-sacrificed'),
        ('instruction-2-effect-1', 'permanent-sacrificed'),
        ('instruction-3-effect-1', 'land-enters-battlefield'),
        ('instruction-4-effect-1', 'draw-a-card'),
    ]
    payment = graph.abilities[0]
    assert payment.output and payment.output.fragment == 't:land'
    assert payment.conditions == ('At the beginning of your upkeep', *detail)
    assert payment.payment_id == (0, 1)


@pytest.mark.parametrize(
    'bad',
    [
        action(DRAW, trigger=end('creature-attacks', 'self', guards=[{'bind': {'actor': {'in': []}}}])),
        action(DRAW, sacrifice_token=True),
        {'line': 1, 'effects': [{'output': DRAW, 'tapped': True}]},
        action(end('invented-event', 'player')),
    ],
)
def test_bad_instruction_loses_its_whole_line_but_preserves_other_paths(tmp_path, bad):
    source = card('Source', 'Artifact', 'Whenever a creature attacks, draw a card and gain 1 life.\n{T}: Draw a card.')
    listener = card('Listener', 'Enchantment', 'Whenever you draw a card, you gain 1 life.')
    author = Author(
        Source=[bad, action(GAIN), action(DRAW, line=2, cost={'tap': True})],
        Listener=[action(GAIN, trigger=DRAW)],
    )
    record = admit(tmp_path, source, author)
    admit(tmp_path, listener, author)
    assert admit(tmp_path, source, author) == record and author.calls == 2
    cached = load_store(tmp_path).cards['Source']
    assert cached.extraction.unsupported == [1]
    assert isinstance(cached.raw, Instructions)
    (gap,) = cached.raw.rejected
    assert gap.positions == [1, 2] and gap.lines == [1] and gap.reason
    graph = identify_engines({'cards': [source, listener]}, store_dir=tmp_path).conditional
    assert graph.incomplete == (0,)
    assert [(a.branch, a.payment_id) for a in graph.abilities if a.position == 0] == [
        ('instruction-3-pay-1', (0, 3)),
        ('instruction-3-effect-1', (0, 3)),
    ]
    assert [(p.source.branch, p.target.position) for p in graph.paths] == [('instruction-3-effect-1', 1)]


def test_bad_mode_withholds_payment_other_modes_and_unlinked_bullets(tmp_path):
    source = card('Modes', 'Artifact', '{T}: Choose one —\n• Draw a card.\n• Scry 1.\nYou gain 1 life.')
    author = Author(
        Modes=[
            {
                'line': 1,
                'cost': {'tap': True},
                'effects': [
                    {'line': 3, 'mode': 'look', 'output': end('scry', 'self')},
                ],
            },
            action(DRAW, line=2),
            action(GAIN, line=4),
        ]
    )
    record = admit(tmp_path, source, author)
    assert record.extraction.unsupported == [1, 2, 3]
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert graph.incomplete == (0,)
    assert [a.line for a in graph.abilities] == [4]


def test_recovery_cannot_replace_current_record_and_correction_clears_gaps(tmp_path):
    source = card('Study', 'Artifact', 'Draw a card.\nYou gain 1 life.')
    broken = Author(Study=[action(DRAW), action(GAIN, line=2, cost={'tap': 'yes'})])
    fixed = Author(Study=[action(DRAW), action(GAIN, line=2)])
    assert admit(tmp_path, source, broken).extraction.unsupported == [2]
    current = admit(tmp_path, source, fixed, force=True)
    assert not current.extraction.unsupported
    with pytest.raises(ValueError):
        admit(tmp_path, source, broken, force=True)
    assert load_store(tmp_path).cards['Study'] == current


@pytest.mark.parametrize(
    'answer',
    [
        {'instructions': [action(DRAW), {'effects': []}], 'unsupported': []},
        {'instructions': [action(DRAW), {'line': 2, 'effects': []}], 'unsupported': []},
        {
            'instructions': [action(DRAW), {'line': 2, 'effects': [{'output': GAIN, 'line': 1, 'mode': 'a'}]}],
            'unsupported': [],
        },
        {'instructions': [action(DRAW), action(GAIN, line=3)], 'unsupported': []},
        {'instructions': [action(DRAW), action(GAIN, line=True)], 'unsupported': []},
        {'instructions': [action(DRAW), action(GAIN, line=2, cost={})], 'unsupported': [], 'ignored': [2]},
        {'instructions': [action(DRAW)], 'unsupported': [], 'rejected': []},
        {'instructions': [action(DRAW)], 'unsupported': ['2']},
        {'instructions': [action(DRAW)]},
        {'instructions': [action(DRAW)] * 129, 'unsupported': []},
        {'instructions': [action(None, cost={'mana': '{2}'})], 'unsupported': [2]},
        {
            'instructions': [{'line': 1, 'cost': {'tap': True}, 'effects': [{'output': None, 'tapped': True}]}],
            'unsupported': [2],
        },
    ],
)
def test_bad_structure_or_no_surviving_evidence_leaves_no_record(tmp_path, answer):
    source = card('Study', 'Artifact', 'Draw a card.\nYou gain 1 life.')

    class Malformed(Author):
        def synthesize(self, prompt):
            return json.dumps(answer)

    with pytest.raises(ValueError):
        admit(tmp_path, source, Malformed())
    assert load_store(tmp_path).is_empty


def test_multiple_gaps_survive_coverage_and_cached_keyword_expansion(tmp_path):
    source = card('Study', 'Sorcery', 'Gain 1 life.\nPopulate.\nDraw a card.\nDraw a card and gain 1 life.\nScry 1.')
    author = Author(
        Study=[
            action(GAIN, cost={'tap': 'no'}),
            {'line': 2, 'keyword': {'name': 'populate'}},
            action(DRAW, line=3, sacrifice_token=False),
            action(GAIN, line=4),
        ]
    )
    admit(tmp_path, source, author)
    record = load_store(tmp_path).cards['Study']
    assert set(record.extraction.unsupported) == {1, 3, 4, 5}
    assert isinstance(record.raw, Instructions)
    assert [g.positions for g in record.raw.rejected] == [[1], [3]]
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert graph.incomplete == (0,)
    assert [(a.branch, a.rule) for a in graph.abilities] == [
        ('instruction-2-effect-1', 'populate'),
        ('instruction-4-effect-1', None),
    ]


def test_rejected_metadata_cannot_cover_a_missing_line_on_replay(tmp_path):
    source = card('Study', 'Artifact', 'Draw a card.\nYou gain 1 life.')
    author = Author(Study=[action(DRAW), action(GAIN, line=2, cost={})])
    admit(tmp_path, source, author)
    (path,) = (tmp_path / 'cards').glob('*.json')
    data = json.loads(path.read_bytes())
    data['extraction']['unsupported'] = []
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        admit(tmp_path, source, author)
    with pytest.raises(ValueError):
        identify_engines({'cards': [source]}, store_dir=tmp_path)
    assert author.calls == 1


def test_partial_named_grant_counts_as_independent_evidence_without_completing_the_line(tmp_path):
    source = card(
        'Wing',
        'Creature',
        'Creatures you control gain flying and get +1/+0.\nWhenever a creature attacks, draw a card.',
    )

    class Partial(Author):
        def synthesize(self, prompt):
            return json.dumps({**json.loads(super().synthesize(prompt)), 'unsupported': [1]})

    author = Partial(
        Wing=[
            action(end('ability-granted', 'deck', 't:creature', granted_keyword='flying')),
            action(DRAW, line=2, trigger=end('creature-attacks', 'any', 'invalid-keyword:flying')),
        ]
    )
    record = admit(tmp_path, source, author)
    assert record.extraction.unsupported == [1, 2]
    graph = identify_engines({'cards': [source]}, store_dir=tmp_path).conditional
    assert graph.incomplete == (0,)
    (grant,) = graph.abilities
    assert grant.output and grant.output.granted_keyword == 'flying'


def test_forced_omission_of_keyword_cannot_displace_verified_record(tmp_path):
    class Silent(Author):
        def synthesize(self, prompt):
            return json.dumps({'instructions': [], 'ignored': [1], 'unsupported': []})

    c = card('Holder', 'Creature', 'Firebending 2')
    original = admit(tmp_path, c, Author(Holder=[{'line': 1, 'keyword': {'name': 'firebending', 'value': 2}}]))
    with pytest.raises(ValueError):
        admit(tmp_path, c, Silent(), force=True)
    assert admit(tmp_path, c, Silent()) == original
