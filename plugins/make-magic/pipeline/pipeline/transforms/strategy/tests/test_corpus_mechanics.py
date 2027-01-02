"""Check frequently confused keyword receipts against the real graph."""

import pytest

from pipeline.transforms.strategy.instructions import Instructions
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def receipt(name, clause):
    return {'line': 1, 'keyword': {'name': name, 'clause': clause}}


def test_same_line_members_and_multiplicity(tmp_path):
    source = card('Holder', 'Creature', 'Flying, shroud, Cascade, cascade, cascade, cascade')
    graph = read(tmp_path, [source], Author(Holder=[receipt('shroud', 'shroud'), receipt('cascade', 'cascade')]))
    assert not graph.incomplete
    assert len(graph.with_property('shroud', position=0)) == 1
    assert not graph.with_property('shroud', position=1)
    assert len({a.action_id for a in graph.abilities if a.keyword_rule == 'cascade'}) == 4


@pytest.mark.parametrize(
    'source,claims',
    [
        ('Other creatures have flying, shroud', [receipt('shroud', 'shroud')]),
        ('Flying creatures have haste, shroud', [receipt('shroud', 'shroud')]),
        ('Flying (This creature has shroud.)', [receipt('shroud', 'shroud')]),
        ('Shroud', [receipt('shroud', 'Shroud')] * 2),
        ('Shroud', [receipt('fear', 'Shroud')]),
        ('Flashback {3}{R}', [receipt('flashback', 'Flashback {R}')]),
        ('Flying', [{'line': 1, 'effects': [{'output': None, 'property': 'shroud'}]}]),
    ],
)
def test_wrong_holder_or_receipt(source, claims):
    with pytest.raises(ValueError):
        Instructions(instructions=claims, unsupported=[]).compile([source])


def test_cycle_distinguishes_paid_discard(tmp_path):
    cards = [
        card('Cycler', 'Artifact', 'Cycling {1}'),
        card('Other', 'Artifact', 'Discard a card: Draw a card.'),
        card('Listener', 'Enchantment', 'Whenever you cycle a card, gain 1 life.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            Cycler=[{'line': 1, 'keyword': {'name': 'cycling', 'mana': '{1}'}}],
            Other=[action(end('draw-a-card', 'player'), cost={'discard': 1})],
            Listener=[action(end('lifegain', 'player'), trigger=end('card-cycled', 'any'))],
        ),
    )
    assert not graph.incomplete
    assert [(p.source.position, p.event) for p in graph.paths] == [(0, 'card-cycled')]


def test_investigating_is_more_specific_than_making_clues(tmp_path):
    cards = [
        card('Investigator', 'Enchantment', '{1}{G}, Exile a creature card from your graveyard: Investigate.'),
        card('Other', 'Sorcery', 'Create a Clue token.'),
        card('Listener', 'Creature', 'Whenever you investigate, gain 1 life.'),
    ]
    clue = {'rule': 'clue', 'output': end('token-created', 'created', token_type='Artifact — Clue')}
    graph = read(
        tmp_path,
        cards,
        Author(
            Investigator=[
                {
                    'line': 1,
                    'cost': {'mana': '{1}{G}', 'exile_from_graveyard': 't:creature'},
                    'effects': [{**clue, 'investigate': True}],
                }
            ],
            Other=[{'line': 1, 'effects': [clue]}],
            Listener=[action(end('lifegain', 'player'), trigger=end('investigate', 'player'))],
        ),
    )
    assert not graph.incomplete
    assert [(p.source.position, p.event) for p in graph.paths if p.event == 'investigate'] == [(0, 'investigate')]
    paid, result = [a for a in graph.abilities if a.position == 0 and a.holder is None]
    assert paid.output and paid.output.event == 'card-exiled' and paid.output.origin == 'graveyard'
    assert paid.payment_id == result.payment_id and paid.payment_id


def test_typecycling_reveals_only_matches_and_shuffles(tmp_path):
    cards = [
        card('Source', 'Creature', 'Swampcycling {2}'),
        card('Swamp', 'Basic Land — Swamp'),
        card('Forest', 'Basic Land — Forest'),
        card('See', 'Enchantment', 'Whenever you reveal a land card, draw a card.'),
        card('Mix', 'Enchantment', 'Whenever you shuffle your library, draw a card.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            Source=[{'line': 1, 'keyword': {'name': 'cycling', 'mana': '{2}', 'land_type': 'swamp'}}],
            See=[action(end('draw-a-card', 'player'), trigger=end('card-revealed', 'any', 't:land'))],
            Mix=[action(end('draw-a-card', 'player'), trigger=end('library-shuffled', 'player'))],
        ),
    )
    assert [p.subject for p in graph.paths if p.event == 'card-revealed'] == ['Swamp']
    assert len([p for p in graph.paths if p.event == 'library-shuffled']) == 1
    assert {p.source.payment_id for p in graph.paths} == {(0, 1)}


@pytest.mark.parametrize(
    'term, clause, counter',
    [
        ('infect', 'Infect', '-1/-1'),
        ('suspend', 'Suspend 2—{G}', 'time'),
    ],
)
def test_keyword_supplies_counter_kind_without_reminders(tmp_path, term, clause, counter):
    graph = read(tmp_path, [card('Holder', 'Creature', clause)], Author(Holder=[receipt(term, clause)]))
    kinds = {a.counter_kind for a in graph.abilities if a.output and a.output.event == 'counter-placed'}
    assert kinds == {counter}


@pytest.mark.parametrize(
    'term, clause, types, event',
    [
        ('mobilize', 'Mobilize 2', 'Creature — Warrior', 'permanent-sacrificed'),
        ('myriad', 'Myriad', 'Creature — Soldier', 'card-exiled'),
        ('living-weapon', 'Living weapon', 'Artifact — Equipment', 'permanent-attached'),
    ],
)
def test_maker_follow_up_uses_only_its_own_token(tmp_path, term, clause, types, event):
    cards = [
        card('Maker', types, clause),
        card('Other', 'Creature — Soldier Warrior Germ'),
        card('See', 'Enchantment', 'Whenever the event happens to a creature, draw a card.'),
        card('Miss', 'Enchantment', 'Whenever the event happens to a nontoken creature, gain 1 life.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            Maker=[receipt(term, clause)],
            See=[action(end('draw-a-card', 'player'), trigger=end(event, 'any', 't:creature'))],
            Miss=[action(end('lifegain', 'player'), trigger=end(event, 'any', 't:creature', token=False))],
        ),
    )
    (maker,) = [a for a in graph.abilities if a.output and a.output.event == 'token-created']
    (path,) = [p for p in graph.paths if p.event == event]
    assert path.target.card == 'See' and path.participant == ('token', maker.key)
    assert path.source.source_id == maker.source_id and path.source.output and path.source.output.event == event
    assert len(graph.tokens) == 1 and not graph.incomplete
    assert not path.source.tapped


def test_repetitions_have_separate_sources(tmp_path):
    graph = read(
        tmp_path, [card('Source', 'Creature', 'Cascade, cascade')], Author(Source=[receipt('cascade', 'Cascade')])
    )
    assert len({a.source_id for a in graph.abilities if a.keyword_rule == 'cascade'}) == 2


def test_omissions_cannot_claim_complete_keyword_coverage():
    ignored = Instructions(instructions=[], ignored=[1], unsupported=[])
    assert ignored.compile(['Flying, shroud']).unsupported == [1]
    assert not ignored.compile(['Creatures you control have shroud.']).unsupported
    partial = Instructions.model_validate({'instructions': [receipt('shroud', 'Shroud')], 'unsupported': []})
    result = partial.compile(['Shroud, cascade'])
    assert result.unsupported == [1]
    assert [b.property_name for b in result.supported_branches(['Shroud, cascade'], independent_effects=True)] == [
        'shroud'
    ]


@pytest.mark.parametrize('name,subject', [('investigate', 'player'), ('card-cycled', 'self')])
def test_a_raw_result_cannot_bypass_the_command_or_card_payment(name, subject):
    with pytest.raises(ValueError):
        Instructions.model_validate({'instructions': [action(end(name, subject))], 'unsupported': []}).compile(
            ['Draw a card.']
        )


@pytest.mark.parametrize('text', ['Draw a card, then investigate.', 'Scry 1. Then investigate twice.'])
def test_later_investigation_is_bound_to_its_clue(tmp_path, text):
    clue = {
        'rule': 'clue',
        'investigate': True,
        'output': end('token-created', 'created', token_type='Artifact — Clue'),
    }
    first = action(end('draw-a-card' if text.startswith('Draw') else 'scry', 'player'))
    first['effects'].append(clue)
    g = read(
        tmp_path,
        [card('Maker', 'Sorcery', text), card('Listener', 'Enchantment', 'Whenever you investigate, draw a card.')],
        Author(Maker=[first], Listener=[action(end('draw-a-card', 'player'), trigger=end('investigate', 'player'))]),
    )
    assert [p.source.rule for p in g.paths if p.event == 'investigate'] == ['clue']


@pytest.mark.parametrize(
    'text', ['Whenever you investigate, create a Clue token.', 'Create a Clue token. (Then investigate.)']
)
def test_mention_in_a_trigger_or_reminder_cannot_prove_the_action(text):
    clue = {
        'rule': 'clue',
        'investigate': True,
        'output': end('token-created', 'created', token_type='Artifact — Clue'),
    }
    with pytest.raises(ValueError, match='Investigate command'):
        Instructions.model_validate({'instructions': [{'line': 1, 'effects': [clue]}], 'unsupported': []}).compile(
            [text]
        )
