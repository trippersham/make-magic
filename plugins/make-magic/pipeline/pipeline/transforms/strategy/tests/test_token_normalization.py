"""Check custom token identity and unsupported actions through both graph builders."""

import pytest

from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    MAKE,
    RESULT,
    SLOT,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    graph,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True, params=['reader', 'direct'])
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


def maker(text, token, name='Maker'):
    source = card(name, 'Creature', f'When this creature enters, create a {text}.')
    create = dict(MAKE, subject=dict(TOKEN, controller='you'), quantity=1, result_id=None)
    action = dict(TRIGGER, triggers=[trigger('creature-enters-battlefield', subject='self')], effects=[create])
    return source, packet(action, tokens=[{'definition': 'spirit', 'token': token}])


@pytest.mark.parametrize('keyword', ['reach', 'lifelink', 'haste', 'changeling'])
def test_repeated_keyword_citation_keeps_the_same_token_identity(keyword):
    text = f'1/2 green Spider creature token with {keyword}'
    token = dict(SPIRIT, type_line='Creature — Spider', toughness=2, colors=['G'], keywords=[keyword])
    first = maker(text, token, 'A')
    second = maker(text, dict(token, lines=[keyword.capitalize()]), 'B')
    result = graph(first, second)
    assert not result.incomplete
    a, b = result.tokens
    assert a.maker != b.maker and a.card_id == b.card_id
    (definition,) = result.token_cards
    assert definition.keywords == (keyword,) and not definition.lines
    assert definition.matches('t:spider c:g pow=1 tou=2')
    assert not any(edge.holder for edge in result.abilities)


@pytest.mark.parametrize(
    'text',
    [
        '1/1 Spirit creature token without reach',
        '1/1 Spirit creature token with flying. Other creatures have reach',
        '1/1 Spirit creature token with reaching',
        '1/1 Spirit creature token. (A token with reach can block fliers.)',
        '1/1 Spirit creature token with reach and flying',
        '1/1 Spirit creature token with flying. Create a 2/2 Bird creature token with reach',
    ],
)
def test_a_mention_or_incomplete_keyword_cannot_supply_the_token(text):
    result = graph(maker(text, dict(SPIRIT, keywords=['reach'], lines=['Reach'])))
    assert result.incomplete and not result.tokens


def conditional_counter() -> dict:
    target = dict(SLOT, kind='spell', zone='stack', controller='either', fragment='-t:creature', guards=[], id='spell')
    offer = {'id': 'fee', 'line': 1, 'optional': True, 'sacrifice_guards': [], 'cost': Cost(mana='{1}').model_dump()}
    counter = dict(
        RESULT,
        event='spell-countered',
        subject=ref('spell'),
        unrestricted=True,
        conditions=['unless its controller pays {1}'],
    )
    return dict(
        ACT,
        cost=Cost(mana='{1}', sacrifice_self=True).model_dump(),
        payments=[offer],
        targets=[target],
        effects=[counter],
    )


COUNTER = '{1}, Sacrifice this token: Counter target noncreature spell unless its controller pays {1}.'
STATIC = 'This token crews Vehicles as though its power were 2 greater.'


@pytest.mark.parametrize(
    'text,ability',
    [
        (COUNTER, conditional_counter()),
        (
            STATIC,
            dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, unavailable='Unsupported modifier')]),
        ),
    ],
)
def test_quoted_unavailable_ability_preserves_creation_without_any_holder_action(text, ability):
    token = dict(SPIRIT, type_line='Creature — Wizard', colors=['U'], lines=[text], abilities=[ability])
    result = graph(maker(f'1/1 blue Wizard creature token with "{text}"', token))
    assert result.incomplete == (0,)
    (created,) = result.tokens
    (definition,) = result.token_cards
    assert created.actor == 'you' and created.quantity == 1
    assert definition.lines == (text,) and definition.unsupported == (1,)
    assert definition.matches('t:wizard c:u pow=1 tou=1')
    assert not any(e.holder for e in result.abilities)
    assert not any(e.output and e.output.event in ('spell-countered', 'permanent-sacrificed') for e in result.abilities)
    assert any(e.trigger and e.output and e.output.event == 'token-created' for e in result.abilities)


@pytest.mark.parametrize(
    'defect', ['invented', 'partial', 'capture', 'wrong-price', 'unlinked', 'citation', 'target', 'wrong-holder']
)
def test_bad_holder_cannot_claim_a_partial_definition(defect):
    ability = conditional_counter()
    token = dict(SPIRIT, lines=[COUNTER], abilities=[ability])
    if defect == 'invented':
        token['lines'] = [COUNTER.replace('noncreature', 'artifact')]
    elif defect == 'partial':
        token['lines'] = [COUNTER[:-1]]
    elif defect == 'capture':
        token['captures'] = [{'id': 'other', 'binding': ref('other')}]
    elif defect == 'wrong-price':
        ability['payments'][0]['cost']['mana'] = '{2}'
    elif defect == 'unlinked':
        ability['effects'][0]['conditions'] = []
    elif defect == 'target':
        ability['targets'][0]['fragment'] = 't:creature'
    elif defect == 'wrong-holder':
        token['keywords'] = ['haste']
    else:
        ability['line'] = 2
    result = graph(maker(f'1/1 Spirit creature token with "{COUNTER}"', token))
    assert result.incomplete and not any(edge.holder for edge in result.abilities)
    if defect in ('wrong-price', 'unlinked', 'target'):
        # The untrusted declaration can never supply mechanics, even when
        # its exact quotation independently identifies the token.
        (definition,) = result.token_cards
        assert definition.lines == (COUNTER,) and definition.unsupported == (1,)
    else:
        assert not result.tokens


@pytest.mark.parametrize(
    'text',
    [
        '{T}: Exchange your life total with your hand size.',
        'Whenever a player scries, double the number of counters on this token.',
        'This token can block any number of creatures.',
    ],
)
@pytest.mark.parametrize('declared', [True, False])
def test_exact_quotation_round_trips_without_executing_any_holder_claim(text, declared):
    unknown = dict(RESULT, unavailable='No executable result')
    use = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[unknown])
    token = dict(SPIRIT, lines=[text], abilities=[use] if declared else [])
    source, doc = maker(f'1/1 Spirit creature token with "{text}"', token)
    stored = record(source, doc)
    raw = stored.model_dump_json(by_alias=True)
    saved = CardRecord.model_validate_json(raw)
    assert saved.packet == doc
    assert saved.model_dump_json(by_alias=True) == raw
    result = graph((source, saved.packet))
    assert result.incomplete == (0,)
    (definition,) = result.token_cards
    assert definition.lines == (text,) and definition.unsupported == (1,)
    assert not definition.instructions and not definition.direct
    assert not any(edge.holder for edge in result.abilities)


def test_two_distinct_quotations_are_not_interchangeable():
    def variant(text):
        return maker(f'1/1 Spirit creature token with "{text}"', dict(SPIRIT, lines=[text]), text)

    result = graph(variant('This token cannot block.'), variant('This token must attack.'))
    assert len({token.card_id for token in result.tokens}) == 2
    assert result.incomplete == (0, 1)


@pytest.mark.parametrize('keyword', [False, True])
@pytest.mark.parametrize(
    'change',
    [
        {'type_line': 'Creature — Dragon', 'colors': ['R'], 'power': 7, 'toughness': 7},
        {'type_line': 'Creature — Dragon'},
        {'type_line': 'Creature — Spirit Dragon'},
        {'type_line': 'Artifact Creature — Spirit'},
        {'type_line': 'Creature — Spirit // Creature — Dragon'},
        {'type_line': 'Creature — Spirit Island'},
        {'colors': ['R']},
        {'colors': ['W', 'U']},
        {'colors': []},
        {'colors': None},
        {'power': 7},
        {'power': None},
        {'toughness': 7},
        {'toughness': None},
        {'name': 'Storm'},
    ],
)
def test_recovery_cannot_lend_a_different_token_to_a_listener(keyword, change):
    token = dict(SPIRIT, colors=['W'], lines=['Reach' if keyword else STATIC], keywords=['reach'] if keyword else [])
    clause = 'reach' if keyword else f'"{STATIC}"'
    result = graph(
        maker(f'1/1 white Spirit creature token with {clause}', token | change),
        watcher('creature-enters-battlefield', fragment='t:dragon'),
    )
    assert result.incomplete == (0,)
    assert not result.tokens and not result.token_cards
    assert not any(p.source.position == 0 and p.target.position == 1 for p in result.paths)


@pytest.mark.parametrize('keyword', [False, True])
def test_recovery_retains_a_matching_spirit_and_only_feeds_its_own_listener(keyword):
    token = dict(SPIRIT, colors=['W'], lines=['Reach' if keyword else STATIC], keywords=['reach'] if keyword else [])
    clause = 'reach' if keyword else f'"{STATIC}"'
    result = graph(
        maker(f'1/1 white Spirit creature token with {clause}', token),
        watcher('creature-enters-battlefield', fragment='t:spirit'),
    )
    (definition,) = result.token_cards
    assert definition.matches('t:spirit c:w pow=1 tou=1')
    assert any(p.source.position == 0 and p.target.position == 1 for p in result.paths)


@pytest.mark.parametrize(
    'text',
    [
        '1/1 white Spirit creature token named Storm with reach',
        '1/1 white and green Spirit creature token with reach',
        '11/1 white Spirit creature token with reach',
        '1/1 white Spirit Dragon creature token with reach',
        '1/1 white Spirit artifact creature token with reach',
    ],
)
def test_unexplained_printed_characteristics_block_keyword_recovery(text):
    token = dict(SPIRIT, colors=['W'], lines=['Reach'], keywords=['reach'])
    assert not graph(maker(text, token)).tokens


def test_multicolor_token_identity_ignores_color_order():
    token = dict(
        SPIRIT,
        type_line='Token Creature — Vampire Demon',
        power=4,
        toughness=3,
        colors=['B', 'W'],
        keywords=['flying'],
        lines=['Flying'],
    )
    result = graph(maker('4/3 white and black Vampire Demon creature token with flying', token))
    (definition,) = result.token_cards
    assert definition.matches('t:vampire t:demon c:w c:b pow=4 tou=3') and not result.incomplete


@pytest.mark.parametrize('keyword', [False, True])
def test_one_correct_citation_cannot_cover_a_different_maker(keyword):
    token = dict(SPIRIT, colors=['W'], lines=['Reach' if keyword else STATIC], keywords=['reach'] if keyword else [])
    clause = 'reach' if keyword else f'"{STATIC}"'
    source, doc = maker(f'1/1 white Spirit creature token with {clause}', token)
    source['oracle_text'] += f'\nWhen this creature enters, create a 7/7 red Dragon creature token with {clause}.'
    data = doc.model_dump()
    data['abilities'].append(dict(data['abilities'][0], line=2))
    result = graph((source, type(doc).model_validate(data)))
    assert result.incomplete and not result.tokens
