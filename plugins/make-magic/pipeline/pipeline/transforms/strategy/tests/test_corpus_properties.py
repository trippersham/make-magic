"""Exercise printed properties, their recipients and their limits on the bound graph."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def keyword(name, clause, line=1):
    return {'line': line, 'keyword': {'name': name, 'clause': clause}}


@pytest.mark.parametrize(
    'name,clause,kind',
    [
        ('banding', 'Banding', 'Creature'),
        ('changeling', 'Changeling', 'Creature — Shapeshifter'),
        ('choose-a-background', 'Choose a Background', 'Legendary Creature'),
        ('devoid', 'Devoid', 'Instant'),
        ('enchant', 'Enchant player', 'Enchantment — Aura'),
        ('fear', 'Fear', 'Creature'),
        ('infect', 'Infect', 'Creature'),
        ('intimidate', 'Intimidate', 'Creature'),
        ('landwalk', 'Desertwalk', 'Creature'),
        ('morph', 'Morph {U}', 'Creature'),
        ('partner', 'Partner', 'Legendary Creature'),
        ('protection', 'Protection from white', 'Creature'),
        ('shadow', 'Shadow', 'Creature'),
        ('shroud', 'Shroud', 'Creature'),
        ('skulk', 'Skulk', 'Creature'),
        ('split-second', 'Split second', 'Instant'),
        ('umbra-armor', 'Umbra armor', 'Enchantment — Aura'),
    ],
)
def test_only_the_printed_holder_has_the_property(tmp_path, name, clause, kind):
    source = card('Source', kind, clause)
    tagged = card('Tagged', kind, keywords=[clause])
    author = Author(Source=[keyword(name, clause)])
    graph = read(tmp_path, [source, tagged], author)
    (ability,) = graph.with_property(name)
    assert (ability.position, ability.line, ability.keyword_rule) == (0, 1, name)
    assert not (ability.output or ability.cost or ability.trigger)
    assert not graph.with_property(name, position=1)
    assert graph == read(tmp_path, [source, tagged], author)
    # An actual mention on the line still cannot license the recipient's ability on its source.
    source['oracle_text'] = f'Target creature gains {clause.lower()} until end of turn.'
    with pytest.raises(ValueError):
        read(tmp_path / 'grant', [source], Author(Source=[keyword(name, clause.lower())]))


@pytest.mark.parametrize(
    ('choice', 'expected', 'other'), [('Day', 'daybound', 'nightbound'), ('Night', 'nightbound', 'daybound')]
)
def test_only_selected_face_has_its_transformation_rule(tmp_path, choice, expected, other):
    faces = [card('Day', 'Creature', 'Daybound'), card('Night', 'Creature', 'Nightbound')]
    source = card('Day // Night', 'Creature // Creature', card_faces=faces, selected_face=choice)
    author = Author(**{'Day // Night': [keyword('daybound', 'Daybound'), keyword('nightbound', 'Nightbound', 2)]})
    graph = read(tmp_path, [source], author)
    (ability,) = graph.with_property(expected)
    assert ability.card == choice and not ability.output
    assert not graph.with_property(other)


@pytest.mark.parametrize(
    'name,clause',
    [
        ('partner-with', 'Partner with'),
        ('partner-with', 'Partner with target creature until end of turn.'),
        ('partner', 'Partner with Another'),
        ('landwalk', 'Landwalk'),
        ('landwalk', 'Dreamwalk'),
        ('enchant', 'Enchant creature you control with flying'),
        ('protection', 'Protection from the chosen color'),
        ('morph', 'Morph {T}'),
        ('morph', 'Morph {U}, Sacrifice a land'),
        ('to-solve', 'To solve —'),
    ],
)
def test_incomplete_or_unknown_parameter_is_not_a_receipt(tmp_path, name, clause):
    with pytest.raises(ValueError):
        read(tmp_path, [card('Source', 'Creature', clause)], Author(Source=[keyword(name, clause)]))


def test_characteristic_definitions_belong_to_the_holder_in_every_zone(tmp_path):
    from pipeline.transforms.strategy.corpus_properties import effective_characteristics

    spell = card('Spell', 'Kindred Instant — Shapeshifter', 'Changeling (This card is every creature type.)')
    body = card('Body', 'Creature', 'Devoid (This card has no color.)', colors=['R'], color_identity=['R'])
    graph = read(
        tmp_path, [spell, body], Author(Spell=[keyword('changeling', 'Changeling')], Body=[keyword('devoid', 'Devoid')])
    )
    changed = effective_characteristics(spell, graph.with_property('changeling', position=0))
    assert compile_fragment('t:elf t:goblin -t:creature -t:forest')(changed) is True
    colorless = effective_characteristics(body, graph.with_property('devoid', position=1))
    assert compile_fragment('-c:r -t:elf')(colorless) is True
    assert colorless['color_identity'] == ['R']
    assert body['colors'] == ['R'] and compile_fragment('t:elf')(spell) is False


def test_partner_pairs_require_reciprocal_names_and_search_only_for_the_named_card(tmp_path):
    from pipeline.transforms.strategy.corpus_properties import can_pair

    cards = [
        card(name, 'Legendary Creature', f'Partner with {other}')
        for name, other in [('First', 'Second'), ('Second', 'First'), ('Third', 'First')]
    ]
    cards += [card('Listener', 'Enchantment', 'Whenever a player searches their library, draw a card.')]
    answers = {c['name']: [keyword('partner-with', c['oracle_text'])] for c in cards[:3]}
    listener = action(end('draw-a-card', 'player'), trigger=end('search-library', 'any', actor='either'))
    graph = read(tmp_path, cards, Author(**answers, Listener=[listener]))
    assert can_pair(graph, cards, 0, 1)
    assert not can_pair(graph, cards, 0, 2)
    assert not graph.with_property('partner')
    assert not any(a.trigger for a in graph.with_property('partner-with'))
    searches = [p for p in graph.paths if p.event == 'search-library']
    assert {(p.source.position, p.position) for p in searches} == {(0, 1), (1, 0), (2, 0)}
    assert all(p.producer.origin == 'library' and p.producer.destination == 'hand' for p in searches)
    assert {
        (p.source.position, p.target.position)
        for p in graph.paths
        if p.target.output and p.target.output.event == 'search-library'
    } == {(0, 0), (1, 1), (2, 2)}


def test_plain_partner_and_background_permissions_do_not_mix(tmp_path):
    from pipeline.transforms.strategy.corpus_properties import can_pair

    cards = [
        card('First', 'Legendary Creature', 'Partner'),
        card('Second', 'Legendary Creature', 'Partner'),
        card('Third', 'Legendary Creature', 'Choose a Background'),
        card('Story', 'Legendary Enchantment — Background'),
        card('Ordinary', 'Enchantment — Background'),
        card('Other', 'Legendary Enchantment'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            First=[keyword('partner', 'Partner')],
            Second=[keyword('partner', 'Partner')],
            Third=[keyword('choose-a-background', 'Choose a Background')],
        ),
    )
    assert can_pair(graph, cards, 0, 1) and can_pair(graph, cards, 3, 2)
    assert not any(can_pair(graph, cards, a, b) for a, b in [(0, 0), (0, 2), (0, 3), (2, 4), (2, 5)])


@pytest.mark.parametrize(
    'clause,yes,no',
    [
        ('Enchant creature you control', {'actor': 'you'}, {'actor': 'opponent'}),
        ('Enchant creature or Vehicle', {'type_line': 'Artifact — Vehicle'}, {'type_line': 'Artifact'}),
        (
            'Enchant creature card in a graveyard',
            {'origin': 'graveyard', 'token': False},
            {'origin': 'battlefield', 'token': False},
        ),
        ('Enchant creature with another Aura attached to it', {'another_aura': True}, {'another_aura': False}),
        ('Enchant player', {'player': True}, {'player': False}),
        (
            'Enchant basic land you control',
            {'type_line': 'Basic Land — Island', 'actor': 'you'},
            {'type_line': 'Land — Island', 'actor': 'you'},
        ),
    ],
)
def test_enchant_checks_the_recipient_without_attaching(tmp_path, clause, yes, no):
    from pipeline.transforms.strategy.corpus_properties import enchant_eligible

    graph = read(tmp_path, [card('Aura', 'Enchantment — Aura', clause)], Author(Aura=[keyword('enchant', clause)]))
    (ability,) = graph.with_property('enchant')

    def matches(**facts):
        return enchant_eligible(
            ability, None if facts.pop('player', False) else {'type_line': facts.pop('type_line', 'Creature')}, **facts
        )

    assert matches(**yes) is True and matches(**no) is False
    assert not graph.paths and not ability.output


@pytest.mark.parametrize(
    'name,clause,qualified,excluded',
    [
        ('landwalk', 'Desertwalk', {'type_line': 'Land — Desert'}, {'type_line': 'Land — Swamp'}),
        ('landwalk', 'Swampwalk', {'type_line': 'Land — Swamp'}, {'type_line': 'Land — Desert'}),
        ('protection', 'Protection from black and from red', {'colors': ['R']}, {'colors': ['U']}),
        ('protection', 'Protection from black and from red', {'colors': ['B']}, {'colors': []}),
        ('fear', 'Fear', {'type_line': 'Artifact Creature', 'colors': []}, {'type_line': 'Creature', 'colors': []}),
    ],
)
def test_qualifying_land_protection_source_or_fear_blocker(tmp_path, name, clause, qualified, excluded):
    from pipeline.transforms.strategy.corpus_properties import property_fragment

    graph = read(tmp_path, [card('Source', 'Creature', clause)], Author(Source=[keyword(name, clause)]))
    (ability,) = graph.with_property(name)
    matches = compile_fragment(property_fragment(ability))
    assert matches(qualified) is True and matches(excluded) is False and matches({}) is None


def test_face_down_price_and_turn_up_cost_are_separate(tmp_path):
    source = card('Source', 'Creature', 'Morph {B} (Turn it face up any time for its morph cost.)')
    graph = read(tmp_path, [source], Author(Source=[keyword('morph', 'Morph {B}')]))
    (ability,) = graph.with_property('morph')
    assert any('{3}' in c and 'face down' in c for c in ability.conditions)
    assert any('{B}' in c and 'face up' in c for c in ability.conditions)
    assert not (ability.output or ability.cost or ability.activation)
    with pytest.raises(ValueError):
        read(tmp_path / 'different', [source], Author(Source=[keyword('morph', 'Morph {U}')]))


def test_infect_list_item_does_not_forecast_damage(tmp_path):
    source = card('Source', 'Creature', 'Trample, infect, indestructible')
    graph = read(tmp_path, [source], Author(Source=[keyword('infect', 'infect')]))
    (ability,) = graph.with_property('infect')
    assert not ability.output and not graph.paths
    with pytest.raises(ValueError):
        read(tmp_path / 'different', [source], Author(Source=[keyword('shroud', 'infect')]))


@pytest.mark.parametrize(
    'role,kind,granted',
    [('Equipped', 'Artifact — Equipment', 'shroud'), ('Enchanted', 'Enchantment — Aura', 'intimidate')],
)
def test_attachment_grants_need_the_same_attachment_but_can_cross_controllers(tmp_path, role, kind, granted):
    source = card('Source', kind, f'{role} creature has {granted}.')
    give = end(
        'ability-granted',
        'deck',
        't:creature',
        actor='either',
        granted_keyword=granted,
        guards=[{'bind': {'attached_to': '$object'}}],
    )
    graph = read(tmp_path, [source], Author(Source=[action(give)]))
    (ability,) = graph.abilities
    assert not graph.with_property(granted)
    assert ability.output and ability.output.granted_keyword == granted
    observed = Observation(
        'ability-granted', {'source': '0', 'object': '1', 'actor': 'opponent'}, {'1': {'type_line': 'Creature'}}
    )
    assert observed.check(ability.output, holder=None, producer=True) is None
    observed.facts['attached_to'] = '1'
    assert observed.check(ability.output, holder=None, producer=True) is True
    observed.facts['attached_to'] = '0'
    assert observed.check(ability.output, holder=None, producer=True) is False


def test_solve_is_a_conditional_event_and_solved_gates_the_later_activation(tmp_path):
    clause = "To solve — You've gained 5 or more life this turn."
    text = (
        'Solved — Sacrifice this Case: Creature cards in your graveyard gain '
        '"You may cast this card from your graveyard" until end of turn.'
    )
    source = card('Case', 'Enchantment — Case', f'{clause}\n{text}')
    grant = end(
        'ability-granted', 'deck', 't:creature', origin='graveyard', granted_keyword='cast-from-graveyard', token=False
    )
    activate = action(
        grant, line=2, kind='activated', conditions=['This Case is solved.'], cost={'sacrifice_self': True}
    )
    graph = read(tmp_path, [source], Author(Case=[keyword('to-solve', clause), activate]))
    solve, payment, give = graph.abilities
    assert solve.kind == 'triggered' and solve.output and solve.output.event == 'case-solved'
    assert solve.output.subject == 'self' and not solve.cost
    assert any('your end step' in c for c in solve.conditions)
    assert any('unsolved' in c for c in solve.conditions)
    assert any('5 or more life this turn' in c for c in solve.conditions)
    assert payment.output and payment.output.event == 'permanent-sacrificed'
    assert give.payment_id == payment.payment_id and give.cost and give.cost.sacrifice_self
    assert give.conditions == payment.conditions == ('This Case is solved.',)
    assert not graph.with_property('solved')
    assert give.output and give.output.granted_keyword == 'cast-from-graveyard'
    facts = {'actor': 'you', 'object': '1', 'token': False, 'origin': 'graveyard'}
    observed = Observation('ability-granted', facts, {'1': {'type_line': 'Creature'}})
    assert observed.check(give.output, holder=None, producer=True) is True
    facts['origin'] = 'hand'
    assert observed.check(give.output, holder=None, producer=True) is False
    with pytest.raises(ValueError):
        read(tmp_path / 'wrong', [card('Case', 'Enchantment — Case', text)], Author(Case=[keyword('to-solve', text)]))


def test_named_search_reveal_and_shuffle_share_one_optional_trigger(tmp_path):
    cards = [
        card('First', 'Legendary Creature', 'Partner with Second'),
        card('Second', 'Creature'),
        card('Third', 'Creature'),
        card('View', 'Enchantment', 'Whenever a player reveals a card, draw a card.'),
        card('Mix', 'Enchantment', 'Whenever a player shuffles, draw a card.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            First=[keyword('partner-with', 'Partner with Second')],
            View=[action(end('draw-a-card', 'player'), trigger=end('card-revealed', 'any', actor='either'))],
            Mix=[action(end('draw-a-card', 'player'), trigger=end('library-shuffled', 'player', actor='either'))],
        ),
    )
    assert {(p.event, p.position) for p in graph.paths if p.source.position == 0 and p.target.position in (3, 4)} == {
        ('card-revealed', 1),
        ('library-shuffled', None),
    }
    actions = [a for a in graph.abilities if a.position == 0 and a.output]
    assert len(actions) == 3 and len({a.action_id for a in actions}) == 1
    assert all(a.conditions and a.trigger and a.trigger.subject == 'self' for a in actions)


@pytest.mark.parametrize(('name', 'time'), [('Daybound', 'night'), ('Nightbound', 'day')])
def test_transformation_of_selected_face_is_conditional_and_never_an_entry(tmp_path, name, time):
    faces = [card('Day', 'Creature', 'Daybound'), card('Night', 'Creature', 'Nightbound')]
    source = card('Day // Night', 'Creature // Creature', card_faces=faces, selected_face=name.removesuffix('bound'))
    listener = card('View', 'Enchantment', 'Whenever a creature transforms, draw a card.')
    graph = read(
        tmp_path,
        [source, listener],
        Author(
            **{
                'Day // Night': [keyword('daybound', 'Daybound'), keyword('nightbound', 'Nightbound', 2)],
                'View': [
                    action(end('draw-a-card', 'player'), trigger=end('permanent-transformed', 'any', 't:creature'))
                ],
            }
        ),
    )
    (path,) = [p for p in graph.paths if p.source.keyword_rule]
    assert path.position == 0 and path.source.keyword_rule == name.lower()
    assert any(f'it is {time}' in c for c in path.conditions)
    assert not path.source.trigger and not path.producer.is_battlefield_entry


def test_infect_changes_only_damage_by_its_holder_to_the_same_victim(tmp_path):
    cards = [
        card('Source', 'Creature', 'Infect\n{T}: This creature deals 1 damage to any target.'),
        card('Other', 'Creature', '{T}: This creature deals 1 damage to any target.'),
        card('Body', 'Creature'),
        card('Walker', 'Planeswalker'),
        card('Watch', 'Enchantment', 'Whenever a creature gets a counter, draw a card.'),
    ]

    def deal(line):
        guards = [{'bind': {'dealer': '$source'}}]
        result = action(
            end('damage-dealt', 'player', actor='opponent', amount=1, guards=guards), line=line, cost={'tap': True}
        )
        result['effects'].append(
            {
                'output': end(
                    'damage-dealt', 'deck', 't:creature or t:planeswalker', actor='either', amount=1, guards=guards
                )
            }
        )
        return result

    graph = read(
        tmp_path,
        cards,
        Author(
            Source=[keyword('infect', 'Infect'), deal(2)],
            Other=[deal(1)],
            Watch=[
                action(end('draw-a-card', 'player'), trigger=end('counter-placed', 'any', 't:creature', actor='either'))
            ],
        ),
    )
    changes = [p for p in graph.paths if p.target.keyword_rule == 'infect']
    assert {p.source.position for p in changes} == {0}
    assert {p.position for p in changes if p.target.output and p.target.output.event == 'counter-placed'} == {0, 1, 2}
    body = next(p for p in changes if p.position == 2)
    assert [p.position for p in graph.downstream(body)] == [2]
    assert body.target.kind is None and any('-1/-1' in c for c in body.conditions)
    (poison,) = [p for p in changes if p.target.output and p.target.output.event == 'poisoned']
    assert poison.target.output and poison.target.output.actor == 'opponent'
    assert not any(a.output and a.output.event == 'life-loss-drain' for a in graph.abilities)


def test_band_grant_requires_actual_payment_and_a_creature(tmp_path):
    source = card('Source', 'Artifact', '{1}, {T}: Target creature gains banding until end of turn.')
    grant = end('ability-granted', 'deck', 't:creature', actor='either', granted_keyword='banding')
    graph = read(
        tmp_path,
        [source],
        Author(
            Source=[
                action(grant, kind='activated', cost={'mana': '{1}', 'tap': True}, conditions=['Until end of turn.'])
            ]
        ),
    )
    pay, give = graph.abilities
    assert pay.output and pay.output.event == 'became-tapped' and pay.payment_id == give.payment_id
    assert give.cost and give.cost.mana == '{1}' and give.output and give.output.granted_keyword == 'banding'
    assert not graph.with_property('banding')
    assert compile_fragment(give.output.fragment)({'type_line': 'Creature'}) is True
    assert compile_fragment(give.output.fragment)(source) is False


def test_created_changeling_can_have_types_its_maker_lacks(tmp_path):
    from pipeline.transforms.strategy.corpus_properties import effective_characteristics

    maker = card('Maker', 'Artifact', '{T}: Create a 2/2 blue Shapeshifter creature token with changeling.')
    creation = action(
        end(
            'token-created',
            'created',
            token_type='Creature — Shapeshifter',
            token_colors=['U'],
            token_power=2,
            token_toughness=2,
        ),
        cost={'tap': True},
    )
    creation['effects'][0]['token_card'] = {
        'lines': ['changeling'],
        'instructions': [keyword('changeling', 'changeling')],
    }
    graph = read(tmp_path, [maker], Author(Maker=[creation]))
    (change,) = graph.with_property('changeling')
    assert change.holder and change.holder == graph.tokens[0].maker
    matches = compile_fragment('t:elf')
    assert matches(effective_characteristics(graph.token_cards[0].subject(), [change])) is True
    assert matches(effective_characteristics(maker, [change])) is False


@pytest.mark.parametrize(
    'name,holder,blocker,shadow,expected',
    [
        ('Intimidate', {'colors': ['R', 'U']}, {'colors': ['U']}, None, True),
        ('Intimidate', {'colors': ['R', 'U']}, {'colors': ['G']}, None, False),
        ('Intimidate', {'colors': []}, {'colors': []}, None, False),
        ('Intimidate', {}, {'type_line': 'Artifact Creature'}, None, True),
        ('Intimidate', {}, {'colors': ['U']}, None, None),
        ('Skulk', {'power': '2'}, {'power': '2'}, None, True),
        ('Skulk', {'power': '2'}, {'power': '3'}, None, False),
        ('Skulk', {'power': '*'}, {'power': '1'}, None, None),
        ('Shadow', {}, {}, True, True),
        ('Shadow', {}, {}, False, False),
        ('Shadow', {}, {}, None, None),
    ],
)
def test_blocker_eligibility_depends_on_the_same_creature(tmp_path, name, holder, blocker, shadow, expected):
    from pipeline.transforms.strategy.corpus_properties import blocker_eligible

    source = card('Source', 'Creature', name, **holder)
    graph = read(tmp_path, [source], Author(Source=[keyword(name.lower(), name)]))
    (restriction,) = graph.with_property(name.lower())
    candidate = {'type_line': 'Creature', **blocker}
    assert blocker_eligible(restriction, source, candidate, shadow=shadow) is expected


def test_combat_infect_requires_damage_by_self_to_a_player(tmp_path):
    graph = read(tmp_path, [card('Source', 'Creature', 'Infect')], Author(Source=[keyword('infect', 'Infect')]))
    (infect,) = [a for a in graph.abilities if a.trigger and a.trigger.event == 'combat-damage-dealt']
    assert infect.trigger and infect.output and infect.output.event == 'poisoned'
    facts = {'object': '0', 'actor': 'you', 'victim_type': 'player'}
    damage = Observation('combat-damage-dealt', facts, {'0': {'type_line': 'Creature'}, '1': {'type_line': 'Creature'}})
    assert damage.check(infect.trigger, holder='0') is True
    facts['object'] = '1'
    assert damage.check(infect.trigger, holder='0') is False
    facts.update(object='0', victim_type='planeswalker')
    assert damage.check(infect.trigger, holder='0') is False
