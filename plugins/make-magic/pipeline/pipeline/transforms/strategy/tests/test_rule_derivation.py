"""Replay the public authoring, store and graph paths with no model at read time."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, card, end, hydrate


def test_different_holders_and_spending_rules(tmp_path: Path):
    cards = [
        card('Mine', 'Land', '{3}, {T}: Create two tapped Vibranium tokens.'),
        card('Druid', 'Creature', 'Tokens you control have "{T}: Add {G}."'),
    ]
    backend = Recorded(
        Mine=[
            branch(
                'make',
                None,
                end('token-created', 'created', token_type='Artifact — Vibranium'),
                rule='vibranium',
                quantity=2,
                tapped=True,
                cost={'mana': '{3}', 'tap': True},
            )
        ],
        Druid=[
            branch(
                'grant', None, end('ability-granted', 'deck', token=True), mana={'symbol': 'G', 'cost': {'tap': True}}
            )
        ],
    )
    hydrate(tmp_path, cards, backend)
    hydrate(tmp_path, cards[::-1], backend)
    assert backend.calls == ['Mine', 'Druid']
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    (maker,) = [a for a in graph.abilities if a.branch == 'make']
    assert maker.cost and maker.cost.mana == '{3}' and maker.cost.tap
    (token,) = graph.tokens
    assert token.quantity == 2 and token.tapped and token.maker == maker.key
    assert 'indestructible' in token.keywords
    assert '111.10w' in token.rules
    restricted, granted = token.mana
    assert restricted.ability.cost.tap and restricted.ability.cost.mana is None
    assert granted.source[0] == 1 and granted.ability.symbol == 'G'
    for route in token.mana:
        assert route.ability.permits_generic('activate', cards[0])
        assert route.ability.permits_generic('cast', {'type_line': 'Artifact Creature'})
    assert restricted.ability.permits_generic('cast', {'type_line': 'Instant'}) is False
    assert restricted.ability.permits_generic('cast', {}) is None
    assert granted.ability.permits_generic('cast', {'type_line': 'Instant'})
    assert identify_engines({'cards': cards[:1]}, store_dir=tmp_path).conditional.tokens[0].mana == (restricted,)


def test_rule_must_match_role(tmp_path: Path):
    with pytest.raises(ValidationError):
        hydrate(
            tmp_path,
            [card('Invalid', 'Creature', 'Draw a card.')],
            Recorded(Invalid=[branch('bad', None, end('draw-a-card', 'player'), rule='vibranium')]),
        )


def test_selection_produces_a_distinct_entry(tmp_path: Path):
    cards = [
        card('Maker', 'Creature', 'Fabricate 1\n{2}, {T}: Choose one —\n• Populate.\n• Proliferate.'),
        card('Alarm', 'Enchantment', 'Whenever a creature enters, untap all creatures.'),
    ]
    common = {'ability_line': 2, 'cost': {'mana': '{2}', 'tap': True}}
    author = Recorded(
        Maker=[
            branch(
                'servo',
                end('creature-enters-battlefield', 'self'),
                end('token-created', 'created', token_type='Artifact Creature — Servo'),
                rule='fabricate',
                mode='tokens',
                quantity=1,
            ),
            branch('tap', None, end('became-tapped', 'self'), 2),
            dict(line=3, branch='copy', mode='copy', trigger=None, output=None, rule='populate', **common),
            branch('grow', None, end('proliferate', 'player'), 4, mode='grow', **common),
        ],
        Alarm=[branch('untap', end('creature-enters-battlefield', 'any'), end('untap', 'deck', 't:creature'))],
    )
    hydrate(tmp_path, cards, author)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    servo, copy = graph.tokens
    assert copy.original == servo.maker and copy.maker != servo.maker
    assert copy.power == 1 and copy.toughness == 1
    hits = [p for p in graph.paths if p.target.card == 'Alarm' and p.source.line]
    assert {p.source.mode for p in hits} == {'copy', 'tokens'}
    assert all(
        p.source.ability_line == 2 and p.source.cost and p.source.cost.tap for p in hits if p.source.mode == 'copy'
    )
    assert len(identify_engines({'cards': cards[:1]}, store_dir=tmp_path).conditional.tokens) == 2


def test_death_witness_binds_one_victim_and_self_entry(tmp_path: Path):
    cards = [
        card(
            'Source',
            'Creature — Spider',
            'Whenever another creature dealt damage this turn by a Spider you controlled dies, copy it as Food.',
        ),
        card('Cat', 'Creature — Cat', 'When this creature enters, you gain 1 life.', colors=['B']),
        card('Oven', 'Artifact', 'Sacrifice a creature: Create a Food token.'),
        card('Alarm', 'Enchantment', 'Whenever a creature enters, untap all creatures.'),
    ]
    damage = {
        'slot': 'dealer',
        'fragment': 't:spider',
        'bind': {'damaged': '$object', 'this_turn': True, 'dealer_controller': 'you'},
    }
    author = Recorded(
        Source=[
            branch(
                'copy',
                end('permanent-dies', 'other', 't:creature', 'either', guards=[damage]),
                end('token-created', 'created', token_type='Artifact — Food'),
                rule='copy',
                added_ability='food',
            )
        ],
        Oven=[branch('offer', None, end('permanent-sacrificed', 'deck', 't:creature'))],
        Cat=[branch('gain', end('creature-enters-battlefield', 'self'), end('lifegain', 'player'))],
        Alarm=[branch('untap', end('creature-enters-battlefield', 'any'), end('untap', 'deck', 't:creature'))],
    )
    hydrate(tmp_path, cards, author)

    def read(**facts):
        return identify_engines({'cards': cards, 'death': facts}, store_dir=tmp_path).conditional

    victim = {'victim': 1, 'actor': 'you', 'dealer': 0, 'damaged': 1, 'this_turn': True, 'dealer_controller': 'you'}
    graph = read(**victim)
    (food,) = graph.tokens
    assert [p.position for p in graph.paths if p.event == 'permanent-dies'] == [1]
    assert not any(p.event == 'permanent-dies' for p in read(**{**victim, 'actor': 'opponent'}).paths)
    assert food.colors == ('B',)
    assert food.original == 1 and food.life and food.life.gain == 3
    assert food.type_line == 'Artifact — Food'
    copied = [p for p in graph.paths if p.source.key == food.maker]
    assert [(p.target.branch, p.event) for p in copied] == [('gain', 'permanent-enters-battlefield')]
    assert copied[0].target.holder == food.maker
    for changes in [
        {'damaged': 0},
        {'this_turn': False},
        {'dealer': 1},
        {'dealer_controller': 'opponent'},
        {'victim': 0, 'damaged': 0},
    ]:
        assert not read(**{**victim, **changes}).tokens
    (unknown,) = read(victim=1).tokens
    assert unknown.original is None
    assert unknown.type_line == food.type_line
    assert not any(p.target.holder for p in read(victim=1).paths)


def test_grants_and_filters_do_not_discard_sibling_abilities(tmp_path: Path):
    cards = [
        card('Craft', 'Artifact — Vehicle', 'Crew 2\nCreate a Blood token.'),
        card('Cost', 'Artifact', 'Sacrifice a Blood: Draw a card.'),
    ]
    hydrate(
        tmp_path,
        cards,
        Recorded(
            Craft=[
                branch('animate', None, end('type-granted', 'self', granted_type='Creature')),
                branch('make', None, end('token-created', 'created', token_type='Artifact — Blood'), 2),
            ],
            Cost=[branch('draw', None, end('draw-a-card', 'player'), cost={'sacrifice': 't:blood'})],
        ),
    )
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    (token,) = graph.tokens
    assert token.can_pay_sacrifice(graph.abilities[-1])
    assert len(graph.abilities) == 3
    assert not graph.paths


def test_selection_evidence_includes_payment_and_survival():
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.token_derivation import Candidate, selection_result
    from pipeline.transforms.strategy.token_rules import Cost

    action = Ability(
        'Enchantment',
        0,
        1,
        'repeat',
        'Sacrifice another creature. If you do, populate.',
        None,
        cost=Cost(sacrifice='t:creature -t:demon'),
        rule='populate',
    )
    own = Candidate({'type_line': 'Creature — Vampire'}, actor='you', token=True)
    blood = Candidate({'type_line': 'Artifact — Blood'}, actor='you', token=True)
    other = Candidate({'type_line': 'Creature — Servo'}, actor='opponent', token=True)
    real = Candidate({'type_line': 'Creature — Angel'}, actor='you', token=False)
    unknown = Candidate({'type_line': 'Creature — Servo'}, actor=None, token=True)
    assert selection_result(action, [own], paid=True) is True
    assert selection_result(action, [own], paid=False) is False
    assert selection_result(action, [own]) is None
    assert selection_result(action, [], paid=True) is False
    assert selection_result(action, None, paid=True) is None
    assert selection_result(action, [blood, real, other], paid=True) is False
    assert selection_result(action, [blood, unknown], paid=True) is None
    assert selection_result(action, [unknown, own], paid=True) is True


@pytest.mark.parametrize('cost,mode', [(None, 'copy'), ({'mana': '{1}'}, 'copy'), ({'tap': True}, 'grow')])
def test_conflicting_modes_do_not_persist(tmp_path: Path, cost, mode):
    actions = [
        branch('header', None, end('became-tapped', 'self'), cost={'tap': True}),
        {
            'line': 2,
            'ability_line': 1,
            'mode': mode,
            'branch': 'copy',
            'trigger': None,
            'output': None,
            'rule': 'populate',
            'cost': cost,
        },
        branch('grow', None, end('proliferate', 'player'), 3, mode='grow', ability_line=1, cost=cost),
    ]
    with pytest.raises(ValueError):
        hydrate(
            tmp_path,
            [card('Source', 'Creature', '{T}: Choose one —\n• Populate.\n• Proliferate.')],
            Recorded(Source=actions),
        )


def test_mana_must_have_evidence_of_payment():
    from pipeline.transforms.strategy.token_rules import Mana

    with pytest.raises(ValueError):
        Mana.model_validate({'symbol': 'C', 'cost': {}})


def test_changed_rule_requires_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json

    from pipeline.transforms.strategy import token_rules

    src = token_rules._DATA
    for path in ('token_rules.json', 'rule_sources.json'):
        (tmp_path / path).write_bytes((src / path).read_bytes())
    path = tmp_path / 'token_rules.json'
    rules = json.loads(path.read_text())
    rules['vibranium']['mana'].pop('spell_filter')
    path.write_text(json.dumps(rules))
    monkeypatch.setattr(token_rules, '_DATA', tmp_path)
    token_rules.definitions.cache_clear()
    try:
        with pytest.raises(ValueError, match='verification'):
            token_rules.definitions()
    finally:
        token_rules.definitions.cache_clear()


def test_entry_role_cannot_borrow_another_permanent():
    from pipeline.transforms.strategy.card_rules import Branch

    with pytest.raises(ValidationError, match='this permanent'):
        Branch.model_validate(
            branch(
                'make',
                end('creature-enters-battlefield', 'other'),
                end('token-created', 'created', token_type='Artifact Creature — Servo'),
                rule='fabricate',
            )
        )


def test_withdrawing_definition_preserves_grant_and_replays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from pipeline.transforms.strategy import token_derivation

    cards = [
        card('Rock', 'Land', '{T}: Create a Powerstone token.'),
        card('Druid', 'Creature', 'Tokens can tap for mana.'),
    ]
    backend = Recorded(
        Rock=[
            branch(
                'make',
                None,
                end('token-created', 'created', token_type='Artifact — Powerstone'),
                rule='powerstone',
                cost={'tap': True},
            )
        ],
        Druid=[
            branch(
                'grant', None, end('ability-granted', 'deck', token=True), mana={'symbol': 'G', 'cost': {'tap': True}}
            )
        ],
    )
    hydrate(tmp_path, cards, backend)

    def read():
        return identify_engines({'cards': cards}, store_dir=tmp_path).conditional

    baseline = read()
    with monkeypatch.context() as patch:
        patch.setattr(token_derivation, 'definitions', lambda: {})
        missing = read()
        assert missing.incomplete == (0,)
        assert missing.abilities[0].cost == baseline.abilities[0].cost
        assert [r.ability.symbol for r in missing.tokens[0].mana] == ['G']
    assert baseline == read()
    assert backend.calls == ['Rock', 'Druid']


def test_unresolved_reference_cannot_supply_its_own_trigger(tmp_path: Path):
    cards = [card('Smith', 'Creature', 'Fabricate 1')]
    hydrate(
        tmp_path,
        cards,
        Recorded(
            Smith=[
                branch(
                    'make',
                    end('creature-enters-battlefield', 'other'),
                    end('token-created', 'created', token_type='Artifact Creature — Servo'),
                    rule='future-mechanic',
                )
            ]
        ),
    )
    g = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    assert g.incomplete == (0,)
    assert not g.paths


def test_dealer_evidence_must_bind_the_damage_recipient():
    from pipeline.transforms.strategy.card_rules import Branch

    incomplete = {'slot': 'dealer', 'fragment': 't:spider', 'bind': {'this_turn': True, 'dealer_controller': 'you'}}
    with pytest.raises(ValidationError, match='victim'):
        Branch.model_validate(
            branch(
                'copy',
                end('permanent-dies', 'other', 't:creature', 'either', guards=[incomplete]),
                end('token-created', 'created', token_type='Artifact — Food'),
                rule='copy',
            )
        )


def test_selection_requires_a_link_to_sibling_payments(tmp_path: Path):
    with pytest.raises(ValueError, match='sacrifice'):
        hydrate(
            tmp_path,
            [card('Source', 'Creature', 'Sacrifice a creature. If you do, populate.')],
            Recorded(
                Source=[
                    branch('payment', None, end('permanent-sacrificed', 'deck', 't:creature')),
                    {'line': 1, 'branch': 'copy', 'trigger': None, 'output': None, 'rule': 'populate'},
                ]
            ),
        )


def test_disconnected_mode_cannot_escape_header(tmp_path: Path):
    with pytest.raises(ValueError, match='header'):
        hydrate(
            tmp_path,
            [card('Source', 'Creature', '{T}: Choose one —\n• Populate.\n• Proliferate.')],
            Recorded(
                Source=[
                    branch('header', None, end('became-tapped', 'self'), cost={'tap': True}),
                    {'line': 2, 'mode': 'copy', 'branch': 'copy', 'trigger': None, 'output': None, 'rule': 'populate'},
                    branch(
                        'grow', None, end('proliferate', 'player'), 3, mode='grow', ability_line=1, cost={'tap': True}
                    ),
                ]
            ),
        )
