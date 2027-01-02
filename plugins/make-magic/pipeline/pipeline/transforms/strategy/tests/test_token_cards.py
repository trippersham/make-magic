"""Check the evidence on token definitions independently of deck membership."""

import json

import pytest

from pipeline.transforms.strategy.card_rules import Endpoint, Extraction
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.instructions import Instruction
from pipeline.transforms.strategy.query import CardView, compile_query
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, read
from pipeline.transforms.strategy.token_derivation import expand_tokens, token_mana_abilities
from pipeline.transforms.strategy.token_rules import Mana


def maker(pos, subtype='Clue', **fields):
    out = end('token-created', 'created', token_type=f'Artifact — {subtype}')
    return Ability('Maker', pos, 1, 'create', 'Create a token.', None, output=Endpoint.model_validate(out), **fields)


def test_investigate_creates_one_shared_definition_but_keeps_each_maker():
    refs = [maker(0, rule='clue', quantity=1), maker(1, rule='clue', quantity=10, tapped=True), maker(2)]
    _, tokens, gaps = expand_tokens(refs, [], None)
    assert not gaps
    assert [t.rules for t in tokens] == [('111.10f',), ('111.10f',), ()]
    cards = {}
    _, (first, second, plain), _ = expand_tokens(refs, [], None, token_cards=cards)
    assert len(cards) == 2
    assert first.card_id == second.card_id != plain.card_id
    assert (first.maker, first.quantity, second.maker, second.quantity) == (refs[0].key, 1, refs[1].key, 10)
    assert second.tapped and not first.tapped
    clue = cards[first.card_id]
    assert clue.rules == ('111.10f',)
    assert clue.instructions[0].moves_library is True
    assert compile_fragment('t:artifact t:clue mv=0 -c:u')(clue.subject()) is True
    sacrifice, draw = clue.branches()
    assert sacrifice.output.event == 'permanent-sacrificed' and sacrifice.output.subject == 'self'
    assert sacrifice.payment == draw.payment == 1
    assert draw.kind == 'activated' and draw.cost.mana == '{2}' and not draw.cost.tap
    assert draw.output.event == 'draw-a-card' and draw.quantity == 1
    assert not cards[plain.card_id].branches()
    clue_query = compile_query('type:Clue')
    draws = compile_query("oracle:'draw a card'")
    printed = CardView.from_card({'type_line': 'Artifact — Clue', 'oracle_text': 'Surveil 1.'})
    for subject in (CardView.from_card(cards[plain.card_id].subject()), printed):
        assert clue_query(subject) and not draws(subject)
    assert draws(CardView.from_card(clue.subject()))


def test_food_and_treasure_bind_distinct_payments_and_keep_grants_separate():
    grant = Ability(
        'Druid',
        2,
        1,
        'grant',
        'Tokens you control have "{T}: Add {G}."',
        None,
        output=Endpoint.model_validate(end('ability-granted', 'deck', token=True)),
        mana=Mana.model_validate({'symbol': 'G', 'cost': {'tap': True}}),
    )
    refs = [maker(0, 'Food', rule='food'), maker(1, 'Treasure', rule='treasure'), grant]
    cards = {}
    _, (meal, treasure), gaps = expand_tokens(refs, [], None, token_cards=cards)
    assert not gaps
    tap, sacrifice, life = cards[meal.card_id].branches()
    assert [b.output.event for b in (tap, sacrifice, life)] == ['became-tapped', 'permanent-sacrificed', 'lifegain']
    assert tap.payment == sacrifice.payment == life.payment == 1
    assert life.cost.mana == '{2}' and life.quantity == 3
    assert meal.life and meal.life.gain == 3 and meal.life.cost == life.cost
    tap, sacrifice, mana = cards[treasure.card_id].branches()
    assert mana.production.symbol == 'any-color' and mana.is_mana_ability
    assert [route.ability.symbol for route in treasure.mana] == ['any-color', 'G']
    sources = {a.key: a for a in refs}
    grants = list(token_mana_abilities([meal, treasure], sources, grants_only=True))
    assert [(a.holder, a.granted_by) for a in grants] == [(meal.maker, grant.key), (treasure.maker, grant.key)]


def pest(gain=1, **changes):
    """Pest Infestation supplies the death trigger. Vary one parameter as a control."""
    trigger = end('permanent-dies', 'self')
    result = {'output': end('lifegain', 'player'), 'quantity': gain}
    return {
        'lines': [f'When this token dies, you gain {gain} life.'],
        'instructions': [{'line': 1, 'kind': 'triggered', 'trigger': trigger, 'effects': [result]}],
        **changes,
    }


def custom(spec, **fields):
    output = end('token-created', 'created', token_type='Creature — Pest', token_power=1, token_toughness=1, **fields)
    raw = {'line': 1, 'effects': [{'output': output, 'token_card': spec}]}
    parsed = Instruction.model_validate(raw)
    (branch,) = Instruction.model_validate_json(parsed.model_dump_json()).expand(1)
    return branch


def test_custom_ability_round_trip_variation_and_populate():
    refs = []
    for pos, spec in enumerate([pest(), pest(), pest(2), pest(keywords=['Flying']), pest(name='Scout')]):
        branch = custom(spec, token_colors=['B', 'G'] if pos else ['G', 'B'])
        refs.append(
            Ability(
                'Source',
                pos,
                1,
                branch.branch,
                'Create a Pest.',
                None,
                output=branch.output,
                token_card=branch.token_card,
            )
        )
    refs.append(Ability('Copy', 5, 1, 'copy', 'Populate.', None, rule='populate'))
    cards = {}
    _, tokens, gaps = expand_tokens(refs, [], None, token_cards=cards)
    assert not gaps and len(cards) == 4
    original, sibling, bigger, flyer, named = tokens[:5]
    assert original.card_id == sibling.card_id
    assert original.card_id != bigger.card_id
    assert original.subject()['name'] == cards[original.card_id].subject()['name'] == 'Pest Token'
    assert named.subject()['name'] == 'Scout'
    assert compile_query('keyword:flying')(CardView.from_card(cards[flyer.card_id].subject()))
    assert compile_fragment('t:creature t:pest c:b c:g pow=1 tou=1')(original.subject())
    first = cards[original.card_id]
    assert isinstance(first.instructions[0], Instruction)
    (death,) = first.branches()
    assert death.trigger.event == 'permanent-dies' and death.trigger.subject == 'self'
    assert death.output.event == 'lifegain' and death.quantity == 1
    assert cards[bigger.card_id].branches()[0].quantity == 2
    assert [(t.original, t.card_id) for t in tokens[5:]] == [(t.maker, t.card_id) for t in tokens[:5]]
    independent = {}
    expand_tokens([refs[1]], [], None, token_cards=independent)
    assert independent == {first.card_id: first}


@pytest.mark.parametrize('change', ['recursive', 'event', 'citation', 'unknown', 'cost', 'spell', 'missing'])
def test_custom_token_evidence_must_compile_as_a_complete_holder_ability(change):
    spec = pest()
    ability = spec['instructions'][0]
    effect = ability['effects'][0]
    if change == 'recursive':
        effect.update(output=end('token-created', 'created', token_type='Creature — Pest'), token_card=pest())
    elif change == 'event':
        effect['output']['event'] = 'invented-event'
    elif change == 'citation':
        ability['line'] = 2
    elif change == 'unknown':
        effect['output']['fragment'] = 't:invented'
    elif change == 'cost':
        del ability['trigger']
        ability['kind'] = 'activated'
    elif change == 'spell':
        del ability['trigger']
        ability['kind'] = 'spell'
    else:
        spec['instructions'] = []
    with pytest.raises(ValueError):
        branch = custom(spec)
        Extraction(branches=[branch], unsupported=[]).validate_source(
            ['Create a Pest with "When this token dies, you gain 1 life."'], {'token-created'}
        )


def test_only_custom_created_tokens_can_supply_a_definition():
    for effect in [
        {'output': end('lifegain', 'player')},
        {'output': end('token-created', 'created', token_type='Artifact — Clue'), 'rule': 'clue'},
        {'output': None, 'rule': 'populate'},
    ]:
        with pytest.raises(ValueError, match='token_card'):
            Instruction.model_validate({'line': 1, 'effects': [{**effect, 'token_card': pest()}]}).expand(1)


def test_predefined_instruction_must_identify_an_activation(tmp_path, monkeypatch):
    """Even a versioned interpretation must carry enough evidence to pay the cost."""
    from pipeline.transforms.strategy import token_rules

    sources = (token_rules._DATA / 'rule_sources.json').read_bytes()
    rows = json.loads((token_rules._DATA / 'token_rules.json').read_bytes())
    clue = rows['clue']
    del clue['instruction']['kind'], clue['verification']
    clue['verification'] = token_rules.verification('clue', clue, json.loads(sources))
    (tmp_path / 'rule_sources.json').write_bytes(sources)
    (tmp_path / 'token_rules.json').write_text(json.dumps(rows))
    monkeypatch.setattr(token_rules, '_DATA', tmp_path)
    token_rules.definitions.cache_clear()
    try:
        with pytest.raises(ValueError, match='activation'):
            token_rules.definitions()
    finally:
        token_rules.definitions.cache_clear()


def test_keyword_parameter_uses_local_token_lines():
    from pipeline.transforms.strategy.token_card import TokenCard

    spec = {'lines': ['Firebending 2'], 'instructions': [{'line': 1, 'keyword': {'name': 'firebending', 'value': 2}}]}
    branch = custom(spec)
    assert branch.output and branch.token_card
    card = TokenCard.from_effect(branch.output, branch.token_card, ())
    (attack,) = card.branches()
    assert attack.trigger and attack.trigger.event == 'creature-attacks'
    assert attack.production and attack.production.symbol == 'R' and attack.quantity == 2
    assert card.carries('keyword:firebending') and card.matches('t:creature')
    spec['lines'] = ['Firebending 3']
    with pytest.raises(ValueError, match='keyword'):
        custom(spec)


def test_fabricate_and_plain_servo_share_characteristics_and_keep_provenance():
    servo = end('token-created', 'created', token_type='Artifact Creature — Servo')
    printed = Ability(
        'Effect',
        0,
        1,
        'servo',
        'Create a 1/1 colorless Servo artifact creature token.',
        None,
        output=Endpoint.model_validate(dict(servo, token_power=1, token_toughness=1, token_colors=[])),
    )
    fabricate = Ability(
        'Other',
        1,
        1,
        'fabricate',
        'Fabricate 2',
        None,
        quantity=2,
        rule='fabricate',
        trigger=Endpoint.model_validate(end('creature-enters-battlefield', 'self')),
        output=Endpoint.model_validate(servo),
    )
    cards, reversed_cards = {}, {}
    _, (plain, derived), gaps = expand_tokens([printed, fabricate], [], None, token_cards=cards)
    expand_tokens([fabricate, printed], [], None, token_cards=reversed_cards)
    assert not gaps and plain.card_id == derived.card_id
    assert cards == reversed_cards and len(cards) == 1
    assert not plain.rules and derived.rules == cards[plain.card_id].rules == ('702.123a',)


class Partial(Author):
    """A maker explicitly reports a gap on the line that cites the token."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec

    def synthesize(self, prompt):
        self.calls += 1
        output = end(
            'token-created',
            'created',
            actor='opponent',
            token_type='Creature — Goblin',
            token_power=1,
            token_toughness=1,
            token_colors=['R'],
        )
        maker = {
            'line': 2,
            'kind': 'triggered',
            'targets': False,
            'conditions': ["At the beginning of each opponent's end step"],
            'effects': [{'output': output, 'relation': 'independent', 'quantity': 1, 'token_card': self.spec}],
        }
        return json.dumps({'instructions': [maker], 'unsupported': [2], 'ignored': [1]})


MANDATE = 'Creatures you control attack each combat if able.'
GOBLIN = card(
    'Goblin Spymaster',
    'Creature — Goblin Rogue',
    "First strike\nAt the beginning of each opponent's end step, that player creates a 1/1 red Goblin "
    f'creature token with "{MANDATE}"',
)


def test_explicit_unknown_keeps_token_evidence_but_supplies_no_ability(tmp_path):
    author = Partial({'lines': [MANDATE], 'instructions': []})
    graph = read(tmp_path, [GOBLIN], author)
    assert graph.incomplete == (0,) and not graph.paths
    (token,) = graph.tokens
    (definition,) = graph.token_cards
    assert token.actor == 'opponent' and token.maker[1] == 2 and token.card_id == definition.card_id
    assert definition.matches('t:goblin pow=1 tou=1 c:r')
    assert definition.lines == (MANDATE,) and definition.unsupported == (1,)
    assert not definition.branches() and not any(a.holder for a in graph.abilities)
    assert read(tmp_path, [GOBLIN], author) == graph and author.calls == 1


@pytest.mark.parametrize('spec', [pest(), pest(lines=[MANDATE], instructions=[{'line': 2}]), pest(instructions=[])])
def test_maker_gap_cannot_mask_invented_token_text_or_invalid_instruction(tmp_path, spec):
    with pytest.raises(ValueError):
        read(tmp_path, [GOBLIN], Partial(spec))


def test_custom_activation_cannot_supply_an_unpaid_draw(tmp_path):
    """A quoted activation cannot become a free-standing draw on the token."""
    from pipeline.transforms.strategy.tests.test_instructions import action

    text = '{1}, Sacrifice this token: Draw a card.'
    cards = [
        card('Fabric', 'Sorcery', f'Create a 1/1 creature token with "{text}"'),
        card('Observer', 'Enchantment', 'Whenever you draw a card, you gain 1 life.'),
    ]
    inner = action(end('draw-a-card', 'player'))
    create = action(end('token-created', 'created', token_type='Creature', token_power=1, token_toughness=1))
    create['effects'][0]['token_card'] = {'lines': [text], 'instructions': [inner]}
    listener = action(end('lifegain', 'player'), trigger=end('draw-a-card', 'player'))
    author = Author(Fabric=[create], Observer=[listener])
    with pytest.raises(ValueError, match='activation'):
        read(tmp_path, cards, author)
    inner.update(kind='activated', cost={'mana': '{1}'})
    incomplete = read(tmp_path / 'partial', cards, author)
    assert not incomplete.paths and not any(a.holder for a in incomplete.abilities)
    assert incomplete.incomplete == (0,)
    inner.update(kind='activated', cost={'mana': '{1}', 'sacrifice_self': True})
    graph = read(tmp_path, cards, author)
    (path,) = graph.paths
    (holder,) = graph.tokens
    assert path.source.payment_id == (holder.maker, 1)
    assert path.source.cost and path.source.cost.sacrifice_self and path.source.cost.mana == '{1}'


def test_definition_round_trip_keeps_payment_and_source_evidence():
    from pipeline.transforms.strategy.token_rules import Definition, definitions

    for row in definitions().values():
        assert Definition.model_validate_json(row.model_dump_json()) == row


def test_token_property_is_separate_from_the_makers_printed_properties(tmp_path):
    from pipeline.transforms.strategy.tests.test_instructions import action

    shroud = {'line': 1, 'keyword': {'name': 'shroud', 'clause': 'Shroud'}}
    create = action(end('token-created', 'created', token_type='Creature — Spirit', token_power=1, token_toughness=1))
    create['effects'][0]['token_card'] = {'lines': ['Shroud'], 'instructions': [shroud]}
    cards = [
        card('Maker', 'Sorcery', 'Create a 1/1 Spirit creature token with "Shroud"'),
        card('Body', 'Creature', 'Shroud'),
    ]
    graph = read(tmp_path, cards, Author(Maker=[create], Body=[shroud]))
    (token,) = graph.tokens
    assert not graph.with_property('shroud', 0)
    (printed,) = graph.with_property('shroud', 1)
    assert printed.holder is None
    assert {a.holder for a in graph.with_property('shroud')} == {None, token.maker}


def test_token_destruction_keeps_the_printed_artifact_restriction(tmp_path):
    from pipeline.transforms.strategy.tests.test_instructions import action

    text = 'When this creature dies, destroy target artifact.'
    destroy = action(
        end('permanent-destroyed', 'deck', 't:artifact', 'either', origin='battlefield'),
        kind='triggered',
        trigger=end('permanent-dies', 'self'),
        targets=True,
    )
    create = action(end('token-created', 'created', token_type='Creature — Pest', token_power=1, token_toughness=1))
    create['effects'][0]['token_card'] = {'lines': [text], 'instructions': [destroy]}
    hear = action(end('draw-a-card', 'player'), trigger=end('permanent-dies', 'any', actor='either'))
    cards = [
        card('Maker', 'Sorcery', f'Create a 1/1 Pest creature token with "{text}"'),
        card('Printed', 'Creature', text),
        card('Watcher', 'Enchantment', 'Whenever a permanent dies, draw a card.'),
        card('Rock', 'Artifact'),
    ]
    result = read(tmp_path, cards, Author(Maker=[create], Printed=[destroy], Watcher=[hear]))
    assert not result.incomplete
    (token,) = result.tokens
    assert {
        (p.source.position, p.source.holder, p.subject)
        for p in result.paths
        if p.target.position == 2 and p.event == 'permanent-dies'
    } == {(0, token.maker, 'Rock'), (1, None, 'Rock')}
