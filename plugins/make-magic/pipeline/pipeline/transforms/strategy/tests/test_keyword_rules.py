"""Exercise direct keyword evidence through offline admission, cache replay and graph binding."""

import json

import pytest

from pipeline.transforms.strategy.instructions import Instructions
from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, card, end, hydrate
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def fire(value=2, line=1):
    return {'line': line, 'keyword': {'name': 'firebending', 'value': value}}


@pytest.mark.parametrize(
    ('text', 'amount'),
    [
        ('Firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)', 2),
        ('Trample, firebending 4, haste', 4),
        ('Firebending 1', 1),
    ],
)
def test_firebending_binds_each_attack_to_its_own_holder(tmp_path, text, amount):
    holder = card('Holder', 'Creature', text)
    cards = [holder, card('Other', 'Creature'), holder]
    author = Author(Holder=[fire(amount)])
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    assert [(p.source.position, p.target.position) for p in graph.paths if p.event == 'creature-attacks'] == [
        (0, 0),
        (2, 2),
    ]
    assert len(graph.abilities) == 2
    for ability in graph.abilities:
        assert ability.keyword_rule == 'firebending'
        assert ability.kind == 'triggered' and ability.is_mana_ability is False
        assert ability.evidence == text and ability.line == 1 and ability.oracle_id == holder['oracle_id']
        assert ability.output and (ability.output.event, ability.output.subject) == ('mana-produced', 'self')
        assert ability.production and ability.production.symbol == 'R' and ability.quantity == amount
        assert ability.cost is None and ability.mana is None and ability.payment_id is None
        assert any('until end of combat' in c.lower() for c in ability.conditions)
    assert read(tmp_path, cards, author) == graph and author.calls == 1


def test_cache_rechecks_the_printed_parameter(tmp_path):
    cards = [card('Holder', 'Creature', 'Firebending 2')]
    author = Author(Holder=[fire()])
    read(tmp_path, cards, author)
    (path,) = (tmp_path / 'cards').glob('*.json')
    data = json.loads(path.read_text())
    (instruction,) = data['extraction']['instructions']
    assert not instruction.get('effects') and not instruction.get('trigger')
    instruction['keyword']['value'] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='keyword'):
        read(tmp_path, cards, author)
    assert author.calls == 1


def test_selected_face_uses_its_own_line_on_replay(tmp_path):
    faces = [
        {'name': 'Day', 'type_line': 'Creature', 'oracle_text': 'Firebending 2'},
        {'name': 'Night', 'type_line': 'Creature', 'oracle_text': 'Firebending 3'},
    ]
    source = card('Day // Night', 'Creature // Creature', card_faces=faces)
    author = Author(**{source['name']: [fire(), fire(3, line=2)]})
    for face, line, quantity in [('Day', 1, 2), ('Night', 2, 3)]:
        graph = read(tmp_path, [{**source, 'selected_face': face}], author)
        (attack,) = graph.paths
        assert (attack.target.card, attack.target.line, attack.target.quantity) == (face, line, quantity)
    assert author.calls == 1


def test_named_grant_never_expands_as_intrinsic(tmp_path):
    cards = [card('Giver', 'Creature', 'Other creatures you control have firebending 2.'), card('Other', 'Creature')]
    grant = end(
        'ability-granted',
        'deck',
        't:creature',
        granted_keyword='firebending',
        grant_amount=2,
        guards=[{'bind': {'object': {'ne': '$source'}}}],
    )
    graph = read(tmp_path, cards, Author(Giver=[action(grant)]))
    (ability,) = graph.abilities
    assert ability.output and ability.output.granted_keyword == 'firebending'
    assert ability.keyword_rule is None and not ability.production and not graph.paths


def test_token_definitions_keep_fabricate_alternatives_and_populate_selection(tmp_path):
    cards = [card('Maker', 'Creature', 'Fabricate 2'), card('Copy', 'Sorcery', 'Populate.')]
    graph = read(
        tmp_path,
        cards,
        Author(
            Maker=[{'line': 1, 'keyword': {'name': 'fabricate', 'value': 2}}],
            Copy=[{'line': 1, 'keyword': {'name': 'populate'}}],
        ),
    )
    assert not graph.incomplete
    assert {p.target.mode for p in graph.paths if p.target.position == 0} == {'tokens', 'counters'}
    (counters,) = [a for a in graph.abilities if a.mode == 'counters']
    assert counters.quantity == 2 and counters.counter_kind == '+1/+1'
    token, copy = graph.tokens
    assert token.quantity == 2 and token.type_line == 'Artifact Creature — Servo' and '702.123a' in token.rules
    assert copy.original == token.maker and copy.maker[0] == 1


def test_legacy_effect_expands_only_once(tmp_path):
    cards = [card('Holder', 'Creature', 'Firebending 2')]
    legacy = action(end('mana-produced', 'self'), trigger=end('creature-attacks', 'self'))
    legacy['effects'][0]['symbol'] = 'R'
    graph = read(tmp_path, cards, Author(Holder=[legacy]))
    (ability,) = graph.abilities
    assert ability.production and ability.production.symbol == 'R'
    assert len(graph.paths) == 1


@pytest.mark.parametrize(
    ('text', 'claims'),
    [
        ('Firebending 2', [fire(1)]),
        ('Firebending 20', [fire()]),
        ('Firebending X', [fire()]),
        ('Firebending 2', [fire(line=2)]),
        ('Firebending 2', [fire(True)]),
        ('Firebending 2', [fire(), fire()]),
        ('Firebending 2', [fire(), action(end('draw-a-card', 'player'))]),
        ('Firebending 2', [{**fire(), 'effects': [{'output': end('draw-a-card', 'player')}]}]),
        ('Firebending 2', [{**fire(), 'trigger': end('creature-attacks', 'other')}]),
        ('Firebending 2', [{**fire(), 'cost': {'tap': True}}]),
        ('Firebending 2', [{**fire(), 'conditions': ['Always']}]),
        ('Firebending 2', [{**fire(), 'keyword_rule': 'firebending'}]),
        ('Firebending 2', [{'line': 1, 'keyword': {'name': 'firebending'}}]),
        ('Flying', [{'line': 1, 'keyword': {'name': 'flying'}}]),
        ('Populate.', [{'line': 1, 'keyword': {'name': 'populate', 'value': 1}}]),
        ('Populate 1', [{'line': 1, 'keyword': {'name': 'populate', 'value': 1}}]),
        ('Equipped creature has firebending 2.', [fire()]),
        ('Creatures you control have flying, firebending 2, haste.', [fire()]),
        ('Each creature you control gains firebending 2 until end of turn.', [fire()]),
        ('Flying (Firebending 2)', [fire()]),
        ('{T}: Populate.', [{'line': 1, 'keyword': {'name': 'populate'}}]),
    ],
)
def test_unsupported_or_conflicting_claim_cannot_supply_an_event(tmp_path, text, claims):
    with pytest.raises(ValueError):
        read(tmp_path, [card('Source', 'Creature', text)], Author(Source=claims))
    assert not list((tmp_path / 'cards').glob('*.json'))


def test_missing_source_never_authorizes_expansion():
    raw = Instructions.model_validate({'instructions': [fire()], 'unsupported': []})
    with pytest.raises(ValueError, match='source'):
        raw.compile()


def test_archive_cannot_forge_keyword_provenance(tmp_path):
    forged = branch('fake', None, end('draw-a-card', 'player'), keyword_rule='firebending')
    with pytest.raises(ValueError, match='keyword'):
        hydrate(tmp_path, [card('Source', 'Creature', 'Flying')], Recorded(Source=[forged]))
    assert not list((tmp_path / 'cards').glob('*.json'))


def test_duplicate_line_does_not_remove_an_independent_attack(tmp_path):
    cards = [card('Holder', 'Creature', 'Firebending 2\nWhenever this creature attacks, draw a card.')]
    draw = action(end('draw-a-card', 'player'), line=2, trigger=end('creature-attacks', 'self'))
    author = Author(Holder=[fire(), fire(), draw])
    graph = read(tmp_path, cards, author)
    assert graph.incomplete == (0,)
    (ability,) = graph.abilities
    assert ability.line == 2 and ability.output and ability.output.event == 'draw-a-card'
    assert read(tmp_path, cards, author) == graph and author.calls == 1


def test_explicit_partial_keyword_line_cannot_supply_mana(tmp_path):
    class Partial(Author):
        def synthesize(self, prompt: str) -> str:
            return json.dumps({'instructions': [fire()], 'unsupported': [1]})

    graph = read(tmp_path, [card('Holder', 'Creature', 'Firebending 2')], Partial())
    assert graph.incomplete == (0,) and not graph.abilities and not graph.paths


def test_verified_template_rejects_an_unreviewed_symbol(tmp_path, monkeypatch):
    from pipeline.transforms.strategy import keyword_rules

    src = keyword_rules._DATA
    rules = json.loads((src / 'keyword_rules.json').read_text())
    rules['firebending']['effect']['symbol'] = 'G'
    (tmp_path / 'keyword_rules.json').write_text(json.dumps(rules))
    (tmp_path / 'rule_sources.json').write_bytes((src / 'rule_sources.json').read_bytes())
    monkeypatch.setattr(keyword_rules, '_DATA', tmp_path)
    keyword_rules._numbered_rules.cache_clear()
    with pytest.raises(ValueError, match='verification'):
        read(tmp_path, [card('Holder', 'Creature', 'Firebending 2')], Author(Holder=[fire()]))


@pytest.mark.parametrize(
    'reminder',
    [
        '',
        ' (Tap any number of other untapped creatures you control with total power 2 or more: '
        'This Vehicle becomes an artifact creature until end of turn.)',
    ],
)
def test_crew_supplies_one_activation_and_one_type_change(tmp_path, reminder):
    vehicle = card('Vehicle', 'Artifact — Vehicle', 'Crew 2' + reminder)
    watcher = card('Watcher', 'Artifact', 'Whenever you activate an ability, draw a card.')
    graph = read(
        tmp_path,
        [vehicle, watcher],
        Author(
            Vehicle=[{'line': 1, 'keyword': {'name': 'crew', 'value': 2}}],
            Watcher=[action(end('draw-a-card', 'player'), trigger=end('ability-activated', 'any'))],
        ),
    )
    [activation, change] = [a for a in graph.abilities if a.position == 0]
    assert activation.cost and activation.cost.crew_power == 2
    assert activation.payment_id == change.payment_id
    assert activation.output and activation.output.event == 'ability-activated'
    assert change.output and change.output.granted_type == 'Creature'
    assert [p.event for p in graph.paths] == ['ability-activated']


def test_ignored_supported_keyword_is_a_visible_omission(tmp_path):
    class Silent(Author):
        def synthesize(self, prompt):
            return json.dumps({'instructions': [], 'ignored': [1], 'unsupported': []})

    g = read(tmp_path, [card('Source', 'Creature', 'Trample, firebending 4, haste')], Silent())
    assert g.incomplete == (0,) and not g.abilities
