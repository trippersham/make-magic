"""Check CR 605 at the public extraction, cache, and qualified path boundary."""

import pytest

from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def add(symbol='R', **source) -> dict:
    return dict(line=1, effects=[{'output': end('mana-produced', 'self'), 'symbol': symbol}], **source)


@pytest.mark.parametrize(
    ('text', 'source', 'classification'),
    [
        (
            'Landfall — Whenever a land you control enters, add one mana of any color.',
            add('any-color', kind='triggered', trigger=end('land-enters-battlefield', 'any')),
            False,
        ),
        ('Add {R}.', add(kind='spell'), False),
        (
            'At the beginning of your postcombat main phase, add {R}.',
            add(kind='triggered', conditions=['At the beginning of your postcombat main phase']),
            False,
        ),
        ('+1: Add {R}.', add(kind='loyalty', cost={'loyalty': 1}), False),
        (
            'Remove a charge counter from this artifact: Add {R}.',
            add(kind='activated', cost={'remove_counter': 'charge'}, targets=False, moves_library=False),
            True,
        ),
        (
            'Exile this card from your hand: Add {R}.',
            add(kind='activated', cost={'exile_self_from_hand': True}, targets=False, moves_library=False),
            True,
        ),
        (
            '{T}: Add {R}. Shuffle this permanent into your library.',
            add(kind='activated', cost={'tap': True}, targets=False, moves_library=True),
            False,
        ),
        ('{T}: Target player adds {R}.', add(kind='activated', cost={'tap': True}, targets=True), False),
        ('{T}: Add {R}.', add(kind='activated', cost={'tap': True}), None),
    ],
)
def test_mana_source(tmp_path, text, source, classification):
    c = card('Source', 'Instant' if source['kind'] == 'spell' else 'Artifact', text)
    g = read(tmp_path, [c], Author(Source=[source]))
    [a] = [a for a in g.abilities if a.output and a.output.event == 'mana-produced']
    assert a.production and a.production.symbol == source['effects'][0]['symbol']
    assert a.kind == source['kind'] and a.is_mana_ability is classification
    assert (a.cost is not None) == ('cost' in source)


def test_mana_boundaries(tmp_path):
    cards = [
        card('Rock', 'Artifact', '{T}: Add {R}.'),
        card('Walker', 'Planeswalker', '+1: Add {R}.'),
        card(
            'Rings', 'Artifact', 'Whenever you activate an ability, if it is not a mana ability, you may draw a card.'
        ),
        card('Land', 'Land', '{T}: Add {R}.'),
        card('Doubler', 'Enchantment', 'Whenever you tap a land for mana, add one mana of any type it produced.'),
        card('Tap', 'Instant', 'Tap target land.'),
    ]
    activate = add(kind='activated', cost={'tap': True}, targets=False, moves_library=False)
    g = read(
        tmp_path,
        cards,
        Author(
            Rock=[activate],
            Land=[activate],
            Walker=[add(kind='loyalty', cost={'loyalty': 1})],
            Rings=[
                action(
                    end('draw-a-card', 'player'),
                    trigger=end('ability-activated', 'any', guards=[{'bind': {'mana_ability': False}}]),
                )
            ],
            Doubler=[
                add(
                    'produced-type',
                    kind='triggered',
                    targets=False,
                    trigger=end('mana-produced', 'any', 't:land', guards=[{'bind': {'tapped_for_mana': True}}]),
                )
            ],
            Tap=[action(end('became-tapped', 'deck', 't:land'))],
        ),
    )
    assert [(p.source.position, p.target.position) for p in g.paths if p.target.position == 2] == [(1, 2)]
    assert [p.source.position for p in g.paths if p.target.position == 4] == [3]
    [doubler] = [a for a in g.abilities if a.position == 4]
    assert doubler.is_mana_ability is True and doubler.cost is None


def test_tapping_selected_permanent_is_not_its_mana_activation(tmp_path):
    relic = card('Relic', 'Artifact', 'Tap an untapped legendary creature you control: Add one mana of any color.')
    kilo = card('Kilo', 'Legendary Creature', 'Whenever Kilo becomes tapped, proliferate.')
    g = read(
        tmp_path,
        [relic, kilo],
        Author(
            Relic=[
                add(
                    'any-color',
                    kind='activated',
                    cost={'tap_permanent': 't:legendary t:creature'},
                    targets=False,
                    moves_library=False,
                )
            ],
            Kilo=[action(end('proliferate', 'player'), trigger=end('became-tapped', 'self'))],
        ),
    )
    assert [(p.source.position, p.position, p.target.position) for p in g.paths] == [(0, 1, 1)]
    assert all(a.is_mana_ability for a in g.abilities if a.position == 0)


@pytest.mark.parametrize(
    'source',
    [
        add(),
        add(kind='activated'),
        add(kind='loyalty'),
        add(kind='triggered'),
        add(kind='activated', cost={'tap': True}, trigger=end('creature-attacks', 'self')),
        add('produced-type', kind='spell'),
    ],
)
def test_unproved_mana_is_not_a_free_activation(tmp_path, source):
    with pytest.raises(ValueError):
        read(tmp_path, [card('Source', 'Artifact', '{T}: Add {R}.')], Author(Source=[source]))


@pytest.mark.parametrize('kind', ['triggered', 'delayed'])
def test_unrepresented_sibling_does_not_erase_typed_mana_result(tmp_path, kind):
    """An independent reveal or counterspell can lack an Event while the mana remains explicit."""
    import json

    class Incomplete(Author):
        def synthesize(self, prompt):
            return json.dumps({**json.loads(super().synthesize(prompt)), 'unsupported': [1]})

    if kind == 'triggered':
        text = 'Whenever a land you control enters, add {R}. Then reveal the top card of your library.'
        source = add(kind=kind, trigger=end('land-enters-battlefield', 'any'))
    else:
        text = 'Counter target spell. At the beginning of your next main phase, add {R}.'
        source = add(kind=kind, conditions=['At the beginning of your next main phase'])
    g = read(
        tmp_path, [card('Source', 'Creature' if kind == 'triggered' else 'Instant', text)], Incomplete(Source=[source])
    )
    assert g.incomplete == (0,)
    [effect] = g.abilities
    assert effect.production and effect.production.symbol == 'R'
    assert effect.kind == kind and effect.is_mana_ability is False


def test_payment_cannot_turn_another_object_into_the_mana_source(tmp_path):
    wrong = add(kind='activated', cost={'tap': True}, targets=False, moves_library=False)
    wrong['effects'][0]['output'] = end('mana-produced', 'deck', 't:land')
    with pytest.raises(ValueError):
        read(tmp_path, [card('Rock', 'Artifact', '{T}: Add {R}.')], Author(Rock=[wrong]))


def test_delayed_mana_cannot_listen_to_an_arbitrary_spell(tmp_path):
    bad = add(
        kind='delayed', conditions=['At the beginning of your next main phase'], trigger=end('spell-on-stack', 'other')
    )
    with pytest.raises(ValueError):
        read(
            tmp_path,
            [card('Source', 'Instant', 'Counter target spell. At the beginning of your next main phase, add {R}.')],
            Author(Source=[bad]),
        )


@pytest.mark.parametrize('production', [False, True])
def test_partial_activation_cannot_prove_either_class(tmp_path, production):
    import json

    class Partial(Author):
        def synthesize(self, prompt):
            data = json.loads(super().synthesize(prompt))
            if json.loads(prompt.splitlines()[-1])['name'] == 'Source':
                data['unsupported'] = [1]
            return json.dumps(data)

    def watcher(value):
        return action(
            end('draw-a-card', 'player'),
            trigger=end('ability-activated', 'any', guards=[{'bind': {'mana_ability': value}}]),
        )

    cards = [
        card('Source', 'Artifact', '{T}: Draw a card and add {R}.'),
        card('Yes', 'Enchantment', 'Whenever you activate a mana ability, draw a card.'),
        card('No', 'Enchantment', 'Whenever you activate a nonmana ability, draw a card.'),
    ]
    ins = add(kind='activated', cost={'tap': True}, targets=False, moves_library=False)
    if not production:
        ins['effects'] = [{'output': end('draw-a-card', 'player')}]
    g = read(tmp_path, cards, Partial(Source=[ins], Yes=[watcher(True)], No=[watcher(False)]))
    assert not g.paths
    assert {p.target.card for p in g.unresolved} == {'Yes', 'No'}
    assert any(a.output and a.output.event == 'became-tapped' for a in g.abilities)


def test_explicit_activation_is_not_duplicated_by_tap_payment(tmp_path):
    source = action(end('ability-activated', 'self'), kind='activated', cost={'tap': True})
    g = read(
        tmp_path,
        [
            card('Source', 'Creature', '{T}: This creature gets +1/+1 until end of turn.'),
            card('Watch', 'Artifact', 'Whenever you activate an ability, draw a card.'),
        ],
        Author(Source=[source], Watch=[action(end('draw-a-card', 'player'), trigger=end('ability-activated', 'any'))]),
    )
    assert [p.source.branch for p in g.paths] == ['instruction-1-effect-1']
