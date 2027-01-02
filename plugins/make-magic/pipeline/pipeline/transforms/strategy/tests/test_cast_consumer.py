"""The read API must not infer a payment from the presence of a similar effect."""

import pytest

from pipeline.transforms.strategy.tests.test_additional_costs import cast
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def test_shared_cost_supplies_one_sacrifice_and_keeps_the_spell_source(tmp_path):
    cards = [
        card(
            'Harrow',
            'Instant',
            'As an additional cost to cast this spell, sacrifice a land.\n'
            'Search your library for up to two basic land cards, put them onto the battlefield, then shuffle.',
            mana_cost='{2}{G}',
        ),
        card('Listener', 'Creature', 'Whenever you sacrifice a land, draw a card.'),
        card('Forest', 'Basic Land — Forest'),
        card('Copy', 'Instant', 'Copy target instant spell.'),
    ]
    cast = {
        'line': 1,
        'cost': {'sacrifice': 't:land'},
        'casting': 'additional',
        'kind': 'spell',
        'effects': [{'line': 2, 'output': end('land-enters-battlefield', 'deck', 't:basic t:land', origin='library')}],
    }
    author = Author(
        Harrow=[cast],
        Listener=[action(end('draw-a-card', 'player'), trigger=end('permanent-sacrificed', 'any', 't:land'))],
        Copy=[
            {
                'line': 1,
                'trigger': end('spell-on-stack', 'any', 't:instant'),
                'effects': [{'output': end('spell-copied', 'deck'), 'relation': 'copy'}],
            }
        ],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    [p] = [p for p in g.paths if p.target.card == 'Listener']
    assert p.subject == 'Forest' and p.source.card == 'Harrow'
    assert any(p.target.card == 'Copy' and p.subject == 'Harrow' for p in g.paths)
    pay, result = [a for a in g.abilities if a.card == 'Harrow']
    assert pay.casting and pay.casting == result.casting and pay.casting.kind == 'additional'
    assert pay.payment_id == result.payment_id and pay.payment_id is not None
    assert (pay.line, result.line) == (1, 2) and not result.mode
    assert g.casting_cost(0).total_mana == 3
    assert g.casting_cost(0).additional[0].sacrifice == 't:land'
    assert not any(a.casting for a in g.abilities if a.card == 'Copy')
    assert read(tmp_path, cards, author) == g and author.calls == 3


def test_additional_discard_must_match_the_cast_before_releasing_the_draw(tmp_path):
    text = 'As an additional cost to cast this spell, discard two cards.\nDraw three cards.'
    source = card('Cathartic Reunion', 'Sorcery', text, mana_cost='{1}{R}')
    draw = {'line': 2, 'output': end('draw-a-card', 'player'), 'quantity': 3}

    def replay(count):
        author = Author(**{source['name']: [cast({'discard': count}, draw)]})
        return read(tmp_path / str(count), [source], author)

    graph = replay(2)
    assert graph.casting_cost(0).additional[0].discard == 2
    payment, result = graph.abilities
    assert payment.output and payment.output.event == 'discard' and payment.cost and payment.cost.discard == 2
    assert result.output and result.output.event == 'draw-a-card' and result.quantity == 3
    assert payment.payment_id == result.payment_id
    with pytest.raises(ValueError, match='payment'):
        replay(1)
