"""A custom holder and the predefined tokens it creates have separate abilities."""

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    CREATURE,
    MAKE,
    RESULT,
    SPELL,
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
from pipeline.transforms.strategy.tests.test_direct_tokens import direct
from pipeline.transforms.strategy.token_rules import Cost

DEATH = 'When Smaug dies, create fourteen Treasure tokens.'
TREASURE = dict(
    MAKE, subject=dict(TOKEN, controller='you'), quantity=14, definition=None, rule='treasure', result_id=None
)


def saga(name='There and Back Again', reward=TREASURE, *, types='Legendary Creature'):
    chapter = f'III — Create Smaug, a legendary 6/6 red Dragon creature token with flying, haste, and "{DEATH}"'
    dies = dict(TRIGGER, triggers=[trigger('permanent-dies', subject='self')], effects=[reward])
    dragon = dict(
        SPIRIT,
        name='Smaug',
        type_line=f'{types} — Dragon',
        power=6,
        toughness=6,
        colors=['R'],
        keywords=['flying', 'haste'],
        lines=[DEATH],
        abilities=[dies],
    )
    make = dict(MAKE, definition='dragon', quantity=1, result_id=None)
    third = dict(TRIGGER, triggers=[trigger('counter-placed', subject='self', actor='either')], effects=[make])
    return card(name, 'Enchantment — Saga', chapter), packet(third, tokens=[{'definition': 'dragon', 'token': dragon}])


def removal(*, nontoken=False):
    body = dict(CREATURE, token=False if nontoken else None)
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('body'))
    text = 'Destroy target nontoken creature.' if nontoken else 'Destroy target creature.'
    return card('Removal', 'Instant', text), packet(dict(SPELL, targets=[body], effects=[destroy]))


def test_each_death_and_activation_use_their_own_maker(monkeypatch):
    direct(monkeypatch)
    mana = watcher('mana-produced', token=True, fragment='t:treasure')
    observer, listen = watcher('artifact-enters', token=True, fragment='t:treasure')
    entry = (dict(observer, name='Entry', oracle_id='Entry'), listen)
    result = graph(saga(), removal(), saga('Second'), mana, entry)
    assert not result.incomplete
    # Two authors share two definitions. Each has one route per definition,
    # regardless of the number printed on its creation effect.
    assert len(result.tokens) == 4 and len(result.token_cards) == 2
    dragons = {t.maker for t in result.tokens if t.name == 'Smaug'}
    rewards = {t.maker for t in result.tokens if t.quantity == 14 and t.type_line == 'Artifact — Treasure'}
    assert len(dragons) == len(rewards) == 2
    deaths = [p for p in result.paths if p.event == 'permanent-dies']
    assert len(deaths) == 2 and {p.target.key for p in deaths} == rewards
    for path in deaths:
        assert path.support and path.support.key == path.target.holder in dragons
        assert path.participant == ('token', path.target.holder)
        assert path.target.quantity == 14 and path.target.rule == 'treasure' and path.target.evidence == DEATH
        assert path.target.action_id == (path.target.holder, 1)
        (arrival,) = result.downstream(path)
        assert arrival.event == 'artifact-enters' and arrival.participant == ('token', path.target.key)
    paths = [p for p in result.paths if p.event == 'mana-produced']
    assert len(paths) == 2 and {p.source.holder for p in paths} == rewards
    for path in paths:
        assert path.support and path.support.key == path.source.holder
        assert path.support.holder in dragons and path.participant == ('token', path.support.key)
        assert path.source.payment_id == (path.support.key, 1)
        assert path.source.cost == Cost(tap=True, sacrifice_self=True)
        assert path.source.is_mana_ability and path.source.production and path.source.production.symbol == 'any-color'
        assert {a.output.event for a in result.action_branches(path.source) if a.output} == {
            'became-tapped',
            'permanent-sacrificed',
            'mana-produced',
        }


def test_unrelated_death_cannot_trigger_the_token(monkeypatch):
    direct(monkeypatch)
    printed = (card('Smaug', 'Creature — Dragon'), packet())
    result = graph(saga(), removal(nontoken=True), printed, watcher('permanent-dies'))
    assert not result.incomplete and len(result.tokens) == 2
    (death,) = [p for p in result.paths if p.event == 'permanent-dies']
    assert death.participant == ('printed', 2) and death.target.card == 'Listener'


@pytest.mark.parametrize('rule', ['missing', 'populate', None])
def test_unknown_copy_or_recursive_result_cannot_borrow_another_maker(monkeypatch, rule):
    direct(monkeypatch)
    invalid = dict(TREASURE, rule=rule, definition=None if rule else 'dragon')
    result = graph(saga('Invalid', invalid), saga(), removal(), watcher('mana-produced', token=True))
    assert result.incomplete == (0,)
    assert {t.maker[0] for t in result.tokens} == {1}
    assert [p.source.position for p in result.paths if p.event == 'mana-produced'] == [1]


def test_other_holder_can_create_an_opponents_food(monkeypatch):
    direct(monkeypatch)
    text = 'When this token dies, create a Food token.'
    food = dict(TREASURE, rule='food', quantity=1)
    dies = dict(TRIGGER, triggers=[trigger('permanent-dies', subject='self')], effects=[food])
    spirit = dict(SPIRIT, lines=[text], abilities=[dies])
    make = dict(MAKE, subject=dict(TOKEN, controller='opponent'), quantity=1)
    spell = packet(dict(SPELL, effects=[make]), tokens=[{'definition': 'spirit', 'token': spirit}])
    source = card('Gift', 'Sorcery', f'An opponent creates a Spirit creature token with "{text}"')
    result = graph((source, spell), removal(), watcher('lifegain', subject='player', actor='opponent'))
    assert not result.incomplete
    parent, child = result.tokens
    assert parent.actor == child.actor == 'opponent'
    assert child.quantity == 1 and child.type_line == 'Artifact — Food'
    (gain,) = [p.source for p in result.paths if p.event == 'lifegain']
    assert gain.holder == child.maker and gain.quantity == 3
    assert gain.cost == Cost(mana='{2}', tap=True, sacrifice_self=True)


def test_unproved_creator_cannot_supply_a_grandchild_activation(monkeypatch):
    direct(monkeypatch)
    chapter, doc = saga()
    source = card(
        'Exchange',
        'Instant',
        'Exile target nontoken creature. Its controller creates ' + chapter['oracle_text'].partition('Create ')[2],
    )
    slot = dict(CREATURE, token=False)
    exile = dict(RESULT, event='card-exiled', subject=ref('body'))
    subject = dict(TOKEN, controller=ref('body', via='controller-before-move'))
    make = dict(MAKE, subject=subject, definition='dragon', quantity=1, result_id=None)
    spell = packet(dict(SPELL, targets=[slot], effects=[exile, make]), tokens=doc.tokens)
    result = graph((source, spell), saga(), removal(), watcher('mana-produced', token=True))
    assert result.incomplete == (0,)
    assert any(t.maker[0] == 0 and t.name == 'Smaug' for t in result.tokens)
    assert [p.source.position for p in result.paths if p.event == 'mana-produced'] == [1]


def test_activated_creation_keeps_the_two_prices_separate(monkeypatch):
    direct(monkeypatch)
    text = '{T}: Create a Clue token.'
    clue = dict(TREASURE, rule='clue', quantity=1)
    activation = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[clue])
    spirit = dict(SPIRIT, lines=[text], abilities=[activation])
    spell = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': spirit}])
    source = card('Makers', 'Sorcery', f'Create two Spirit creature tokens with "{text}"')
    result = graph((source, spell), watcher('draw-a-card', subject='player'))
    assert not result.incomplete
    parents, child = result.tokens
    assert parents.quantity == 2 and child.quantity == 1
    (draw,) = [p.source for p in result.paths if p.event == 'draw-a-card' and p.source.holder]
    (create,) = [a for a in result.abilities if a.key == child.maker]
    assert create.holder == parents.maker and create.cost == Cost(tap=True)
    assert draw.holder == create.key and draw.cost == Cost(mana='{2}', sacrifice_self=True)
    assert create.payment_id == (parents.maker, 1) and draw.payment_id == (child.maker, 1)


@pytest.mark.parametrize('event', ['permanent-dies', 'permanent-sacrificed'])
def test_bound_token_cannot_supply_a_card_arrival(monkeypatch, event):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    direct(monkeypatch)
    g = deck(saga(), removal(), watcher('card-enters-graveyard', actor='either'))
    assert not g.gaps
    (listener,) = g.select(Selector(2, 'draw-a-card'))
    if event == 'permanent-dies':
        (source,) = g.select(Selector(1, event))
        (maker,) = (t.maker for t in g.tokens if t.type_line.endswith('Dragon'))
    else:
        (source,) = g.select(Selector(0, event))
        maker = source.holder
    assert maker
    obj = f'token:{maker}'
    facts = {
        'object': obj,
        'actor': 'you',
        'source': source.object_id,
        'object_controller': 'you',
        'origin': 'battlefield',
    }
    subject = {obj: g._subjects[maker]}

    def check(**extra):
        outcome = g.replace_pending(source, Observation(event, facts | extra, subject), ())
        return outcome.permitted, g.matches_outcome(listener, outcome)

    assert check(token=True) == (True, False)
    assert check() == (True, False)
    assert check(token=False)[0] is False
    assert check(token=True) == (True, False)


@pytest.mark.parametrize('declaration', ['Legendary Creature', 'Token Legendary Creature', 'Legendary Token Creature'])
def test_bound_token_preserves_all_characteristics_across_display_labels(monkeypatch, declaration):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    direct(monkeypatch)
    result = deck(saga(types=declaration))
    assert not result.gaps
    (maker,) = [t.maker for t in result.tokens if t.name == 'Smaug']
    (edge,) = [a for a in result.abilities if a.key == maker]

    def accepts(types, token=True):
        pending = Observation(
            'token-created', {'actor': 'you', 'object': 'new', 'token': token}, {'new': {'type_line': types}}
        )
        return result.bind_pending(edge, pending)[0]

    assert accepts('Legendary Creature — Dragon') is True
    assert accepts('Legendary Token Creature — Dragon') is True
    assert accepts('Creature — Dragon') is False
    assert accepts('Legendary Creature — Food') is False
    assert accepts('Legendary Creature — Dragon Token') is False
    assert accepts('Legendary Creature — Dragon', token=False) is False
