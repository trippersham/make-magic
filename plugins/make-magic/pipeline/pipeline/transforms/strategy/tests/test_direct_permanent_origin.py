"""A permanent's departure retains the holder or trigger that established its identity."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost

LEAVE = 'permanent-leaves-battlefield'
DIES = 'permanent-dies'
RETURN = 'permanent-returned'
DESTROY = 'permanent-destroyed'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def self_return(instruction, target='self', step=False, kind='Creature'):
    move = dict(RESULT, event=RETURN, subject=ref(target))
    if step:
        action = dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], effects=[move])
        line = 'At the beginning of your end step, ' + instruction
    else:
        action = dict(ACT, cost=Cost(mana='{W}').model_dump(), effects=[move])
        line = '{W}: ' + instruction
    return deck(
        (card('Traveller', kind, line), packet(action)),
        watcher(LEAVE, origin='battlefield'),
        (card('Other', 'Creature'), packet()),
    )


@pytest.mark.parametrize('step', [False, True])
def test_verified_return_keeps_the_same_permanent_and_action(step):
    graph = self_return(('return' if step else 'Return') + " this creature to its owner's hand.", step=step)
    (returned,) = graph.select(Selector(0, RETURN))
    (leave,) = graph.select(Selector(0, LEAVE))
    assert leave.action_id == returned.action_id and leave.action_id is not None
    assert leave.cost == returned.cost == (None if step else Cost(mana='{W}'))
    assert leave.output and leave.output.origin == 'battlefield' and leave.output.subject == 'self'
    assert not graph.select(Selector(0, DIES))
    assert observe(graph, Selector(0, LEAVE), Selector(1, 'draw-a-card'), participant=0).status == 'supported'
    assert observe(graph, Selector(0, LEAVE), Selector(1, 'draw-a-card'), participant=2).status != 'supported'


@pytest.mark.parametrize(
    'instruction',
    [
        'Return this card from your graveyard to your hand.',
        "Return another creature to its owner's hand.",
        "Return target permanent to its owner's hand.",
        'Draw a card. (Return this creature to its owner\u2019s hand.)',
        'Target creature gains "{W}: Return this creature to its owner\u2019s hand."',
    ],
)
def test_a_self_reference_alone_does_not_prove_a_departure(instruction):
    assert not self_return(instruction).select(Selector(0, LEAVE))


def restriction(*, tapped=True, origin=None):
    guards = (
        [
            {
                'fragment': '',
                'condition': 'event.tapped_for_mana',
                'slot': 'object',
                'snapshot': 'objects',
            }
        ]
        if tapped
        else []
    )
    entry = trigger('mana-produced', actor='either', fragment='t:land', origin=origin, guards=guards)
    effect = dict(RESULT, event=DESTROY, subject=ref('trigger'))
    a = dict(TRIGGER, triggers=[entry], effects=[effect], conditions=["if it's not that player's turn"])
    text = "Whenever a player taps a land for mana, if it's not that player's turn, destroy that land."
    return card('Restriction', 'Enchantment', text), packet(a)


def mana_source(**changes):
    return deck(restriction(**changes), watcher(LEAVE, origin='battlefield'))


def test_tapped_mana_source_is_the_same_land_on_conditional_departure():
    graph = mana_source()
    (destroy,) = graph.select(Selector(0, DESTROY))
    for event in (LEAVE, DIES):
        (branch,) = graph.select(Selector(0, event))
        assert branch.trigger == destroy.trigger and branch.relation == 'same'
        assert branch.trigger and branch.trigger.fragment == 't:land' and branch.trigger.guards
        assert branch.output and branch.output.origin == 'battlefield'
        assert set(destroy.conditions) < set(branch.conditions)
        assert branch.action_id == destroy.action_id


@pytest.mark.parametrize('fields', [{'tapped': False}, {'origin': 'graveyard'}])
def test_mana_alone_or_a_conflicting_zone_cannot_establish_a_permanent(fields):
    graph = mana_source(**fields)
    assert not graph.select(Selector(0, LEAVE))
    assert not graph.select(Selector(0, DIES))


def test_holder_type_is_verified_against_the_card():
    command = "Return this Aura to its owner's hand."
    assert self_return(command, kind='Enchantment — Aura').select(Selector(0, LEAVE))
    assert not self_return(command, kind='Creature').select(Selector(0, LEAVE))


@pytest.mark.parametrize('reverse', [True, False])
@pytest.mark.parametrize('produces', [True, False])
def test_death_and_departure_require_the_exact_land_that_tapped_for_mana(reverse, produces):
    from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, MANA

    doc = packet(dict(ACTIVATE, effects=[MANA]))
    pieces = [
        restriction(),
        (card('Producer', 'Land', ADD if produces else ''), doc if produces else packet()),
        (card('Stone', 'Artifact', ADD), doc),
        (card('Desert', 'Land'), packet()),
        (card('Body', 'Creature'), packet()),
        watcher(LEAVE, origin='battlefield'),
    ]
    if reverse:
        pieces.reverse()
    paths = deck(*pieces).traverse().paths
    exits = [p for p in paths if p.source.card == 'Restriction' and p.event == LEAVE]
    assert [p.subject for p in exits] == (['Producer'] if produces else [])
    if exits:
        assert any(p.event == 'mana-produced' and p.subject == 'Producer' and p.continues_to(exits[0]) for p in paths)


@pytest.mark.parametrize('zone', ['hand', 'graveyard'])
def test_payment_from_another_zone_is_not_a_battlefield_return(zone):
    text = f"Exile this card from your {zone}: Return this creature to its owner's hand."
    price = Cost.model_validate({f'exile_self_from_{zone}': True})
    action = dict(ACT, cost=price.model_dump(), effects=[dict(RESULT, event=RETURN, subject=ref('self'))])
    g = deck((card('Traveller', 'Creature', text), packet(action)), watcher(LEAVE, origin='battlefield'))
    assert not g.select(Selector(0, LEAVE))


@pytest.mark.parametrize('spent', ['sacrifice', 'return', 'other', None])
def test_mana_witness_preserves_the_controller_and_cannot_spend_the_land_twice(spent):
    from pipeline.transforms.strategy.tests.test_direct_siblings import MANA

    cost = Cost(
        tap=True,
        sacrifice_self=spent == 'sacrifice',
        return_permanent='t:land' if spent in ('return', 'other') else None,
    )
    price = {
        'sacrifice': ', Sacrifice this land',
        'return': ", Return this land to its owner's hand",
        'other': ", Return another land you control to its owner's hand",
        None: '',
    }
    text = '{T}' + price[spent] + ': Add one mana of any color.'
    source = card('Land', 'Land', text), packet(dict(ACT, cost=cost.model_dump(), effects=[MANA]))

    def listener(actor):
        c, doc = watcher(LEAVE, actor=actor, origin='battlefield')
        return dict(c, oracle_id=actor, name=actor), doc

    g = deck(restriction(), source, listener('you'), listener('opponent'), (card('Other', 'Land'), packet()))
    tr = g.traverse()
    assert [p.target.card for p in tr.paths if p.event == LEAVE and p.source.position == 0] == (
        [] if spent in ('sacrifice', 'return') else ['you']
    )
    if spent:
        assert any(p.event == LEAVE and p.source.position == 1 for p in tr.paths)


def test_rejected_result_cannot_alias_the_trigger():
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE
    from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, MANA

    _, doc = restriction()
    target = dict(CREATURE, id='device', fragment='t:artifact', controller='either')
    untap = dict(RESULT, event='untap', subject=ref('device'), result_id='trigger')
    effect = dict(RESULT, event=DESTROY, subject=ref('trigger'))
    action = dict(
        TRIGGER,
        triggers=doc.model_dump(by_alias=True)['abilities'][0]['triggers'],
        targets=[target],
        effects=[untap, effect],
    )
    line = 'Whenever a player taps a land for mana, untap target artifact. Destroy it.'
    g = deck(
        (card('Storm', 'Enchantment', line), packet(action)),
        (card('Rock', 'Artifact'), packet()),
        (card('Field', 'Land', ADD), packet(dict(ACTIVATE, effects=[MANA]))),
        watcher(LEAVE, origin='battlefield'),
    )
    assert g.gaps
    assert not g.select(Selector(0, DESTROY))
