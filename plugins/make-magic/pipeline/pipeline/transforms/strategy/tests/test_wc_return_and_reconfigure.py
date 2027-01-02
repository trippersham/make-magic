"""Check the source of a departure replacement and the pair in an attachment instruction."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE as COST
from pipeline.transforms.strategy.tests.test_cost_events import TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate, sacrifice

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct graph')
RETURN = 'recursion-from-graveyard'
SACRIFICE = 'permanent-sacrificed'
ATTACH = 'permanent-attached'


def target(name, fragment):
    return named(name, targeting=True, eligible=dict(OBJ, fragment=fragment, zone='battlefield', controller='either'))


@pytest.fixture
def moves():
    zombie = card(
        'Dregscape Zombie',
        'Creature — Zombie',
        'Unearth {B} ({B}: Return this card from your graveyard to the battlefield. It gains haste. '
        'Exile it at the beginning of the next end step or if it would leave the battlefield. '
        'Unearth only as a sorcery.)',
    )
    keyword = dict(BASE, keyword=KeywordUse(name='unearth', clause='Unearth {B}').model_dump(exclude_none=True))
    seer = card(
        'Viscera Seer',
        'Creature — Vampire Wizard',
        'Sacrifice a creature: Scry 1. (Look at the top card of your library. You may put that card on the bottom.)',
    )
    scry = activate(dict(COST, events=[sacrifice()]), effect(event='scry', subject=ref('you'), quantity=1))
    listener = dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None)
    prophecy = card(
        'Dark Prophecy', 'Enchantment', 'Whenever a creature you control dies, you draw a card and you lose 1 life.'
    )
    dies = trigger('permanent-dies', fragment='t:creature', origin='battlefield')
    loss = effect(event='life-loss-drain', subject=ref('you'), quantity=1)
    beetle = card(
        'Mortician Beetle',
        'Creature — Insect',
        'Whenever a player sacrifices a creature, you may put a +1/+1 counter on this creature.',
    )
    sacrificed = trigger(SACRIFICE, actor='either', fragment='t:creature', origin='battlefield')
    counter = effect(
        event='counter-placed',
        subject=ref('self'),
        counter_kind='+1/+1',
        quantity=1,
        placer=None,
        optional=True,
        conditions=['you may put a +1/+1 counter on this creature.'],
    )
    bounce = spell([target('creature', 't:creature')], effect(event='permanent-returned', subject=ref('creature')))
    whisper = card(
        'Whisper, Blood Liturgist',
        'Legendary Creature — Human Cleric',
        '{T}, Sacrifice two creatures: Return target creature card from your graveyard to the battlefield.',
    )
    own = dict(
        OBJ,
        controller='either',
        zone='graveyard',
        token=False,
        fragment='t:creature',
        guards=[authored_guard('event.object_owner == event.actor')],
    )
    revive = activate(
        dict(COST, events=[TAP, sacrifice(quantity=2)]),
        effect(event=RETURN, subject=ref('chosen'), destination='battlefield', entry_controller='you', tapped=None),
    )
    revive['participants'] = [named('chosen', targeting=True, eligible=own)]
    g = deck(
        (zombie, packet(keywords=[keyword])),
        (seer, packet(scry)),
        (prophecy, packet(dict(listener, triggers=[dies], effects=[effect(DRAW), loss]))),
        (beetle, packet(dict(listener, triggers=[sacrificed], effects=[counter]))),
        (card('Unsummon', 'Instant', "Return target creature to its owner's hand."), packet(bounce)),
        (whisper, packet(revive)),
    )
    assert not g.gaps
    return g


def edge(graph, position, event):
    (result,) = graph.select(Selector(position, event))
    return result


def entry(graph, **changes):
    proposal = Observation(
        RETURN,
        {
            'actor': 'you',
            'object': '0',
            'origin': 'graveyard',
            'destination': 'battlefield',
            'object_controller': 'you',
            'activation_id': 'raise',
        }
        | changes,
        {'0': graph.cards[0]},
    )
    return graph.replace_pending(edge(graph, 0, RETURN), proposal, ())


def leave(graph, returned, identity='0', *, position=1, event=SACRIFICE, destination='graveyard', **changes):
    facts = {
        'actor': 'you',
        'object': identity,
        'origin': 'battlefield',
        'destination': destination,
        'object_controller': 'you',
        'object_owner': 'you',
        'destination_player': 'you',
        'token': False,
    }
    pending = Observation(event, facts | changes, {identity: graph.cards[0]})
    return graph.replace_pending(edge(graph, position, event), pending, (), returned=returned)


def test_unearth_changes_the_move_without_erasing_the_sacrifice(moves):
    death = edge(moves, 2, 'draw-a-card')
    sacrifice_listener = edge(moves, 3, 'counter-placed')
    returned = entry(moves)
    assert returned.observed and returned.observed.completed
    for identity, dies in [('0', False), ('another', True), ('0', False)]:
        out = leave(moves, returned, identity)
        assert out.permitted and out.observed and out.observed.completed
        assert out.proposed.facts['destination'] == 'graveyard'
        assert out.observed.facts['object'] == identity
        assert out.observed.producer_key == edge(moves, 1, SACRIFICE).key
        assert moves.matches_outcome(death, out) is dies
        assert moves.matches_outcome(sacrifice_listener, out) is True
        if dies:
            assert out.status == 'unchanged'
        else:
            assert out.applied == (edge(moves, 0, RETURN).key,)
            assert out.status == 'substituted' and out.observed.event == 'card-exiled'
            assert out.observed.facts['destination'] == 'exile' and 'destination_player' not in out.observed.facts
    assert moves.matches_outcome(death, leave(moves, None)) is True


def test_unearth_replacement_stays_with_the_returned_incarnation(moves):
    death = edge(moves, 2, 'draw-a-card')
    returned = entry(moves, incarnation='raised')
    for label, status, dies in (
        ('raised', 'substituted', False),
        ('blinked', 'unchanged', True),
        (None, 'unknown', None),
        ('raised', 'substituted', False),
    ):
        result = leave(moves, returned, incarnation=label)
        assert result.status == status
        assert moves.matches_outcome(death, result) is dies
    assert leave(moves, returned).permitted is None
    assert leave(moves, entry(moves), incarnation='blinked').permitted is None


def test_unearth_requires_a_completed_return_from_this_graph(moves):
    receipt = entry(moves)
    death = edge(moves, 2, 'draw-a-card')
    assert receipt.observed
    assert leave(moves, receipt).status == 'substituted'
    missing = entry(moves, object_controller=None)
    assert missing.permitted is None
    unknown = leave(moves, missing)
    assert unknown.status == 'unknown' and moves.matches_outcome(death, unknown) is None
    invalid = entry(moves, object_controller='opponent')
    assert invalid.permitted is False and leave(moves, invalid).permitted is False
    without_entry = replace(moves, abilities=tuple(a for a in moves.abilities if a is not receipt.producer))
    assert leave(without_entry, receipt).status == 'unknown'
    haste = edge(moves, 0, 'ability-granted')
    gift = moves.replace_pending(
        haste, Observation('ability-granted', {'actor': 'you', 'object': '0', 'granted_keyword': 'haste'}, {}), ()
    )
    assert gift.observed and leave(moves, gift).permitted is False
    assert leave(moves, receipt).status == 'substituted'


def test_one_unearth_return_cannot_change_a_whole_group_payment(moves):
    # One observed destination cannot attest both the exile and the other sacrifice.
    fee = edge(moves, 5, SACRIFICE)
    returned = entry(moves)
    for a, b, status in [('0', '1', 'unknown'), ('1', '0', 'unknown'), ('1', '3', 'unchanged')]:
        facts = {
            'actor': 'you',
            'object': a,
            'second': b,
            'object_controller': 'you',
            'second_controller': 'you',
            'origin': 'battlefield',
            'destination': 'graveyard',
        }
        move = Observation(SACRIFICE, facts, {obj: moves.cards[int(obj)] for obj in (a, b)})
        assert moves.replace_pending(fee, move, ()).status == 'unchanged'
        assert moves.replace_pending(fee, move, (), returned=returned).status == status


def test_unearth_replaces_a_bounce_and_preserves_the_direct_exile(moves):
    returned = entry(moves)
    bounce = leave(moves, returned, position=4, event='permanent-returned', destination='hand')
    assert bounce.status == 'substituted' and bounce.observed and bounce.observed.event == 'card-exiled'
    exile = edge(moves, 0, 'card-exiled')
    assert exile.kind == 'delayed'
    pending = Observation(
        'card-exiled',
        {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'destination': 'exile'},
        {'0': moves.cards[0]},
    )
    out = moves.replace_pending(exile, pending, (), returned=returned)
    assert out.status == 'unchanged' and out.observed and not out.applied


def test_beatrix_checks_lion_sash_at_resolution():
    offer = 'you may attach any number of Equipment you control to target creature you control.'
    beatrix = card(
        'Beatrix, Loyal General',
        'Legendary Creature — Human Soldier',
        "Vigilance (Attacking doesn't cause this creature to tap.)\nAt the beginning of combat on your turn, " + offer,
    )
    body = named(
        'body', targeting=True, eligible=dict(OBJ, controller='you', zone='battlefield', fragment='t:creature')
    )
    items = named(
        'gear',
        count={'kind': 'any'},
        eligible=dict(OBJ, controller='you', zone='battlefield', snapshot='resolution', fragment='t:equipment'),
    )
    attach = effect(event=ATTACH, source=ref('gear'), recipient=ref('body'), optional=True, conditions=[offer])
    action = dict(
        ACTION,
        line=2,
        kind='triggered',
        triggers=[{'step': 'beginning-of-combat', 'player': 'you'}],
        participants=[body, items],
        created_by=None,
        missing_trigger=None,
        effects=[attach],
    )
    vigilance = dict(BASE, keyword={'name': 'vigilance', 'clause': 'Vigilance'})
    sash = card(
        'Lion Sash',
        'Artifact Creature — Equipment Cat',
        '{W}: Exile target card from a graveyard. If it was a permanent card, put a +1/+1 counter on this permanent.\n'
        'Equipped creature gets +1/+1 for each +1/+1 counter on this Equipment.\n'
        'Reconfigure {2} ({2}: Attach to target creature you control; or unattach from a creature. '
        "Reconfigure only as a sorcery. While attached, this isn't a creature.)",
        keywords=['Reconfigure'],
    )
    sash['oracle_id'] = '50330e48-db74-4c5f-a0bc-f9a8607e8f31'
    gauntlet = card(
        'Leech Gauntlet',
        'Artifact Creature — Equipment Leech',
        'Lifelink\nEquipped creature has lifelink.\n'
        'Reconfigure {4} ({4}: Attach to target creature you control; or unattach from a creature. '
        "Reconfigure only as a sorcery. While attached, this isn't a creature.)",
        keywords=['Lifelink', 'Reconfigure'],
    )
    gauntlet['oracle_id'] = '1aaddaeb-baab-42b6-a442-d97339da54db'
    graph = deck(
        (beatrix, packet(action, keywords=[vigilance])),
        (sash, packet()),
        (card('Grizzly Bears', 'Creature — Bear'), packet()),
        (gauntlet, packet()),
    )
    result = edge(graph, 0, ATTACH)
    faces = {'gear': graph.cards[1], 'body': graph.cards[2]}

    def move(current, *, position: int | None = 1, local=None):
        images = dict(faces, gear=current)
        gear = Member('gear', 'object', position, 'you', 'you', 'battlefield', False, resolution=local)
        body = Member('body', 'object', 2, 'you', 'you', 'battlefield', False, resolution=faces['body'])
        proof = ParticipantEvidence(result, {'gear': (gear,), 'body': (body,)}, {}, 'you')
        facts = {
            'actor': 'you',
            'object': 'body',
            'attachment': 'gear',
            'origin': 'battlefield',
            'attachment_controller': 'you',
        }
        pending = Observation(ATTACH, facts, faces, images, participants=proof)
        return graph.replace_pending(result, pending, ())

    active = faces['gear']
    unknown = {k: v for k, v in active.items() if k != 'keywords'}
    absent_id = {k: v for k, v in active.items() if k != 'oracle_id'}
    lost = dict(active, keywords=[])
    for current, expected in ((active, True), (lost, False), (unknown, None), (absent_id, None), (active, True)):
        out = move(current)
        assert out.permitted is expected
        assert bool(out.observed) is (expected is True)
    assert move(lost, local=active).permitted is False
    assert move(active, local=lost).permitted is False
    assert move(active, position=3).permitted is False
    assert move(active, position=None).permitted is None
    assert move(active).permitted is True


@pytest.mark.parametrize('color,allowed', [('U', False), ('R', True)])
def test_ongoing_equipment_requires_legal_target_of_moving_spell(color, allowed):
    gear = card(
        'Sword',
        'Artifact — Equipment',
        'Equip legendary creature {2}\nWhenever equipped creature becomes tapped, draw a card.',
        colors=[],
    )
    equip = dict(BASE, keyword={'name': 'equip', 'clause': 'Equip legendary creature {2}'})
    attached = authored_guard('event.attached_to == event.object')
    tapped = trigger('became-tapped', actor='either', fragment='t:creature', guards=[attached])
    listen = dict(
        ACTION,
        kind='triggered',
        line=2,
        participants=[],
        created_by=None,
        missing_trigger=None,
        triggers=[tapped],
        effects=[effect(DRAW)],
    )
    body = card('Body', 'Creature', 'Protection from blue\n{T}: Draw a card.')
    protection = dict(BASE, keyword={'name': 'protection', 'clause': 'Protection from blue'})
    draw = dict(activate(dict(COST, events=[TAP])), line=2)
    mover = card('Move', 'Instant', 'Attach an Equipment you control to target creature you control.', colors=[color])
    item = named('item', eligible=dict(OBJ, zone='battlefield', controller='you', fragment='t:equipment'))
    creature = named(
        'body', targeting=True, eligible=dict(OBJ, zone='battlefield', controller='you', fragment='t:creature')
    )
    move = spell([item, creature], effect(event=ATTACH, source=ref('item'), recipient=ref('body')))
    graph = deck(
        (gear, packet(listen, keywords=[equip])), (body, packet(draw, keywords=[protection])), (mover, packet(move))
    )
    assert not graph.gaps
    result = graph.traverse()
    assert not result.unresolved
    assert [(p.event, p.position, p.target.position) for p in result.paths] == (
        [('became-tapped', 1, 0)] if allowed else []
    )
