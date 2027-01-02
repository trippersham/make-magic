"""CR 122.5. A printed move needs both changes under the same activation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_move
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.benchmark_continuity import participant_uses
from pipeline.transforms.strategy.casting_payments import Unit
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_recovery import SCALES
from pipeline.transforms.strategy.tests.test_life_exchange import listener, modifier
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_pending_replacement import OBJECTS, PLAYERS
from pipeline.transforms.strategy.tests.test_restrictions import LIMIT, TIMING
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, activate, reject

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical operation contract')
TAKE, PUT = 'counter-removed', 'counter-placed'
KIND = '+1/+1'
RACK = 'Move a +1/+1 counter from this artifact onto target creature.'
FLUX = 'Move a +1/+1 counter from this creature onto target creature.'
TWO = 'Move a +1/+1 counter from target creature onto a second target creature.'
RULE = {
    'kind': 'move-counter',
    'clause': RACK,
    'donor': 'self',
    'recipient': 'recipient',
    'counter_kind': KIND,
    'quantity': 1,
}
TARGET = named('recipient', targeting=True)
SOURCE = card('Weapon Rack', 'Artifact', '{T}: ' + RACK + ' ' + TIMING)


def rack(rule=RULE, slot=TARGET):
    return dict(
        activate(dict(BASE, events=[TAP]), effect(operation=rule)),
        participants=[slot],
        conditions=[TIMING],
        requires=[LIMIT],
    )


def test_move_has_one_owner_and_no_independent_producers():
    (example,) = provision_move.CounterMove.model_json_schema()['examples']
    assert example == RULE
    graph = deck((SOURCE, accept(rack(example))))
    assert not graph.gaps
    (bound,) = graph.provisions
    assert bound.rule.model_dump() == RULE and bound.edge.output is None
    assert ('provision/recipient', 'recipient') in participant_uses(bound.edge.printed_result)
    assert not any(p.event in (TAKE, PUT) for _, p in graph.supplies)
    reject(rack(dict(RULE, counter_kind='misspelled')))
    for quantity in (0, 2, True, None):
        reject(rack(dict(RULE, quantity=quantity)))
    for action in (
        rack(dict(RULE, counter_kind='charge')),
        rack(dict(RULE, donor='absent')),
        rack(dict(RULE, recipient='self')),
        rack(dict(RULE, clause=FLUX)),
        rack(slot=dict(TARGET, count={'kind': 'up-to', 'amount': 1})),
        rack(slot=named(eligible={'kind': 'player', 'player': 'either', 'guards': []}, name='recipient')),
    ):
        bad = deck((SOURCE, packet(action)))
        assert bad.gaps and not bad.provisions
    repeated = deck((SOURCE, packet(dict(rack(), effects=rack()['effects'] * 2))))
    assert repeated.gaps and len(repeated.provisions) == 1


def solemnity():
    player = trigger(PUT, actor='either', subject='player')['match']
    obj = trigger(PUT, actor='either', fragment='(t:artifact or t:creature or t:enchantment or t:land)')['match']
    return card('Solemnity', 'Enchantment', PLAYERS + '\n' + OBJECTS), packet(
        modifier(1, PLAYERS, player), modifier(2, OBJECTS, obj)
    )


@pytest.fixture
def graph():
    flux = card('Simic Fluxmage', 'Creature — Merfolk Wizard', '{1}{U}, {T}: ' + FLUX)
    ability = activate(dict(BASE, mana='{1}{U}', events=[TAP]), effect(operation=dict(RULE, clause=FLUX)))
    pair = card('Daghatar the Adamant', 'Legendary Creature — Human Warrior', '{1}{B/G}{B/G}: ' + TWO)
    transfer = activate(dict(BASE, mana='{1}{B/G}{B/G}'), effect(operation=dict(RULE, clause=TWO, donor='donor')))
    choices = [named('donor', targeting=True), dict(TARGET, distinct_from=['donor'])]
    # Isolate the reverse veto, independently of the placement prohibition.
    ban = "Counters can't be removed from permanents."
    stop = modifier(1, ban, trigger(TAKE, actor='either')['match'])
    growth = 'Whenever one or more +1/+1 counters are put on a creature you control, you gain 1 life.'
    placed = trigger(PUT, fragment='t:creature', guards=[guard('event.counter_kind == "+1/+1"')])
    graph = deck(
        (SOURCE, packet(rack())),
        (flux, packet(dict(ability, participants=[TARGET]))),
        (pair, packet(dict(transfer, participants=choices))),
        listener(
            card('Removal observer', 'Enchantment', 'Whenever a counter is removed from a permanent, draw a card.'),
            trigger(TAKE, actor='either'),
            effect(DRAW),
        ),
        listener(
            card('Growth observer', 'Enchantment', growth),
            placed,
            effect(event='lifegain', subject=ref('you'), quantity=1),
        ),
        solemnity(),
        (card('Removal prohibition', 'Enchantment', ban), packet(stop)),
        (SCALES, packet(modifier(1, SCALES['oracle_text'], placed['match'], 'adjust', delta=1))),
    )
    # The compiler defers Daghatar's distinct_from check to the joint assignment.
    assert [(gap.position, gap.lines) for gap in graph.gaps] == [(2, (1,))]
    return graph


def member(graph, index, **facts):
    return Member(
        str(index), 'object', index, 'you', 'you', 'battlefield', False, resolution=dict(graph.cards[index], **facts)
    )


def move(graph, position=0, *, count=1, kind=KIND, donor=None, recipient=None, fee=None, main=True, mods=()):
    bound = graph.provisions[position]
    edge = bound.edge
    who = edge.object_id
    donor = donor or member(graph, 1 if position == 2 else position, counters={kind: count})
    selected = {'recipient': (recipient or member(graph, 2),)}
    payments = []
    if position == 2:
        selected['donor'] = (donor,)
    else:
        (tap,) = (p for p in graph.payment_components if p.position == position)
        facts = {
            'object': who,
            'actor': 'you',
            'activation_id': 'use',
            'origin': 'battlefield',
            'tapped': False,
            'object_controller': 'you',
        }
        payments.append(
            Observation('became-tapped', facts | (fee or {}), {who: graph.cards[position]}, producer_key=tap.key)
        )
    window = RestrictionFacts(
        edge.source_id, who, controller='you', priority='you', main_phase=main, turn_player='you', empty_stack=True
    )
    spend: tuple[tuple[Unit, ...], ...] = ((), ('C', 'U'), ('C', 'G', 'B'))
    return provision_move.resolve(
        bound,
        graph,
        selected,
        holder=donor if position != 2 else None,
        stack_identity='use',
        modifiers=mods,
        payments=payments,
        units=spend[position],
        window=window,
    )


def hears(graph, result):
    (removed,) = graph.select(Selector(3, 'draw-a-card'))
    (placed,) = graph.select(Selector(4, 'lifegain'))
    return graph.matches_outcome(removed, result), graph.matches_outcome(placed, result)


@pytest.mark.parametrize('position', [0, 1, 2])
def test_both_changes_share_one_proof_and_veto(graph, position):
    players, objects, removal, _ = graph.modifiers
    for mods in ((), (objects,), (removal,), (players,)):
        result = move(graph, position, mods=mods, count=3)
        ok = objects not in mods and removal not in mods
        assert result.permitted is ok and hears(graph, result) == (ok, ok)
        if not ok:
            assert not result.consequences and result.applied == tuple(ban.key for ban in mods)
            continue
        take, put = result.consequences
        assert [(e.event, e.facts['object']) for e in (take, put)] == [(TAKE, '0' if not position else '1'), (PUT, '2')]
        for change in take, put:
            assert (
                change.completed
                and change.cause == result.producer.source_id
                and change.producer_key == result.producer.key
            )
            assert change.facts['amount'] == 1 and change.facts['counter_kind'] == KIND
            assert change.facts['activation_id'] == 'use' and change.facts['source'] == str(position)
        assert take.facts['counter_count'] == 3 and 'counter_count' not in put.facts


def test_replacement_changes_only_the_placement_after_joint_permission(graph):
    _, ban, _, boost = graph.modifiers
    result = move(graph, mods=[boost])
    assert result.applied == (boost.key,) and hears(graph, result) == (True, True)
    assert [c.facts['amount'] for c in result.consequences] == [1, 2]
    assert hears(graph, replace(result, applied=())) == (False, False)
    assert hears(graph, replace(result, modifiers=())) == (False, False)
    for mods in ([boost, ban], [ban, boost]):
        barred = move(graph, mods=mods)
        assert barred.permitted is False and barred.applied == (ban.key,) and not barred.consequences
    other = replace(member(graph, 2), controller='opponent')
    assert hears(graph, move(graph, recipient=other, mods=[boost])) == (True, False)


def test_one_donor_at_resolution_and_one_paid_use(graph):
    for changed, expected in [
        ({'count': 0}, False),
        ({'count': None}, None),
        ({'count': True}, None),
        ({'kind': 'charge'}, None),
        ({'donor': member(graph, 1, counters={KIND: 1})}, False),
        ({'donor': replace(member(graph, 0), facts={'counter_kind': KIND, 'counter_count': 2})}, None),
        ({'recipient': member(graph, 2, zone='graveyard')}, False),
        ({'recipient': member(graph, 2, type_line='Land')}, False),
        ({'recipient': replace(member(graph, 2), resolution=None)}, None),
        ({'recipient': member(graph, 2, counters={KIND: 7}), 'count': 0}, False),
        ({'donor': member(graph, 0, counters={KIND: 2}, counter_kind=KIND, counter_count=0)}, None),
        ({'donor': member(graph, 0, counters={KIND: 2}, stack_identity='another')}, False),
        ({'donor': member(graph, 0, counter_kind=KIND, counter_count=3)}, None),
        ({'donor': member(graph, 0, counters={KIND: 2}, oracle_id='another')}, False),
        ({'donor': member(graph, 0, counters={KIND: 2}, zone='exile')}, False),
        ({'main': False}, False),
        ({'main': None}, None),
        ({'fee': {'activation_id': 'other'}}, False),
        ({'fee': {'object': '1'}}, False),
        ({'fee': {'source': '1'}}, False),
        ({'recipient': member(graph, 2, stack_identity='other')}, False),
        ({'donor': member(graph, 0, counters={KIND: 1}, source='1')}, False),
        (
            {'donor': replace(member(graph, 0, counters={KIND: 1}), facts={'counter_kind': KIND, 'counter_count': 0})},
            None,
        ),
        ({'fee': {'tapped': True}}, False),
        ({'count': None, 'mods': [graph.modifiers[1]]}, False),
    ]:
        result = move(graph, **changed)
        assert result.permitted is expected and not result.consequences, changed
        assert hears(graph, result) == (expected, expected)
    assert move(graph, 1, recipient=member(graph, 1)).permitted is False
    assert move(graph, 2, recipient=member(graph, 1)).permitted is False
    assert hears(graph, move(graph, donor=member(graph, 0, counters={KIND: 2, 'charge': 0}, stack_identity='use'))) == (
        True,
        True,
    )


def test_replay_rejects_a_detached_or_altered_half(graph):
    result = move(graph)
    take, put = result.consequences
    for changes in (
        (take,),
        (put,),
        (put, take),
        (take, replace(put, completed=False)),
        (replace(take, producer_key=graph.provisions[1].edge.key), put),
        (take, replace(put, facts=put.facts | {'amount': True})),
        (take, replace(put, facts=put.facts | {'source': '1'})),
    ):
        assert hears(graph, replace(result, consequences=changes)) == (False, False)
    assert hears(graph, replace(result, actor='opponent')) == (False, False)
    assert hears(graph, replace(result, stack_identity='other')) == (False, False)
    assert hears(replace(graph, payments=()), result) == (None, None)
    with pytest.raises(ValueError, match='this graph'):
        move(graph, mods=[replace(graph.modifiers[1])])
    assert hears(graph, result) == (True, True)
    # A modified receipt must not edit the input to its own replay.
    take.objects['0']['counters'][KIND] = 2
    assert hears(graph, result) == (False, False)


def test_price_survives_a_prohibited_placement():
    from pipeline.transforms.strategy.casting_payments import assess_activation

    source = card(
        'Spike Feeder',
        'Creature — Spike',
        '{2}, Remove a +1/+1 counter from this creature: Put a +1/+1 counter on target creature.',
    )
    charge = {'event': TAKE, 'subject': ref('self'), 'quantity': 1, 'counter_kind': KIND}
    reward = effect(event=PUT, subject=ref('recipient'), quantity=1, counter_kind=KIND, placer=None, optional=False)
    action = dict(activate(dict(BASE, mana='{2}', events=[charge]), reward), participants=[TARGET])
    graph = deck((source, packet(action)), solemnity())
    assert not graph.gaps and not graph.provisions
    (price,) = graph.payment_components
    (put,) = graph.select(Selector(0, PUT))
    facts = {
        'object': '0',
        'source': '0',
        'actor': 'you',
        'object_controller': 'you',
        'origin': 'battlefield',
        'activation_id': 'use',
        'counter_kind': KIND,
        'amount': 1,
        'counter_count': 1,
    }
    cards = {'0': source}
    debit = Observation(TAKE, facts, cards, producer_key=price.key)
    proof = ParticipantEvidence(put, {'recipient': (member(graph, 0),)}, {}, 'you')
    credit = Observation(PUT, facts, cards, cards, participants=proof)
    assert graph.replace_pending(put, credit, ()).observed
    assert graph.replace_pending(put, credit, graph.modifiers).status == 'prohibited'
    use = Observation(
        'ability-activated', {'activation_id': 'use', 'actor': 'you', 'object': '0'}, {}, action=put.source_id
    )
    window = RestrictionFacts(put.source_id, '0', controller='you', priority='you')
    assert (
        assess_activation(graph, put, use, ('C', 'C'), window=window, payments=[debit], modifiers=graph.modifiers)
        is True
    )
    assert graph.replace_pending(price, debit, graph.modifiers).observed


def test_unselected_or_barred_placement_leaves_independent_removal():
    text = (
        'Whenever this creature attacks, remove a -1/-1 counter from target creature you control '
        'and put a -1/-1 counter on up to one target creature defending player controls.'
    )
    own = named('own', targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='battlefield', controller='you'))
    their = named(
        'their',
        targeting=True,
        count={'kind': 'up-to', 'amount': 1},
        eligible=dict(
            OBJ, fragment='t:creature', zone='battlefield', guards=[guard('event.controlled_by_defending_player')]
        ),
    )
    effects = [
        effect(event=event, subject=ref(slot), counter_kind='-1/-1', quantity=1, placer=None, optional=False)
        for event, slot in ((TAKE, 'own'), (PUT, 'their'))
    ]
    action = dict(
        ACTION,
        kind='triggered',
        participants=[own, their],
        triggers=[trigger('creature-attacks', subject='self')],
        created_by=None,
        missing_trigger=None,
        effects=effects,
    )
    graph = deck(
        (card('Decimator Beetle', 'Creature — Insect', text), packet(action)),
        (card('Spike Feeder', 'Creature — Spike'), packet()),
        solemnity(),
    )
    assert not graph.gaps and not graph.provisions
    cards = {str(i): graph.cards[i] for i in (0, 1)}
    attack = Observation(
        'creature-attacks',
        {
            'object': '0',
            'actor': 'you',
            'attack_target': 'opponent',
            'attack_target_kind': 'player',
            'object_controller': 'you',
            'declared': True,
        },
        cards,
    )
    peer = replace(
        member(graph, 1), controller='opponent', owner='opponent', facts={'controlled_by_defending_player': True}
    )
    for choice in ((peer,), ()):
        assignments = {'own': (member(graph, 0),), 'their': choice}
        for i, event in enumerate((TAKE, PUT)):
            (edge,) = graph.select(Selector(0, event))
            side = 'opponent' if i else 'you'
            facts = {
                'object': str(i),
                'source': '0',
                'actor': side,
                'object_controller': side,
                'origin': 'battlefield',
                'controlled_by_defending_player': bool(i),
                'amount': 1,
                'counter_kind': '-1/-1',
                'counter_count': 1,
                'stack_identity': 'trigger',
            }
            proposal = Observation(
                event,
                facts,
                cards,
                cards,
                trigger=attack,
                participants=ParticipantEvidence(edge, assignments, {}, 'you'),
            )
            assert graph.participants(edge, assignments, actor='you', context=proposal.context()).possible is True
            plain = graph.replace_pending(edge, proposal, ())
            blocked = graph.replace_pending(edge, proposal, graph.modifiers)
            assert bool(plain.observed) is (event == TAKE or bool(choice))
            assert bool(blocked.observed) is (event == TAKE)
            if event == PUT and choice:
                assert blocked.status == 'prohibited'


@pytest.mark.parametrize('tags', [{}, {'cast_id': 'cast'}])
def test_optional_sibling_is_independent_of_a_barred_spell_move(tags):
    """Synthetic sibling isolates a resolution choice on the same cast."""
    rule = dict(RULE, clause=TWO, donor='donor')
    action = spell([named('donor', targeting=True), TARGET], effect(operation=rule))
    action['effects'].append(effect(DRAW, optional=True, conditions=['You may draw a card.']))
    graph = deck(
        (card('Transfer', 'Instant', TWO + ' You may draw a card.'), packet(action)),
        (card('Spike Feeder', 'Creature — Spike'), packet()),
        (card('Simic Fluxmage', 'Creature — Merfolk Wizard'), packet()),
        solemnity(),
    )
    assert not graph.gaps
    (bound,) = graph.provisions
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert draw.optional and draw.source_id == bound.edge.source_id
    selections = {'donor': (member(graph, 1, counters={KIND: 1}, **tags),), 'recipient': (member(graph, 2),)}
    for mods in ((), graph.modifiers):
        result = provision_move.resolve(bound, graph, selections, stack_identity='cast', modifiers=mods)
        assert result.permitted is (not mods)
        assert [e.facts['cast_id'] for e in result.consequences] == ([] if mods else ['cast', 'cast'])
        pending = Observation('draw-a-card', {'object': 'you', 'actor': 'you', 'amount': 1, 'cast_id': 'cast'}, {})
        assert graph.replace_pending(draw, pending, mods).observed


@pytest.mark.parametrize('alias', [{'line': 1}, {'operation': dict(RULE, clause=RACK[:-1])}])
def test_move_citation_cannot_supply_a_second_operation(alias):
    action = rack()
    action['effects'].append(dict(action['effects'][0], **alias))
    graph = deck((SOURCE, accept(action)))
    assert graph.gaps and len(graph.provisions) == 1
    assert graph.provisions[0].rule.model_dump() == RULE


@pytest.mark.parametrize('event, endpoint', [(TAKE, 'self'), (PUT, 'recipient')])
@pytest.mark.parametrize('first', [True, False])
def test_single_move_rejects_an_uncited_independent_half(event, endpoint, first):
    action = rack()
    extra = effect(event=event, subject=ref(endpoint), quantity=1, counter_kind=KIND, placer=None, optional=False)
    action['effects'].insert(0 if first else 1, extra)
    graph = deck((SOURCE, accept(action)), (card('Grizzly Bears', 'Creature — Bear'), packet()), solemnity())
    assert not graph.select(Selector(0, event))
    assert graph.gaps and len(graph.provisions) == 1
    recipient = member(graph, 1)
    assert move(graph, recipient=recipient).permitted is True
    blocked = move(graph, recipient=recipient, mods=graph.modifiers)
    assert blocked.permitted is False and not blocked.consequences


def test_different_counter_kind_survives_a_move():
    # A different counter kind on the same bearer is a separate instruction.
    source = dict(SOURCE, oracle_text='{T}: ' + RACK + ' Remove a charge counter from this artifact. ' + TIMING)
    action = rack()
    action['effects'].append(
        effect(event=TAKE, subject=ref('self'), quantity=1, counter_kind='charge', placer=None, optional=False)
    )
    graph = deck((source, accept(action)))
    assert not graph.gaps and len(graph.provisions) == 1
    (independent,) = graph.select(Selector(0, TAKE))
    assert independent.counter_kind == 'charge'


@pytest.mark.parametrize('position', [0, 1, 2])
def test_tagged_donor_stock_matches_the_paid_activation(graph, position):
    donor = member(graph, min(position, 1), counters={KIND: 1}, activation_id='use')
    good = move(graph, position, donor=donor)
    assert good.permitted is True and hears(graph, good) == (True, True)
    assert donor.resolution is not None
    for changed in (
        replace(donor, facts={'activation_id': 'other'}),
        replace(donor, resolution=dict(donor.resolution, activation_id='other')),
    ):
        denied = move(graph, position, donor=changed)
        assert denied.permitted is False and not denied.consequences


def test_activated_move_cannot_borrow_a_cast_recipient(graph):
    recipient = member(graph, 2, cast_id='other')
    result = move(graph, recipient=recipient)
    assert result.permitted is False and not result.consequences
