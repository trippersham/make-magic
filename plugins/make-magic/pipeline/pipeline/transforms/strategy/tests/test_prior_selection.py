"""A prior Event can support a target restriction without proving that object's history."""

import pytest

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    CREATURE,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_evidence import selector_guard
from pipeline.transforms.strategy.token_rules import Cost

DAMAGE = 'that was dealt damage this turn'
MILLED = 'that was milled this turn'
RETURN = 'recursion-from-graveyard'
CONTROL = 'under your control'
STATS = 'power-toughness-changed'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def requirement(clause, event, fragment, origin=None):
    port = {'event': event, 'actor': 'either', 'subject': 'any', 'fragment': fragment, 'origin': origin, 'token': None}
    return {'endpoint': port, 'window': 'this-turn', 'clause': clause}


def destroy() -> dict:
    target = dict(CREATURE, guards=[selector_guard('event.damaged_this_turn')])
    prior = requirement(DAMAGE, 'damage-dealt', 't:creature')
    remove = dict(RESULT, event='permanent-destroyed', subject=ref('body'), conditions=[DAMAGE], requires=[prior])
    return dict(SPELL, targets=[target], moves_library=True, effects=[remove, dict(DRAW, line=2)])


def restore(noun: str) -> tuple[str, dict]:
    fragment = 't:' + noun
    target = dict(CREATURE, zone='graveyard', fragment=fragment, guards=[selector_guard('event.milled_this_turn')])
    prior = requirement(MILLED, 'card-milled', fragment, 'library')
    move: dict = dict(
        RESULT, event=RETURN, subject=ref('body'), conditions=[CONTROL], destination='battlefield', tapped=None
    )
    text = f'{{T}}: Put target {noun} card in a graveyard {MILLED} onto the battlefield'
    effects = [move]
    if noun == 'land':
        text += f' tapped {CONTROL}.'
        move['tapped'] = True
    else:
        text += f" {CONTROL}. It's a green Mutant with base power and toughness 3/3."
        move['result_id'] = 'entrant'
        effects.extend(
            [
                dict(RESULT, event='type-granted', subject=ref('entrant'), granted_type='Mutant'),
                dict(RESULT, event=STATS, subject=ref('entrant'), conditions=['base power and toughness 3/3']),
            ]
        )
    return text, dict(
        ACT, cost=Cost(tap=True).model_dump(), targets=[target], requires=[prior], conditions=[MILLED], effects=effects
    )


def check_history(port, fact, kind):
    """The same participant must satisfy the selector and the positive historical fact."""
    assert port.guards == [Guard(condition=f'event.{fact}')]
    facts = {'object': 'chosen', 'actor': 'you', 'origin': port.origin, 'destination': port.destination}
    for flag in (None, False, True):
        objects = {'chosen': {'type_line': kind}, 'other': {'type_line': 'Instant'}}
        event = Observation(port.event, {**facts, fact: flag} if flag is not None else facts.copy(), objects)
        assert event.check(port, holder=None, producer=True) is flag
        event.facts['object'] = 'other'
        assert event.check(port, holder=None, producer=True) is False


@pytest.mark.parametrize('named', [True, False])
def test_destruction_and_its_consequences_keep_the_selected_victim(named):
    source = card('Removal', 'Instant', f'Destroy target creature {DAMAGE}.\nDraw a card.')
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('body'), amount=1)
    dealer = card('Ping', 'Instant', 'Ping deals 1 damage to target creature.')
    shroud = dict(BASE, keyword={'name': 'shroud', 'clause': 'Shroud', 'value': None, 'mana': None, 'land_type': None})
    action = destroy()
    if named:
        from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named as declaration

        obj = dict(
            OBJ,
            zone='battlefield',
            fragment='t:creature',
            controller='either',
            guards=[selector_guard('event.damaged_this_turn')],
        )
        action['targets'] = [declaration('body', targeting=True, eligible=obj)]
    view = deck(
        (source, packet(action)),
        (dealer, packet(dict(SPELL, targets=[CREATURE], effects=[hit]))),
        watcher('permanent-dies', actor='either'),
        (card('Victim', 'Creature'), packet()),
        (card('Protected', 'Creature', 'Shroud'), packet(keywords=[shroud])),
    )
    (target,) = view.select(Selector(0, 'became-target'))
    (draw,) = view.select(Selector(0, 'draw-a-card'))
    assert not view.gaps and not target.requires and not draw.requires
    check_history(target.output, 'damaged_this_turn', 'Creature')
    walk = view.traverse()
    for event in ('permanent-destroyed', 'permanent-dies', 'permanent-leaves-battlefield'):
        (effect,) = view.select(Selector(0, event))
        assert view.dependency_roles(effect) == {'subject': (target,)}
        assert effect.output and effect.output.actor == 'either' and effect.output.origin == 'battlefield'
        check_history(effect.output, 'damaged_this_turn', 'Creature')
        (support,) = [r for r in walk.requirements if r.target == effect]
        assert support.requirement.clause == DAMAGE and support.requirement.endpoint.event == 'damage-dealt'
        assert {p.position for p in support.witnesses} == {3}
        assert all(not walk.downstream(p) for p in support.witnesses)
    assert {p.position for p in walk.unresolved if p.source.position == 0} == {3}
    assert not any(p.source.position == 0 for p in walk.paths)
    independent = deck((source, packet(destroy())), watcher('draw-a-card', subject='player'))
    draw_path = observe(independent, Selector(0, 'draw-a-card'), Selector(1, 'draw-a-card'), participant='you')
    assert draw_path.witnesses


@pytest.mark.parametrize(
    'noun,zone,clause,event,suffix',
    [
        ('planeswalker', 'battlefield', DAMAGE, 'card-exiled', '.'),
        ('creature', 'battlefield', DAMAGE, 'permanent-returned', " to its owner's hand."),
        ('artifact', 'graveyard', MILLED, 'card-exiled', '.'),
        ('enchantment', 'graveyard', MILLED, RETURN, ' to the battlefield under your control.'),
    ],
)
def test_the_same_target_proof_applies_to_other_actions(noun, zone, clause, event, suffix):
    fragment = 't:' + noun
    if zone == 'graveyard':
        prior = requirement(clause, 'card-milled', fragment, 'library')
        fact, selection = 'milled_this_turn', f'{noun} card in a graveyard'
    else:
        prior = requirement(clause, 'damage-dealt', fragment)
        fact, selection = 'damaged_this_turn', noun
    target = dict(CREATURE, id='chosen', fragment=fragment, zone=zone, guards=[selector_guard(f'event.{fact}')])
    result: dict = dict(RESULT, event=event, subject=ref('chosen'), requires=[prior], conditions=[clause])
    if event == RETURN:
        result.update(destination='battlefield', tapped=None, conditions=[clause, CONTROL])
    if event == 'permanent-returned':
        prefix, kind = '{T}: Return', 'Artifact'
        action = dict(ACT, cost=Cost(tap=True).model_dump(), targets=[target], effects=[result])
        listener = watcher(event, actor='either', destination=None)
    else:
        prefix, kind = ('Return' if event == RETURN else 'Exile'), 'Sorcery'
        action = dict(SPELL, targets=[target], effects=[result])
        listener = watcher('permanent-enters-battlefield') if event == RETURN else watcher(event, actor='either')
    source = card('Source', kind, f'{prefix} target {selection} {clause}{suffix}')
    view = deck((source, packet(action)), listener, (card('Choice', noun.title()), packet()))
    (effect,) = view.select(Selector(0, event))
    assert not view.gaps and effect.requires[0].clause == clause
    check_history(effect.output, fact, noun.title())
    path = observe(view, Selector(0, event), Selector(1, 'draw-a-card'), participant=2)
    assert path.unresolved and not path.witnesses


@pytest.mark.parametrize('noun', ['land', 'creature'])
def test_mill_support_never_authorizes_an_unguarded_return_or_another_participant(noun):
    text, action = restore(noun)
    mill = dict(RESULT, event='mill', subject=ref('you'), quantity=1)
    event = RETURN if noun == 'land' else STATS
    listener = watcher('land-enters-battlefield' if noun == 'land' else event)
    view = deck(
        (card('Reclaimer', 'Creature', text), packet(action)),
        (card('Mill', 'Sorcery', 'Mill a card.'), packet(dict(SPELL, moves_library=True, effects=[mill]))),
        listener,
        (card('Eligible', noun.title()), packet()),
        (card('Wrong', 'Artifact'), packet()),
    )
    (paid,) = view.select(Selector(0, 'became-tapped'))
    (move,) = view.select(Selector(0, RETURN))
    assert not view.gaps and paid.output and paid.output.subject == 'self'
    assert paid.cost == move.cost == Cost(tap=True) and paid.payment_id == move.payment_id
    assert paid.requires == move.requires and move.requires[0].clause == MILLED
    assert move.output and move.output.actor == 'you'
    assert move.output.origin == 'graveyard' and move.output.destination == 'battlefield'
    assert move.tapped is (True if noun == 'land' else None)
    check_history(move.output, 'milled_this_turn', noun.title())
    if noun == 'creature':
        for change in ('type-granted', STATS):
            (effect,) = view.select(Selector(0, change))
            assert view.dependency_roles(effect) == {'subject': (move,)}
            assert effect.output and effect.output.actor == 'you' and effect.payment_id == paid.payment_id
            assert effect.requires == move.requires
    walk = view.traverse()
    (support,) = [r for r in walk.requirements if r.target == move]
    assert support.requirement.endpoint.origin == 'library'
    assert any(p.position == 3 and p.source.position == 1 for p in support.witnesses)
    assert not any(p.position == 4 or walk.downstream(p) for p in support.witnesses)
    for position, status in [(3, 'unknown'), (4, 'incompatible'), (0, 'incompatible')]:
        result = observe(view, Selector(0, event), Selector(2, 'draw-a-card'), participant=position)
        assert result.status == status
        assert bool(result.unresolved) == (position == 3)

    payment = deck((card('Reclaimer', 'Creature', text), packet(action)), watcher('became-tapped'))
    tap = observe(payment, Selector(0, 'became-tapped'), Selector(1, 'draw-a-card'), participant=0)
    assert tap.witnesses and all(path.source.requires == move.requires for path in tap.witnesses)


@pytest.mark.parametrize('actor', ['you', 'opponent'])
def test_type_grant_requires_the_same_return_and_controller(actor):
    text, action = restore('creature')
    listener, doc = watcher('type-granted', actor=actor, subject='self', granted_type='Mutant')
    view = deck((card('Reclaimer', 'Creature', text), packet(action)), (dict(listener, type_line='Creature'), doc))
    result = observe(view, Selector(0, 'type-granted'), Selector(1, 'draw-a-card'), participant=1)
    assert not result.witnesses
    if actor == 'you':
        assert result.unresolved and result.status == 'unknown'
    else:
        assert result.excluded and result.status == 'incompatible'


@pytest.mark.parametrize(
    'fault', ['missing', 'false', 'slot', 'detached', 'clipped', 'other', 'mismatch', 'quote', 'qualified', 'borrowed']
)
def test_invalid_damage_evidence_cannot_lend_a_target_to_destruction(fault):
    action = destroy()
    target = action['targets'][0]
    remove = action['effects'][0]
    prior = remove['requires'][0]
    text = f'Destroy target creature {DAMAGE}.'
    if fault == 'missing':
        target['guards'] = []
    elif fault == 'false':
        target['guards'] = [selector_guard('!event.damaged_this_turn')]
    elif fault == 'slot':
        target['guards'][0]['slot'] = 'dealer'
    elif fault == 'detached':
        remove['subject'] = dict(OBJ, fragment='t:creature', zone='battlefield', guards=target['guards'])
    elif fault == 'clipped':
        prior['clause'] = 'dealt damage this turn'
    elif fault == 'other':
        prior['endpoint']['subject'] = 'self'
    elif fault == 'mismatch':
        prior['endpoint']['event'] = 'card-milled'
    elif fault == 'qualified':
        text = f'Destroy target creature {DAMAGE} by a red source.'
    elif fault == 'borrowed':
        text = f'Destroy target creature. Exile a creature {DAMAGE}.'
    else:
        text = f'Target creature gains "{text}"'
    view = deck((card('Removal', 'Instant', text + '\nDraw a card.'), packet(action)))
    assert view.gaps and not view.select(Selector(0, 'permanent-destroyed'))
    assert view.select(Selector(0, 'draw-a-card'))


@pytest.mark.parametrize(
    'fault', ['missing', 'fragment', 'origin', 'subject', 'condition', 'suffix', 'tapped', 'other', 'conflict']
)
def test_invalid_shared_selection_cannot_release_the_payment_or_its_dependents(fault):
    text, action = restore('creature')
    prior = action['requires'][0]['endpoint']
    move = action['effects'][0]
    if fault == 'missing':
        action['targets'][0]['guards'] = []
    elif fault == 'fragment':
        prior['fragment'] = 't:land'
    elif fault == 'origin':
        prior['origin'] = 'hand'
    elif fault == 'subject':
        move['subject'] = ref('self')
    elif fault == 'condition':
        move['conditions'] = []
    elif fault == 'suffix':
        text = text.replace(CONTROL, "under its owner's control")
    elif fault == 'other':
        text = text.replace(CONTROL, "under its owner's control, then create a token under your control")
    elif fault == 'conflict':
        action['targets'][0]['guards'].append(selector_guard('!event.milled_this_turn'))
    else:
        move['tapped'] = True
    view = deck((card('Reclaimer', 'Creature', text), packet(action)))
    assert view.gaps and not view.select(Selector(0))


def test_shared_entry_controller_cannot_transfer_to_an_unrelated_object():
    text, action = restore('creature')
    action['effects'][-1]['subject'] = ref('self')
    view = deck((card('Reclaimer', 'Creature', text), packet(action)))
    assert view.gaps and not view.select(Selector(0, STATS))
    assert view.select(Selector(0, RETURN, actor='you'))
