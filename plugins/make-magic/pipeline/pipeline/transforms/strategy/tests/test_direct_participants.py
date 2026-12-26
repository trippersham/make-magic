"""Check the participant underlying an emitted Event and its dependent consequences."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    graph,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_trigger_links import record


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def inspect(source, *actions):
    return inspect_card(source, record(source, packet(*actions)), set(load_assets().events))


def test_blocked_creature_is_the_returned_permanent_and_departure():
    text = "Whenever a creature you control becomes blocked, you may return it to its owner's hand."
    entry = trigger('creature-becomes-blocked', fragment='t:creature')
    result = dict(RESULT, event='permanent-returned', subject=ref('trigger', 'subject'))

    def read(subject):
        act = dict(TRIGGER, triggers=[entry], effects=[dict(result, subject=subject)])
        return inspect(card('Recall', 'Creature', text), act)

    snapshot = read(result['subject'])
    (leave,) = snapshot.select(Selector(0, 'permanent-leaves-battlefield'))
    (returned,) = snapshot.select(Selector(0, 'permanent-returned'))
    assert returned.output and returned.output.origin == 'battlefield'
    assert leave.trigger == returned.trigger and leave.relation == returned.relation == 'same'
    assert leave.declaration is returned.declaration and leave.printed_result is returned.printed_result
    assert not read(ref('absent')).select(Selector(0, 'permanent-leaves-battlefield'))


def test_source_match_requires_explicit_recipient_and_preserves_dealer_predicate():
    text = 'Whenever one or more creatures you control deal combat damage to a player, draw a card.'
    recipient = dict(SOURCE, slot='recipient', fragment='', bind=[{'fact': 'kind', 'op': 'eq', 'value': 'player'}])

    def snapshot(*guards):
        hit = trigger('combat-damage-dealt', fragment='t:creature', guards=list(guards))
        return inspect(
            card('Watcher', 'Creature', text), dict(TRIGGER, triggers=[dict(hit, role='source')], effects=[DRAW])
        )

    (draw,) = snapshot(recipient).select(Selector(0, 'draw-a-card'))
    assert draw.trigger and draw.trigger.subject == 'player' and draw.trigger.actor == 'either'

    def check(kind, controller):
        obs = Observation(
            'combat-damage-dealt',
            {'dealer': 'a', 'dealer_controller': controller, 'actor': 'opponent', 'victim_type': 'player'},
            {'a': {'type_line': kind}},
        )
        assert draw.trigger
        return obs.check(draw.trigger, holder='watcher')

    assert check('Creature', 'you') is True
    assert check('Creature', 'opponent') is False
    assert check('Artifact', 'you') is False
    assert check('Creature', None) is None
    assert not snapshot().abilities
    assert not snapshot(dict(recipient, bind=[{'fact': 'kind', 'op': 'ne', 'value': 'player'}])).abilities


def test_attached_recipient_retains_both_exclusive_counter_payoffs():
    text = (
        'Whenever a creature dies, put a +1/+1 counter on equipped creature. '
        'If equipped creature is a Vampire, put two +1/+1 counters on it instead.'
    )

    def effect(n, frag) -> dict:
        recipient = ref('self', via='equipped')
        check = {'participant': recipient, 'guard': dict(SOURCE, slot='object', fragment=frag)}
        return dict(
            RESULT,
            event='counter-placed',
            counter_kind='+1/+1',
            placer=None,
            quantity=n,
            subject=recipient,
            check=[check],
        )

    source = card('Blade', 'Artifact — Equipment', text)
    entry = trigger('permanent-dies', actor='either', fragment='t:creature')

    def read(*effects):
        return inspect(source, dict(TRIGGER, triggers=[entry], effects=list(effects)))

    snap = read(effect(1, '-t:vampire'), effect(2, 't:vampire'))
    edges = snap.select(Selector(0, 'counter-placed'))
    assert len(edges) == 2
    for kind, n in [('Creature — Vampire', 2), ('Creature — Human', 1)]:
        for holder, want in [('v', [n]), ('other', [])]:
            obs = Observation(
                'counter-placed',
                {'object': 'v', 'origin': 'battlefield', 'attached_to': holder, 'counter_kind': '+1/+1'},
                {'v': {'type_line': kind}},
            )
            assert [
                e.quantity for e in edges if e.output and obs.check(e.output, holder='equip', producer=True)
            ] == want
    bad = effect(1, 't:vampire')
    bad['check'][0]['participant'] = ref('self', via='enchanted')
    assert not read(bad).abilities


def test_manifest_destination_must_agree_with_face_down_entry():
    spell = card('Shift', 'Instant', 'Exile target creature. Its controller manifests the top card of their library.')

    def seen(destination, controller='either'):
        manifest = dict(
            RESULT,
            event='card-manifested',
            subject=dict(OBJ, zone='library', destination=destination, controller=controller),
        )
        move = dict(RESULT, event='card-exiled', subject=ref('body'))
        doc = packet(dict(SPELL, targets=[CREATURE], effects=[move, manifest]))
        view = inspect_card(spell, record(spell, doc), set(load_assets().events))
        assert view.select(Selector(0, 'card-exiled')) and view.gaps
        g = graph((spell, doc), watcher('creature-enters-battlefield', actor='either'))
        assert not any(p.source.output and p.source.output.event == 'card-manifested' for p in g.paths)
        claims = view.select(Selector(0, 'card-manifested'))
        if claims:
            assert any(p.source in claims for p in g.unresolved)
        return claims

    assert seen('battlefield')
    assert not seen('hand')
    assert seen(None)
    for actor in ('you', 'opponent'):
        assert seen('battlefield', actor)
    own = dict(
        RESULT, event='card-manifested', subject=dict(OBJ, controller='you', zone='library', destination='battlefield')
    )
    standalone = card('Alone', 'Sorcery', 'Manifest the top card of your library.')
    doc = packet(dict(SPELL, effects=[own]))
    g = graph((standalone, doc), watcher('creature-enters-battlefield', actor='you'))
    assert any(p.source.output and p.source.output.event == 'card-manifested' for p in g.paths)


def test_incomplete_trigger_cannot_supply_target_selection():
    source = card('Chapter', 'Enchantment', 'I — Gain control of target creature.')
    act = dict(
        TRIGGER,
        missing_trigger='unverified threshold',
        targets=[CREATURE],
        triggers=[trigger('counter-placed', subject='self')],
        effects=[dict(RESULT, unavailable='control change')],
    )
    snap = inspect(source, act)
    assert snap.gaps and not snap.abilities


def test_standalone_earthbend_must_have_its_marker_and_cannot_supply_other_outputs():
    source = card('Movement', 'Sorcery', 'Earthbend 4.')
    land = dict(CREATURE, fragment='t:land', controller='you')
    command = dict(RESULT, rule='earthbend', participant=ref('body'), quantity=4)
    good = inspect(source, dict(SPELL, targets=[land], effects=[command]))
    assert not good.gaps and len(good.select(Selector(0, 'became-target'))) == 1
    omitted = inspect_card(source, record(source, packet(ignored=[1])), set(load_assets().events))
    assert omitted.gaps
    bad = inspect(source, dict(SPELL, effects=[DRAW]))
    assert bad.gaps and not bad.abilities


@pytest.mark.parametrize('via', ['enchanted', 'equipped'])
@pytest.mark.parametrize('role', [None, 'source', 'recipient'])
def test_observed_attachment_keeps_the_event_participant(role, via):
    text = 'Whenever attached creature dies, draw a card.'
    entry = trigger('permanent-dies', actor='either', fragment='t:creature', origin='battlefield')
    facts = {'object': 'a', 'actor': 'you', 'origin': 'battlefield'}
    if role:
        text = (
            'Whenever attached creature deals damage to a player, draw a card.'
            if role == 'source'
            else 'Whenever attached creature is dealt damage, draw a card.'
        )
        recipient = dict(SOURCE, slot='recipient', fragment='', bind=[{'fact': 'kind', 'op': 'eq', 'value': 'player'}])
        entry = trigger(
            'damage-dealt',
            actor='either',
            amount=None,
            fragment='t:creature',
            guards=[recipient] if role == 'source' else [],
        )
        facts = {
            'object': 'b',
            'dealer': 'a',
            'actor': 'you',
            'victim_type': 'player' if role == 'source' else 'creature',
        }
    link = dict(entry, role=role, same_as=ref('self', via=via))
    source = card(
        'Link', 'Artifact — Equipment' if via == 'equipped' else 'Enchantment — Aura', text.replace('attached', via)
    )

    def linked(t):
        return inspect(source, dict(TRIGGER, triggers=[t], effects=[DRAW])).select(Selector(0, 'draw-a-card'))

    (draw,) = linked(link)
    assert draw.trigger and draw.declaration and draw.declaration.model_dump()['triggers'][0]['same_as']['via'] == via
    objects = {'a': card('First', 'Creature'), 'b': card('Second', 'Creature'), 'c': source}
    for attachment, want in [('a', role != 'recipient'), ('b', role == 'recipient'), (None, None)]:
        event = Observation(
            draw.trigger.event, facts if attachment is None else dict(facts, attached_to=attachment), objects
        )
        assert event.check(draw.trigger, holder='c', producer=False) is want
    assert not linked(dict(link, same_as=ref('missing', via=via)))


@pytest.mark.parametrize('event', ['power-toughness-changed', 'permanent-destroyed'])
def test_target_condition_restricts_only_the_effect_that_cites_it(event):
    text = "Tap target creature. If it's an artifact, " + (
        'destroy it.' if event == 'permanent-destroyed' else 'it gets +1/+1 until end of turn.'
    )
    source = card('Test', 'Instant', text)

    def read(name, *, slot='object'):
        eff = dict(
            RESULT,
            event=event,
            subject=ref('body'),
            check=[
                {
                    'participant': ref(name),
                    'guard': dict(SOURCE, slot=slot, fragment='t:artifact', snapshot='resolution'),
                }
            ],
        )
        tap = dict(RESULT, event='became-tapped', subject=ref('body'))
        return inspect(source, dict(SPELL, targets=[CREATURE], effects=[tap, eff]))

    snap = read('body')
    (target,) = snap.select(Selector(0, 'became-target'))
    (unconditional,) = snap.select(Selector(0, 'became-tapped'))
    (dependent,) = snap.select(Selector(0, event))
    assert snap.dependencies(dependent) == (target,)

    def permitted(edge, kind: str | None):
        port = edge.output
        assert port
        obs = Observation(
            port.event,
            {'object': 'body', 'origin': 'battlefield'},
            {'body': {'type_line': 'Creature'}},
            resolution={'body': {'type_line': kind}} if kind else None,
        )
        return obs.check(port, holder='spell', producer=True)

    assert permitted(dependent, 'Artifact Creature')
    assert permitted(dependent, 'Creature') is False
    assert permitted(dependent, None) is None
    assert permitted(unconditional, 'Creature')
    assert not read('other').select(Selector(0, event))
    assert not read('body', slot='player').select(Selector(0, event))
