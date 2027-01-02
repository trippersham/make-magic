"""CR 702.127a, 601.2 and 608.2b on a selected split spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import regulations
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.fuse_rules import split_spell
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    MAKE,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    archived_packet,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_fuse import action
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import source as active_source

LAND = Member('buried', 'object', 1, owner='Ben', zone='graveyard', token=False)
WALKER = Member('walker', 'object', 2, controller='Ben', zone='battlefield')
PAID = CastPaymentTotal('cast', '0', 'Ada', 2)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def source(face='Echo', *, missing=False, slot='pick', subtype='Spirit', cost='{1}{U}'):
    left = {
        'name': 'Break',
        'type_line': 'Sorcery',
        'mana_cost': '{2}{R}',
        'oracle_text': 'Destroy target creature or planeswalker.',
    }
    right = {
        'name': 'Echo',
        'type_line': 'Sorcery',
        'mana_cost': cost,
        'oracle_text': 'Aftermath (Reminder.)\nExile target card from a graveyard. '
        f'Create a 1/1 {subtype} creature token.',
    }
    split = card('Break // Echo', 'Sorcery // Sorcery', layout='split', card_faces=[left, right], selected_face=face)
    victim = named(
        'victim',
        targeting=True,
        eligible=dict(OBJ, controller='either', zone='battlefield', fragment='t:creature or t:planeswalker'),
    )
    destroy = dict(RESULT, event='permanent-destroyed', subject=ref('victim'), optional=False)
    target = named(slot, targeting=True, eligible=dict(OBJ, controller='either', zone='graveyard', token=False))
    move = dict(
        RESULT, event='recursion-from-graveyard', subject=ref(slot), destination='exile', tapped=None, optional=False
    )
    make = dict(
        MAKE,
        subject=dict(OBJ, controller='you', token=True),
        quantity=1,
        definition='piece',
        result_id=None,
        optional=False,
    )
    return split, archived_packet(
        dict(SPELL, line=1, targets=[victim], effects=[destroy]),
        dict(SPELL, line=3, targets=[] if missing else [target], effects=[move, make]),
        keywords=[dict(BASE, line=2, keyword=KeywordUse(name='aftermath', clause='Aftermath').model_dump())],
        tokens=[{'definition': 'piece', 'token': dict(SPIRIT, type_line='Token Creature — ' + subtype)}],
    )


def build(face='Echo', *extra, **kw):
    return deck(
        source(face, **kw),
        (card('Ground', 'Land'), packet()),
        (card('Leader', 'Planeswalker'), packet()),
        (card('Scout', 'Creature'), packet()),
        *extra,
    )


def play(spell, *, proposal=None, payment: CastPaymentTotal | None = PAID, **kwargs):
    defaults = {
        'identity': 'cast',
        'targets': {(3, 'pick'): LAND},
        'current': {'buried': LAND},
        'ordinary': False,
        'timing': True,
        'countered': False,
        'payment': (spell.price, payment) if payment else None,
    }
    return spell.bind(proposal or action(2, origin='graveyard'), **(defaults | kwargs))


def test_cast_listener_and_discovery_follow_only_the_selected_keyword():
    for face, zone, expected in (('Break', 'hand', 0), ('Echo', 'graveyard', 2)):
        for origin in ('hand', 'graveyard'):
            graph = build(face, watcher('spell-cast', origin=origin))
            assert not graph.gaps
            paths = [p.source.line for p in graph.traverse().paths if p.source.position == 0 and p.target.position == 4]
            assert paths == ([expected] if origin == zone else [])
    graph = build()
    spell = split_spell(graph, 0)
    proposal = action(2, origin='graveyard')
    assert graph.discover_regulations(proposal) == (spell,)
    assert graph.discover_regulations(source=spell.cast) == (spell,)
    assert not graph.discover_regulations(action(2, subject='1', origin='graveyard'))
    assert regulations.resolve(graph, proposal, (), ordinary=False) is True
    assert regulations.resolve(graph, action(2), (), ordinary=True) is False


def test_graveyard_announcement_and_token_are_bound_to_the_same_resolution():
    graph = build()
    assert [e.selection_id for e in graph.select(Selector(0, 'became-target', origin='graveyard'))] == ['pick']
    spell = split_spell(graph, 0)
    success = play(spell)
    assert success.permitted is success.resolves is True
    (move, chosen), (maker, token) = success.results
    assert move.exile_port and move.exile_port.origin == 'graveyard' and chosen == LAND
    assert maker.output and maker.quantity == 1 and maker.output.event == 'token-created'
    assert token.resolution
    assert token.token and token.owner == token.controller == 'Ada' and token.resolution['name'] == 'Spirit Token'
    for current in (None, replace(LAND, zone='exile'), replace(LAND, identity='reentered'), replace(LAND, position=2)):
        result = play(spell, current={'buried': current})
        assert result.permitted is True and result.resolves is False and not result.results
    assert play(spell, current={}).resolves is None
    assert not play(spell, current={}).results
    assert play(spell).results == success.results


def test_origin_price_priority_and_mandatory_target_before_cast():
    spell = split_spell(build(), 0)
    assert play(spell).permitted is True
    for changed in (
        {'origin': 'hand'},
        {'origin': 'exile'},
        {'origin': 'command'},
        {'origin_player': 'Ben'},
        {'priority': False},
        {'subject': '1'},
    ):
        proposal = action(2, **({'origin': 'graveyard'} | changed))
        assert play(spell, proposal=proposal).permitted is False
    for key in ('origin', 'origin_player', 'priority'):
        assert play(spell, proposal=action(2, **({'origin': 'graveyard', key: None}))).permitted is None
    for wrong in (replace(PAID, mana_spent=1), replace(PAID, cast_id='other'), replace(PAID, caster='Ben')):
        assert play(spell, payment=wrong).permitted is False
    assert play(spell, timing=False).permitted is False
    assert play(spell, payment=None).permitted is None
    assert play(spell, targets={}).permitted is None
    assert play(spell, timing=None).permitted is None
    for wrong in (
        replace(LAND, zone='battlefield'),
        replace(LAND, token=True),
        replace(LAND, identity='cast', position=0),
    ):
        assert play(spell, targets={(3, 'pick'): wrong}).permitted is False
    other = replace(LAND, identity='other', position=0)
    assert play(spell, targets={(3, 'pick'): other}, current={'other': other}).resolves is True


def test_losing_selection_cannot_leave_a_token_listener_or_damage_the_other_half():
    listener = watcher('token-created', fragment='t:spirit')
    for missing in (False, True, False):
        graph = build('Echo', listener, missing=missing)
        assert bool(graph.gaps) is missing
        assert (
            bool([p for p in graph.traverse().paths if p.source.position == 0 and p.target.position == 4])
            is not missing
        )
        sibling = split_spell(build('Break', missing=missing), 0)
        result = play(
            sibling,
            proposal=action(),
            payment=replace(PAID, mana_spent=3),
            ordinary=True,
            targets={(1, 'victim'): WALKER},
            current={'walker': WALKER},
        )
        assert result.resolves is True and result.results == ((sibling.effects[0], WALKER),)


@pytest.mark.parametrize('defect', ['zone', 'destination', 'keyword'])
def test_independent_facts_survive_but_cannot_supply_an_incomplete_spell(defect):
    face = 'Break' if defect == 'keyword' else 'Echo'
    split, document = source(face)
    raw = document.model_dump(mode='json', by_alias=True)
    if defect == 'keyword':
        raw['keywords'][0]['line'] = 1
    elif defect == 'zone':
        raw['abilities'][1]['targets'][0]['eligible']['zone'] = 'exile'
    else:
        raw['abilities'][1]['effects'][0]['destination'] = 'hand'
    amended = type(document).model_validate(raw)
    graph = deck((split, amended), watcher('token-created', fragment='t:spirit'))
    assert graph.gaps
    if defect == 'keyword':
        (destroy,) = graph.select(Selector(0, 'permanent-destroyed'))
        assert destroy.targets
        return
    (maker,) = graph.select(Selector(0, 'token-created'))
    assert any(token.maker == maker.key and token.quantity == 1 for token in graph.tokens)
    assert not any(source.key == maker.key for source, _ in graph.supplies)
    assert not any(path.source.position == 0 and path.target.position == 1 for path in graph.traverse().paths)
    assert graph.bind_pending(maker, Observation('token-created', {'object': 'piece'}, {}))[0] is None
    with pytest.raises(ValueError, match='supported split'):
        split_spell(graph, 0)


def test_no_standalone_self_exile_or_uncast_copy():
    graph = build('Echo', watcher('card-exiled', origin='stack', actor='either'))
    (exit_edge,) = graph.select(Selector(0, 'card-exiled', origin='stack'))
    pending = Observation('card-exiled', {'object': '0', 'actor': 'you', 'origin': 'stack'}, {})
    assert graph.replace_pending(exit_edge, pending, ()).observed is None
    assert not [p for p in graph.traverse().paths if p.source.position == 0 and p.target.position == 4]


def departure(**changes):
    facts = {
        'origin': 'stack',
        'object': 'cast',
        'kind': 'spell',
        'is_card': True,
        'copy': False,
        'destination': 'graveyard',
    }
    return Observation('card-enters-graveyard', facts | changes, {})


@pytest.mark.parametrize('outcome', ['resolved', 'countered', 'illegal', 'bounce'])
def test_only_a_pending_departure_of_the_graveyard_cast_is_replaced(outcome):
    graph = build('Echo', watcher('card-exiled', origin='stack', actor='either'))
    spell = split_spell(graph, 0)
    pending = departure()
    if outcome == 'bounce':
        pending = replace(departure(destination='hand'), event='card-put-into-hand')
    result = play(
        spell,
        departure=pending,
        current={'buried': None if outcome == 'illegal' else LAND},
        countered=outcome in ('countered', 'bounce'),
    )
    assert result.permitted and result.resolves is (outcome == 'resolved')
    assert bool(result.results) is (outcome == 'resolved')
    exit_move = result.departure
    assert exit_move and exit_move.observed
    assert exit_move.status == 'substituted' and exit_move.proposed.event == pending.event
    assert exit_move.observed.event == 'card-exiled' and exit_move.observed.facts['object'] == 'cast'
    assert exit_move.observed.facts['destination'] == 'exile'
    (heard,) = graph.select(Selector(4, trigger='card-exiled'))
    assert graph.matches_outcome(heard, exit_move) is True
    assert play(spell).departure is None
    for wrong in (
        departure(object='copy'),
        departure(copy=True, is_card=False),
        departure(origin='hand'),
        departure(kind='ability'),
        replace(pending, completed=True),
    ):
        assert play(spell, departure=wrong).departure is None
    assert play(spell, targets={}, departure=pending).departure is None
    assert play(spell, proposal=action(2), ordinary=True, departure=pending).departure is None


def test_an_independent_origin_grant_cannot_override_the_other_zone_ban():
    permit = issuer(
        'Access',
        'You may cast spells from exile.',
        {
            'operation': 'cast',
            'duration': 'while-source-applies',
            'timing': None,
            'limit': None,
            'eligibility': 'actor == controller && origin == "exile"',
            'consequence': {'kind': 'allow-origin', 'origin': 'exile'},
        },
    )
    graph = build('Echo', permit)
    proposal = action(2, origin='exile', origin_player=None)
    (rule,) = graph.regulations_for(proposal)
    decision = rule.bind(graph, proposal, active_source(rule, controller='Ada'))
    assert decision.permits() is True
    assert regulations.resolve(graph, proposal, [decision], ordinary=False) is False
    assert play(split_spell(graph, 0), proposal=proposal, decisions=[decision]).permitted is False


def test_another_price_target_and_token_use_their_own_evidence():
    graph = build(slot='lost', cost='{4}{W}', subtype='Bird')
    spell = split_spell(graph, 0)
    changed: dict = {
        'targets': {(3, 'lost'): LAND},
        'proposal': action(5, origin='graveyard'),
        'payment': replace(PAID, mana_spent=5),
    }
    bird = play(spell, **changed).results[1][1].resolution
    assert bird and bird['name'] == 'Bird Token'
    wrong: dict = {**changed, 'targets': {(3, 'pick'): LAND}}
    assert play(spell, **wrong).permitted is False
    for event in ('became-target', 'recursion-from-graveyard', 'token-created'):
        (lost,) = graph.select(Selector(0, event))
        altered = replace(graph, abilities=tuple(e for e in graph.abilities if e is not lost))
        assert play(split_spell(altered, 0), **changed).permitted is None
    assert play(spell, **changed).resolves is True


def test_graveyard_selection_reaches_card_listeners_without_a_battlefield_filter():
    for event in ('became-target', 'card-exiled'):
        graph = build('Echo', watcher(event, origin='graveyard', actor='either'))
        participants = {p.position for p in graph.traverse().paths if p.source.position == 0 and p.target.position == 4}
        assert participants == {1, 2, 3, 4}
    assert not [
        p
        for p in build('Echo', watcher('became-target', origin='battlefield')).traverse().paths
        if p.source.position == 0 and p.target.position == 4
    ]


def test_ordinary_half_needs_priority_and_retains_its_other_legal_target():
    sibling = split_spell(build('Break'), 0)
    creature = replace(WALKER, position=3, identity='scout')
    args = {
        'payment': replace(PAID, mana_spent=3),
        'targets': {(1, 'victim'): creature},
        'current': {'scout': creature},
        'ordinary': True,
    }
    assert play(sibling, proposal=action(), **args).resolves is True
    assert play(sibling, proposal=action(priority=False), **args).permitted is False


def test_prohibiting_the_selected_exile_does_not_charge_it_as_a_token_payment():
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
    from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, modifier, trigger

    prohibition = modifier(
        'Stay',
        "Cards in graveyards can't be exiled.",
        trigger('card-exiled', origin='graveyard', actor='either')['match'],
        BAN,
    )
    graph = build('Echo', prohibition, watcher('token-created', fragment='t:spirit'))
    spell = split_spell(graph, 0)
    (move, land), (maker, token) = play(spell).results
    pending = Observation(
        'recursion-from-graveyard',
        {'object': 'buried', 'actor': 'you', 'origin': 'graveyard', 'destination': 'exile', 'token': False},
        {},
        cast_payment=PAID,
        participants=ParticipantEvidence(move, {'pick': (land,)}, {}, 'Ada'),
    )
    assert graph.replace_pending(move, pending, ()).observed
    assert graph.replace_pending(move, pending, graph.modifiers).status == 'prohibited'
    assert token.identity and token.resolution
    creation = Observation(
        'token-created',
        {'object': token.identity, 'actor': 'you', 'token': True},
        {token.identity: token.resolution},
        cast_payment=PAID,
    )
    assert graph.replace_pending(maker, creation, ()).observed is None
    for candidate in (replace(land, zone='exile'), replace(land, identity='cast'), land):
        proof = ParticipantEvidence(maker, {'pick': (candidate,)}, {}, 'Ada')
        result = graph.replace_pending(maker, replace(creation, participants=proof), graph.modifiers)
        assert bool(result.observed) is (candidate == land)
        if result.observed:
            (listener,) = graph.select(Selector(5, trigger='token-created'))
            assert graph.matches_outcome(listener, result) is True


def test_graveyard_target_needs_an_identity_to_exclude_the_cast():
    graph = build()
    (edge,) = graph.select(Selector(0, 'became-target'))

    def eligible(identity, stack=None):
        pick = replace(LAND, identity=identity)
        return graph.participants(edge, {'pick': (pick,)}, actor='Ada', stack_identity=stack).possible

    assert eligible(LAND.identity) is True
    assert eligible(edge.object_id) is False
    assert eligible('cast', 'cast') is False
    assert eligible(None, 'cast') is None
    assert eligible(None) is None
