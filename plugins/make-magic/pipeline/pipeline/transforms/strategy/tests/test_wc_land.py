"""A proposed land play, its printed permissions and a real play have different witnesses."""

from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction
from pipeline.transforms.strategy.regulation_discovery import LandRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    DRAW,
    EMPTY,
    MAKE,
    OBJ,
    SPIRIT,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_permissions import ALLOW, LINES, SHOW, TOP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect, spell
from tools import whole_card_observation as obs

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses the canonical direct author')
EXTRA = {'kind': 'additional-plays', 'count': 1}
GRAVE = {'kind': 'allow-origin', 'origin': 'graveyard', 'owner': 'actor'}
PLAY = ProposedAction('play-land', 'p', 'land')
DESERT = Member('land', 'object', owner='p', token=False, zone='graveyard', resolution={'type_line': 'Land — Desert'})
DESERTS = 'You may play Desert lands from your graveyard.'
CHANI = 'Chani, Blade of Sietch Tabr'
BROOD = 'Exploration Broodship'
ORACLE = 'Oracle of Mul Daya'
HAZEZON = 'Hazezon, Shaper of Sand'
STATION = (
    'Station (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. '
    "Station only as a sorcery. It's an artifact creature at 8+.)"
)


def rule(clause=LINES[0], disposition=EXTRA, **changes):
    return {
        'operation': 'play-land',
        'clause': clause,
        'actor': 'you',
        'fragment': 't:land',
        'duration': 'while-source-applies',
        'disposition': disposition,
    } | changes


def facts(route, **changes):
    return replace(
        PermissionFacts(
            route.edge.position, route.edge.object_id, 'p', applies=True, turn_player='p', result_eligible=True
        ),
        **changes,
    )


def citation(name, line, role):
    return obs.RegulationRef(name, name, line, 'play-land', role)


def extra(name, **changes):
    station = name == BROOD
    lines = [STATION, '3+ | ' + LINES[0], '8+ | Flying'] if station else ['Double strike', LINES[0]]
    keywords: list[dict] = [
        dict(
            BASE,
            keyword={
                'name': 'station' if station else 'double-strike',
                'clause': 'Station' if station else 'Double strike',
            },
        )
    ]
    if station:
        keywords.append(dict(BASE, line=3, keyword={'name': 'flying', 'clause': 'Flying'}))
    row = dict(STATIC, line=2, conditions=['3+'] if station else [], effects=[effect(regulate=rule(**changes))])
    return card(
        name, 'Artifact — Spacecraft' if station else 'Legendary Creature — Human Warrior', '\n'.join(lines)
    ), packet(row, keywords=keywords)


def hazezon():
    text = (
        "Desertwalk (This creature can't be blocked as long as defending player controls a Desert.)\n"
        + DESERTS
        + '\nWhenever a Desert you control enters, create two 1/1 red, green, and white Sand Warrior creature tokens.'
    )
    grant = rule(DESERTS, GRAVE, fragment='t:land t:desert')
    make = effect(MAKE, subject=dict(OBJ, token=True, controller='you'), definition='sand', result_id=None)
    listener = dict(
        ACTION,
        line=3,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        participants=[],
        triggers=[trigger('land-enters-battlefield', fragment='t:desert')],
        effects=[make],
    )
    token = dict(SPIRIT, type_line='Creature — Sand Warrior', colors=['R', 'G', 'W'])
    doc = packet(
        dict(STATIC, line=2, effects=[effect(regulate=grant)]),
        listener,
        keywords=[dict(BASE, keyword={'name': 'landwalk', 'clause': 'Desertwalk'})],
        tokens=[{'definition': 'sand', 'token': token}],
    )
    return card(HAZEZON, 'Legendary Creature — Human Warrior', text), doc


def oracle():
    show = effect(display={'clause': LINES[1], 'position': 'library-top', 'player': 'you'})
    top = rule(LINES[2], dict(GRAVE, origin='library-top'))
    return card(ORACLE, 'Creature — Elf Shaman', '\n'.join(LINES)), packet(
        dict(STATIC, effects=[effect(regulate=rule())]),
        dict(STATIC, line=2, effects=[show]),
        dict(STATIC, line=3, effects=[effect(regulate=top)]),
    )


@pytest.mark.parametrize('names', [(CHANI, BROOD), (BROOD,), (BROOD, CHANI)])
def test_independent_allowances_and_station_band(names):
    graph = deck(*(extra(name) for name in names))
    assert not graph.gaps
    routes = graph.discover_regulations(PLAY)
    assert len(routes) == len(names)
    for idx, name in enumerate(names):
        (route,) = [r for r in routes if r.edge.position == idx]
        assert isinstance(route, LandRegulation) and route.bound
        assert graph.discover_regulations(source=route.edge) == (route,)
        assert route.edge.line == 2 and route.edge.evidence == ('3+ | ' if name == BROOD else '') + LINES[0]
        assert not route.edge.output and not graph.dependencies(route.edge)
        assert route.bound.belongs_to(graph) and route.bound.rule.model_dump() == rule()
        ref = citation(name, 2, 'additional-plays')
        assert obs.discover_regulation(graph, ref).operations == (route.edge,)
        assert obs.discover_regulation(graph, replace(ref, role='allow-origin')).status == 'missing'
        for count, expected in [(3, True), (2, name != BROOD), (None, None if name == BROOD else True), (8, True)]:
            assert route.evaluate(graph, PLAY, DESERT, facts(route), charge_counters=count) is expected
        for patch, want in [
            ({'controller': 'q'}, False),
            ({'turn_player': 'q'}, False),
            ({'source': 'other'}, False),
            ({'applies': False}, False),
            ({'controller': None}, None),
            ({'turn_player': None}, None),
            ({'applies': None}, None),
            ({'result_eligible': None}, None),
            ({}, True),
        ]:
            assert route.evaluate(graph, PLAY, DESERT, facts(route, **patch), charge_counters=3) is want
    assert not any(port.event == 'card-played' for _, port in graph.supplies)


def test_desert_permission_and_real_entry_have_separate_consumers():
    graph = deck(
        hazezon(), (card('Desert', 'Land — Desert'), packet()), (card('Forest', 'Basic Land — Forest'), packet())
    )
    assert not graph.gaps
    (route,) = graph.discover_regulations(PLAY)
    assert isinstance(route, LandRegulation) and route.bound
    assert graph.discover_regulations(source=route.edge) == (route,)
    assert route.bound.rule.clause == DESERTS
    assert obs.discover_regulation(graph, citation(HAZEZON, 2, 'allow-origin')).operations == (route.edge,)
    assert not [(edge, port) for edge, port in graph.supplies if edge.position == 0 and edge.line == 2]
    target = Selector(0, 'token-created', trigger='land-enters-battlefield')
    assert graph.select(target)[0].quantity == 2
    for position, matches in [(1, True), (2, False)]:
        result = observe(graph, Selector(position, 'land-enters-battlefield'), target, participant=position)
        assert result.status == ('supported' if matches else 'incompatible')
        assert bool(result.witnesses) is matches and bool(result.excluded) is not matches
    for patch, expected in [
        ({}, True),
        ({'zone': 'hand'}, False),
        ({'owner': 'q', 'controller': 'p'}, False),
        ({'resolution': {'type_line': 'Basic Land — Forest'}}, False),
        ({'resolution': {'type_line': 'Creature'}}, False),
        ({'identity': 'another'}, False),
        ({'token': True}, False),
        ({'owner': None, 'controller': 'p'}, None),
        ({'zone': None}, None),
        ({'resolution': {}}, None),
        ({'identity': None}, None),
        ({'token': None}, None),
        ({'resolution': {}, 'zone': 'exile'}, False),
        ({}, True),
    ]:
        assert route.evaluate(graph, PLAY, replace(DESERT, **patch), facts(route)) is expected
    for patch, expected in [
        ({'actor': 'q'}, False),
        ({'actor': None}, None),
        ({'source_zone': 'hand'}, False),
        ({'kind': 'cast'}, False),
        ({}, True),
    ]:
        assert route.evaluate(graph, replace(PLAY, **patch), DESERT, facts(route)) is expected
    with pytest.raises(ValueError):
        route.evaluate(deck(hazezon()), PLAY, DESERT, facts(route))
    with pytest.raises(ValueError):
        route.evaluate(graph, PLAY, DESERT, facts(route, position=1))


def test_top_access_needs_position_and_owner_and_display_is_neither_an_action_nor_a_grant():
    graph = deck(oracle())
    assert not graph.gaps
    allowance, top = graph.discover_regulations(PLAY)
    assert isinstance(allowance, LandRegulation) and isinstance(top, LandRegulation)
    assert [allowance.edge.line, top.edge.line] == [1, 3]
    assert obs.discover_regulation(graph, citation(ORACLE, 3, 'from-top')).operations == (top.edge,)
    assert not graph.discover_regulations(replace(PLAY, kind='cast'))
    (display,) = [p for p in graph.provisions if p.line == 2]
    assert display.authentic() and display.rule.clause == LINES[1]
    assert not graph.discover_regulations(source=display.edge)
    assert all(not p.edge.output and p.declaration.moves_library is False for p in graph.provisions)
    assert not any(port.event in ('card-revealed', 'card-played') for _, port in graph.supplies)
    for rank, owner, expected in [
        (1, 'p', True),
        (2, 'p', False),
        (True, 'p', False),
        (None, 'p', None),
        (1, 'q', False),
        (1, None, None),
        (1, 'p', True),
    ]:
        land = replace(DESERT, zone='library', owner=owner, facts={'library_rank': rank})
        assert top.evaluate(graph, PLAY, land, facts(top)) is expected
        assert allowance.evaluate(graph, PLAY, land, facts(allowance)) is True


def test_real_commands_keep_event_consumers():
    for result, text in [
        (
            effect(event='card-played', subject=dict(OBJ, fragment='t:land', zone='hand'), actor='you'),
            'Play a land from your hand.',
        ),
        (effect(SHOW, result_id='shown'), 'Reveal the top card of your library.'),
    ]:
        listener = dict(
            ACTION,
            kind='triggered',
            created_by=None,
            missing_trigger=None,
            participants=[],
            triggers=[trigger(result['event'])],
            effects=[effect(DRAW)],
        )
        graph = deck(
            (card('Command', 'Sorcery', text), packet(spell([], result))),
            (card('Witness', 'Enchantment', 'Whenever this happens, draw a card.'), packet(listener)),
            (card('Forest', 'Basic Land — Forest'), packet()),
        )
        assert not graph.gaps and not graph.discover_regulations(PLAY)
        result_path = observe(graph, Selector(0, result['event']), Selector(1, 'draw-a-card'), participant=2)
        assert result_path.witnesses
        bad = deck((card('Static', 'Enchantment', text), packet(dict(STATIC, effects=[result]))))
        assert bad.gaps and not bad.select(Selector(0, result['event']))


def test_wire_rejects_retired_permission_shapes_and_conflicting_dispositions():
    for item in [
        effect(ALLOW),
        effect(TOP),
        effect(provision=rule()),
        effect(regulate=dict(rule(), kind='regulate')),
        effect(regulate=rule(disposition=dict(EXTRA, origin='graveyard'))),
        effect(regulate=rule(disposition=dict(EXTRA, count=0))),
    ]:
        with pytest.raises(ValidationError):
            packet(dict(STATIC, effects=[item]))
    for item in (effect(SHOW), effect(event='card-played', actor='you', subject=dict(OBJ, zone='graveyard'))):
        graph = deck((card('Grant', 'Enchantment', LINES[1]), packet(dict(STATIC, effects=[item]))))
        assert graph.gaps and not graph.discover_regulations(PLAY)
        assert not any(e.line for e, _ in graph.supplies)
    for change in [{'clause': 'an additional land'}, {'fragment': 't:unrecognized'}, {'duration': 'end-of-turn'}]:
        graph = deck(extra(CHANI, **change))
        assert graph.gaps and not graph.discover_regulations(PLAY)


def test_verified_archive_replays_without_acquiring_ownership_or_losing_evidence():
    for old, line, expected in [
        (ALLOW, 0, rule()),
        (TOP, 2, rule(LINES[2], dict(GRAVE, origin='library-top'))),
        (SHOW, 1, {'clause': LINES[1], 'position': 'library-top', 'player': 'you'}),
    ]:
        raw = dict(EMPTY, abilities=[dict(STATIC, moves_library=False, effects=[dict(old, conditions=[LINES[line]])])])
        saved = deepcopy(raw)
        base = migration.migrate_operations(migration.migrate_requirements(raw))
        wire = migration.migrate_land(base, [LINES[line]])
        assert raw == saved and base == migration.migrate_operations(migration.migrate_requirements(saved))
        assert migration.migrate_land(wire, [LINES[line]]) == wire
        doc = Extraction.model_validate(migration.migrate_evidence(wire)[0])
        (bound,) = deck((card('Migrated', 'Enchantment', LINES[line]), doc)).provisions
        assert bound.authentic() and bound.rule.model_dump() == expected
        assert bound.edge.printed_result and bound.edge.printed_result.conditions == [LINES[line]]
    legacy: dict = dict(
        TOP,
        from_top=None,
        subject=dict(OBJ, zone='graveyard', token=False, controller='you', fragment='t:land t:desert'),
    )
    owner = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.object_owner == event.actor'}
    proven: dict = dict(legacy, subject=dict(legacy['subject'], controller='either', guards=[owner]))

    def upgrade(item):
        return migration.migrate_land(dict(EMPTY, abilities=[dict(STATIC, effects=[effect(item)])]), [DESERTS])

    for bad in [
        legacy,
        dict(ALLOW, additional_plays=None),
        dict(ALLOW, payment='fee'),
        dict(TOP, from_top=None),
        dict(proven, until=None),
        dict(
            proven,
            subject=dict(proven['subject'], guards=[dict(owner, condition='event.object_controller == event.actor')]),
        ),
    ]:
        with pytest.raises(ValueError, match='/abilities/0/effects/0'):
            upgrade(bad)
    got = upgrade(proven)
    assert got['abilities'][0]['effects'][0]['regulate'] == rule(DESERTS, GRAVE, fragment='t:land t:desert')


@pytest.mark.parametrize('name', [CHANI, BROOD])
@pytest.mark.parametrize('controller', ['you', 'either', None])
def test_allowance_election_and_controller_of_an_unselected_card(name, controller):
    source, doc = extra(name)
    raw = doc.model_dump(mode='json', by_alias=True)
    row = raw['abilities'][0]
    quoted = effect(
        ALLOW, subject=dict(OBJ, fragment='t:land', controller=controller), optional=True, conditions=[LINES[0]]
    )
    row['effects'] = [quoted]
    lines = source['oracle_text'].splitlines()
    wire = migration.migrate_land(raw, lines)
    assert row['effects'][0]['optional'] is True
    (route,) = deck((source, Extraction.model_validate(wire))).discover_regulations(PLAY)
    assert isinstance(route, LandRegulation) and route.bound
    assert route.bound.rule.model_dump() == rule()
    for bad in [
        dict(quoted, optional=False),
        dict(quoted, subject=dict(OBJ, fragment='t:land', controller='opponent')),
    ]:
        row['effects'] = [bad]
        with pytest.raises(ValueError, match='/abilities/0/effects/0'):
            migration.migrate_land(raw, lines)


def test_spell_allowance_expires_without_removing_the_draw():
    clause = 'You may play an additional land this turn.'
    grant = effect(regulate=rule(clause, duration='end-of-turn'))
    action = dict(spell([], grant), effects=[grant, effect(DRAW, line=2)])
    graph = deck((card('Explore', 'Sorcery', clause + '\nDraw a card.'), packet(action)))
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (route,) = graph.discover_regulations(PLAY)
    assert isinstance(route, LandRegulation)
    assert route.edge.action_id == draw.action_id and route.edge.action_id
    for resolved, turn, want in [
        (True, 't', True),
        (False, 't', False),
        (True, 'u', False),
        (None, 't', None),
        (True, None, None),
    ]:
        context = facts(route, resolved=resolved, current_turn=turn, effect_turn='t', applies=False)
        assert route.evaluate(graph, PLAY, DESERT, context) is want


def test_migration_preserves_real_plays_payments_and_the_exact_token_citation():
    actor = dict(ALLOW, attribute=None, additional_plays=None, until=None, result_id='used', payment='fee')
    raw = dict(
        EMPTY,
        abilities=[spell([], effect(actor))],
        tokens=[
            {
                'definition': 'grant',
                'token': dict(SPIRIT, lines=[LINES[0]], abilities=[dict(STATIC, effects=[effect(ALLOW)])]),
            }
        ],
    )
    wire = migration.migrate_land(raw, ['Play a land.'])
    play = wire['abilities'][0]['effects'][0]
    assert play == effect(event='card-played', subject=actor['subject'], actor='you', result_id='used', payment='fee')
    assert wire['tokens'][0]['token']['abilities'][0]['effects'] == [effect(regulate=rule())]
    assert migration.migrate_land(wire, ['Play a land.']) == wire


def test_land_observer_records_exclusion_unknown_and_restoration():
    graph = deck(hazezon())
    (route,) = graph.discover_regulations(PLAY)
    ref = citation(HAZEZON, 2, 'allow-origin')
    for patch, expected in [
        ({}, 'conditional'),
        ({'owner': 'other'}, 'incompatible'),
        ({'zone': None}, 'unknown'),
        ({}, 'conditional'),
    ]:
        result = obs.land_eligibility(graph, ref, PLAY, replace(DESERT, **patch), facts(route))
        assert result.status == expected and result.operations == (route.edge,)
    assert obs.land_eligibility(replace(graph, abilities=()), ref, PLAY, DESERT, facts(route)).status == 'missing'
    assert obs.land_eligibility(graph, ref, PLAY, DESERT, facts(route, position=9)).status == 'invalid'


def test_one_issuer_cannot_double_one_clause_and_independent_issuers_still_apply():
    grant = effect(regulate=rule())
    for repeats in [1, 2, 1]:
        graph = deck(
            (card('Issuer', 'Creature', LINES[0]), packet(dict(STATIC, effects=[grant] * repeats))), extra(CHANI)
        )
        assert bool(graph.gaps) is (repeats == 2)
        routes = graph.discover_regulations(PLAY)
        assert [r.edge.position for r in routes].count(0) <= 1
        assert [r.edge.position for r in routes].count(1) == 1
    source = card('Independent', 'Creature', '\n'.join([LINES[0]] * 2))
    for order in [(1, 2), (2, 1)]:
        doc = packet(*(dict(STATIC, line=i, effects=[grant]) for i in order))
        graph = deck((source, doc))
        assert not graph.gaps
        assert sorted(r.edge.line for r in graph.discover_regulations(PLAY)) == [1, 2]


def test_candidate_at_rest_and_distinct_shared_allowance():
    text = 'Each player may play two additional basic lands on each of their turns.'
    grant = rule(text, dict(EXTRA, count=2), actor='either', fragment='t:land t:basic')
    doc = packet(dict(STATIC, effects=[effect(regulate=grant)]))
    graph = deck(
        (card('Shared', 'Enchantment', text), doc),
        (card('Desert', 'Land — Desert'), packet()),
        (card('Plains', 'Basic Land — Plains'), packet()),
    )
    (route,) = graph.discover_regulations(PLAY)
    assert isinstance(route, LandRegulation) and route.bound
    assert route.bound.rule.model_dump() == grant
    for position, want in [(2, True), (1, False), (None, None), (2, True)]:
        candidate = replace(DESERT, position=position, resolution=None, owner='q', zone='hand')
        assert route.evaluate(graph, PLAY, candidate, facts(route, controller='q')) is want
    foreign = replace(route, bound=replace(route.bound, line=2))
    with pytest.raises(ValueError):
        foreign.evaluate(graph, PLAY, DESERT, facts(route))


def test_migrate_only_a_supported_filter_and_an_exact_source():
    for changes in [{'fragment': ''}, {'fragment': 't:elf'}, {'fragment': 't:land or t:creature'}]:
        item = effect(ALLOW, subject=dict(OBJ, **changes))
        with pytest.raises(ValueError, match='/abilities/0/effects/0'):
            migration.migrate_land(dict(EMPTY, abilities=[dict(STATIC, effects=[item])]), [LINES[0]])
    for patch in [{'source_clause': 'Wrong citation'}, {'line': 2}]:
        with pytest.raises(ValueError, match='/abilities/0/effects/0'):
            migration.migrate_land(dict(EMPTY, abilities=[dict(STATIC, effects=[effect(ALLOW)], **patch)]), [LINES[0]])


def test_triggered_reveal_and_continuous_display_do_not_share_a_port():
    text = (
        "When this creature enters, reveal the top card of your library. If it's a land card, "
        'put it onto the battlefield. Otherwise, put that card into your hand.'
    )
    show = dict(
        ACTION,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        participants=[],
        triggers=[trigger('creature-enters-battlefield', subject='self')],
        effects=[effect(SHOW, result_id='shown', optional=False)],
    )
    graph = deck(oracle(), (card('Coiling Oracle', 'Creature — Snake Elf Druid', text), packet(show)))
    assert not graph.gaps
    assert not graph.select(Selector(0, 'card-revealed'))
    (reveal,) = graph.select(Selector(1, 'card-revealed', trigger='creature-enters-battlefield'))
    assert reveal.output and reveal.output.origin == 'library' and reveal.evidence == text
    assert not graph.discover_regulations(source=reveal)


def test_created_holder_and_catalog_agree_on_the_entire_default_name():
    """A name search may address either the token definition or its creation route."""
    from pipeline.transforms.strategy.fragments import compile_fragment

    graph = deck(hazezon())
    (holder,) = graph.tokens
    (definition,) = graph.token_cards
    assert holder.card_id == definition.card_id
    for subject in (definition.subject(), holder.subject()):
        assert compile_fragment('!"Sand Warrior Token"')(subject) is True
        assert compile_fragment('!"Creature — Sand Warrior"')(subject) is False
        assert compile_fragment('t:warrior t:sand')(subject) is True


@pytest.mark.parametrize('index,expected', [(1, True), (0, False)])
def test_top_permission_checks_the_face_proposed_for_play(index, expected):
    faces = [
        {'name': 'Bala Ged Recovery', 'type_line': 'Sorcery', 'oracle_text': ''},
        {'name': 'Bala Ged Sanctuary', 'type_line': 'Land', 'oracle_text': ''},
    ]
    modal = card(
        'Bala Ged Recovery // Bala Ged Sanctuary',
        'Sorcery // Land',
        layout='modal_dfc',
        card_faces=faces,
        selected_face=faces[index]['name'],
    )
    graph = deck(oracle(), (modal, packet()))
    assert not graph.gaps and graph.card_at_rest(1)['type_line'] == 'Sorcery'
    allowance, top = graph.discover_regulations(PLAY)
    assert isinstance(allowance, LandRegulation) and isinstance(top, LandRegulation)
    member = Member('land', 'object', position=1, owner='p', token=False, zone='library', facts={'library_rank': 1})
    assert top.evaluate(graph, PLAY, member, facts(top)) is expected
    assert allowance.evaluate(graph, PLAY, member, facts(allowance)) is expected
    assert top.evaluate(graph, PLAY, replace(member, owner='q'), facts(top)) is False
    assert top.evaluate(graph, PLAY, replace(member, facts={}), facts(top)) is (None if expected else False)
