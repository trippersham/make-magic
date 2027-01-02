"""Exercise conditional self grants, copy defaults, search limits and sibling resolution."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, TOKEN, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_land import BROOD, extra
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect, spell
from pipeline.transforms.strategy.tests.test_wc_saga_evidence import search_chapter
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import chandra

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses the canonical direct author')


@pytest.mark.parametrize('key,bad', [('tapped', True), ('counter_count', 1)])
def test_populate_does_not_copy_status_or_counters(key, bad):
    make = effect(MAKE, quantity=1, subject=dict(TOKEN, controller='you'))
    spirit = card('Maker', 'Sorcery', 'Create a 1/1 colorless Spirit creature token.')
    doc = packet(spell([], make), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    copy = effect(make, definition=None, rule='populate', result_id=None)
    board = deck((spirit, doc), (card('Grow', 'Sorcery', 'Populate.'), packet(spell([], copy))))
    assert not board.gaps
    (edge,) = board.select(Selector(1, 'token-created'))
    assert edge.template
    original = f'token:{edge.template}'
    current = {
        'type_line': 'Creature — Spirit',
        'zone': 'battlefield',
        'controller': 'you',
        'token': True,
        'tapped': True,
        'counter_count': 1,
    }
    facts = {'actor': 'you', 'original': original, 'object': 'new', 'object_controller': 'you', 'token': True}

    def resolve(**changes):
        event = Observation('token-created', facts | changes, {'new': SPIRIT}, {original: current})
        return board.replace_pending(edge, event, ())

    assert resolve(tapped=False, counter_count=0).permitted is True
    assert resolve(**{key: bad}).permitted is False
    assert resolve(original='other').permitted is False
    observed = resolve().observed
    assert observed and observed.facts['tapped'] is False


def broodship(**printed):
    """Keep the 3+ land allowance separate from the creature and flying grants at 8+."""
    source, doc = extra(BROOD)
    grant = effect(event='type-granted', subject=ref('self'), granted_type='creature', optional=False)
    wing = effect(
        event='ability-granted',
        subject=ref('self'),
        grant={'keyword': 'flying'},
        until='while-source-applies',
        optional=False,
    )
    action = dict(STATIC, line=3, effects=[grant, wing])
    return dict(source, **printed), packet(*doc.abilities, action, keywords=doc.keywords[:1])


@pytest.fixture
def band():
    board = deck(broodship())
    assert not board.gaps
    (edge,) = board.select(Selector(0, 'type-granted'))
    return board, edge


def test_station_band_requires_a_battlefield_holder(band):
    board, edge = band
    facts = RestrictionFacts(edge.source_id, '0', charge_counters=8)
    assert board.check_restrictions(edge, facts).possible is True
    assert board.check_restrictions(edge, replace(facts, zone_at_resolution='hand')).possible is False
    assert board.check_restrictions(edge, replace(facts, source_remained=False)).possible is False
    assert board.check_restrictions(edge, replace(facts, zone_at_resolution='battlefield')).possible is True


def test_station_projects_the_printed_base_only_on_the_active_creature_grant():
    board = deck(broodship(power='4', toughness='4'))
    assert not board.gaps
    (land,) = board.select(Selector(0, source_line=2))
    (grant,) = board.select(Selector(0, 'type-granted'))
    (flying,) = board.select(Selector(0, 'ability-granted'))

    def check(edge, count, holder: str | None = '0', zone: str | None = 'battlefield'):
        facts = RestrictionFacts(edge.source_id, holder, charge_counters=count, zone_at_resolution=zone)
        return board.check_restrictions(edge, facts)

    for count, lower, upper in [
        (None, None, None),
        (2, False, False),
        (3, True, False),
        (7, True, False),
        (8, True, True),
        (9, True, True),
        (7, True, False),
    ]:
        play, body, wing = (check(edge, count) for edge in (land, grant, flying))
        assert play.possible is lower and body.possible is wing.possible is upper
        assert play.station_base is wing.station_base is None
        if upper:
            base = body.station_base
            assert base and (base.power, base.toughness) == (4, 4)
        else:
            assert body.station_base is None
    assert check(grant, 8, holder='other').station_base is None
    assert check(grant, 8, zone='hand').station_base is None
    assert check(grant, 8, zone=None).station_base is None
    assert check(grant, 8, holder=None).station_base is None
    hidden = replace(board, _withheld=frozenset({grant.key}))
    active = RestrictionFacts(grant.source_id, '0', charge_counters=8, zone_at_resolution='battlefield')
    assert hidden.check_restrictions(grant, active).station_base is None


@pytest.mark.parametrize('printed', [{}, {'power': '4'}, {'toughness': '4'}, {'power': '*', 'toughness': 4}])
def test_station_missing_box_does_not_disable_the_type_grant(printed):
    # Vary only the second copy's stat box to expose swapped or borrowed values.
    board = deck(broodship(**printed), broodship(power=0, toughness='5'))
    for pos in (1, 0):
        (edge,) = board.select(Selector(pos, 'type-granted'))
        facts = RestrictionFacts(edge.source_id, edge.object_id, charge_counters=8, zone_at_resolution='battlefield')
        result = board.check_restrictions(edge, facts)
        assert result.possible is True
        base = result.station_base
        if pos:
            assert base and (base.power, base.toughness) == (0, 5)
        else:
            assert base is None


def test_station_type_grant_preserves_artifact(band):
    board, edge = band

    def check(typ, zone='battlefield'):
        pending = Observation(
            'type-granted',
            {'actor': 'you', 'object': '0', 'origin': 'battlefield'},
            {'0': board.cards[0]},
            {'0': {'type_line': typ, 'zone': zone}},
        )
        return board.bind_pending(edge, pending)[0]

    assert check('Artifact Creature — Spacecraft') is True
    assert check('Creature — Spacecraft') is False
    assert check('Artifact — Spacecraft') is False
    assert check('Artifact Creature — Spacecraft', 'hand') is False
    assert check(None) is None
    assert check('Legendary Artifact Creature — Spacecraft') is True


@pytest.mark.parametrize('change', [{'object_owner': 'opponent'}, {'quantity': 2}])
def test_one_find_in_the_declared_library(change):
    source, action = search_chapter()
    chapters = deck((source, declaration(action)))
    (search,) = chapters.select(Selector(0, 'search-library'))
    facts = {
        'actor': 'you',
        'object': 'ring',
        'origin': 'library',
        'token': False,
        'object_owner': 'you',
        'quantity': 1,
    }
    cards = {'ring': {'type_line': 'Artifact', 'mana_cost': '{1}'}}

    def find(**changes):
        return chapters.bind_pending(search, Observation('search-library', facts | changes, cards, cards))[0]

    assert find() is True
    assert find(**change) is False
    assert find(object_owner=None) is None
    assert find(quantity=0) is False
    assert find() is True


@pytest.mark.parametrize('overfull', [True, False])
def test_sibling_mana_needs_a_legal_assignment_and_any_chosen_target_to_survive(overfull):
    board = deck(chandra())
    (mana,) = board.select(Selector(0, 'mana-produced', 1))
    body = {'type_line': 'Planeswalker'}
    walker = Member('walker', 'object', zone='battlefield', controller='B', resolution=body)

    def resolve(*members):
        proof = ParticipantEvidence(mana, {'chosen': members}, {}, 'A')
        facts = {'actor': 'you', 'source': '0', 'object': '0', 'stack_identity': 'use'}
        current = {m.identity: m.resolution for m in members if m.resolution is not None}
        event = Observation('mana-produced', facts, {'walker': body}, current, participants=proof)
        return board.replace_pending(mana, event, ()).permitted

    assert resolve() is True
    assert resolve(Member('A', 'player')) is True
    assert resolve(replace(walker, resolution=None)) is None
    assert resolve(walker) is True
    if overfull:
        assert resolve(walker, replace(walker, identity='other')) is False
    else:
        assert resolve(replace(walker, resolution={'type_line': 'Land'})) is False
    assert resolve(walker) is True


def test_origin_grant_does_not_supply_priority():
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.ability_migration import migrate_costs
    from pipeline.transforms.strategy.regulations import resolve
    from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, RESULT
    from pipeline.transforms.strategy.tests.test_direct_price import PAID, TEXT
    from pipeline.transforms.strategy.tests.test_station_regulation import RULE
    from pipeline.transforms.strategy.tests.test_wc_action_permissions import migrate
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

    raw = migrate_costs(dict(EMPTY, abilities=[dict(PAID, effects=[dict(RESULT, provision=RULE, payment='fee')])]))
    doc = Extraction.model_validate(migrate(raw))
    board = deck((card('Exploration Broodship', 'Artifact — Spacecraft', TEXT), doc))
    (grant,) = board.regulations
    for priority in (True, False, None, True):
        action = cast(priority=priority)
        decision = grant.bind(board, action, source(grant))
        assert decision.permits(prior=0) is True
        assert resolve(board, action, [decision], timing=True, ordinary=False, prior=[(decision, 0)]) is priority
