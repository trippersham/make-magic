"""The same cast restrictions reach action discovery from a source or a proposed cast."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, EMPTY, RESULT, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

pytestmark = pytest.mark.skipif(not CANONICAL, reason='direct author')
MYREL = (
    "During your turn, your opponents can't cast spells or activate abilities of artifacts, creatures, or enchantments."
)
BRISELA = "Your opponents can't cast spells with mana value 3 or less."


def archive(rule):
    action = dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, provision=rule)])
    return dict(EMPTY, abilities=[action])


def migrate(raw):
    return migration.migrate_evidence(migration.migrate_operations(migration.migrate_requirements(raw)))[0]


@pytest.mark.parametrize(
    ('text', 'terms', 'guard', 'timing'),
    [
        (MYREL, {'kind': 'cast-prohibition', 'during': 'controller-turn'}, 'opponent', 'controller == turn_player'),
        (BRISELA, {'kind': 'cast-mana-value-prohibition', 'maximum': 3}, 'opponent && mana_value <= 3', None),
    ],
)
def test_ban_equivalence(text, terms, guard, timing):
    raw = archive(dict(terms, clause=text))
    saved = deepcopy(raw)
    wire = migrate(raw)
    assert raw == saved and migration.migrate_evidence(wire) == (wire, ())
    item = wire['abilities'][0]['effects'][0]
    assert 'provision' not in item
    assert item['regulate'] == {
        'operation': 'cast',
        'disposition': {'kind': 'prohibit'},
        'eligibility': guard,
        'timing': timing,
        'duration': 'while-source-applies',
        'limit': None,
        'clause': text,
    }
    with pytest.raises(ValidationError):
        Extraction.model_validate(migration.migrate_requirements(raw))
    graph = deck((card('Issuer', 'Creature', text), Extraction.model_validate(wire)))
    assert not graph.gaps
    (route,) = graph.regulations
    assert route.edge.output is None and route.edge.payment_id is None
    assert graph.discover_regulations(source=route.edge) == (route,)
    for mv, turn, roster, expected in [
        (3, 'a', ('b',), False),
        (3, 'a', (), True),
        (3, 'a', None, None),
        (4, 'a', ('b',), text == BRISELA),
        (3, 'b', ('b',), text == MYREL),
        (None, 'a', ('b',), False if text == MYREL else None),
        (3, None, ('b',), None if text == MYREL else False),
    ]:
        action = cast(actor='b', mana_value=mv)
        assert graph.discover_regulations(action) == (route,)
        witness = source(route, opponents=roster, turn_player=turn)
        assert route.bind(graph, action, witness).permits() is expected


def test_disposition_has_one_spelling_and_one_operation():
    terms = {
        'operation': 'cast',
        'kind': 'regulate',
        'clause': BRISELA,
        'duration': 'while-source-applies',
        'eligibility': 'opponent && mana_value <= 3',
        'timing': None,
        'limit': None,
        'consequence': {'kind': 'prohibit'},
    }
    wire = migrate(archive(terms))
    stored = wire['abilities'][0]['effects'][0]['regulate']
    assert 'consequence' not in stored and 'kind' not in stored
    for change in ({'operation': 'activate'}, {'kind': 'regulate'}, {'consequence': terms['consequence']}):
        broken = deepcopy(wire)
        broken['abilities'][0]['effects'][0]['regulate'].update(change)
        with pytest.raises(ValidationError):
            Extraction.model_validate(broken)


def test_activated_source_is_the_proposed_permanent():
    from pipeline.transforms.strategy.regulations import Activate

    rule = {
        'clause': MYREL,
        'kind': 'activation-prohibition',
        'during': 'controller-turn',
        'source_types': ['artifact', 'creature', 'enchantment'],
    }
    wire = migrate(archive(rule))
    assert wire['abilities'][0]['effects'][0]['regulate']['operation'] == 'activate'
    graph = deck((card('Myrel, Shield of Argive', 'Legendary Creature', MYREL), Extraction.model_validate(wire)))
    (route,) = graph.regulations
    for types, zone, allowed in [
        (('artifact', 'land'), 'battlefield', False),
        (('land',), 'battlefield', True),
        (('creature',), 'hand', True),
        (('creature',), None, None),
        (None, 'battlefield', None),
        (None, 'hand', True),
        (('artifact',), 'battlefield', False),
        (('enchantment',), 'battlefield', False),
    ]:
        proposal = Activate(
            kind='activate', actor='b', subject='artifact', source_zone=zone, source_types=types, mana_ability=True
        )
        assert route.bind(graph, proposal, source(route, opponents=('b',))).permits() is allowed


def test_resolved_timing_needs_priority_and_its_own_turn():
    from pipeline.transforms.strategy.regulations import resolve
    from pipeline.transforms.strategy.tests.test_ability_compiler import SPELL

    text = 'You may cast spells this turn as though they had flash.'
    rule = {'kind': 'casting-as-flash', 'clause': text, 'scope': 'spells-you-cast', 'until': 'end-of-turn'}
    raw = dict(EMPTY, abilities=[dict(SPELL, effects=[dict(RESULT, provision=rule)])])
    wire = migrate(raw)
    assert wire['abilities'][0]['effects'][0]['regulate']['disposition']['kind'] == 'allow-timing'
    graph = deck((card('Emergence effect', 'Instant', text), Extraction.model_validate(wire)))
    (route,) = graph.regulations
    for priority, current, expected in [
        (True, 't', True),
        (None, 't', None),
        (True, None, None),
        (True, 'later', False),
        (False, 't', False),
    ]:
        action = cast(priority=priority, origin='hand')
        witness = source(route, current_turn=current, effect_turn='t')
        decision = route.bind(graph, action, witness)
        assert resolve(graph, action, [decision], timing=False, ordinary=True) is expected
        assert resolve(graph, action, [decision], timing=False, ordinary=False) is False
        if expected:
            assert resolve(graph, action, [decision], timing=None, ordinary=True) is None


@pytest.mark.parametrize(
    ('rule', 'operation', 'wrong'),
    [
        ({'kind': 'activation-mana-any-color', 'source_types': ['creature']}, 'activate', 'cast'),
        ({'kind': 'attack-alone'}, 'attack', 'block'),
        ({'kind': 'combat-assignment-prohibition', 'until': 'end-of-combat'}, 'assign-combat-damage', 'attack'),
        (
            {
                'kind': 'generic-price-reduction',
                'scope': 'blitz',
                'per': {'kind': 'commander-casts', 'player': 'you', 'origin': 'command', 'period': 'game'},
            },
            'cast',
            'activate',
        ),
    ],
)
def test_specific_terms_cannot_cross_actions(rule, operation, wrong):
    from pipeline.transforms.strategy.ability_events import RegulateResult

    raw = archive(rule | {'clause': 'Printed restriction'})
    item = migrate(raw)['abilities'][0]['effects'][0]
    assert item['regulate']['operation'] == operation
    assert item['regulate']['disposition']['kind'] == rule['kind']
    assert RegulateResult.model_validate(item).rule.kind == rule['kind']
    item['regulate']['operation'] = wrong
    with pytest.raises(ValidationError):
        RegulateResult.model_validate(item)


def test_direct_examples_do_not_teach_the_retired_action_envelope():
    from pipeline.transforms.strategy import provision_regulation as terms
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
    from pipeline.transforms.strategy.tests.test_ability_author import SOURCE

    defs = Extraction.model_json_schema()['$defs']
    prompt = ability_prompt(card_input(SOURCE))
    assert 'effects[].regulate' in prompt
    assert 'offer on its provision' not in prompt
    for model in (terms.ActivationRule, terms.CastRule):
        (example,) = defs[model.__name__]['examples']
        assert 'disposition' in example and 'kind' not in example
        assert model.model_validate(example).model_dump_json(by_alias=True) in prompt
    for name in ('CastManaValueProhibition', 'CastProhibition', 'ActivationProhibition', 'CastingAsFlash'):
        assert name not in defs


@pytest.mark.parametrize('role', ['source', 'action', 'recipient'])
def test_a_payment_replacement_can_only_name_the_exact_mana_result(role):
    from pipeline.transforms.strategy.provision_foundry import PaidSpellResolutionExile
    from pipeline.transforms.strategy.tests.test_provision_foundry import rule_data

    raw = rule_data()
    raw['mana']['role'] = role
    with pytest.raises(ValidationError):
        PaidSpellResolutionExile.model_validate(raw)


def test_linked_exile_reference_defaults_have_one_meaning():
    from pipeline.transforms.strategy.provision_foundry import LinkedPaidExileOffer, PaidSpellResolutionExile
    from pipeline.transforms.strategy.tests.test_ability_compiler import ref
    from pipeline.transforms.strategy.tests.test_provision_foundry import rule_data

    mana = rule_data()
    offer: dict = {
        'kind': 'linked-paid-exile-offer',
        'clause': 'You may cast cards exiled with this artifact without paying their mana costs.',
        'producer': ref('deposit'),
        'exile_group': 'stored',
        'optional': True,
        'window': 'during-resolution',
        'mana_cost': 'waived',
    }
    for model, declaration, name, explicit in (
        (PaidSpellResolutionExile, mana, 'mana', 'subject'),
        (LinkedPaidExileOffer, offer, 'producer', 'action'),
    ):
        implicit = model.model_validate(declaration)
        declaration[name]['role'] = explicit
        assert implicit == model.model_validate(declaration)
        declaration[name]['from'] = 'other'
        assert implicit != model.model_validate(declaration)


def test_paid_static_permission_never_creates_an_exercise_of_the_permission():
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.regulations import resolve
    from pipeline.transforms.strategy.tests.test_direct_price import PAID, TEXT
    from pipeline.transforms.strategy.tests.test_station_regulation import RULE

    source_card = card('Exploration Broodship', 'Artifact — Spacecraft', TEXT)
    raw = migration.migrate_costs(dict(EMPTY, abilities=[deepcopy(PAID)]))
    old = deck((source_card, Extraction.model_validate(migrate(raw))))
    assert old.gaps and not old.select(Selector(0, 'spell-cast'))
    # Eligibility and limit require a separate, typed authoring decision.
    raw['abilities'][0]['effects'] = [dict(RESULT, provision=RULE, payment='fee')]
    graph = deck((source_card, Extraction.model_validate(migrate(raw))))
    assert not graph.gaps and not graph.select(Selector(0, 'spell-cast'))
    (route,) = graph.regulations
    for prior, paid, expected in [(0, True, True), (0, False, False), (1, True, False), (None, True, None)]:
        action = cast()
        decision = route.bind(graph, action, source(route))
        assert route.origin_price is not None
        prices = frozenset([route.origin_price] if paid else [])
        assert (
            resolve(graph, action, [decision], ordinary=False, prior=[(decision, prior)], origin_prices=prices)
            is expected
        )


def test_self_timing_agrees_with_printed_flash_for_the_proposed_spell():
    from pipeline.transforms.strategy.regulations import resolve

    text = 'You may cast this spell as though it had flash.'
    raw = archive({'kind': 'casting-as-flash', 'scope': 'self', 'until': 'while-source-applies', 'clause': text})
    graph = deck((dict(card('Necromancy', 'Enchantment', text), cmc=3), Extraction.model_validate(migrate(raw))))
    (route,) = graph.regulations
    for mv, permanent, window, expected in [
        (3, True, False, True),
        (2, True, False, False),
        (3, False, False, False),
        (3, True, None, None),
    ]:
        action = cast(subject='0', origin='hand', mana_value=mv, permanent_spell=permanent)
        decision = route.bind(graph, action, source(route))
        assert resolve(graph, action, [decision], ordinary=True, timing=window) is expected


def test_timing_permission_needs_its_own_draw_even_when_active():
    from dataclasses import replace

    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.regulations import resolve
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, packet
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

    clause = 'you may cast spells this turn as though they had flash.'
    rule = {
        'operation': 'cast',
        'clause': clause,
        'disposition': {'kind': 'allow-timing'},
        'eligibility': 'actor == controller',
        'duration': 'end-of-turn',
        'timing': None,
        'limit': None,
    }
    row = spell([], effect(DRAW, result_id='drawn'))
    row['effects'].append(effect(regulate=rule, requires=[{'succeeded': 'drawn'}]))
    graph = deck(
        (card('Emergence effect', 'Instant', 'Draw a card. If you do, ' + clause), packet(row)),
        (card('Other draw', 'Sorcery', 'Draw a card.'), packet(spell([], effect(DRAW)))),
    )
    assert not graph.gaps
    action = cast(origin='hand')
    (route,) = graph.regulations_for(action)
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert graph.requires(route.edge) == (draw,)
    remaining = tuple(e for e in graph.abilities if e is not draw)
    witness = source(route, current_turn='t', effect_turn='t')
    decision = route.bind(graph, action, witness)
    for extra, expected in [((draw,), True), ((), None), ((replace(draw),), None), ((draw,), True)]:
        view = replace(graph, abilities=remaining + extra)
        assert resolve(view, action, [decision], timing=False, ordinary=True) is expected
        assert route.bind(view, action, witness).permits() is expected
        expired = source(route, current_turn='later', effect_turn='t')
        assert route.bind(view, action, expired).permits() is False
        assert resolve(view, action, [decision], timing=False, ordinary=False) is False
