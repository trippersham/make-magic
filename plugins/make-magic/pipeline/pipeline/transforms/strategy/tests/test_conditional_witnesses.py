"""Regression cases through the persisted author and deck consumer."""

from pathlib import Path

import pytest

from pipeline.transforms.strategy.card_rules import Branch
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.tests.test_conditional_edges import (
    LAND,
    TOKEN,
    Recorded,
    author,
    branch,
    card,
    end,
    hydrate,
    lands,
)


def report(path: Path, cards: list[dict], backend: Recorded):
    hydrate(path, cards, backend)
    return identify_engines({'cards': cards}, store_dir=path).conditional


@pytest.mark.parametrize('relation', [None, 'copy', 'independent'])
def test_copy_preserves_selected_spell_but_fresh_selection_does_not(tmp_path: Path, relation: str | None):
    cards = [
        card('Opt', 'Instant'),
        card('Denial', 'Instant'),
        card('Opt', 'Instant'),
        card('Copier', 'Creature', 'Copy target instant spell.'),
        card('Witness', 'Creature', 'Whenever you copy an instant, draw a card.'),
    ]
    backend = Recorded(
        Copier=[
            branch(
                'copy',
                end('spell-on-stack', 'any', 't:instant'),
                end('spell-copied', 'deck', 't:instant'),
                relation=relation,
            )
        ],
        Witness=[branch('payoff', end('spell-copied', 'any'), end('draw-a-card', 'player'))],
    )
    graph = report(tmp_path, cards, backend)
    hit = next(p for p in graph.paths if p.position == 0 and p.target.card == 'Copier')
    copies = [p for p in graph.downstream(hit) if p.target.card == 'Witness']
    assert [p.position for p in copies] == ([0, 1, 2] if relation == 'independent' else [0])
    assert all(p.producer.event == 'spell-copied' for p in copies)


def test_food_can_pay_for_a_sacrifice_without_becoming_a_creature_or_a_printed_card(tmp_path: Path):
    cards = [
        card(name, 'Artifact', text)
        for name, text in [
            ('Cook', 'Create a Food token.'),
            ('Enemy', 'An opponent creates a Food token.'),
            ('King', 'Sacrifice three Foods: Return this card.'),
            ('Feast', 'Whenever you sacrifice a Food, draw a card.'),
            ('Rites', 'Sacrifice a creature: Draw a card.'),
            ('Observer', 'Whenever a nontoken permanent is sacrificed, draw a card.'),
        ]
    ]
    sac = 'permanent-sacrificed'
    backend = Recorded(
        Cook=[branch('make', None, end(TOKEN, 'created', token_type='Artifact — Food'))],
        Enemy=[branch('make', None, end(TOKEN, 'created', actor='opponent', token_type='Artifact — Food'))],
        King=[branch('cost', None, end(sac, 'deck', 't:food', token=True), conditions=['Sacrifice three Foods.'])],
        Rites=[branch('cost', None, end(sac, 'deck', 't:creature'))],
        Feast=[branch('reward', end(sac, 'any', 't:food'), end('draw-a-card', 'player'))],
        Observer=[branch('reward', end(sac, 'any', token=False), end('draw-a-card', 'player'))],
    )
    graph = report(tmp_path, cards, backend)
    (pay,) = [p for p in graph.paths if p.event == sac]
    assert (pay.source.card, pay.target.card, pay.position) == ('King', 'Feast', None)
    assert pay.support and pay.support.card == 'Cook'
    assert pay.source.conditions == ('Sacrifice three Foods.',)


def test_sacrifice_can_lead_to_death_only_if_a_creature_reaches_the_graveyard(tmp_path: Path):
    cards = [
        card('Outlet', 'Artifact', 'Sacrifice a permanent.'),
        card('Plains', 'Land'),
        card('Blade', 'Artifact', 'Whenever a creature dies, draw a card.'),
        card('Bear', 'Creature'),
    ]
    backend = Recorded(
        Outlet=[branch('cost', None, end('permanent-sacrificed', 'deck'))],
        Blade=[branch('death', end('permanent-dies', 'any', 't:creature', 'either'), end('draw-a-card', 'player'))],
    )
    graph = report(tmp_path, cards, backend)
    (hit,) = [p for p in graph.paths if p.event == 'permanent-dies']
    assert hit.subject == 'Bear'
    assert hit.producer.event == 'permanent-sacrificed'
    assert 'graveyard' in ' '.join(hit.conditions)


def test_typed_entries_also_reach_general_entry_with_the_original_restrictions(tmp_path: Path):
    cards = [
        card('Search', 'Sorcery', 'Put a land onto the battlefield tapped.'),
        card('Forest', 'Land'),
        card('Stone', 'Artifact', 'Whenever a permanent enters, draw a card.'),
    ]
    backend = Recorded(
        Search=[branch('land', None, end(LAND, 'deck', origin='library'), conditions=['Enters tapped.'])],
        Stone=[branch('reward', end('permanent-enters-battlefield', 'any'), end('draw-a-card', 'player'))],
    )
    graph = report(tmp_path, cards, backend)
    (hit,) = [p for p in graph.paths if p.source.card == 'Search']
    assert hit.subject == 'Forest' and hit.source.conditions == ('Enters tapped.',)
    assert len([p for p in graph.paths if p.source.card == 'Forest']) == 1


def test_conditional_grant_keeps_printed_search_separate_from_effective_entry(tmp_path: Path):
    cards = [*lands(), card('Chanter', 'Creature', 'Lands you control are Deserts in addition to their other types.')]
    backend = author()
    backend.cards['Chanter'] = [branch('grant', None, end('type-granted', 'deck', 't:land', granted_type='Desert'))]
    backend.cards['Farseek'].append(branch('desert-search', None, end(LAND, 'deck', 't:desert', origin='library')))
    graph = report(tmp_path, cards, backend)
    direct = [p for p in graph.paths if p.target.card == 'Hazezon' and not p.support]
    assert {p.subject for p in direct} == {'Ruins'}
    extra = [p for p in graph.paths if p.target.card == 'Hazezon' and p.support]
    assert {(p.source.branch, p.subject) for p in extra} == {
        ('land-enters-battlefield', 'Foundry'),
        ('fetch', 'Foundry'),
    }
    assert {p.source.card for p in extra} == {'Reclaimer', 'Farseek', 'Foundry'}
    assert all(p.support and p.support.card == 'Chanter' for p in extra)
    assert cards[4]['type_line'] == 'Land — Plains Mountain'


def test_reject_impossible_relations():
    with pytest.raises(ValueError):
        Branch.model_validate(branch('fake', None, end('spell-copied', 'deck'), relation='copy'))
    with pytest.raises(ValueError):
        Branch.model_validate(
            branch('inject', None, end('type-granted', 'deck', 't:land', granted_type='Desert or t:plains'))
        )
    with pytest.raises(ValueError):
        Branch.model_validate(
            branch('free', end('counter-placed', 'any'), end('counter-placed', 'deck'), relation='modify')
        )


@pytest.mark.parametrize(
    ('text', 'closes'),
    [
        ('At the beginning of combat, if another Human entered, create a Human token.', False),
        ('{T}: Create a Human token if another Human entered.', False),
        ('Whenever another Human enters, create a Human token.', True),
    ],
)
def test_conditional_setup_is_not_automatic_recurrence(tmp_path: Path, text: str, closes: bool):
    cards = [card('Maker', 'Creature', text, role='commander'), card('Visitor', 'Creature — Human')]
    backend = Recorded(
        Maker=[
            branch(
                'create',
                end('creature-enters-battlefield', 'other', 't:human'),
                end(TOKEN, 'created', token_type='Creature — Human'),
            )
        ]
    )
    report(tmp_path, cards, backend)
    probe = identify_engines({'cards': cards}, store_dir=tmp_path).commander_loop
    assert probe and probe['closes'] is closes


def test_shared_type_grant_needs_zone_specific_evidence(tmp_path: Path):
    cards = [
        *lands(),
        card(
            'Grant',
            'Creature',
            'Lands you control and land cards you own elsewhere are Deserts in addition to their other types.',
        ),
    ]
    backend = author()
    backend.cards['Farseek'] = [branch('search', None, end(LAND, 'deck', 't:desert', origin='library'))]
    backend.cards['Grant'] = [
        branch('in-play', None, end('type-granted', 'deck', 't:land', granted_type='Desert', origin='battlefield')),
        branch(
            'owned',
            None,
            end(
                'type-granted',
                'deck',
                't:land',
                granted_type='Desert',
                guards=[{'bind': {'origin': {'ne': 'battlefield'}}}],
            ),
        ),
    ]
    g = report(tmp_path, cards, backend)
    (p,) = [p for p in g.paths if p.source.card == 'Farseek' and p.subject == 'Foundry']
    assert p.support and p.support.branch == 'in-play'
    assert p.origin_support and p.origin_support.branch == 'owned'
    assert all(p.support.branch == 'in-play' for p in g.paths if p.support)


def test_tapped_entry_does_not_follow_an_explicitly_untapped_entry(tmp_path: Path):
    cards = [
        card('Search', 'Sorcery', 'Put a land onto the battlefield tapped.'),
        card('Other', 'Sorcery', 'Put a land onto the battlefield untapped.'),
        card('Forest', 'Basic Land — Forest'),
        card('Amulet', 'Artifact', 'Whenever a permanent you control enters tapped, untap it.'),
    ]
    backend = Recorded(
        Search=[branch('fetch', None, end(LAND, 'deck'))],
        Other=[branch('fetch', None, end(LAND, 'deck'))],
        Amulet=[branch('untap', end('permanent-enters-battlefield', 'any'), end('untap', 'deck'))],
    )
    g = report(tmp_path, cards, backend)
    assert {p.source.card for p in g.paths} == {'Search'}
    assert 'Forest' in {p.source.card for p in g.unresolved}
    assert 'Other' not in {p.source.card for p in g.unresolved}


def test_counter_replacement_accepts_only_its_own_counter_kind(tmp_path: Path):
    cards = [
        card(
            'Scales',
            'Enchantment',
            'If one or more +1/+1 counters would be put on a creature you control, put twice that many instead.',
        ),
        card('Seed', 'Artifact Creature', 'Put a +1/+1 counter on this creature.'),
        card('Charge', 'Artifact Creature', 'Put a charge counter on this creature.'),
        card('Unknown', 'Creature', 'Put a counter on this creature.'),
    ]
    backend = Recorded(
        Scales=[
            branch(
                'modify',
                end('counter-placed', 'any', 't:creature'),
                end('counter-modified', 'deck', 't:creature'),
                relation='modify',
            )
        ],
        **{c['name']: [branch('put', None, end('counter-placed', 'self'))] for c in cards[1:]},
    )
    g = report(tmp_path, cards, backend)
    assert {p.source.card for p in g.paths} == {'Seed'}
    assert {p.source.card for p in g.unresolved} == {'Unknown'}


def test_opponent_draw_exception_remains_conditional(tmp_path: Path):
    cards = [
        card(
            'Watcher',
            'Creature',
            'Whenever an opponent draws a card except the first one they draw in each of their draw steps,'
            ' create a Snake token.',
        ),
        card('Hit', 'Creature', 'Whenever this creature deals combat damage to a player, that player draws a card.'),
        card('Other', 'Instant', 'An opponent draws a card.'),
    ]
    draw = end('draw-a-card', 'player', actor='opponent')
    backend = Recorded(
        Watcher=[branch('snake', draw, end(TOKEN, 'created', token_type='Creature — Snake'))],
        Hit=[branch('combat', end('combat-damage-dealt', 'self'), draw)],
        Other=[branch('unknown', None, draw)],
    )
    g = report(tmp_path, cards, backend)
    assert {p.source.card for p in g.paths} == {'Hit'}
    assert {p.source.card for p in g.unresolved} == {'Other'}
    from pipeline.transforms.strategy.conditional_edges import Observation

    event = Observation('draw-a-card', {'actor': 'opponent', 'first_in_own_draw_step': True}, {})
    assert event.check(g.paths[0].listener, holder='watcher') is False


def test_created_objects_keep_their_maker_through_another_event(tmp_path: Path):
    cards = [
        card('One', 'Sorcery', 'Create a Bear token.'),
        card('Two', 'Sorcery', 'Create a Bear token.'),
        card('Bear', 'Creature — Bear'),
        card('Tapper', 'Enchantment', 'Whenever a creature enters, tap it.'),
        card('Watcher', 'Artifact', 'Whenever a creature becomes tapped, draw a card.'),
    ]
    make = [branch('make', None, end(TOKEN, 'created', token_type='Creature — Bear'))]
    backend = Recorded(
        One=make,
        Two=make,
        Tapper=[
            branch(
                'tap',
                end('creature-enters-battlefield', 'any'),
                end('became-tapped', 'deck', 't:creature'),
                relation='same',
            )
        ],
        Watcher=[branch('reward', end('became-tapped', 'any', 't:creature'), end('draw-a-card', 'player'))],
    )
    g = report(tmp_path, cards, backend)
    starts = [p for p in g.paths if p.target.card == 'Tapper']
    assert len(starts) == 3
    for start in starts:
        (step,) = g.downstream(start)
        assert step.target.card == 'Watcher'
        assert step.participant == start.participant
    assert len({p.participant for p in starts}) == 3


def test_entry_cannot_supply_its_own_missing_graveyard_transition(tmp_path: Path):
    cards = [
        card(
            'Returner',
            'Creature',
            'When this creature enters, return target creature card from your graveyard to the battlefield.',
            role='commander',
        ),
        card('Other', 'Creature', 'When this creature enters, draw a card.'),
    ]
    enter = 'creature-enters-battlefield'
    backend = Recorded(
        Returner=[branch('return', end(enter, 'self'), end(enter, 'deck', 't:creature', origin='graveyard'))],
        Other=[branch('draw', end(enter, 'self'), end('draw-a-card', 'player'))],
    )
    g = report(tmp_path, cards, backend)
    assert {p.subject for p in g.paths if p.source.line} == {'Other'}
    assert any(p.subject == 'Returner' for p in g.unresolved)
    probe = identify_engines({'cards': cards}, store_dir=tmp_path).commander_loop
    assert probe and not probe['closes']


def test_other_creatures_are_relative_to_the_sacrifice_source(tmp_path: Path):
    cards = [
        card(
            'Bringer', 'Creature', 'When this creature enters, each player sacrifices all other creatures they control.'
        ),
        card('Listener', 'Creature', 'Whenever a creature dies, draw a card.'),
        card('Third', 'Creature'),
    ]
    backend = Recorded(
        Bringer=[
            branch(
                'sac',
                end('creature-enters-battlefield', 'self'),
                end('permanent-sacrificed', 'deck', 't:creature', guards=[{'bind': {'object': {'ne': '$listener'}}}]),
            )
        ],
        Listener=[branch('watch', end('permanent-dies', 'any', 't:creature'), end('draw-a-card', 'player'))],
    )
    g = report(tmp_path, cards, backend)
    assert {p.subject for p in g.paths if p.event == 'permanent-dies'} == {'Listener', 'Third'}
