"""A printed allowance or visible library position supplies no actual play."""

import json

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import card_extraction
from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.ability_events import PlayResult, RevealResult
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_rules import Branch
from pipeline.transforms.strategy.conditional_edges import compile_graph
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card

STATIC = dict(ACTION, kind='static', modifies=None)
LAND = dict(OBJ, fragment='t:land')
ALLOW = dict(
    RESULT,
    event='card-played',
    subject=LAND,
    actor='you',
    attribute='play-additional-land',
    additional_plays=1,
    until='while-source-applies',
    from_top=None,
)
TOP = dict(ALLOW, subject=dict(LAND, zone='library'), attribute=None, additional_plays=None, from_top=True)
SHOW = dict(RESULT, event='card-revealed', subject=dict(OBJ, zone='library'), from_top=True)
LINES = [
    'You may play an additional land on each of your turns.',
    'Play with the top card of your library revealed.',
    'You may play lands from the top of your library.',
]


def test_library_permissions_retain_their_own_sources_without_supplying_events():
    source = card('Guide', 'Creature', '\n'.join(LINES))
    doc = packet(
        dict(STATIC, effects=[ALLOW], conditions=['on each of your turns']),
        dict(STATIC, line=2, effects=[dict(SHOW, line=2)]),
        dict(STATIC, line=3, effects=[dict(TOP, line=3)], moves_library=True),
    )
    result = graph((card('Field', 'Land'), packet()), (source, doc), watcher('land-enters-battlefield'))
    assert not result.incomplete
    abilities = [a for a in result.abilities if a.position == 1]
    assert [(a.source_id.line, a.evidence) for a in abilities] == list(enumerate(LINES, 1))
    assert all(a.output is None and a.trigger is None and a.activation is None for a in abilities)
    assert [a.permission for a in abilities] == [a.effects[0] for a in doc.abilities]
    allowance, reveal, play = abilities
    assert isinstance(allowance.permission, PlayResult) and allowance.permission.additional_plays == 1
    assert isinstance(reveal.permission, RevealResult) and reveal.permission.from_top
    assert isinstance(play.permission, PlayResult) and play.permission.from_top and not play.permission.additional_plays
    assert [p.source.position for p in result.paths] == [0]


@pytest.mark.parametrize(
    ('text', 'player', 'count'),
    [
        ('Each player may play an additional land on each of their turns.', 'either', 1),
        ('You may play two additional lands on each of your turns.', 'you', 2),
    ],
)
def test_extra_land_count_is_evidence_on_one_ability(text, player, count):
    doc = packet(dict(STATIC, effects=[dict(ALLOW, actor=player, additional_plays=count)]))
    result = graph((card('Allowance', 'Enchantment', text), doc))
    assert not result.incomplete
    (ability,) = result.abilities
    assert isinstance(ability.permission, PlayResult)
    assert (ability.permission.actor, ability.permission.additional_plays) == (player, count)
    assert not ability.output and not ability.payment_id


@pytest.mark.parametrize(
    ('line', 'effect'),
    [
        (0, dict(ALLOW, additional_plays=2)),
        (0, dict(ALLOW, attribute=None, additional_plays=None)),
        (0, dict(ALLOW, actor='either')),
        (0, dict(ALLOW, until='end-of-turn')),
        (0, dict(ALLOW, subject=dict(LAND, zone='hand'))),
        (0, dict(ALLOW, subject=dict(OBJ, fragment='t:basic t:land'))),
        (0, dict(ALLOW, result_id='free')),
        (1, dict(SHOW, from_top=None)),
        (1, dict(SHOW, subject=dict(OBJ, zone='hand'))),
        (1, dict(SHOW, subject=dict(LAND, zone='library'))),
        (1, TOP),
        (2, SHOW),
        (2, dict(TOP, actor=None)),
        (2, dict(TOP, from_top=None)),
        (2, dict(TOP, subject=dict(OBJ, zone='library'))),
        (2, dict(TOP, subject=dict(LAND, zone='graveyard'))),
        (2, dict(TOP, additional_plays=1)),
    ],
)
def test_incomplete_or_conflicting_permission_never_falls_through_to_a_use(line, effect):
    raw = compile_abilities(packet(dict(STATIC, effects=[effect])), [LINES[line]], source_name='Guide')
    assert raw.unsupported == [1] and raw.diagnostics
    assert not raw.compile().branches


def test_allowance_is_not_a_receipt_for_a_card_and_does_not_hide_the_draw():
    lines = ['You may play an additional land this turn.', 'Draw a card.']
    extra = dict(ALLOW, until='end-of-turn', conditions=['this turn'])
    doc = packet(dict(SPELL, effects=[extra, dict(DRAW, line=2)], moves_library=True))
    source = card('Journey', 'Sorcery', '\n'.join(lines))
    result = graph((source, doc), watcher('draw-a-card', subject='player'))
    assert not result.incomplete
    allowance, draw = [a for a in result.abilities if a.position == 0]
    assert allowance.action_id == draw.action_id and allowance.action_id is not None
    assert allowance.permission == doc.abilities[0].effects[0] and not allowance.output
    assert [(p.source.line, p.event) for p in result.paths if p.source.position == 0] == [(2, 'draw-a-card')]
    bad = packet(dict(SPELL, effects=[dict(extra, result_id='land'), dict(DRAW, line=2)]))
    raw = compile_abilities(bad, lines, source_name='Journey')
    assert raw.unsupported == [1]
    assert [(b.line, b.output.event) for b in raw.compile().branches if b.output] == [(2, 'draw-a-card')]


def test_permission_cannot_be_authored_through_the_legacy_envelope():
    with pytest.raises(ValidationError):
        Effect.model_validate({'output': None, 'permission': ALLOW})
    with pytest.raises(ValidationError):
        Branch.model_validate({'line': 1, 'branch': 'play', 'trigger': None, 'output': None, 'permission': ALLOW})
    assert 'permission' not in Effect.model_json_schema()['properties']
    assert 'permission' not in Branch.model_json_schema()['properties']


def test_bad_refresh_preserves_checked_permissions_and_no_library_supply(tmp_path):
    source = card('Guide', 'Creature', '\n'.join(LINES))

    class Saved:
        calls = 0

        def generate(self, prompt, *, schema):
            assert json.loads(prompt.splitlines()[-1]) == card_extraction.card_input(source)
            self.calls += 1
            last = TOP if self.calls == 1 else dict(TOP, from_top=None)
            return packet(
                dict(STATIC, effects=[ALLOW]),
                dict(STATIC, line=2, effects=[SHOW]),
                dict(STATIC, line=3, effects=[last]),
            ).model_dump_json(by_alias=True)

    backend = Saved()

    def read(force=False):
        return card_extraction.materialize_card_edges(
            [source], model_id='offline', backend=backend, store_dir=tmp_path, force=force
        )

    first = read()
    snapshot = compile_graph([source], first, set(load_assets().events))
    assert not snapshot.gaps and len(snapshot.abilities) == 3
    assert not [(a, p) for a, p in snapshot.supplies if a.line]
    with pytest.raises(ValueError, match='replace'):
        read(True)
    warm = read()
    assert warm == first and backend.calls == 2
    assert compile_graph([source], warm, set(load_assets().events)).abilities == snapshot.abilities


def test_reveal_of_a_found_card_keeps_the_original_selection():
    found = dict(
        RESULT,
        event='search-library',
        subject=ref('you'),
        found=dict(LAND, zone='library'),
        maximum=1,
        library_owner=None,
        result_id='found',
    )
    reveal = dict(SHOW, subject=ref('found', 'found'), from_top=None)
    doc = packet(dict(SPELL, effects=[found, reveal]))
    source = card('Seek', 'Sorcery', 'Search your library for a land card and reveal it.')
    result = graph((source, doc), (card('Field', 'Land'), packet()), watcher('card-revealed', actor='either'))
    assert not result.incomplete
    assert [(p.subject, p.event) for p in result.paths] == [('Field', 'card-revealed')]


def test_named_exile_remains_the_play_origin_despite_an_earlier_library_reference():
    line = 'Exile a card from the top of your library. You may play that card this turn.'
    exile = dict(RESULT, event='card-exiled', subject=dict(OBJ, zone='library'), result_id='gone')
    play = dict(TOP, from_top=None, subject=ref('gone'), until='end-of-turn')
    raw = compile_abilities(packet(dict(SPELL, effects=[exile, play])), [line], source_name='Offer')
    assert not raw.diagnostics
    first, second = raw.compile().branches
    assert second.from_results == (first.branch,)
    assert second.output and (second.output.event, second.output.origin) == ('card-played', 'exile')


@pytest.mark.parametrize('position', [True, None])
def test_unverified_one_shot_top_reveal_cannot_select_any_card_in_the_library(position):
    reveal = dict(SHOW, from_top=position)
    line = 'Reveal the top card of your library.'
    raw = compile_abilities(packet(dict(SPELL, effects=[reveal])), [line], source_name='Look')
    assert raw.unsupported == [1] and not raw.compile().branches


def test_a_declared_modifier_cannot_supply_a_standalone_allowance():
    from pipeline.transforms.strategy.tests.test_ability_compiler import trigger

    doc = packet(dict(STATIC, modifies=trigger('land-enters-battlefield'), effects=[ALLOW]))
    raw = compile_abilities(doc, [LINES[0]], source_name='Change')
    assert raw.unsupported == [1] and not raw.compile().branches


@pytest.mark.parametrize(
    ('text', 'base', 'grant', 'fragment'),
    [
        (
            'This turn, you may play three additional basic lands.',
            SPELL,
            dict(ALLOW, additional_plays=3, until='end-of-turn', conditions=['This turn']),
            't:land t:basic',
        ),
        (
            'On each of your turns, you may play one additional Desert land.',
            STATIC,
            ALLOW,
            't:desert t:land',
        ),
        (
            'You may play snow lands from the top of your library.',
            STATIC,
            TOP,
            't:land t:snow',
        ),
    ],
)
def test_restricted_permission_preserves_the_authored_filter_and_rejects_a_broader_one(text, base, grant, fragment):
    subject = dict(grant['subject'], fragment=fragment)
    doc = packet(dict(base, effects=[dict(grant, subject=subject)]))
    source = card('Grant', 'Sorcery' if base == SPELL else 'Creature', text)
    result = graph((source, doc))
    assert not result.incomplete
    (ability,) = result.abilities
    assert ability.permission == doc.abilities[0].effects[0]
    assert ability.evidence == text and ability.output is None
    for selector in ('t:land', 't:land t:forest'):
        weaker = dict(grant, subject=dict(subject, fragment=selector))
        raw = compile_abilities(packet(dict(base, effects=[weaker])), [text], source_name='Grant')
        assert raw.unsupported == [1] and not raw.compile().branches


@pytest.mark.parametrize(
    'text',
    [
        'Your opponents may play lands from the top of your library.',
        'You may play lands from the top of your library only during combat.',
        'You may play lands from the top of your graveyard.',
        'You may play lands from the top of each library.',
        'You may look at the top card of your library any time.',
        'If you control a Forest, you may play lands from the top of your library.',
        'Other creatures have "You may play lands from the top of your library."',
    ],
)
def test_similar_words_cannot_corroborate_an_unrestricted_permission(text):
    raw = compile_abilities(packet(dict(STATIC, effects=[TOP])), [text], source_name='Near miss')
    assert raw.unsupported == [1] and not raw.compile().branches


@pytest.mark.parametrize('grant', [TOP, SHOW])
def test_substituted_holder_cannot_hide_a_missing_top_position(grant):
    line = LINES[2 if grant == TOP else 1]
    doc = packet(dict(STATIC, effects=[dict(grant, from_top=None, subject=ref('self'))]))
    raw = compile_abilities(doc, [line], source_name='Holder')
    assert raw.unsupported == [1] and not raw.compile().branches


def test_unrelated_additional_instruction_cannot_suppress_a_hand_reveal():
    show = dict(SHOW, from_top=None, subject=dict(OBJ, zone='hand', controller='you'))
    text = 'Reveal a card from your hand. You may play an additional land this turn.'
    raw = compile_abilities(
        packet(dict(SPELL, effects=[show]), unsupported=[{'line': 1, 'reason': 'Partial'}]), [text], source_name='Study'
    )
    (branch,) = raw.compile().branches
    assert branch.output and (branch.output.event, branch.output.origin) == ('card-revealed', 'hand')


@pytest.mark.parametrize(
    ('text', 'supported'),
    [
        ('You play with the top card of your library revealed.', True),
        ('Each player plays with the top card of their library revealed.', False),
        ('Play with the top card of your library revealed during your turn.', False),
        ('Play with the top two cards of your library revealed.', False),
        ('You may look at the top card of your library.', False),
    ],
)
def test_continuous_reveal_needs_the_same_player_position_and_scope(text, supported):
    doc = packet(dict(STATIC, effects=[SHOW]))
    result = graph((card('Display', 'Artifact', text), doc))
    if supported:
        assert not result.incomplete
        (display,) = result.abilities
        assert display.permission == doc.abilities[0].effects[0] and display.output is None
    else:
        assert result.incomplete == (0,) and not result.abilities
