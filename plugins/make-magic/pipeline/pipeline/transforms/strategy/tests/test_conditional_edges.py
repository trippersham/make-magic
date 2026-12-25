"""Contract tests through the same author, durable store and report used by a deck."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.tests.branch_fixtures import branches as branch_fixture

LAND = 'land-enters-battlefield'
ENTER = 'creature-enters-battlefield'
TAP = 'became-tapped'
CAST = 'spell-cast'
TOKEN = 'token-created'


def card(name: str, line: str, text: str = '', **extra: Any) -> dict:
    return dict(name=name, oracle_id=name, type_line=line, oracle_text=text, otags=[], cmc=0, **extra)


def end(event: str, subject: str, fragment: str = '', actor: str = 'you', **fields: Any) -> dict:
    return dict(event=event, subject=subject, fragment=fragment, actor=actor, **fields)


def branch(key: str, incoming: dict | None, outgoing: dict, line: int = 1, **extra: Any) -> dict:
    return dict(line=line, branch=key, trigger=incoming, output=outgoing, **extra)


class Recorded:
    """The author gets only a single card. It never sees its neighbors or test verdicts."""

    def __init__(self, **cards: list[dict]) -> None:
        self.cards = cards
        self.calls: list[str] = []

    def synthesize(self, prompt: str) -> str:
        request = json.loads(prompt.splitlines()[-1])
        assert 'role' not in request and 'deck' not in request
        name = request['name']
        self.calls.append(name)
        return json.dumps({'branches': self.cards[name], 'unsupported': []})


def hydrate(path: Path, cards: list[dict], backend: Recorded, *, force: bool = False):
    return replay_card_edges(
        cards, replay_branches=True, backend=backend, model_id='recorded', store_dir=path, force=force
    )


def lands():
    commander = card(
        'Hazezon', 'Legendary Creature', 'Whenever a Desert you control enters, create two Warriors.', role='commander'
    )
    return [
        commander,
        card('Reclaimer', 'Creature', 'Search for a land.'),
        card('Farseek', 'Sorcery', 'Search for a Plains.'),
        card('Ruins', 'Land — Desert'),
        card('Foundry', 'Land — Plains Mountain'),
    ]


def author():
    return Recorded(
        Hazezon=[
            branch('warriors', end(LAND, 'any', 't:desert'), end(TOKEN, 'created', token_type='Creature — Warrior'))
        ],
        Reclaimer=[branch('fetch', None, end(LAND, 'deck', 't:land', origin='library'))],
        Farseek=[branch('fetch', None, end(LAND, 'deck', 't:land t:plains', origin='library'))],
    )


def test_one_extraction_per_card_and_filtered_static_join(tmp_path: Path):
    cards = lands()
    backend = author()
    hydrate(tmp_path, [*cards, cards[0]], backend)
    hydrate(tmp_path, list(reversed(cards)), backend)
    assert sorted(backend.calls) == ['Farseek', 'Hazezon', 'Reclaimer']
    report = identify_engines({'cards': cards}, store_dir=tmp_path)
    paths = report.conditional.paths
    assert {(p.source.card, p.subject) for p in paths if p.target.branch == 'warriors'} == {
        ('Ruins', 'Ruins'),
        ('Reclaimer', 'Ruins'),
    }
    assert report.conditional == identify_engines({'cards': cards}, store=load_store(tmp_path)).conditional
    # A corrected filter replaces the complete record and its prior support.
    backend.cards['Hazezon'][0]['trigger']['fragment'] = 't:plains'
    hydrate(tmp_path, [cards[0]], backend, force=True)
    report = identify_engines({'cards': cards}, store_dir=tmp_path)
    assert {p.source.card for p in report.conditional.paths if p.target.branch == 'warriors'} == {
        'Foundry',
        'Reclaimer',
        'Farseek',
    }


def test_parallel_abilities_keep_each_subject_and_consequence(tmp_path: Path):
    deck = json.loads((Path(__file__).parent / 'fixtures/comparison_decks/wakanda.json').read_text())
    tc = deck['cards'][0]
    produce = end(TOKEN, 'created', token_type='Artifact — Vibranium')
    backend = Recorded(
        **{
            tc['name']: [
                branch('entry', end(ENTER, 'self'), produce),
                branch('attack', end('creature-attacks', 'self'), produce),
                branch('counters', end(CAST, 'any', 't:artifact mv>=4'), end('counter-placed', 'self'), line=2),
            ]
        }
    )
    hydrate(tmp_path, [tc], backend)
    report = identify_engines(deck, store_dir=tmp_path)
    paths = report.conditional.paths
    producers = {row['event']: row['producers'] for row in report.raw_isolation['engines']}
    assert 'spell-cast-to-counter-placed' in producers['counter-placed']
    assert 'spell-cast-to-token-created' not in producers['token-created']
    assert {p.target.branch for p in paths} == {'entry', 'attack', 'counters'}
    hits = {p.subject for p in paths if p.event == CAST}
    assert 'Sol Ring' not in hits
    assert {p.target.branch for p in paths if p.event == CAST} == {'counters'}
    expected = {
        c['name']
        for c in deck['cards']
        if 'Artifact' in c['type_line'].split()
        and c['cmc'] >= 4
        and '{X}' not in c['mana_cost']
        and 'Land' not in c['type_line'].split()
    }
    assert expected and hits == expected


def test_tokens_and_holder_identity_are_not_interchangeable(tmp_path: Path):
    cards = [
        card('Kilo', 'Legendary Artifact Creature', 'When Kilo becomes tapped, proliferate.', role='commander'),
        card('Freed', 'Enchantment — Aura', 'Tap enchanted creature.'),
        card('Gimli', 'Legendary Creature', 'Whenever another legendary creature enters, put a counter on Gimli.'),
        card('Visions', 'Sorcery', 'Create a Human.'),
    ]
    backend = Recorded(
        Kilo=[branch('proliferate', end(TAP, 'self'), end('proliferate', 'player'))],
        Freed=[branch('tap', None, end(TAP, 'deck', 't:creature'), conditions=['Enchant that creature and pay blue.'])],
        Gimli=[branch('counter', end(ENTER, 'other', 't:legendary'), end('counter-placed', 'self'))],
        Visions=[branch('human', None, end(TOKEN, 'created', token_type='Creature — Human'))],
    )
    hydrate(tmp_path, cards, backend)
    paths = identify_engines({'cards': cards}, store_dir=tmp_path).conditional.paths
    assert {(p.source.card, p.subject) for p in paths if p.event == TAP} == {('Freed', 'Kilo')}
    assert {p.subject for p in paths if p.target.card == 'Gimli'} == {'Kilo'}
    backend.cards['Visions'][0]['output']['token_type'] = 'Legendary Creature — Human'
    hydrate(tmp_path, cards[-1:], backend, force=True)
    paths = identify_engines({'cards': cards}, store_dir=tmp_path).conditional.paths
    assert any(p.source.card == 'Visions' and p.target.card == 'Gimli' for p in paths)


@pytest.mark.parametrize('change', [{'fragment': 'controller:opponent'}, {'event': 'new-event'}, {'actor': 'maybe'}])
def test_rejected_refresh_preserves_good_extraction(tmp_path: Path, change: dict):
    cards = lands()
    backend = author()
    hydrate(tmp_path, cards, backend)
    before = load_store(tmp_path)
    backend.cards['Hazezon'][0]['trigger'].update(change)
    with pytest.raises(ValueError):
        hydrate(tmp_path, cards[:1], backend, force=True)
    assert load_store(tmp_path) == before


def test_partial_data_and_explicit_corrections(tmp_path: Path):
    cards = lands()
    backend = author()
    hydrate(tmp_path, cards, backend)
    current = identify_engines({'cards': cards}, store_dir=tmp_path)
    assert current.conditional.incomplete == ()
    cards[0]['oracle_text'] = 'Whenever a Plains enters, create a Warrior.'
    changed = identify_engines({'cards': cards}, store_dir=tmp_path)
    assert changed.conditional.incomplete == (0,)
    assert changed.dark_cards == ['Hazezon']
    assert not changed.conditional.paths
    assert identify_engines(
        {'cards': [card('Other', 'Instant')]}, store=load_store(tmp_path)
    ).conditional.incomplete == (0,)
    with pytest.raises(ValueError, match='inconsistent'):
        hydrate(tmp_path, [cards[0], lands()[0]], backend)


def test_chani_resolution_is_the_same_land_and_sibling_is_independent(tmp_path: Path):
    from pipeline.transforms.strategy.conditional_edges import Observation

    cards = lands()
    backend = author()
    receive = end(LAND, 'any')
    later = end(LAND, 'any', 't:desert', snapshot='resolution')
    backend.cards['Hazezon'] = [
        branch('counter', receive, end('counter-placed', 'deck', 't:creature')),
        branch('bonus', later, end('ability-granted', 'deck', 't:creature')),
    ]
    hydrate(tmp_path, cards, backend)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    assert {p.target.branch for p in graph.paths} == {'counter'}
    bonus = next(p for p in graph.unresolved if p.source.card == 'Ruins')
    assert bonus.target.output is not None
    assert bonus.target.output.event == 'ability-granted'
    assert bonus.target.oracle_id == cards[0]['oracle_id']
    observed = Observation(event=LAND, facts={'object': 'land', 'actor': 'you'}, objects={'land': cards[3]})
    assert observed.check(bonus.listener, holder='chani') is None
    observed.resolution = {'land': cards[4], 'other': cards[3]}
    assert observed.check(bonus.listener, holder='chani') is False
    observed.resolution = {'land': cards[3]}
    assert observed.check(bonus.listener, holder='chani') is True
    observed.facts['actor'] = 'opponent'
    assert observed.check(bonus.listener, holder='chani') is False


def test_caster_origin_ordinal_and_different_abilities_on_same_holder(tmp_path: Path):
    cards = [
        card(
            'Watcher',
            'Creature',
            'Whenever an opponent casts a second spell from exile, draw.\nWhenever you cast a spell, gain life.',
            role='commander',
        ),
        card('Permission', 'Artifact', 'An opponent may cast it.'),
        card('Copy', 'Instant', 'Copy a spell.'),
        card('Reward', 'Creature', 'Whenever you draw, gain life.'),
    ]
    need = end(CAST, 'any', 't:instant', actor='opponent', origin='exile', ordinal=2)
    backend = Recorded(
        Watcher=[
            branch('opponent', need, end('draw-a-card', 'player')),
            branch('yours', end(CAST, 'any'), end('lifegain', 'player'), line=2),
        ],
        Permission=[
            branch(str_id, None, end(CAST, 'deck', 't:instant', actor='opponent', origin=origin, ordinal=ordinal))
            for str_id, origin, ordinal in [('second', 'exile', 2), ('first', 'exile', 1), ('hand', 'hand', 2)]
        ],
        Copy=[branch('copy', None, end('spell-copied', 'deck', 't:instant'))],
        Reward=[branch('reward', end('draw-a-card', 'player'), end('lifegain', 'player'))],
    )
    hydrate(tmp_path, cards, backend)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    hits = [p for p in graph.paths if p.target.branch == 'opponent']
    assert [(p.source.branch, p.subject) for p in hits] == [('second', 'Copy')]
    assert [p.target.branch for p in graph.downstream(hits[0])] == ['reward']
    assert all(not graph.downstream(p) for p in graph.paths if p.target.branch == 'yours')


def test_no_inference_without_explicit_author(tmp_path: Path, capsys, monkeypatch):
    import subprocess

    from pipeline.transforms.strategy.card_edges import main

    deck = tmp_path / 'deck.json'
    deck.write_text(json.dumps({'cards': lands()}))
    opts = [str(deck), '--store-dir', str(tmp_path)]
    backend = author()

    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_author import EFFECT, REPLY, SPELL

    def provider(command, **kwargs):
        assert command[0:2] == ['claude', '-p']
        assert command[2:8] == ['--output-format', 'json', '--model', 'example', '--tools', '']
        assert command[8] == '--json-schema' and json.loads(command[9]) == Extraction.model_json_schema()
        (row,) = json.loads(backend.synthesize(kwargs['input']))['branches']
        obj = {
            'kind': 'object',
            'controller': 'you',
            'snapshot': 'objects',
            'token': None,
            'guards': [],
            'fragment': '',
            'zone': None,
            'destination': None,
        }
        effect = {k: v for k, v in EFFECT.items() if k not in {'event', 'subject', 'quantity'}}
        if row['trigger']:
            match = {
                **row['trigger'],
                'guards': [],
                'origin': None,
                'ordinal': None,
                'snapshot': 'objects',
                'token': None,
            }
            trigger = {'match': match, 'role': None, 'same_as': None}
            token = {
                'name': None,
                'type_line': 'Creature — Warrior',
                'colors': None,
                'power': None,
                'toughness': None,
                'lines': [],
                'abilities': [],
                'captures': [],
                'keywords': [],
            }
            output = dict(
                effect,
                event=TOKEN,
                subject=dict(obj, token=True),
                definition='warrior',
                rule=None,
                quantity=2,
                tapped=None,
            )
            action = {k: v for k, v in SPELL.items() if k != 'additional'}
            action.update(kind='triggered', triggers=[trigger], effects=[output], missing_trigger=None, created_by=None)
            packet = dict(REPLY, abilities=[action], tokens=[{'definition': 'warrior', 'token': token}])
        else:
            subject = dict(obj, zone='library', fragment=row['output']['fragment'])
            output = dict(effect, event=LAND, subject=subject, tapped=None)
            packet = dict(REPLY, abilities=[dict(SPELL, effects=[output])])
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({'structured_output': packet}))

    monkeypatch.setattr(subprocess, 'run', provider)
    main(opts)
    assert not backend.calls and not json.loads(capsys.readouterr().out)['paths']
    main([*opts, '--model', 'example'])
    graph = json.loads(capsys.readouterr().out)
    main(opts)
    assert json.loads(capsys.readouterr().out) == graph
    assert len(backend.calls) == 3 and len(graph['paths']) == 2


def test_engine_report_suppresses_unwitnessed_covered_catalog_pair(tmp_path: Path):
    """Three ramp spells and a landfall commander meet structural admission. Require a common land."""
    cards = lands()
    cards[0]['otags'] = ['landfall']
    cards = [cards[0], *[{**cards[2], 'otags': ['land-ramp']} for _ in range(3)], *cards[3:]]
    deck = {'cards': cards}

    def pairs():
        return {e['event'] for e in identify_engines(deck, store_dir=tmp_path).raw_isolation['engines']}

    assert LAND in pairs()
    backend = author()
    hydrate(tmp_path, cards, backend)
    assert LAND not in pairs()
    cards.append(card('Dual', 'Land — Plains Desert'))
    assert LAND in pairs()


def test_omitting_an_ability_cannot_silently_clear_the_frontier(tmp_path: Path):
    cards = lands()
    cards[0]['oracle_text'] += '\nYou may play an additional land.'
    records = hydrate(tmp_path, cards, author())
    assert records['Hazezon'].extraction.unsupported == [2]
    assert branch_fixture(records['Hazezon'].extraction).ignored == []
    report = identify_engines({'cards': cards}, store_dir=tmp_path)
    assert report.dark_cards == ['Hazezon']
    assert report.conditional.incomplete == (0,)
    assert any(p.source.card == 'Reclaimer' and p.target.card == 'Hazezon' for p in report.conditional.paths)


def test_unsupported_partial_extraction_keeps_receipts_and_coverage(tmp_path: Path):
    cards = lands()
    cards[0]['oracle_text'] += '\nA replacement.\nTrample'

    class Partial(Recorded):
        def synthesize(self, prompt: str) -> str:
            return json.dumps({**json.loads(super().synthesize(prompt)), 'unsupported': [2], 'ignored': [3]})

    backend = Partial(**author().cards)
    hydrate(tmp_path, cards[:1], backend)
    hydrate(tmp_path, cards[:1], backend)
    assert len(backend.calls) == 1
    report = identify_engines({'cards': cards}, store_dir=tmp_path)
    assert report.dark_cards == ['Hazezon']
    assert report.conditional.paths[0].target.evidence == cards[0]['oracle_text'].splitlines()[0]


def test_version_and_intrinsic_source_changes_invalidate_cache(tmp_path: Path, monkeypatch):
    from pipeline.transforms.strategy.card_extraction import machine_vocab

    cards = lands()[:1]
    backend = author()
    hydrate(tmp_path, cards, backend)
    cards[0]['role'] = 'main'
    hydrate(tmp_path, cards, backend)
    assert backend.calls == ['Hazezon']
    cards[0]['oracle_text'] = 'Whenever you play a Desert, create two Warriors.'
    hydrate(tmp_path, cards, backend)
    monkeypatch.setattr(machine_vocab, 'EXTRACTION_VERSION', machine_vocab.EXTRACTION_VERSION + 1)
    hydrate(tmp_path, cards, backend)
    assert backend.calls == ['Hazezon'] * 3


def test_multiple_cards_competing_for_same_ability_stay_bound(tmp_path: Path):
    cards = lands()
    cards.extend([cards[0].copy(), cards[1].copy()])
    backend = author()
    backend.cards['Hazezon'][0]['trigger']['guards'] = [{'bind': {'object': {'ne': '$source'}}}]
    hydrate(tmp_path, cards, backend)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    assert {(p.source.position, p.target.position) for p in graph.paths} == {(1, 0), (1, 5), (6, 0), (6, 5)}


def test_concurrent_authors_share_the_same_record(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    start = Barrier(2)
    backend = author()

    def run():
        start.wait(timeout=10)
        return hydrate(tmp_path, lands(), backend)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run) for _ in range(2)]
        assert futures[0].result() == futures[1].result()
    assert sorted(backend.calls) == ['Farseek', 'Hazezon', 'Reclaimer']


def test_tap_requires_a_permanent_and_self_uses_instance_identity(tmp_path: Path):
    cards = [
        card('Legendary instant', 'Legendary Instant', 'Spell', role='commander'),
        card('Legendary land', 'Legendary Land', 'Mana'),
        card('Shaku', 'Artifact', 'Tap an untapped legendary permanent you control.'),
    ]
    watch = branch('see-tap', end(TAP, 'any'), end('lifegain', 'player'))
    backend = Recorded(
        **{
            'Legendary instant': [watch],
            'Legendary land': [watch],
            'Shaku': [branch('pay', None, end(TAP, 'deck', 't:legendary'))],
        }
    )
    hydrate(tmp_path, cards, backend)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    assert {p.subject for p in graph.paths} == {'Legendary land'}


def test_incomplete_faces_cannot_author_branches_from_the_back_as_the_front(tmp_path: Path):
    holder = card(
        'Two faces',
        'Creature // Land',
        '',
        role='commander',
        card_faces=[
            {'name': 'Front', 'oracle_text': ''},
            {'name': 'Back', 'oracle_text': 'Whenever a land enters, draw a card.'},
        ],
    )
    backend = Recorded(**{'Two faces': [branch('draw', end(LAND, 'any'), end('draw-a-card', 'player'))]})
    cards = [holder, lands()[3]]
    hydrate(tmp_path, cards, backend)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    assert 0 in graph.incomplete
    assert not graph.paths


def test_printing_suffixes_do_not_split_the_cache(tmp_path: Path):
    first, second = [{**lands()[0], 'name': 'Hazezon|TDM|' + n} for n in ('2', '3')]
    backend = author()
    hydrate(tmp_path, [first, second], backend)
    hydrate(tmp_path, [second, first], backend)
    assert backend.calls == ['Hazezon']
    graph = identify_engines({'cards': [second, lands()[3]]}, store_dir=tmp_path).conditional
    assert graph.paths[0].target.card == second['name']


def test_listener_source_and_selected_card_are_independent_slots(tmp_path: Path):
    backend = author()
    candidate = backend.cards['Reclaimer'][0]['output']
    candidate['guards'] = [
        {'slot': 'source', 'fragment': 't:creature', 'bind': {'source': {'ne': '$listener'}}},
        {'slot': 'listener', 'fragment': 't:legendary'},
    ]
    hydrate(tmp_path, lands(), backend)

    def hits():
        return [
            p
            for p in identify_engines({'cards': lands()}, store_dir=tmp_path).conditional.paths
            if p.source.card == 'Reclaimer'
        ]

    assert len(hits()) == 1
    candidate['guards'] = [{'bind': {'source': '$listener'}}]
    hydrate(tmp_path, lands(), backend, force=True)
    assert not hits()


def test_stack_union_death_and_ordinal_scopes(tmp_path: Path):
    cards = [
        card('Watch', 'Creature', 'Watch.', role='commander'),
        card('Copy', 'Instant', 'Copy.'),
        card('Forest', 'Land'),
        card('Destroy', 'Sorcery', 'Destroy.'),
    ]
    backend = Recorded(
        Watch=[
            branch(k, end(ev, 'any', **props), end('lifegain', 'player'))
            for k, ev, props in [
                ('magecraft', 'spell-on-stack', {}),
                ('death', 'permanent-dies', {}),
                ('entry', ENTER, {'ordinal': 1}),
            ]
        ],
        Copy=[branch('copy', None, end('spell-copied', 'deck'))],
        Destroy=[
            branch('die', None, end('permanent-dies', 'deck')),
            branch('make', None, end(TOKEN, 'created', token_type='Creature — Bird', ordinal=1)),
        ],
    )
    hydrate(tmp_path, cards, backend)
    graph = identify_engines({'cards': cards}, store_dir=tmp_path).conditional
    stack = [p for p in graph.paths if p.event == 'spell-on-stack']
    assert {p.producer.event for p in stack} == {CAST, 'spell-copied'}
    assert {p.subject for p in stack} == {'Watch', 'Copy', 'Destroy'}
    assert {p.subject for p in graph.paths if p.event == 'permanent-dies'} == {'Watch', 'Forest'}
    assert not any(p.event == ENTER for p in graph.paths)
    assert any(p.event == ENTER and p.source.card == 'Destroy' for p in graph.unresolved)


def test_either_is_a_domain_of_actual_actors(tmp_path: Path):
    cards = [card('Watch', 'Creature', 'Watch.', role='commander'), card('Draw', 'Instant', 'Draw.')]

    def rule(test):
        return [{'bind': {'actor': test}}]

    backend = Recorded(
        Watch=[
            branch(
                'see',
                end('draw-a-card', 'player', actor='either', guards=rule({'ne': 'you'})),
                end('lifegain', 'player'),
            )
        ],
        Draw=[branch('draw', None, end('draw-a-card', 'player', actor='either', guards=rule({'ne': 'opponent'})))],
    )
    hydrate(tmp_path, cards, backend)
    assert not identify_engines({'cards': cards}, store_dir=tmp_path).conditional.paths
    backend.cards['Draw'][0]['output']['guards'] = rule({'in': ['you', 'opponent']})
    hydrate(tmp_path, cards, backend, force=True)
    assert identify_engines({'cards': cards}, store_dir=tmp_path).conditional.paths


def test_opposite_actor_relays_cannot_revive_a_false_cycle(tmp_path: Path):
    cards = [
        card('A', 'Creature', 'Whenever an opponent draws a card, you gain life.', role='commander'),
        card('B', 'Creature', 'Whenever an opponent gains life, you draw a card.'),
    ]
    cards[0]['otags'] = ['draw-matters', 'lifegain']
    cards[1]['otags'] = ['lifegain-matters']
    backend = Recorded(
        A=[branch('gain', end('draw-a-card', 'player', actor='opponent'), end('lifegain', 'player'))],
        B=[branch('draw', end('lifegain', 'player', actor='opponent'), end('draw-a-card', 'player'))],
    )

    def loops():
        return {
            e['event']
            for e in identify_engines({'cards': cards}, store_dir=tmp_path).raw_isolation['engines']
            if e['kind'] == 'recursive-engine'
        }

    assert loops() == {'lifegain', 'draw-a-card'}
    hydrate(tmp_path, cards, backend)
    assert not loops()
    for branches in backend.cards.values():
        branches[0]['trigger']['actor'] = 'you'
    hydrate(tmp_path, cards, backend, force=True)
    assert loops() == {'lifegain', 'draw-a-card'}
    # The exact same witnessed cycle can supply a relay without curated tags.
    for c in cards:
        c['otags'] = []
    hydrate(tmp_path, cards, backend)
    assert loops() == {'lifegain', 'draw-a-card'}


def test_validated_correction_supersedes_legacy_role_for_that_source(tmp_path: Path):
    from pipeline.transforms.strategy.machine_vocab import CardAttribute, Provenance, persist

    cards = [card('A', 'Creature', 'Flying', role='commander'), card('B', 'Creature', 'Whenever you gain life, draw.')]
    cards[0]['otags'] = ['flying']
    cards[1]['otags'] = ['lifegain-matters']
    persist(
        CardAttribute(
            name='draw-to-gain',
            query='otag:flying',
            trigger_event='draw-a-card',
            produced_event='lifegain',
            provenance=Provenance(source='haiku', source_card_oracle_id='A', extraction_version=1),
        ),
        store_dir=tmp_path,
    )

    def loops():
        return [
            e
            for e in identify_engines({'cards': cards}, store_dir=tmp_path).raw_isolation['engines']
            if e['kind'] == 'recursive-engine'
        ]

    assert loops()

    class Ignore(Recorded):
        def synthesize(self, prompt: str) -> str:
            return '{"branches":[],"unsupported":[],"ignored":[1]}'

    hydrate(tmp_path, cards[:1], Ignore(), force=True)
    assert not loops()
    # A matching card in a different deck cannot reuse the corrected source.
    cards[0] = {**cards[0], 'oracle_id': 'C', 'name': 'C'}
    assert not loops()
    assert identify_engines({'cards': cards}, store_dir=tmp_path) == identify_engines(
        {'cards': cards}, store=load_store(tmp_path)
    )


def test_copy_to_magecraft_preserves_actor_in_the_engine_projection(tmp_path: Path):
    cards = [
        card('Mage', 'Creature', 'Whenever an opponent casts or copies a spell, draw.', role='commander'),
        *[card('Copy', 'Instant', 'Copy a spell.') for _ in range(3)],
    ]
    cards[0]['otags'] = ['magecraft']
    for c in cards[1:]:
        c['otags'] = ['copy-spell']
    backend = Recorded(
        Mage=[branch('watch', end('spell-on-stack', 'any', actor='opponent'), end('draw-a-card', 'player'))],
        Copy=[branch('copy', None, end('spell-copied', 'deck'))],
    )

    def stack():
        return any(
            e['event'] == 'spell-on-stack'
            for e in identify_engines({'cards': cards}, store_dir=tmp_path).raw_isolation['engines']
        )

    assert stack()
    hydrate(tmp_path, cards, backend)
    assert not stack()
    backend.cards['Mage'][0]['trigger']['actor'] = 'you'
    hydrate(tmp_path, cards[:1], backend, force=True)
    assert stack()
