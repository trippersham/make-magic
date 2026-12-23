"""Replay real responses, source-derived obligations and independently authored edits offline."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.semantic_verification import Obligation, Probe, verify, verify_inventory
from pipeline.transforms.strategy.tests.instruction_replay import verify_instruction_prompt

FIXTURES = Path(__file__).parent / 'fixtures' / 'semantic'
CARDS = json.loads((FIXTURES / 'cards.json').read_bytes())
EDITS = json.loads((FIXTURES / 'edits.json').read_bytes())
REVIEWED = json.loads((FIXTURES / 'reviewed.json').read_bytes())
CLAIMS = json.loads((FIXTURES / 'obligations.json').read_bytes())
INSTRUCTIONS_V6 = json.loads((FIXTURES / 'instructions.json').read_bytes())
INSTRUCTIONS_V7 = json.loads((FIXTURES / 'instructions-v7.json').read_bytes())

# Exact known failures of the original uncorrected replies, kept independent of the challenge key.
GAPS = {
    '05-31': {'fabricator-return', 'fabricator-creature'},
    '02-33': {'cayth-grant-keyword'},
    '04-0': {'shelob-deathtouch-keyword', 'shelob-ward-keyword'},
    '05-48': {'cloak-shroud-keyword'},
    '05-10': {'return-to-hand'},
    'case-2': {'mine-land'},
}


class Captured:
    """The sole test double is the inference provider. It never sees the expected verdict."""

    replay_branches = True

    def __init__(self, *, reviewed: bool = False, edit: dict | None = None):
        self.reviewed = reviewed
        self.edit = {k: edit[k] for k in ('card', 'line', 'changes')} if edit else None
        self.calls: list[str] = []

    def synthesize(self, prompt: str) -> str:
        request = json.loads(prompt.splitlines()[-1])
        key = next(k for k, c in CARDS.items() if c['oracle_id'] == request['oracle_id'])
        data = CARDS[key]
        expected = {field: data[field] for field in ('oracle_id', 'name', 'type_line', 'lines')}
        assert request == {**expected, 'keywords': sorted(data['keywords']), 'otags': sorted(data['otags'])}
        self.calls.append(key)
        branches = data['record']['branches']
        if self.reviewed and key in REVIEWED:
            # A prompt change needs an explicit re-evaluation of the independent replies.
            assert (
                sha256(prompt.rsplit('\n', 1)[0].encode()).hexdigest()
                == '9a9408decf61832e342bc6064dee39b9ada0ab4a2161ede766fdbe981673901d'
            )
            return json.dumps(REVIEWED[key])
        change = self.edit
        if change and change['card'] == key:
            n = change['line']
            assert all(b['line'] == n for b in change['changes'])
            first = next(i for i, b in enumerate(branches) if b['line'] == n)
            branches = [*branches[:first], *change['changes'], *(b for b in branches[first:] if b['line'] != n)]
        return json.dumps({**data['record'], 'branches': branches})


def source(k: str) -> dict:
    row = CARDS[k]
    return {
        **{field: value for field, value in row.items() if field not in ('record', 'lines')},
        'oracle_text': '\n'.join(row['lines']),
    }


# Direct effects outside the original projection obligations. Crew and the
# power boost remain incomplete even when these visible results are present.
DIRECT_EFFECTS = {
    '05-31': {
        2: [
            ('became-tapped', 'self', 'you'),
            ('recursion-from-graveyard', 'deck', 'you'),
            ('counter-placed', 'deck', 'you'),
        ],
    },
    '05-34': {
        3: [('ability-activated', 'self', 'you')],
        4: [('ability-activated', 'self', 'you'), ('type-granted', 'self', 'you')],
    },
}


def check_card(tmp_path: Path, k: str, replay: Captured):
    claims = [row for row in CLAIMS if row['card'] == k]
    maker = {r['maker'] for r in claims if 'maker' in r}
    deck = [source(k), *(source(m) for m in sorted(maker))]
    materialize_card_edges(
        deck, replay_branches=replay.replay_branches, backend=replay, model_id='captured', store_dir=tmp_path
    )
    assert len(replay.calls) == len(deck)
    faces = deck[0]['name'].split(' // ')
    failures = {}
    checked = set()
    for index, face in enumerate(faces):
        selected = dict(deck[0], selected_face=face) if len(faces) > 1 else deck[0]
        graph = identify_engines({'cards': [selected, *deck[1:]]}, store_dir=tmp_path).conditional
        for row in claims:
            line = row['line']
            if CARDS[k]['lines'][: line - 1].count('//') != index:
                continue
            obligation = Obligation.model_validate(
                {key: value for key, value in row.items() if key not in ('card', 'maker')}
            )
            checked.add(obligation.id)
            issues = verify(graph, 0, obligation)
            if issues:
                failures[obligation.id] = issues
        if not replay.replay_branches:
            for line, expected in DIRECT_EFFECTS.get(k, {}).items():
                if issues := verify_inventory(graph, 0, line, expected):
                    failures[f'line-{line}-inventory'] = issues
    assert checked == {r['id'] for r in claims}
    return failures


def test_panel_inventory():
    assert set(REVIEWED) == set(GAPS)
    for edit in EDITS:
        assert bool(edit.get('violates') or edit.get('reject')) == (edit['kind'] == 'fault')
        assert set(edit.get('violates', [])) <= {
            r['id'] for r in CLAIMS if r['card'] == edit['card'] and r['line'] == edit['line']
        }
    assert len(CARDS) == 21 and set(CARDS) == {c['card'] for c in CLAIMS}
    assert len(CLAIMS) == len({r['id'] for r in CLAIMS}) == 84
    assert sum(len(r.get('tests', [])) for r in CLAIMS) == 235
    assert len(EDITS) == len({r['id'] for r in EDITS}) == 52
    assert Counter(r['kind'] for r in EDITS) == {'equivalent': 16, 'fault': 36}


@pytest.mark.parametrize('key', CARDS)
def test_original_evidence_exposes_exact_review_gaps(tmp_path: Path, key: str):
    failures = check_card(tmp_path, key, Captured())
    assert set(failures) == GAPS.get(key, set()), failures


@pytest.mark.parametrize('key', CARDS)
def test_reviewed_evidence_meets_every_obligation(tmp_path: Path, key: str):
    assert not check_card(tmp_path, key, Captured(reviewed=True))


@pytest.mark.parametrize('edit', EDITS, ids=[r['id'] for r in EDITS])
def test_source_verification_discriminates_changes(tmp_path: Path, edit: dict):
    key = edit['card']
    if 'reject' in edit:
        # Dropping Artifact from the Servo is rejected before a graph can be built.
        with pytest.raises(ValidationError, match=edit['reject']):
            check_card(tmp_path, key, Captured(edit=edit))
        return
    failures = check_card(tmp_path, key, Captured(edit=edit))
    assert GAPS.get(key, set()) <= set(failures)
    regressions = set(failures) - GAPS.get(key, set())
    assert regressions == set(edit.get('violates', [])), (edit['reason'], failures)
    for claim in regressions:
        unknown = all(f.kind == 'unknown' for f in failures[claim])
        assert unknown == edit.get('unknown', False), (edit['reason'], failures)


def test_fresh_colossus_checks_the_second_controller_and_reports_unknown(tmp_path: Path):
    """The second sacrifice belongs to the Event. A bare cost fragment has no controller."""
    deck = [source('05-10')]
    materialize_card_edges(
        deck, replay_branches=True, backend=Captured(reviewed=True), model_id='fresh', store_dir=tmp_path
    )
    g = identify_engines({'cards': deck}, store_dir=tmp_path).conditional
    row = next(c for c in CLAIMS if c['id'] == 'colossus-payment')
    check = row['tests'][0]
    facts = {**check['facts'], 'second_controller': 'opponent'}
    negative = {**check, 'want': False, 'facts': facts}
    claim = Obligation(
        id='control',
        why='Both sacrificed artifacts must be yours.',
        line=2,
        match=row['match'],
        tests=[Probe.model_validate(negative)],
    )
    assert not verify(g, 0, claim)
    del facts['second_controller']
    missing = Obligation(
        id='unknown', why=claim.why, line=2, match=row['match'], tests=[Probe.model_validate(negative)]
    )
    assert verify(g, 0, missing)[0].kind == 'unknown'
    assert verify(g, 1, claim)


def test_replayed_deck_carries_the_same_objects_through_real_paths(tmp_path: Path):
    """Returning the Mech creates Vibranium. Returning the Colossus can trigger granted Fabricate."""
    deck = [source(k) for k in ('05-31', '05-34', '05-0', '02-33', '05-48', '05-10')]
    backend = Captured(reviewed=True)
    for _ in range(2):
        materialize_card_edges(deck, replay_branches=True, backend=backend, model_id='fresh', store_dir=tmp_path)
    assert len(backend.calls) == len(deck)
    graph = identify_engines({'cards': deck}, store_dir=tmp_path).conditional
    returned = [p for p in graph.paths if p.producer.destination == 'battlefield']
    assert len(returned) == 3
    assert {(p.source.position, p.target.position, p.position, p.event, p.target.mode) for p in returned} == {
        (0, 1, 1, 'artifact-enters', None),
        (0, 5, 5, 'creature-enters-battlefield', 'tokens'),
        (0, 5, 5, 'creature-enters-battlefield', 'counters'),
    }
    assert not any(p.producer.destination == 'hand' for p in graph.paths)
    assert {(p.subject, p.target.mode) for p in graph.paths if p.target.granted_by} == {
        (deck[pos]['name'], mode) for pos in (2, 5) for mode in ('tokens', 'counters')
    }
    assert {p.position for p in graph.paths if p.event == 'spell-cast' and p.target.position == 2} == {0, 1, 5}


@pytest.mark.parametrize(
    ('key', 'defect', 'obligation'),
    [
        ('05-0', 'parallel', 'panther-attack'),
        ('02-24', 'identity', 'alarm-trigger'),
        ('04-0', 'restrict-ward', 'shelob-ward-keyword'),
        ('04-57', 'overlap', 'oven-food-1'),
        ('04-57', 'overlap', 'oven-food-2'),
        ('07-28', 'missing-payment', 'heart-vampire'),
        ('07-28', 'missing-payment', 'heart-loss'),
        ('07-28', 'missing-payment', 'heart-gain'),
        ('case-2', 'wrong-effect', 'survey-entrant'),
        ('05-31', 'self-return', 'fabricator-return'),
        ('02-33', 'unsupported', 'cayth-grant-keyword'),
    ],
)
def test_sibling_evidence_cannot_hide_an_incorrect_claim(tmp_path: Path, key: str, defect: str, obligation: str):
    """Synthetic counterexamples discovered during review of the two original panels."""

    class Altered(Captured):
        def synthesize(self, prompt: str) -> str:
            data = json.loads(super().synthesize(prompt))
            branches = data['branches']
            by_name = {b['branch']: b for b in branches}
            if defect == 'parallel':
                b = by_name['attack-vibranium']
                branches.append({**b, 'branch': 'others', 'trigger': {**b['trigger'], 'subject': 'other'}})
            elif defect == 'identity':
                branches[0]['trigger']['guards'] = [{'bind': {'source': '$listener'}}]
            elif defect == 'restrict-ward':
                by_name['grant-ward']['output']['fragment'] = 't:spider t:artifact'
            elif defect == 'overlap':
                for name in ('one-food', 'two-food'):
                    by_name[name]['cost']['sacrifice'] = 't:creature'
            elif defect == 'missing-payment':
                for b in branches:
                    if b['output']['event'] in ('token-created', 'life-loss-drain', 'lifegain'):
                        b.pop('cost', None)
            elif defect == 'wrong-effect':
                by_name['other-creature-entry']['output'] = {
                    'event': 'lifegain',
                    'subject': 'player',
                    'actor': 'you',
                    'fragment': '',
                }
            elif defect == 'self-return':
                del by_name['return-artifact']['output']['guards']
            elif defect == 'unsupported':
                data['unsupported'] = [2]
            return json.dumps(data)

    assert obligation in check_card(tmp_path, key, Altered(reviewed=True))


def test_sacrificing_a_noncreature_does_not_supply_a_death(tmp_path: Path):
    deck = [source('05-10')]
    materialize_card_edges(
        deck, replay_branches=True, backend=Captured(reviewed=True), model_id='fresh', store_dir=tmp_path
    )
    graph = identify_engines({'cards': deck}, store_dir=tmp_path).conditional
    sample = next(c for c in CLAIMS if c['id'] == 'colossus-payment')['tests'][0]
    # Both artifacts can pay the cost. Only the artifact creature can die.
    ordinary = Probe.model_validate({**sample, 'want': False})
    creature = Probe.model_validate(
        {**sample, 'objects': {**sample['objects'], 'other': {'type_line': 'Artifact Creature'}}}
    )
    claim = Obligation(
        id='dies',
        why='Only a sacrificed creature dies.',
        line=2,
        match={'output': 'permanent-dies'},
        tests=[ordinary, creature],
    )
    assert not verify(graph, 0, claim)


def test_a_possible_listener_type_alone_does_not_prove_a_projected_output(tmp_path: Path):
    deck = [source('05-31')]
    materialize_card_edges(
        deck, replay_branches=True, backend=Captured(reviewed=True), model_id='fresh', store_dir=tmp_path
    )
    graph = identify_engines({'cards': deck}, store_dir=tmp_path).conditional
    claim = Obligation(
        id='untested',
        why='No eligible artifact land has been supplied.',
        line=2,
        match={'output': 'land-enters-battlefield'},
    )
    assert verify(graph, 0, claim)[0].kind == 'unknown'


def test_no_empty_expectations():
    with pytest.raises(ValidationError, match='expectation'):
        Obligation(id='empty', why='A line number alone proves nothing.', line=1)


class InstructionAuthor(Captured):
    """One captured first response per source, including any unsupported clauses."""

    replay_branches = False
    answers = INSTRUCTIONS_V7

    def synthesize(self, prompt: str) -> str:
        oid = json.loads(prompt.splitlines()[-1])['oracle_id']
        key = next(k for k, v in CARDS.items() if v['oracle_id'] == oid)
        self.calls.append(key)
        verify_instruction_prompt(
            prompt,
            source(key),
            v7=INSTRUCTIONS_V7[key]['prompt_sha256'],
            v6=INSTRUCTIONS_V6[key]['prompt_sha256'],
        )
        return json.dumps(self.answers[key]['reply'])


class ArchivedInstructionAuthor(InstructionAuthor):
    answers = INSTRUCTIONS_V6


def test_branch_prompt_cannot_request_an_instruction_reply(tmp_path: Path):
    """Both prompts end in identical card data. Only one asks for instructions."""
    with pytest.raises(AssertionError, match='instruction prompt'):
        materialize_card_edges(
            [source(next(iter(CARDS)))],
            replay_branches=True,
            backend=InstructionAuthor(),
            model_id='captured',
            store_dir=tmp_path,
        )


@pytest.mark.parametrize('author,version', [(ArchivedInstructionAuthor, 'v6'), (InstructionAuthor, 'v7')])
def test_replay_rejects_a_digest_from_a_different_card(tmp_path: Path, monkeypatch, author, version: str):
    """Even with the right card, a reply must have the prompt receipt for its own source."""
    first, other, *_ = CARDS
    monkeypatch.setitem(author.answers[first], 'prompt_sha256', author.answers[other]['prompt_sha256'])
    with pytest.raises(AssertionError, match=version):
        materialize_card_edges([source(first)], backend=author(), model_id='captured', store_dir=tmp_path)


@pytest.mark.parametrize('key', CARDS)
@pytest.mark.parametrize('author', [ArchivedInstructionAuthor, InstructionAuthor])
def test_instruction_author_meets_source_obligations(tmp_path: Path, key: str, author):
    assert set(author.answers) == set(CARDS)
    assert not check_card(tmp_path, key, author())


def test_paid_sacrifice_reaches_only_the_damaged_creature(tmp_path: Path):
    """The creature the source killed must be the creature the Spider damaged."""
    cards = [source(k) for k in ('04-57', '04-49', '04-0', '05-0')]
    author = InstructionAuthor()
    materialize_card_edges(cards, backend=author, model_id='captured', store_dir=tmp_path)

    def paths(damaged):
        death = {
            'victim': 1,
            'actor': 'you',
            'dealer': 2,
            'dealer_controller': 'you',
            'damaged': damaged,
            'this_turn': True,
        }
        g = identify_engines({'cards': cards, 'death': death}, store_dir=tmp_path).conditional
        return [
            p.subject
            for p in g.paths
            if p.source.position == 0 and p.target.position == 2 and p.event == 'permanent-dies'
        ]

    assert paths(1) == [cards[1]['name']]
    assert not paths(3)
    assert len(author.calls) == len(cards)


@pytest.mark.parametrize('author,count_expected', [(ArchivedInstructionAuthor, 58), (InstructionAuthor, 56)])
def test_each_authored_result_is_verified_or_marked_incomplete(tmp_path: Path, author, count_expected):
    """Delete one result without changing any other available instruction."""

    class Delete(author):
        def synthesize(self, prompt: str) -> str:
            packet = json.loads(super().synthesize(prompt))
            if self.calls[-1] == key:
                instructions = packet['instructions']
                row = instructions[index]
                if 'keyword' not in row:
                    row['effects'].pop(effect)
                if not row.get('effects'):
                    instructions.pop(index)
            return json.dumps(packet)

    missed = []
    count = 0
    for key, example in author.answers.items():
        reply = example['reply']
        for index, instruction in enumerate(reply['instructions']):
            for effect in range(1 if 'keyword' in instruction else len(instruction['effects'])):
                count += 1
                store = tmp_path / str(count)
                try:
                    findings = check_card(store, key, Delete())
                except ValueError as error:
                    assert 'unaccounted' in str(error) or 'mode' in str(error).lower(), str(error)
                    continue
                if findings:
                    continue
                line = instruction['line']
                cached = load_store(store).cards[CARDS[key]['oracle_id']].extraction
                if line not in cached.unsupported or line in reply['unsupported']:
                    missed.append((key, line, index, effect))
    assert not missed
    assert count == count_expected
