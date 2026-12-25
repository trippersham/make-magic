"""Stack responses keep the original selector separate from the action's own targets."""

import pytest

from pipeline.transforms.strategy.instructions import Instructions
from pipeline.transforms.strategy.machine_vocab import load_store
from pipeline.transforms.strategy.tests.branch_fixtures import branches as branch_fixture
from pipeline.transforms.strategy.tests.test_instruction_recovery import admit
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end

CHANGE = 'Change the target of target spell or ability with a single target.'
CHOOSE = 'You may choose new targets for target spell or ability.'
PROTECT = 'Counter target spell that targets a permanent you control.'
BOTH = 'Counter target spell or ability that targets you or a creature you control.'
PRICE = '{U}, Sacrifice this creature: '
COST = {'mana': '{U}', 'sacrifice_self': True}


def response(clause, operation, kind, event=None, **filters):
    port = end(event, 'deck', actor='either', origin='stack') if event else None
    row = action(port, kind='spell', targets=True, single_target=True)
    row['effects'][0]['response'] = dict(operation=operation, kind=kind, clause=clause, **filters)
    return row


@pytest.mark.parametrize(
    'row',
    [
        response(CHANGE, 'change', 'either', single_only=True),
        response(CHOOSE, 'change', 'either'),
        response(PROTECT, 'counter', 'spell', 'spell-countered', controlled=''),
        response(
            'Counter target ability that targets you.', 'counter', 'ability', 'ability-countered', protects_you=True
        ),
    ],
)
def test_response_survives_admission_and_reload(tmp_path, row):
    effect = row['effects'][0]
    source = card('Source', 'Instant', effect['response']['clause'])
    author = Author(Source=[row])
    stored = admit(tmp_path, source, author)
    cached = load_store(tmp_path).cards['Source']
    assert cached == stored and isinstance(cached.raw, Instructions)
    assert not cached.extraction.unsupported
    (branch,) = branch_fixture(cached.extraction).branches
    assert branch.action == 1 and branch.targets and branch.single_target
    assert branch.response and branch.response.model_dump(exclude_defaults=True) == effect['response']
    assert (branch.output.model_dump(exclude_defaults=True) if branch.output else None) == effect['output']


def test_response_and_target_metadata_never_attach_to_sacrifice(tmp_path):
    row = response(BOTH, 'counter', 'either', 'spell-or-ability-countered', controlled='t:creature', protects_you=True)
    row.update(kind='activated', cost=COST, moves_library=False)
    admit(tmp_path, card('Source', 'Creature', PRICE + BOTH), Author(Source=[row]))
    pay, counter = branch_fixture(load_store(tmp_path).cards['Source'].extraction).branches
    assert pay.output and pay.output.event == 'permanent-sacrificed'
    assert pay.response is pay.targets is pay.single_target is pay.target_player is None
    assert pay.action == counter.action == pay.payment == counter.payment == 1
    assert counter.cost and counter.cost.model_dump(exclude_defaults=True) == COST
    assert counter.response and counter.response.controlled == 't:creature' and counter.response.protects_you
    assert counter.targets and counter.single_target and counter.target_player is None


def test_unrestricted_counter_still_loads(tmp_path):
    row = action(end('spell-countered', 'deck', actor='either', origin='stack'), kind='spell')
    admit(tmp_path, card('Source', 'Instant', 'Counter target spell.'), Author(Source=[row]))
    (branch,) = branch_fixture(load_store(tmp_path).cards['Source'].extraction).branches
    assert branch.output and branch.output.event == 'spell-countered'
    assert branch.response is branch.single_target is branch.target_player is None


@pytest.mark.parametrize(
    'line,port,targets,single,player',
    [
        ('Destroy all creatures.', end('permanent-destroyed', 'deck', 't:creature'), False, None, None),
        ('Tap up to one target land.', end('became-target', 'deck', 't:land'), True, None, None),
        ('Tap two target lands.', end('became-target', 'deck', 't:land'), True, False, None),
        ('Tap target land.', end('became-target', 'deck', 't:land'), True, True, None),
        ('Target opponent loses 1 life.', end('life-loss-drain', 'player', actor='opponent'), True, True, 'opponent'),
    ],
)
def test_original_action_metadata_on_reload(tmp_path, line, port, targets, single, player):
    row = action(port, kind='spell', targets=targets, single_target=single, target_player=player)
    admit(tmp_path, card('Source', 'Sorcery', line), Author(Source=[row]))
    (branch,) = branch_fixture(load_store(tmp_path).cards['Source'].extraction).branches
    assert (branch.targets, branch.single_target, branch.target_player) == (targets, single, player)


@pytest.mark.parametrize(
    'fields',
    [
        {'targets': False},
        {'single_target': False},
        {'single_target': None},
        {'target_player': 'you'},
        {'kind': None},
        {'kind': 'activated'},
        {'kind': 'triggered', 'trigger': end('spell-cast', 'any')},
        {'cost': COST},
        {'trigger': end('spell-on-stack', 'any')},
    ],
)
def test_responder_requires_its_own_paid_or_cast_action(tmp_path, fields):
    row = response(CHOOSE, 'change', 'either')
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', CHOOSE), Author(Source=[dict(row, **fields)]))


@pytest.mark.parametrize(
    'bad',
    [
        {'single_only': True},
        {'controlled': None},
        {'controlled': 'controller:you'},
        {'protects_you': True},
        {'kind': 'either'},
        {'operation': 'change'},
        {'clause': 'Counter target spell'},
        {'clause': BOTH},
        {'single_only': 0},
        {'actor': 'you'},
    ],
)
def test_malformed_response_cannot_become_an_ordinary_counter(tmp_path, bad):
    row = response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')
    row['effects'][0]['response'].update(bad)
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', PROTECT), Author(Source=[row]))


@pytest.mark.parametrize(
    'fields', [{'event': 'ability-countered'}, {'subject': 'self'}, {'origin': None}, {'origin': 'battlefield'}]
)
def test_protection_requires_matching_stack_output(tmp_path, fields):
    row = response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')
    row['effects'][0]['output'].update(fields)
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', PROTECT), Author(Source=[row]))


@pytest.mark.parametrize('cost', [{'mana': '{U}'}, {'sacrifice_self': True}, {'mana': '{R}', 'sacrifice_self': True}])
def test_wrong_price_blocks_counter_and_payment(tmp_path, cost):
    row = response(BOTH, 'counter', 'either', 'spell-or-ability-countered', controlled='t:creature', protects_you=True)
    row.update(kind='activated', cost=cost)
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Creature', PRICE + BOTH), Author(Source=[row]))


@pytest.mark.parametrize(
    'text', [f'Draw a card. ({CHOOSE})', f'This artifact has "{{1}}: {CHOOSE}"', CHANGE, 'Draw a card.']
)
def test_change_cannot_borrow_another_command(tmp_path, text):
    row = response(CHOOSE, 'change', 'either')
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', text), Author(Source=[row]))


def test_bad_source_loses_its_group_only(tmp_path):
    row = response(CHOOSE, 'change', 'either')
    other = action(end('draw-a-card', 'player'), kind='spell', line=3, targets=False)
    source = card('Source', 'Instant', f'Draw a card.\n{CHOOSE}\nDraw a card.')
    admit(tmp_path, source, Author(Source=[row, dict(row, line=2), other]))
    cached = load_store(tmp_path).cards['Source']
    assert cached.extraction.unsupported == [1]
    change, draw = branch_fixture(cached.extraction).supported_branches(cached.lines, independent_effects=True)
    assert change.response and change.response.clause == CHOOSE and change.action == 2
    assert draw.output and draw.output.event == 'draw-a-card' and draw.action == 3


@pytest.mark.parametrize(
    'row',
    [
        action(None, kind='spell', targets=True, single_target=True),
        response(CHOOSE, 'change', 'either', controlled=''),
        response(CHOOSE, 'change', 'either', protects_you=True),
        response(CHOOSE, 'change', 'either', 'spell-countered'),
        response(CHOOSE, 'change', 'either', single_only=True),
        response('Change a target of target spell or ability to this creature.', 'change', 'either'),
        response(CHANGE, 'change', 'either'),
        response(PROTECT, 'counter', 'spell', controlled=''),
        response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='t:creature'),
        response(BOTH, 'counter', 'either', 'spell-or-ability-countered', controlled='', protects_you=True),
    ],
)
def test_no_free_null_or_conflicting_filter(tmp_path, row):
    text = row['effects'][0].get('response', {}).get('clause', CHOOSE)
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', text), Author(Source=[row]))


@pytest.mark.parametrize(
    'fields',
    [
        {'single_target': True, 'targets': False},
        {'single_target': False},
        {'targets': False, 'target_player': 'you'},
        {'targets': True, 'target_player': 'opponent'},
        {'targets': True, 'single_target': True},
    ],
)
def test_affected_opponent_is_not_a_target(tmp_path, fields):
    row = action(end('life-loss-drain', 'player', actor='opponent'), kind='spell', **fields)
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', 'Each opponent loses 1 life.'), Author(Source=[row]))


@pytest.mark.parametrize('fields', [{'targets': False}, {'single_target': False}, {'target_player': 'either'}])
def test_archived_branches_cannot_supply_target_facts(tmp_path, fields):
    from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, hydrate

    row = branch('one', None, end('draw-a-card', 'player'), **fields)
    with pytest.raises(ValueError, match='Archived branches'):
        hydrate(tmp_path, [card('Source', 'Instant', 'Draw a card.')], Recorded(Source=[row]))


@pytest.mark.parametrize('typed', [True, False])
def test_partial_line_does_not_license_response(tmp_path, typed):
    import json

    class Partial(Author):
        def synthesize(self, prompt):
            return json.dumps({**json.loads(super().synthesize(prompt)), 'unsupported': [1]})

    row = response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')
    if not typed:
        del row['single_target']
        del row['effects'][0]['response']
    source = card('Source', 'Instant', PROTECT + '\nDraw a card.')
    draw = action(end('draw-a-card', 'player'), line=2, kind='spell', targets=False)
    admit(tmp_path, source, Partial(Source=[row, draw]))
    saved = load_store(tmp_path).cards['Source']
    assert saved.extraction.unsupported == [1]
    selected = branch_fixture(saved.extraction).branches[0]
    if typed:
        assert selected.response and selected.response.clause == PROTECT
    else:
        assert selected.unqualified_target and not selected.response
        assert selected.output and selected.output.event == 'spell-countered'
        legacy = type(saved).model_validate({**saved.model_dump(by_alias=True), 'extraction_version': 13})
        assert len(branch_fixture(legacy.extraction).supported_branches(legacy.lines, independent_effects=True)) == 2
    (good,) = branch_fixture(saved.extraction).supported_branches(saved.lines, independent_effects=True)
    assert good.action == 2 and good.output and good.output.event == 'draw-a-card'


def test_restricted_counter_cannot_drop_response_from_typed_action(tmp_path):
    out = end('spell-countered', 'deck', actor='either', origin='stack')
    row = action(out, kind='spell', targets=True, single_target=True)
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', PROTECT), Author(Source=[row]))
    source = card('Source', 'Instant', 'Counter target spell.')
    (branch,) = branch_fixture(admit(tmp_path, source, Author(Source=[row])).extraction).branches
    assert branch.response is None and branch.single_target and branch.targets


def test_typed_responder_cannot_supply_a_direct_permanent_selection(tmp_path):
    row = response(CHOOSE, 'change', 'either')
    row['effects'].append({'output': end('became-target', 'deck', 't:creature')})
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', CHOOSE), Author(Source=[row]))


def test_same_response_cannot_supply_an_ordinary_counter_as_a_sibling(tmp_path):
    row = response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')
    row['effects'].append({'output': row['effects'][0]['output']})
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Instant', PROTECT), Author(Source=[row]))


def test_opponent_target_is_not_interchangeable_with_an_unrestricted_player(tmp_path):
    row = action(end('life-loss-drain', 'player', actor='opponent'), kind='spell', targets=True, target_player='either')
    with pytest.raises(ValueError):
        admit(tmp_path, card('Source', 'Sorcery', 'Target opponent loses 1 life.'), Author(Source=[row]))


@pytest.mark.parametrize('fields', [{}, {'targets': True}, {'targets': False}])
def test_omitting_both_fields_does_not_make_a_restricted_counter_free(tmp_path, fields):
    from pipeline.transforms.strategy.instructions import CardRecord

    out = end('spell-countered', 'deck', actor='either', origin='stack')
    row = action(out, kind='spell', **fields)
    source = card('Source', 'Instant', PROTECT)
    historical = CardRecord(
        oracle_id='Source',
        fingerprint='test',
        model_id='offline',
        lines=[PROTECT],
        extraction_version=13,
        extraction=Instructions.model_validate({'instructions': [row], 'unsupported': []}),
    )
    (old,) = branch_fixture(historical.extraction).branches
    assert old.output and old.output.event == 'spell-countered' and old.response is None
    with pytest.raises(ValueError, match='target restriction'):
        admit(tmp_path, source, Author(Source=[row]))
    assert not load_store(tmp_path).cards
