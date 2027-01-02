"""Untargeted stack groups bind exact occurrences independently of their siblings."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_entry_projection import listener

OTHER = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.object != event.source'}
ABILITY = {'kind': 'ability', 'controller': 'either', 'fragment': '', 'guards': []}
STACK = dict(ABILITY, kind='spell', zone='stack', guards=[OTHER])
EACH = {'kind': 'each'}
MOVE = dict(RESULT, event='card-exiled', subject=ref('casts'), optional=False)
COUNTER = dict(RESULT, event='ability-countered', subject=ref('pending'), unrestricted=True, optional=False)

SELF = Member('resolving', 'spell', 0, 'A', zone='stack')
OTHER_CAST = replace(SELF, identity='0')
COPY = Member('copy', 'spell', controller='B', zone='stack', facts={'counterable': False})
ACTIVATION = Member('activation', 'ability', controller='A', zone='stack', facts={'ability_kind': 'activated'})
TRIGGER = Member('trigger', 'ability', controller='B', zone='stack', facts={'ability_kind': 'triggered'})
ALL = CandidatePool((SELF, OTHER_CAST, COPY, ACTIVATION, TRIGGER), complete=True)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def sweep(*extras):
    source = card('Clear', 'Instant', 'Exile all other spells and counter all abilities.')
    groups = [named('casts', eligible=STACK, count=EACH), named('pending', eligible=ABILITY, count=EACH)]
    return deck((source, packet(dict(SPELL, targets=groups, effects=[MOVE, COUNTER]))), *extras)


def test_ordinary_movement_never_proves_a_counter():
    graph = sweep()
    assert not graph.gaps, graph.gaps
    (move,) = graph.select(Selector(0, 'card-exiled', origin='stack'))
    (counter,) = graph.select(Selector(0, 'ability-countered', origin='stack'))
    (derived,) = graph.select(Selector(0, 'spell-or-ability-countered'))
    assert not move.targets and not counter.targets and move.source_id == counter.source_id
    assert graph.derived_from(derived) is counter
    assert not graph.derived_from(move)
    for event in ('spell-countered', 'card-enters-graveyard', 'became-target'):
        assert not graph.select(Selector(0, event))


def test_ability_group_survives_missing_and_incompatible_spell_evidence():
    graph = sweep()
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    for other in ({}, {'casts': ()}, {'casts': (SELF,)}):
        result = graph.participants(
            edge,
            {'pending': (ACTIVATION, TRIGGER), **other},
            pools={'pending': ALL, 'casts': ALL},
            stack_identity='resolving',
            uses={(1, 'subject'): ('trigger', 'activation')},
        )
        assert result.possible is True
    assert graph.participants(edge, {'pending': (ACTIVATION,)}, pools={'pending': ALL}).possible is False


def test_every_other_spell_includes_copies_and_another_cast_of_the_same_printing():
    graph = sweep()
    (edge,) = graph.select(Selector(0, 'card-exiled'))

    def check(*chosen, source: str | None = 'resolving', pool=ALL, use=None):
        return graph.participants(
            edge,
            {'casts': chosen},
            stack_identity=source,
            pools={'casts': pool},
            uses={} if use is None else {(0, 'subject'): use},
        ).possible

    assert check(OTHER_CAST, COPY, use=('copy', '0')) is True
    assert check(OTHER_CAST, COPY, use=('activation',)) is False
    assert check(OTHER_CAST, COPY, SELF) is False
    assert check(OTHER_CAST) is check(COPY) is check() is False
    assert check(OTHER_CAST, COPY, source=None) is None
    assert check(OTHER_CAST, COPY, pool=replace(ALL, complete=False)) is None
    assert check(pool=CandidatePool((SELF, TRIGGER), complete=True)) is True
    assert check(SELF, COPY, source='0') is True


@pytest.mark.parametrize(
    ('member', 'expected'),
    [
        (replace(ACTIVATION, zone='battlefield'), False),
        (replace(TRIGGER, zone=None), None),
        (replace(TRIGGER, facts={'mana_ability': True}), False),
        (replace(ACTIVATION, facts={'ability_kind': 'static'}), False),
        (replace(ACTIVATION, identity=None), None),
    ],
)
def test_ability_pool_and_assignment_require_stack_evidence(member, expected):
    graph = sweep()
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    pool = CandidatePool((member,), complete=True)
    for chosen, answer in [((member,), expected), ((), True if expected is False else None)]:
        assert graph.participants(edge, {'pending': chosen}, pools={'pending': pool}).possible is answer


def test_one_identity_cannot_be_both_a_spell_and_an_ability():
    graph = sweep()
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    for identity, expected in [('copy', False), ('resolving', False), ('other', True)]:
        ability = replace(ACTIVATION, identity=identity)
        selected = {'casts': (COPY,), 'pending': (ability,)}
        pools = {key: CandidatePool(value, complete=True) for key, value in selected.items()}
        assert graph.participants(edge, selected, pools=pools, stack_identity='resolving').possible is expected


def test_counter_use_cannot_claim_a_protected_ability_or_drop_it_from_selection():
    graph = sweep()
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    protected = replace(TRIGGER, facts={'counterable': False})
    both = (ACTIVATION, protected)
    pools = {'pending': CandidatePool(both, complete=True)}

    def check(chosen, used):
        return graph.participants(edge, {'pending': chosen}, pools=pools, uses={(1, 'subject'): (used,)}).possible

    assert check(both, 'activation') is True
    assert check(both, 'trigger') is False
    assert check((ACTIVATION, TRIGGER), 'trigger') is False
    assert check((ACTIVATION, replace(TRIGGER, facts={'counterable': True})), 'trigger') is False
    assert check((ACTIVATION,), 'activation') is False


@pytest.mark.parametrize('event', ['card-exiled', 'card-enters-graveyard'])
def test_stack_movement_transfers_to_other_dispositions_and_names(event):
    text = 'Exile all spells you control.' if event == 'card-exiled' else 'Put all spells you control into graveyards.'
    slot = named('mine', eligible=dict(STACK, controller='you', guards=[]), count=EACH)
    move = dict(MOVE, subject=ref('mine'), event=event)
    graph = deck((card('Withdraw', 'Instant', text), packet(dict(SPELL, targets=[slot], effects=[move]))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event, origin='stack'))
    for chosen, answer in [((SELF, OTHER_CAST), True), ((SELF,), False), ((COPY,), False)]:
        assert (
            graph.participants(
                edge, {'mine': chosen}, pools={'mine': ALL}, actor='A', stack_identity='resolving'
            ).possible
            is answer
        )


@pytest.mark.parametrize('identity', [None, '', ' ', 'either'])
def test_an_unidentified_stack_member_cannot_prove_presence_or_absence(identity):
    graph = sweep()
    (move,) = graph.select(Selector(0, 'card-exiled'))
    unknown = replace(COPY, identity=identity)
    for selected in ((), (unknown,)):
        assert (
            graph.participants(
                move,
                {'casts': selected},
                pools={'casts': CandidatePool((unknown,), complete=True)},
                stack_identity='resolving',
            ).possible
            is None
        )


def test_stack_move_requires_typed_members_and_real_scope():
    graph = sweep()
    (move,) = graph.select(Selector(0, 'card-exiled'))
    for candidate in (
        replace(COPY, kind='object', facts={'kind': 'spell'}),
        replace(COPY, zone='hand'),
        replace(ACTIVATION, facts={'kind': 'spell'}),
    ):
        assert (
            graph.participants(
                move,
                {'casts': (candidate,)},
                stack_identity='resolving',
                pools={'casts': CandidatePool((candidate,), complete=True)},
            ).possible
            is False
        )
    with pytest.raises(ValueError, match='out-of-scope'):
        graph.participants(move, {'unavailable': ()})
    with pytest.raises(ValueError, match='Unknown result'):
        graph.participants(move, {}, uses={(3, 'subject'): ()})
    both = {'casts': (OTHER_CAST, COPY), 'pending': ()}
    assert (
        graph.participants(
            move, both, pools=dict.fromkeys(both, ALL), stack_identity='resolving', uses={(1, 'subject'): ('trigger',)}
        ).possible
        is False
    )


@pytest.mark.parametrize('change', [{'zone': 'hand'}, {'zone': None}, {'kind': 'ability'}])
def test_a_wrong_supplier_loses_only_the_movement(change):
    source = card('Clear', 'Instant', 'Exile all other spells and counter all abilities.')
    wrong = ABILITY if 'kind' in change else STACK | change
    groups = [named('casts', eligible=wrong, count=EACH), named('pending', eligible=ABILITY, count=EACH)]
    graph = deck((source, packet(dict(SPELL, targets=groups, effects=[MOVE, COUNTER]))))
    assert graph.gaps and not graph.select(Selector(0, 'card-exiled'))
    (survivor,) = graph.select(Selector(0, 'ability-countered'))
    assert graph.participants(survivor, {'pending': (ACTIVATION, TRIGGER)}, pools={'pending': ALL}).possible is True


def test_pending_exile_requires_a_spell_and_is_independent_of_counterability():
    graph = sweep()
    (move,) = graph.select(Selector(0, 'card-exiled'))
    for kind, origin, expected in [
        ('spell', 'stack', True),
        ('ability', 'stack', False),
        (None, 'stack', None),
        ('spell', 'hand', False),
    ]:
        facts = {'object': 'copy', 'kind': kind, 'origin': origin, 'counterable': False, 'stack_identity': 'resolving'}
        result = graph.replace_pending(move, Observation('card-exiled', facts, {}), ())
        assert result.permitted is expected
        if expected:
            assert result.observed and result.observed.facts['object'] == 'copy'


@pytest.mark.parametrize('event', ['ability-countered', 'spell-or-ability-countered'])
@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({}, True),
        ({'counterable': False}, False),
        ({'kind': 'spell'}, False),
        ({'origin': 'battlefield'}, False),
        ({'origin': None}, None),
        ({'ability_kind': 'static'}, False),
        ({'mana_ability': True}, False),
    ],
)
def test_pending_counter_and_derived_view_share_the_ability_domain(event, changes, expected):
    graph = sweep()
    (edge,) = graph.select(Selector(0, event))
    facts = {'object': 'other', 'kind': 'ability', 'origin': 'stack'} | changes
    outcome = graph.replace_pending(edge, Observation(event, facts, {}), ())
    assert outcome.permitted is expected
    assert (outcome.observed is not None) is (expected is True)


@pytest.mark.parametrize(
    ('identity', 'acting', 'expected'),
    [('other', 'other', False), ('0', 'acting', True), ('other', None, None), ('other', 'acting', True)],
)
def test_pending_movement_uses_the_same_stack_identity_as_selection(identity, acting, expected):
    graph = sweep()
    (edge,) = graph.select(Selector(0, 'card-exiled'))
    member = replace(COPY, identity=identity)
    selection = graph.participants(
        edge, {'casts': (member,)}, stack_identity=acting, pools={'casts': CandidatePool((member,), complete=True)}
    )
    assert selection.possible is expected
    facts = {'object': identity, 'origin': 'stack', 'kind': 'spell', 'counterable': False}
    if acting is not None:
        facts['stack_identity'] = acting
    outcome = graph.replace_pending(edge, Observation('card-exiled', facts, {}), ())
    assert outcome.permitted is expected
    assert (outcome.observed is not None) is (expected is True)


@pytest.mark.parametrize('event', ['ability-countered', 'spell-or-ability-countered'])
@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({'object': 'resolving'}, False),
        ({'object': 'either'}, None),
        ({'kind': None, 'mana_ability': True}, False),
        ({'kind': None, 'ability_kind': 'static'}, False),
        ({'kind': None, 'ability_kind': 'activated'}, True),
        ({'destination': 'hand'}, False),
        ({'is_card': True}, False),
        ({'kind': 'ability', 'ability_kind': 'triggered', 'copy': True}, True),
    ],
)
def test_counter_projections_keep_the_same_stack_occurrence(event, changes, expected):
    graph = sweep()
    (edge,) = graph.select(Selector(0, event))
    facts = {'object': 'other', 'kind': 'ability', 'origin': 'stack', 'stack_identity': 'resolving'}
    result = graph.replace_pending(edge, Observation(event, facts | changes, {}), ())
    assert result.permitted is expected
    assert (result.observed is not None) is (expected is True)


@pytest.mark.parametrize(
    ('changes', 'permitted', 'heard'),
    [
        ({'object': 'either'}, None, None),
        ({'destination': 'hand'}, False, False),
        ({'ability_kind': 'activated'}, False, False),
        ({'copy': 'false'}, False, False),
        ({'is_card': False, 'copy': True}, True, False),
        ({'copy': True}, True, False),
        ({'is_card': True, 'copy': False}, True, True),
        ({'is_card': True, 'destination': None}, True, True),
        ({'is_card': True, 'destination': 'exile'}, True, True),
        ({'is_card': True, 'copy': True}, False, False),
        ({}, True, None),
    ],
)
def test_moving_a_stack_copy_cannot_supply_an_exiled_card(changes, permitted, heard):
    source = card('Sweep', 'Instant', 'Exile all other spells.')
    group = named('casts', eligible=STACK, count=EACH)
    action = packet(dict(SPELL, targets=[group], effects=[MOVE]))
    graph = deck((source, action), listener('card-exiled', actor='either'))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'card-exiled'))
    (watch,) = graph.select(Selector(1, 'draw-a-card'))
    facts = {'object': 'other', 'kind': 'spell', 'origin': 'stack', 'stack_identity': 'resolving'}
    result = graph.replace_pending(edge, Observation('card-exiled', facts | changes, {}), ())
    assert result.permitted is permitted
    assert (result.observed is not None) is (permitted is True)
    assert graph.matches_outcome(watch, result) is heard


@pytest.mark.parametrize(
    ('event', 'kind', 'changes'),
    [
        ('card-exiled', 'spell', {'kind': 'ability'}),
        ('card-exiled', 'spell', {'origin': 'hand'}),
        ('card-exiled', 'spell', {'copy': True}),
        ('card-exiled', 'spell', {'destination': 'graveyard'}),
        ('ability-countered', 'ability', {'kind': 'spell'}),
        ('ability-countered', 'ability', {'destination': 'hand'}),
        ('spell-or-ability-countered', 'ability', {'mana_ability': True}),
    ],
)
def test_a_completed_stack_receipt_cannot_change_domain_or_supply_a_sibling(event, kind, changes):
    events = ('card-exiled', 'ability-countered', 'spell-or-ability-countered', 'spell-countered')
    graph = sweep(*(listener(name, actor='either') for name in events))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    facts = {'object': 'w', 'kind': kind, 'origin': 'stack', 'stack_identity': 's', 'is_card': kind == 'spell'}
    outcome = graph.replace_pending(edge, Observation(event, facts, {}), ())
    assert outcome.observed
    altered = replace(outcome.observed, facts=outcome.observed.facts | changes)
    for position, name in enumerate(events, start=1):
        (watch,) = graph.select(Selector(position, 'draw-a-card'))
        assert graph.matches_outcome(watch, outcome) is (name == event)
        assert graph.matches_outcome(watch, replace(outcome, observed=altered)) is False
        if name != event:
            sibling = replace(outcome.observed, event=name)
            assert graph.matches_outcome(watch, replace(outcome, observed=sibling)) is False


def test_a_countered_copy_does_not_supply_the_derived_graveyard_card():
    from pipeline.transforms.strategy.tests.test_wc_stack_identity import counter

    graph, edge = counter('spell')
    (move,) = graph.select(Selector(0, 'card-enters-graveyard'))
    facts = {'object': 'other', 'kind': 'spell', 'origin': 'stack', 'stack_identity': 'acting', 'copy': True}
    pending = Observation('spell-countered', facts, {'other': {'type_line': 'Instant'}})
    assert graph.replace_pending(edge, pending, ()).permitted is True
    graveyard = replace(pending, event='card-enters-graveyard')
    assert graph.replace_pending(move, graveyard, ()).permitted is False
    card_move = replace(graveyard, facts=dict(facts, copy=False, is_card=True))
    assert graph.replace_pending(move, card_move, ()).permitted is True


@pytest.mark.parametrize(
    ('identity', 'claim', 'allowed', 'listens'),
    [
        ('0', {}, True, True),
        ('copy', {}, True, False),
        ('copy', {'is_card': True, 'copy': False}, False, False),
        ('0', {'is_card': False}, False, False),
        ('trigger', {'is_card': True}, False, False),
        ('unselected', {'is_card': True}, False, False),
    ],
)
def test_one_stack_move_cannot_relabel_a_selected_member(identity, claim, allowed, listens):
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence

    graph = sweep(listener('card-exiled', actor='either'))
    (edge,) = graph.select(Selector(0, 'card-exiled'))
    (watch,) = graph.select(Selector(1, 'draw-a-card'))
    original = replace(OTHER_CAST, facts={'is_card': True, 'copy': False})
    duplicate = replace(COPY, facts={'copy': True})
    pool = CandidatePool((SELF, original, duplicate, TRIGGER), complete=True)
    evidence = ParticipantEvidence(
        edge, {'casts': (original, duplicate), 'pending': (TRIGGER,)}, {'casts': pool, 'pending': pool}, 'A'
    )
    facts = {'object': identity, 'kind': 'spell', 'origin': 'stack', 'stack_identity': 'resolving'}
    outcome = graph.replace_pending(edge, Observation('card-exiled', facts | claim, {}, participants=evidence), ())
    assert outcome.permitted is allowed
    assert graph.matches_outcome(watch, outcome) is listens


def test_counter_replacement_uses_the_counter_selection():
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
    from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE, force

    graph = deck((card('Force', 'Instant', FORCE), packet(force())), (card('Other', 'Instant'), packet()))
    (counter,) = graph.select(Selector(0, 'spell-countered'))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    selected = Member('other', 'spell', 1, 'B', zone='stack', facts={'is_card': True})
    group = ParticipantEvidence(counter, {'target': (selected,)}, {}, 'A')
    facts = {'object': 'other', 'kind': 'spell', 'origin': 'stack', 'stack_identity': 'force', 'is_card': True}
    proposal = Observation('card-exiled', facts, {'other': graph.cards[1]}, participants=group)
    assert graph.bind_pending(exile, proposal)[0] is True
