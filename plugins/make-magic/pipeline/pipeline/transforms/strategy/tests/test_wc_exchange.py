"""An exchange binds one pair. Choosing new targets does not require a successful transfer."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.joint_selection import SHARED_PERMANENT_TYPE
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    OBJ,
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_joint_selection import slots
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source

PAIR = 'Exchange control of two target permanents that share a permanent type.'
SPLIT = (
    'Split second (As long as this spell is on the stack, '
    "players can't cast spells or activate abilities that aren't mana abilities.)"
)
TRADE = (
    'Exchange control of target noncreature spell and target creature. '
    "Then the spell's controller may choose new targets for it."
)
A = Member('first', 'object', 1, controller='B', owner='D', zone='battlefield')
B = Member('second', 'object', 2, controller='C', owner='E', zone='battlefield')
STACK = Member('first', 'spell', 1, controller='B', owner='D', zone='stack')
CAN = {('first', 'C'): True, ('second', 'B'): True}


pytestmark = pytest.mark.usefixtures('direct_exchange')


@pytest.fixture
def direct_exchange(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def exchange(text, retarget=None, **changes):
    rule = {'kind': 'exchange-control', 'clause': text, 'left': 'anchor', 'right': 'peer', 'retarget': retarget}
    return dict(RESULT, provision=rule | changes)


def pair():
    doc = archived_packet(dict(SPELL, targets=slots(SHARED_PERMANENT_TYPE, 't:permanent'), effects=[exchange(PAIR)]))
    return deck(
        (card('Role Reversal', 'Sorcery', PAIR), doc),
        (card('First', 'Legendary Artifact'), packet()),
        (card('Second', 'Legendary Artifact Creature'), packet()),
    )


def choose(first=A, second=B):
    return {'anchor': (first,), 'peer': (second,)}


def run(graph, first=A, second=B, *, current=None, can=CAN, identity='acting', choice=None, bound=None):
    from pipeline.transforms.strategy.provision_exchange import resolve

    if bound is None:
        (bound,) = [p for p in graph.provisions if p.rule.kind == 'exchange-control']
    return resolve(
        bound,
        graph,
        choose(first, second),
        current=choose(first, second) if current is None else current,
        can_change=can,
        stack_identity=identity,
        actor='A',
        choice=choice,
    )


def test_role_reversal_binds_both_occurrences_to_one_change():
    graph = pair()
    # A target projection alone retains the existing joint-assignment diagnostic.
    assert len(graph.select(Selector(0, 'became-target'))) == 2
    result = run(graph)
    assert result.eligible is result.exchanged is True
    assert result.controllers == (('first', 'C'), ('second', 'B'))
    assert result.chooser is None
    for key in CAN:
        denied = run(graph, can=CAN | {key: False})
        assert denied.exchanged is False and denied.controllers is None
        missing = run(graph, can={k: v for k, v in CAN.items() if k != key})
        assert missing.exchanged is None and missing.controllers is None
    assert run(graph).controllers == result.controllers


def sudden():
    ban = {
        'kind': 'regulate',
        'clause': 'Split second',
        'timing': None,
        'duration': 'while-on-stack',
        'consequence': {'kind': 'prohibit'},
        'limit': None,
    }
    rules = [
        dict(RESULT, provision=dict(ban, operation=op, eligibility=guard))
        for op, guard in [('cast', None), ('activate', '!mana_ability')]
    ]
    split = dict(ACTION, kind='static', modifies=None, effects=rules)
    spell = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': '-t:creature', 'guards': []}
    targets = [
        named('anchor', targeting=True, eligible=spell),
        dict(named('peer', targeting=True), distinct_from=['anchor']),
    ]
    trade = dict(SPELL, line=2, targets=targets, effects=[exchange(TRADE, 'anchor')])
    return card('Sudden Substitution', 'Instant', SPLIT + '\n' + TRADE, keywords=['Split second']), archived_packet(
        split, trade
    )


def stack_graph():
    spell = {'kind': 'spell', 'controller': 'either', 'zone': 'stack', 'fragment': '', 'guards': []}
    effect = dict(RESULT, event='spell-countered', subject=ref('prey'), unrestricted=True, optional=False)
    counter = packet(dict(SPELL, targets=[named('prey', targeting=True, eligible=spell)], effects=[effect]))
    graph = deck(
        sudden(),
        (card('Counter', 'Instant', 'Counter target spell.'), counter),
        (card('Body', 'Artifact Creature'), packet()),
    )
    assert not graph.gaps, graph.gaps
    return graph


def test_independent_choice_follows_the_still_legal_spell():
    graph = stack_graph()
    result = run(graph, STACK)
    assert result.controllers == (('first', 'C'), ('second', 'B'))
    assert result.chooser == 'C'
    for case in [
        {'current': choose(STACK, replace(B, zone='graveyard'))},
        {'can': {('first', 'C'): False}},
        {'current': choose(STACK, replace(B, controller='B'))},
    ]:
        result = run(graph, STACK, **case)
        assert result.eligible is True and result.exchanged is False
        assert result.controllers is None and result.chooser == 'B'
    gone = replace(STACK, zone='graveyard')
    for peer in (B, replace(B, zone='graveyard')):
        result = run(graph, STACK, current=choose(gone, peer))
        assert result.exchanged is False and result.chooser is None


def test_stack_identity_and_both_snapshots():
    graph = stack_graph()
    for member, identity, expected in [
        (STACK, 'first', False),
        (STACK, None, None),
        (replace(STACK, position=0), 'other', True),
        (replace(STACK, position=2), 'other', False),
        (replace(STACK, kind='ability'), 'other', False),
        (replace(STACK, identity=None), 'other', None),
        (STACK, 'other', True),
    ]:
        result = run(graph, member, identity=identity)
        assert result.eligible is result.exchanged is expected
        if expected is not True:
            assert result.controllers is result.chooser is None
    assert run(graph, STACK, current=choose(replace(STACK, identity='decoy'), B)).chooser is None
    assert run(graph, STACK, current=choose(replace(STACK, position=0), B)).chooser is None
    assert run(graph, STACK, can={}).chooser is None
    assert run(graph, STACK, current={'anchor': (STACK,)}).exchanged is None
    with pytest.raises(ValueError):
        run(graph, STACK, bound=next(p for p in stack_graph().provisions if p.rule.kind == 'exchange-control'))


def test_joint_constraint_and_exact_identity_are_rechecked():
    graph = pair()
    for change, verdict in [
        ({'resolution': {'type_line': 'Legendary Creature'}}, False),
        ({'resolution': {}}, None),
        ({'identity': 'other'}, False),
        ({'identity': None}, None),
        ({'controller': 'B'}, False),
        ({'controller': None}, None),
        ({}, True),
    ]:
        result = run(graph, current=choose(A, replace(B, **change)))
        assert result.eligible is True
        assert result.exchanged is verdict
        assert (result.controllers is not None) == (verdict is True)
    assert run(graph, A, A).eligible is False
    assert run(graph, A, replace(B, identity=None)).eligible is None


def test_split_second_regulates_only_during_the_window():
    from pipeline.transforms.strategy.regulations import Activate, resolve

    graph = stack_graph()
    for proposal, expected in [
        (cast(origin='hand'), False),
        *[
            (Activate(kind='activate', actor='B', subject='second', mana_ability=mana), mana)
            for mana in (True, False, None)
        ],
    ]:
        (rule,) = graph.regulations_for(proposal)
        assert rule.edge.position == 0 and rule.edge.line == 1
        for active in (True, False):
            decision = rule.bind(graph, proposal, source(rule, active=active))
            assert resolve(graph, proposal, [decision], ordinary=True) is (expected if active else True)


@pytest.mark.parametrize('changes', [{'left': 'missing'}, {'right': 'anchor'}, {'retarget': 'peer'}])
def test_exchange_needs_two_bound_targets_and_retarget_needs_a_spell(changes):
    effect = exchange(PAIR, **changes)
    doc = packet(dict(SPELL, targets=slots(SHARED_PERMANENT_TYPE, 't:permanent'), effects=[effect]))
    graph = deck((card('Role Reversal', 'Sorcery', PAIR), doc))
    assert not graph.provisions


def test_spell_controllers_own_choice_including_when_the_exchange_fails():
    from pipeline.transforms.strategy.provision_exchange import TargetChoice

    graph = stack_graph()
    (edge,) = graph.select(Selector(1, 'spell-countered'))

    def target(identity, position=1):
        return {'prey': (Member(identity, 'spell', position=position, zone='stack'),)}

    choice = TargetChoice(edge, 'first', 'C', target('old'), target('acting', 0))
    for changes, expected in [
        ({}, True),
        ({'actor': 'B'}, False),
        ({'actor': 'A'}, False),
        ({'identity': 'other'}, False),
        ({'new': target('first')}, False),
        ({'new': target('acting', 1)}, False),
        ({'new': target('second', 2)}, False),
        ({'new': target(None)}, None),
        ({'old': target('first')}, False),
        ({'new': None}, True),
        ({'new': {'prey': ()}}, False),
        ({'new': {'prey': (B,)}}, False),
        ({'division': {'prey': (3,)}, 'new_division': {'prey': (2,)}}, False),
        ({}, True),
    ]:
        result = run(graph, STACK, choice=replace(choice, **changes))
        assert result.exchanged is True
        assert result.choice_allowed is expected
    for peer in [replace(B, controller='B'), replace(B, zone='graveyard')]:
        for actor, expected in [('C', False), ('B', True), ('A', False)]:
            result = run(graph, STACK, current=choose(STACK, peer), choice=replace(choice, actor=actor))
            assert result.exchanged is False and result.choice_allowed is expected
    assert run(graph, STACK, current=choose(replace(STACK, zone='graveyard'), B), choice=choice).choice_allowed is False
    assert run(graph, STACK, can={}, choice=choice).choice_allowed is None
    assert run(graph, replace(STACK, position=0), choice=choice).choice_allowed is False
    with pytest.raises(ValueError):
        (other,) = stack_graph().select(Selector(1, 'spell-countered'))
        run(graph, STACK, choice=replace(choice, spell=other))


@pytest.fixture
def ready():
    from pipeline.transforms.strategy.provision_exchange import TargetChoice
    from pipeline.transforms.strategy.tests.test_wc_split_second import printed

    slot = named(
        'body', targeting=True, eligible=dict(OBJ, controller='you', zone='battlefield', fragment='t:creature')
    )
    effect = dict(RESULT, event='untap', subject=ref('body'))
    spell = card('Ready', 'Instant', 'Untap target creature you control.')
    graph = deck(
        printed(), (spell, packet(dict(SPELL, targets=[slot], effects=[effect]))), (card('Body', 'Creature'), packet())
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(1, 'untap'))
    prior = replace(B, identity='prior', controller='B')

    def check(target, *, actor='C', peer=B, old=prior, can=CAN):
        new = None if target is None else {'body': (target,)}
        choice = TargetChoice(edge, 'first', actor, {'body': (old,)}, new)
        result = run(graph, STACK, current=choose(STACK, peer), can=can, choice=choice)
        assert result.chooser == actor
        return result.choice_allowed

    return check


def test_new_target_cannot_borrow_the_original_peer_controller(ready):
    independent = replace(B, identity='another')
    assert ready(independent) is True
    assert ready(replace(B, controller='B')) is False
    assert ready(replace(B, controller=None)) is False
    assert ready(B) is False
    assert ready(independent) is True


@pytest.mark.parametrize('controller', ['C', 'B'])
def test_departed_peer_can_be_kept_but_not_selected_anew(ready, controller):
    gone = replace(B, zone='graveyard', controller=controller)
    original = replace(B, controller='B')
    independent = replace(original, identity='another')
    assert ready(None, actor='B', peer=gone, old=original) is True
    assert ready(gone, actor='B', peer=gone, old=original) is True
    assert ready(gone, actor='B', peer=gone, old=B) is False
    assert ready(independent, actor='B', peer=gone) is True
    assert ready(original, actor='B', peer=gone) is False
    assert ready(independent, actor='B', peer=gone) is True


def test_failed_exchange_uses_the_current_peer_controller(ready):
    same = replace(B, controller='B')
    denied = {('first', 'C'): False}
    assert ready(same, actor='B', peer=same) is True
    assert ready(B, actor='B', peer=same) is False
    assert ready(same, actor='B', can=denied) is False
    assert ready(same, actor='B', peer=same) is True


def test_new_target_uses_only_established_peer_facts(ready):
    same = replace(B, controller='B')
    assert ready(replace(same, zone=None, controller=None), actor='B', peer=same) is True
    assert ready(same, actor='B', peer=replace(same, zone=None)) is None
    assert ready(replace(same, identity='other', controller=None), actor='B', peer=same) is None


def test_crossed_binding_cannot_authorize_the_previous_controller():
    graph = stack_graph()
    for peer in (replace(B, identity='decoy'), replace(B, position=1), replace(B, identity=None, zone='graveyard')):
        result = run(graph, STACK, current=choose(STACK, peer))
        assert result.controllers is result.chooser is None
    result = run(graph, STACK, current=choose(replace(STACK, controller='D'), replace(B, zone='graveyard')))
    assert result.chooser == 'D'
    result = run(
        graph,
        STACK,
        current=choose(STACK, replace(B, controller='D')),
        can={('first', 'D'): True, ('second', 'B'): True},
    )
    assert result.controllers == (('first', 'D'), ('second', 'B')) and result.chooser == 'D'


def test_retarget_reuses_the_mixed_slot_and_restriction():
    from pipeline.transforms.strategy.provision_exchange import TargetChoice
    from pipeline.transforms.strategy.tests.test_wc_stack import ABILITY, EVENT, LEGEND

    slot = named('focus', targeting=True, eligible={'one_of': [ABILITY, LEGEND]})
    counter = dict(RESULT, event=EVENT, subject=ref('focus'), unrestricted=True, optional=False)
    text = 'Counter target activated ability, triggered ability, or legendary spell.'
    graph = deck(
        sudden(),
        (card('Intervene', 'Instant', text), packet(dict(SPELL, targets=[slot], effects=[counter]))),
        (card('Body', 'Legendary Creature'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(1, EVENT))
    old = {'focus': (Member('prior', 'ability', 1, zone='stack'),)}
    for target, expected in [
        (Member('different', 'ability', 1, zone='stack'), True),
        (Member('different', 'spell', 1, zone='stack'), False),
        (Member('different', 'spell', 2, zone='stack'), True),
    ]:
        change = {'focus': (target,)}
        choice = TargetChoice(edge, 'first', 'C', old, change)
        assert run(graph, STACK, choice=choice).choice_allowed is expected


def test_split_second_applies_to_the_actual_activation_on_one_holder():
    from pipeline.transforms.strategy.regulations import Activate, resolve
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW
    from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, MANA

    supplier = card('Supplier', 'Artifact', '{T}: Draw a card.\n' + ADD)
    doc = packet(dict(ACTIVATE, moves_library=True, effects=[DRAW]), dict(ACTIVATE, line=2, effects=[MANA]))
    graph = deck(sudden(), (supplier, doc))
    assert not graph.gaps
    for event, expected in [('draw-a-card', False), ('mana-produced', True)]:
        (edge,) = graph.select(Selector(1, event))
        proposal = Activate(
            kind='activate',
            subject=edge.object_id,
            ability=edge.source_id,
            actor='B',
            mana_ability=edge.is_mana_ability,
        )
        (rule,) = graph.regulations_for(proposal)
        decision = rule.bind(graph, proposal, source(rule))
        assert resolve(graph, proposal, [decision], ordinary=True) is expected


def test_new_peer_uses_current_characteristics_without_rewriting_an_old_choice(ready):
    same = replace(B, controller='B')
    other = replace(same, identity='another')
    for snapshot, expected in (
        ({'type_line': 'Creature'}, True),
        ({'type_line': 'Artifact'}, False),
        ({}, None),
        ({'type_line': 'Creature'}, True),
    ):
        current = replace(same, resolution=snapshot)
        assert ready(same, actor='B', peer=current, old=other) is expected
        assert ready(other, actor='B', peer=current, old=same) is True
        assert ready(same, actor='B', peer=current, old=same) is True
        # A proposed participant cannot change the peer's actual attributes.
        if expected is False:
            assert (
                ready(replace(same, resolution={'type_line': 'Creature'}), actor='B', peer=current, old=other) is False
            )


def test_resolution_keeps_the_original_pair_even_when_one_becomes_illegal():
    graph = stack_graph()
    gone = replace(STACK, zone='graveyard')
    missing = replace(B, zone=None)
    for peer, expected in ((B, True), (replace(B, zone='graveyard'), False), (missing, None)):
        result = run(graph, STACK, current=choose(gone, peer))
        assert result.eligible is True
        assert result.surviving_target is expected
        assert result.exchanged is False
    assert run(graph, STACK, current=choose(gone, replace(B, identity='other'))).surviving_target is False
    assert run(graph, STACK, can={}).surviving_target is True


def test_exchange_carries_control_without_transferring_ownership():
    for g, first in ((stack_graph(), STACK), (pair(), A)):
        result = run(g, first)
        assert result.matches_control('first', controller='C', owner='D') is True
        assert result.matches_control('first', controller='B', owner='D') is False
        assert result.matches_control('first', controller='C', owner='C') is False
        assert result.matches_control('second', controller='B', owner='E') is True
        assert result.matches_control('other', controller='C', owner='D') is False
        assert result.matches_control('first', controller='C', owner=None) is None
        assert result.matches_control('first', controller='C', owner='D') is True
        assert run(g, first, can={}).matches_control('first', controller='C', owner='D') is None
        assert run(g, first, can={('first', 'C'): False}).matches_control('first', controller='C', owner='D') is False


def test_ordinary_entry_requires_the_exchanged_spell_on_this_cast():
    from pipeline.transforms.strategy.event_evidence import Observation

    g = deck(sudden(), (card('Knowledge Pool', 'Artifact'), packet()), (card('Body', 'Creature'), packet()))
    result = run(g, STACK)
    f = {
        'object': '1',
        'object_controller': 'C',
        'object_owner': 'D',
        'origin': 'stack',
        'actor': 'you',
        'cast_id': 'first',
        'cast': True,
    }
    entry = Observation('artifact-enters', f, {'1': g.cards[1]})
    assert result.matches_cast_entry(g, entry) is True
    for changes, expected in (
        ({'object': '2'}, False),
        ({'object_owner': 'C'}, False),
        ({'object_controller': 'B'}, False),
        ({'cast_id': 'another'}, False),
        ({'cast_id': None}, None),
        ({'origin': 'graveyard'}, False),
        ({'cast': False}, False),
    ):
        assert result.matches_cast_entry(g, replace(entry, facts=f | changes)) is expected
    assert result.matches_cast_entry(g, replace(entry, objects={'1': g.cards[2]})) is False
    assert result.matches_cast_entry(g, replace(entry, objects={})) is None
    assert result.matches_cast_entry(g, entry) is True


@pytest.fixture
def abrade():
    text = 'Choose one —\n• Abrade deals 3 damage to target creature.\n• Destroy target artifact.'
    choices = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'damage', 'line': 2, 'cost': None}, {'id': 'destroy', 'line': 3, 'cost': None}],
    }
    targets = [
        named(kind, mode=mode, targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:' + kind))
        for kind, mode in [('creature', 'damage'), ('artifact', 'destroy')]
    ]
    hit = dict(
        RESULT, line=2, mode='damage', event='damage-dealt', source=ref('self'), recipient=ref('creature'), amount=3
    )
    destroy = dict(RESULT, line=3, mode='destroy', event='permanent-destroyed', subject=ref('artifact'), optional=False)
    doc = archived_packet(dict(SPELL, choices=choices, targets=targets, effects=[hit, destroy]))
    graph = deck(sudden(), (card('Abrade', 'Instant', text), doc), (card('Body', 'Artifact Creature'), packet()))
    assert not graph.gaps, graph.gaps
    return graph


def test_exchange_choice_cannot_change_the_selected_spells_mode(abrade):
    from pipeline.transforms.strategy.provision_exchange import TargetChoice

    graph = abrade
    announced = replace(STACK, facts={'choice': 'damage'})

    def check(event, slot, member=announced):
        (edge,) = graph.select(Selector(1, event))
        old = {slot: (replace(B, identity='old'),)}
        new = {slot: (replace(B, identity='new'),)}
        result = run(graph, member, choice=TargetChoice(edge, 'first', 'C', old, new))
        assert result.controllers == (('first', 'C'), ('second', 'B'))
        return result.choice_allowed

    assert check('damage-dealt', 'creature') is True
    assert check('permanent-destroyed', 'artifact') is False
    assert check('permanent-destroyed', 'artifact', STACK) is None
    destroy_mode = replace(STACK, facts={'choice': 'destroy', 'cast_id': 'first'})
    assert check('permanent-destroyed', 'artifact', destroy_mode) is True
    foreign = replace(STACK, facts={'choice': 'damage', 'cast_id': 'other'})
    assert check('damage-dealt', 'creature', foreign) is False


def test_keeping_joint_targets_does_not_reselect_them_or_guarantee_exchange():
    from pipeline.transforms.strategy.provision_copies import check_retarget

    graph = pair()
    (exchange_rule,) = graph.provisions
    changed = replace(B, resolution={'type_line': 'Creature'})

    def check(first, second):
        return check_retarget(
            graph,
            exchange_rule.edge,
            original_identity='acting',
            stack_identity='acting',
            old=choose(),
            new=choose(first, second),
            actor='A',
            original_actor='A',
        )

    assert check(replace(A, identity='new'), changed) is False
    assert check(A, replace(changed, identity='new')) is False
    assert check(A, changed) is True
    result = run(graph, current=choose(A, changed))
    assert result.exchanged is False and result.controllers is None


def test_current_snapshot_can_omit_but_cannot_contradict_the_selected_position():
    graph = pair()
    for position, expected in [(2, True), (1, False), (None, True)]:
        current = replace(B, position=position, resolution={'type_line': 'Artifact'})
        result = run(graph, current=choose(A, current))
        assert result.exchanged is expected
        assert result.controllers == ((('first', 'C'), ('second', 'B')) if expected else None)
    missing = replace(B, position=None, resolution={})
    assert run(graph, current=choose(A, missing)).exchanged is None


def test_current_snapshot_cannot_let_a_new_target_change_the_peers_printing(abrade):
    from pipeline.transforms.strategy.provision_exchange import TargetChoice

    (edge,) = abrade.select(Selector(1, 'damage-dealt'))
    spell = replace(STACK, facts={'choice': 'damage'})
    peer = replace(B, position=None, resolution={'type_line': 'Creature'})
    old = {'creature': (replace(B, identity='old'),)}
    for position, expected in [(2, True), (1, False)]:
        new = {'creature': (replace(B, controller='B', position=position),)}
        choice = TargetChoice(edge, 'first', 'C', old, new)
        result = run(abrade, spell, current=choose(spell, peer), choice=choice)
        assert result.exchanged is True and result.choice_allowed is expected
