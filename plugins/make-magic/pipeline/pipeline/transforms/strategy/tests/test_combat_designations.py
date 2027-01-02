"""Ask about a proposed combat action without declaring an attacker or a blocker."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_copies as copies
from pipeline.transforms.strategy import provision_permissions as permissions
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, OBJ, RESULT, TRIGGER, card, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

SUSPECT = 'creature-suspected'
GOAD = 'creature-goaded'
DURATION = 'As long as this enchantment remains on the battlefield'
ATTACK = permissions.ProposedAction('attack', 'Ben', 'one', combat='second', declared_attackers=1)
BLOCK = permissions.ProposedAction('block', 'Ben', 'one', combat='second')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def sources():
    """Use the entry abilities and the attack restriction from three printed cards."""
    pursuit = card(
        'Hot Pursuit',
        'Enchantment',
        'When this enchantment enters, suspect target creature an opponent controls. '
        f'{DURATION}, that creature is also goaded.',
    )
    target = dict(OBJ, zone='battlefield', fragment='t:creature', controller='opponent')
    suspect = dict(RESULT, event=SUSPECT, subject=ref('chosen'), optional=False)
    goad = dict(RESULT, event=GOAD, subject=ref('chosen'), optional=False)
    duration = {'kind': 'duration', 'until': 'while-source-on-battlefield', 'clause': DURATION}
    entry = dict(
        TRIGGER,
        triggers=[trigger('permanent-enters-battlefield', subject='self')],
        targets=[named(targeting=True, eligible=target)],
        effects=[suspect, dict(goad, conditions=[DURATION], requires=[duration])],
    )
    alone = 'This creature can only attack alone.'
    master = card('Master of Cruelties', 'Creature — Demon', alone)
    rule = dict(RESULT, provision={'kind': 'attack-alone', 'clause': alone})
    restriction = dict(ACTION, kind='static', modifies=None, effects=[rule])
    homunculus = card(
        'Jeering Homunculus', 'Creature — Homunculus', 'When this creature enters, you may goad target creature.'
    )
    offer = dict(
        entry,
        targets=[named(targeting=True, eligible=dict(target, controller='either'))],
        effects=[dict(goad, optional=True, conditions=['you may goad target creature'])],
    )
    graph = deck((pursuit, declaration(entry)), (master, declaration(restriction)), (homunculus, declaration(offer)))
    assert not graph.gaps
    return graph


def designation(graph, event, position=0, *, controller: str | None = 'Ada', **facts):
    """Propose the actual selected object with a separate resolution snapshot."""
    (edge,) = graph.select(Selector(position, event))
    cards = {str(position): graph.cards[position], 'one': graph.cards[1]}
    selected = Member('one', 'object', 1, 'opponent', zone='battlefield', resolution=cards['one'])
    evidence = ParticipantEvidence(edge, {'chosen': (selected,)}, {}, 'you')
    entry = Observation('permanent-enters-battlefield', {'object': str(position), 'actor': 'you'}, cards)
    result = Observation(
        event,
        dict(
            object='one',
            actor='opponent',
            origin='battlefield',
            object_controller='Ben',
            source_controller=controller,
            **facts,
        ),
        cards,
        cards,
        trigger=entry,
        participants=evidence,
    )
    return graph.replace_pending(edge, result, [])


def current(graph, **facts):
    return Member(
        'one',
        'object',
        1,
        'Ben',
        zone='battlefield',
        resolution=graph.cards[1],
        facts=dict(occurrence='second', **facts),
    )


def defenders(*seats, complete=True):
    return CandidatePool(tuple(Member(seat, 'player') for seat in seats), complete=complete)


def test_suspicion_belongs_to_the_same_permanent_until_cleared():
    graph = sources()
    proof = designation(graph, SUSPECT, suspected=False)
    assert proof.observed and proof.observed.completed
    member = current(graph, suspected=True, goaded=False)
    for who, expected in (
        (member, True),
        (replace(member, identity='returned'), False),
        (replace(member, zone='graveyard'), False),
        (current(graph, suspected=False, goaded=True), False),
        (current(graph, goaded=True), None),
        (member, True),
    ):
        result = permissions.combat_designation(
            graph, proof, who, replace(BLOCK, subject=who.identity), source_remained=False
        )
        assert result.menace is expected
        assert result.cannot_block is expected
        assert result.must_attack is False
    for action, expected in (
        (ATTACK, False),
        (replace(BLOCK, subject='elsewhere'), False),
        (replace(BLOCK, actor='Ada'), False),
        (replace(BLOCK, combat='first'), False),
        (replace(BLOCK, subject=None), None),
        (BLOCK, True),
    ):
        result = permissions.combat_designation(graph, proof, member, action)
        assert result.menace is True and result.cannot_block is expected


def test_missing_or_unsuccessful_receipt_cannot_supply_the_designation():
    graph = sources()
    member = current(graph, suspected=True)
    for prior, expected in ((False, True), (True, False), (None, None), (False, True)):
        proof = designation(graph, SUSPECT, suspected=prior)
        assert proof.permitted is True
        result = permissions.combat_designation(graph, proof, member, BLOCK)
        assert result.menace is expected and result.cannot_block is expected
    with pytest.raises(ValueError):
        permissions.combat_designation(sources(), proof, member, BLOCK)


def test_legal_players_are_independent_of_the_opponent_roster_and_each_other():
    graph = sources()
    proof = designation(graph, GOAD, suspected=True)
    assert proof.observed and proof.observed.completed
    attacker = permissions.PermissionFacts(1, 'one', 'Ben', applies=True, result_eligible=True, opponents=('Ada', 'Cy'))
    both = defenders('Ada', 'Cy')
    for target, pool, expected in (
        ('Cy', both, True),
        ('Ada', both, False),
        ('Ada', defenders('Ada'), True),
        ('Ada', defenders('Ada', complete=False), None),
        ('Ada', defenders('Ada', None), None),
        ('Ada', defenders('Cy', complete=False), False),
        ('Cy', defenders('Cy', complete=False), True),
        ('Cy', defenders('Ada'), False),
        ('Ben', defenders('Ben'), False),
        ('Ben', defenders('Ada', complete=False), False),
        ('Dev', defenders('Cy', complete=False), False),
        ('Ada', None, None),
        (None, both, None),
        ('Cy', both, True),
    ):
        member = current(graph, goaded=True, tapped=False, attack_target_kind='player', attack_target=target)
        result = permissions.combat_designation(
            graph,
            proof,
            member,
            ATTACK,
            source_remained=True,
            legal_defenders=pool,
            attacker=attacker,
        )
        assert result.attack_matches is expected, (target, pool)
        assert result.menace is False and result.cannot_block is False


def test_goad_requires_ability_but_supplies_neither_an_attack_nor_a_permission_override():
    graph = sources()
    proof = designation(graph, GOAD)
    attacker = permissions.PermissionFacts(1, 'one', 'Ben', applies=True, result_eligible=True)
    member = current(graph, goaded=True, tapped=False, attack_target_kind='player', attack_target='Cy')
    both = defenders('Ada', 'Cy')

    def assess(
        action=ATTACK,
        who=member,
        receipt=proof,
        pool=both,
        source: bool | None = True,
        permission: permissions.PermissionFacts | None = attacker,
    ):
        return permissions.combat_designation(
            graph,
            receipt,
            who,
            action,
            source_remained=source,
            legal_defenders=pool,
            attacker=permission,
        )

    assert assess().must_attack is True and assess().attack_matches is True
    for key, value, expected in (
        ('goaded', False, False),
        ('goaded', None, None),
        ('tapped', True, False),
        ('tapped', None, None),
        ('occurrence', 'first', False),
    ):
        result = assess(who=replace(member, facts=dict(member.facts) | {key: value}))
        assert result.must_attack is expected and result.attack_matches is expected
    assert assess(pool=defenders()).must_attack is False
    assert assess(pool=defenders(complete=False)).must_attack is None
    assert assess(source=False).must_attack is False
    assert assess(source=None).must_attack is None
    assert (
        assess(who=replace(member, identity='returned'), action=replace(ATTACK, subject='returned')).must_attack
        is False
    )
    assert assess(action=replace(ATTACK, kind='enter-attacking')).attack_matches is False
    assert assess(action=replace(ATTACK, declared_attackers=2)).attack_matches is False
    for position in (1, None, 1):
        result = assess(replace(ATTACK, declared_attackers=2), replace(member, position=position), permission=None)
        assert result.must_attack is True and result.attack_matches is None
    assert assess(action=replace(ATTACK, declared_attackers=None)).attack_matches is None
    assert assess(permission=replace(attacker, source='other')).attack_matches is False
    assert assess(permission=replace(attacker, position=2)).attack_matches is False
    assert assess(who=replace(member, resolution=None)).must_attack is None
    assert assess(who=replace(member, resolution=graph.cards[0])).must_attack is False
    assert assess(receipt=designation(graph, GOAD, controller='opponent')).attack_matches is None
    assert assess(receipt=designation(graph, GOAD, controller=None)).attack_matches is None
    assert assess(receipt=designation(graph, GOAD, controller='Cy')).attack_matches is False
    # An independent entry trigger can supply the same requirement without a source-presence duration.
    other = designation(graph, GOAD, 2)
    assert other.observed and other.observed.completed
    assert assess(receipt=other, source=False).attack_matches is True
    assert assess(receipt=designation(graph, GOAD, 2, controller='Cy')).attack_matches is False
    assert assess().attack_matches is True
    assert not graph.select(Selector(1, 'creature-attacks'))


def test_a_planeswalker_is_a_destination_but_never_a_preferred_player():
    graph = sources()
    proof = designation(graph, GOAD)
    attacker = permissions.PermissionFacts(1, 'one', 'Ben', applies=True, result_eligible=True)
    walker = Member('walker', 'object', resolution=card('Jace Beleren', 'Legendary Planeswalker — Jace'))
    for target, kind, seat, expected in (
        ('walker', 'planeswalker', 'Ada', True),
        ('walker', 'planeswalker', 'Cy', False),
        ('walker', 'player', 'Ada', False),
        ('walker', 'battle', 'Ada', False),
        ('Ada', 'player', 'Ada', True),
        ('walker', 'planeswalker', 'Ada', True),
    ):
        member = current(graph, goaded=True, tapped=False, attack_target_kind=kind, attack_target=target)
        legal = CandidatePool((walker, Member(seat, 'player')), complete=True)
        result = permissions.combat_designation(
            graph, proof, member, ATTACK, attacker=attacker, source_remained=True, legal_defenders=legal
        )
        assert result.must_attack is True
        assert result.attack_matches is expected, (target, kind, seat)


def test_self_suspicion_uses_the_holder_even_after_control_changes():
    source = card('Barbed Servitor', 'Artifact Creature — Construct', 'When this creature enters, suspect it.')
    effect = dict(RESULT, event=SUSPECT, subject=ref('self'), optional=False)
    entry = dict(TRIGGER, triggers=[trigger('permanent-enters-battlefield', subject='self')], effects=[effect])
    graph = deck((source, declaration(entry)))
    (edge,) = graph.select(Selector(0, SUSPECT))
    cards = {'0': source}
    cause = Observation('permanent-enters-battlefield', {'object': '0', 'actor': 'you'}, cards)
    proposal = Observation(
        SUSPECT, {'object': '0', 'actor': 'you', 'origin': 'battlefield', 'suspected': False}, cards, trigger=cause
    )
    receipt = graph.replace_pending(edge, proposal, [])
    assert receipt.observed and receipt.observed.completed
    for active, expected in ((True, True), (False, False), (None, None), (True, True)):
        now = Member('0', 'object', 0, 'Ben', zone='battlefield', facts={'occurrence': 'second', 'suspected': active})
        result = permissions.combat_designation(graph, receipt, now, replace(BLOCK, subject='0'))
        assert result.menace is expected and result.cannot_block is expected


@pytest.mark.parametrize('event', [SUSPECT, GOAD])
def test_designation_needs_its_own_entry_and_selection(event):
    graph = sources()
    receipt = designation(graph, event, suspected=False)
    assert receipt.producer
    request = receipt.proposed
    other = designation(graph, GOAD, 2).proposed.trigger
    member = current(graph, suspected=True, goaded=True, tapped=False, attack_target_kind='player', attack_target='Cy')
    attacker = permissions.PermissionFacts(1, 'one', 'Ben', applies=True, result_eligible=True)
    for proposal, expected in (
        (request, True),
        (replace(request, trigger=other), False),
        (replace(request, trigger=None), None),
        (replace(request, participants=None), None),
        (request, True),
    ):
        proof = graph.replace_pending(receipt.producer, proposal, ())
        if event == SUSPECT:
            block = permissions.combat_designation(graph, proof, member, BLOCK)
            assert block.menace is block.cannot_block is expected
        else:
            attack = permissions.combat_designation(
                graph, proof, member, ATTACK, source_remained=True, attacker=attacker, legal_defenders=defenders('Cy')
            )
            assert attack.must_attack is attack.attack_matches is expected


def test_granted_goad_requires_the_accepted_copy_and_current_shared_name():
    graph, _ = candidate_graph('entry')
    values, _ = graph.provisions
    (copied,) = graph.select(Selector(0, 'creature-copied'))
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (goad,) = graph.select(Selector(0, GOAD))
    holder = Member('0', 'object', 0, 'Ada', zone='battlefield')
    target = current(graph, goaded=True, tapped=False, attack_target_kind='player', attack_target='Cy')
    facts = {
        'actor': 'opponent',
        'origin': 'battlefield',
        'object': 'one',
        'object_controller': 'Ben',
        'source_controller': 'Ada',
    }
    receipt = graph.replace_pending(goad, Observation(GOAD, facts, {'0': graph.cards[0], 'one': graph.cards[1]}), ())
    name = (graph.cards[1]['name'],)

    def check(view, *, accept=True, names=name):
        proof = copies.copy_values(values, graph, copied, entrant=holder, original=target, accept=accept, actor='Ada')
        return permissions.combat_designation(
            view,
            receipt,
            target,
            ATTACK,
            source_remained=True,
            legal_defenders=defenders('Cy'),
            copied=proof,
            holder_names=name,
            candidate_names=names,
        ).attack_matches

    assert check(graph) is True
    assert check(graph, accept=False) is False
    assert check(graph, names=(graph.cards[2]['name'],)) is False
    assert check(graph, names=None) is None
    assert check(replace(graph, _withheld=frozenset({grant.key}))) is None
    assert check(replace(graph, abilities=tuple(e for e in graph.abilities if e is not grant))) is None
    assert (
        permissions.combat_designation(
            graph, receipt, target, ATTACK, source_remained=True, legal_defenders=defenders('Cy')
        ).attack_matches
        is None
    )
    assert check(graph) is True
