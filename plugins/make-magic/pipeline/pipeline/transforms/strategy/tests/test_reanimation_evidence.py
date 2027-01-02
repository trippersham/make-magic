"""Occurrence checks across selections, returns, attachments and delayed departures."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_characteristics as changes
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_migration import migrate_costs
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests import test_provision_characteristics as fixtures
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_enchant_cast import GRAVE
from pipeline.transforms.strategy.tests.test_named_counters import placement
from pipeline.transforms.strategy.tests.test_provision_characteristics import query, returned
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_aura_links import build, cleanup, entry, issue
from pipeline.transforms.strategy.tests.test_wc_bindings import BONUS, STATIC
from pipeline.transforms.strategy.tests.test_wc_myriad import keyword

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical assignments')
MOVE = 'recursion-from-graveyard'
ENTER = 'permanent-enters-battlefield'
LEAVE = 'permanent-leaves-battlefield'
ATTACH = 'permanent-attached'
SAC = 'permanent-sacrificed'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def edge(graph, event):
    (result,) = graph.select(Selector(0, event))
    return result


@pytest.mark.parametrize('fixture', [entry(True), entry(False), cleanup()])
def test_delayed_sacrifice_uses_present_controller(fixture):
    graph = build(*fixture)
    producer = edge(graph, SAC)
    who = '1' if producer.from_results else '0'
    for actor, controller, expected in [
        ('opponent', 'opponent', True),
        ('you', 'opponent', False),
        ('you', None, None),
        (None, 'you', None),
        ('you', 'you', True),
    ]:
        facts = {
            'object': who,
            'actor': actor,
            'object_controller': controller,
            'object_owner': 'you',
            'origin': 'battlefield',
        }
        assert graph.replace_pending(producer, Observation(SAC, facts, {}), ()).permitted is expected


def linked(starts):
    source, raw = entry(starts)
    graph = deck((source, Extraction.model_validate(issue(raw))), (card('Guest', 'Creature'), packet()))
    rows = {str(i): c for i, c in enumerate(graph.cards)}
    triggered = Observation(ENTER, {'object': '0', 'actor': 'you', 'destination': 'battlefield'}, rows)
    return graph, rows, triggered


def choice(producer):
    target = Member('1', 'object', 1, zone='graveyard', owner='you', token=False)
    return ParticipantEvidence(producer, {'target_1': (target,)}, {}, 'you')


def receipt(graph, rows, triggered, starts):
    move = edge(graph, MOVE)
    facts = {
        'object': '1',
        'actor': 'you',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
        'object_owner': 'you',
    }
    if starts:
        facts['attached_to'] = '1'
    proposed = Observation(MOVE, facts, rows, rows, trigger=triggered, participants=None if starts else choice(move))
    observed = graph.replace_pending(move, proposed, ()).observed
    assert observed and observed.completed
    return observed


@pytest.mark.parametrize('starts', [True, False])
@pytest.mark.parametrize(('event', 'role'), [(ATTACH, 'recipient'), (SAC, 'subject')])
def test_result_reference_requires_matching_move(starts, event, role):
    graph, rows, triggered = linked(starts)
    move = receipt(graph, rows, triggered, starts)
    producer = edge(graph, event)
    selected = choice(producer).assignments if not starts and event == ATTACH else {}

    def eligible(witness, who):
        assert producer.result_index is not None
        return graph.participants(
            producer, selected, actor='you', context=witness.context(), uses={(producer.result_index, role): (who,)}
        ).possible

    assert eligible(move, '1') is True
    assert eligible(move, 'other') is False
    assert eligible(replace(move, producer_key=producer.key), '1') is False
    assert eligible(replace(move, completed=False), '1') is not True
    assert eligible(replace(move, facts=move.facts | {'destination': 'exile'}), '1') is False


@pytest.mark.parametrize('starts', [True, False])
def test_delayed_subject_can_lose_type_but_cannot_be_a_new_occurrence(starts):
    graph, rows, triggered = linked(starts)
    move = receipt(graph, rows, triggered, starts)
    later = dict(rows['1'], type_line='Artifact', zone='battlefield')
    now = rows | {'1': later, 'new': later}
    for who, witness, expected in [
        ('1', move, True),
        ('new', move, False),
        ('1', replace(move, producer_key=None), None),
        ('1', replace(move, producer_key=edge(graph, SAC).key), False),
    ]:
        left = Observation(
            LEAVE,
            {'object': '0', 'actor': 'you', 'origin': 'battlefield', 'destination': 'graveyard'},
            now,
            trigger=witness,
        )
        offer = Observation(
            SAC,
            {'actor': 'you', 'object_controller': 'you', 'object': who, 'origin': 'battlefield'},
            now,
            now,
            trigger=left,
        )
        assert graph.replace_pending(edge(graph, SAC), offer, ()).permitted is expected


@pytest.mark.parametrize('event', ['type-granted', 'ability-granted'])
def test_only_target_is_rechecked_for_sibling_grants(event):
    graph, rows, triggered = linked(False)
    grant = edge(graph, event)
    selected = choice(grant)
    for assignments, current, expected in [
        (selected.assignments, rows['1'], True),
        ({'target_1': ()}, rows['1'], False),
        (selected.assignments, {'type_line': 'Artifact'}, False),
        (selected.assignments, {}, None),
        (selected.assignments, dict(rows['1'], zone='exile'), False),
    ]:
        offer = Observation(
            event,
            {'object': '0', 'actor': 'you', 'origin': 'battlefield'},
            rows,
            rows | {'1': current},
            trigger=triggered,
            participants=replace(selected, assignments=assignments),
        )
        assert graph.replace_pending(grant, offer, ()).permitted is expected


def test_entry_selection_retains_source_and_chooser_for_player():
    slot = named('recipient', targeting=True, eligible={'kind': 'player', 'player': 'either', 'guards': []})
    action = dict(
        TRIGGER,
        targets=[slot],
        triggers=[trigger('creature-enters-battlefield', subject='self')],
        effects=[placement('experience')],
    )
    graph = build(
        card('Visitor', 'Creature', 'When this creature enters, target player gets four experience counters.'),
        dict(EMPTY, abilities=[action]),
    )
    effect = edge(graph, 'counter-placed')
    for identity, actor, expected in [
        ('0', 'you', True),
        ('other', 'you', False),
        ('0', 'Alice', True),
        ('0', 'opponent', False),
        (None, 'you', None),
    ]:
        selected = ParticipantEvidence(effect, {'recipient': (Member('Pat', 'player'),)}, {}, actor)
        incoming = (
            Observation('creature-enters-battlefield', {'actor': 'you', 'object': identity}, {}) if identity else None
        )
        proposed = Observation(
            'counter-placed',
            {'object': 'Pat', 'actor': 'opponent', 'placer': 'you', 'counter_kind': 'experience'},
            {},
            trigger=incoming,
            participants=selected,
        )
        assert graph.replace_pending(effect, proposed, ()).permitted is expected


@pytest.fixture
def returned_fixture(monkeypatch):
    def migrated(*abilities):
        return Extraction.model_validate(issue(migrate_costs(dict(EMPTY, abilities=list(abilities)))))

    monkeypatch.setattr(fixtures, 'packet', migrated)
    return returned()


def test_controller_change_preserves_characteristics_of_same_return_only(returned_fixture):
    graph, bound, move, original, member = returned_fixture
    witness = changes.CharacteristicWitness(move, (member,), True)
    for change, expected in [
        ({'controller': 'other'}, True),
        ({'zone': 'exile'}, False),
        ({'identity': 'again'}, False),
    ]:
        assert (
            query(
                graph, bound, replace(member, **change), assignments={'chosen': (original,)}, witnesses=(witness,)
            ).possible
            is expected
        )


def test_activation_window_on_another_turn_still_needs_priority(returned_fixture):
    graph, _, move, _, _ = returned_fixture
    facts = RestrictionFacts(move.source_id, move.object_id, controller='you', turn_player='opponent')
    for priority, expected in [('you', True), ('opponent', False), (None, None)]:
        assert graph.check_restrictions(move, replace(facts, priority=priority)).possible is expected
    assert graph.check_restrictions(move, RestrictionFacts(move.source_id, move.object_id)).possible is True


def test_static_attachment_modifier_requires_current_source():
    source = card('Frost', 'Enchantment — Aura', 'Enchanted creature gets -2/+0.')
    graph = build(source, dict(EMPTY, abilities=[dict(STATIC, effects=[BONUS])]))
    modifier = edge(graph, 'power-toughness-changed')
    for remained, zone, expected in [
        (True, 'battlefield', True),
        (False, 'battlefield', False),
        (True, 'graveyard', False),
        (None, 'battlefield', None),
    ]:
        facts = RestrictionFacts(
            modifier.source_id, modifier.object_id, source_remained=remained, zone_at_resolution=zone
        )
        assert graph.check_restrictions(modifier, facts).possible is expected


def test_enchant_targets_exactly_one_recipient():
    graph = build(card('Bond', 'Enchantment — Aura', GRAVE), dict(EMPTY, keywords=[keyword('enchant', GRAVE, 1)]))
    (enchant,) = graph.traverse().with_property('enchant', 0)
    assert enchant.targets is True and enchant.single_target is True


@pytest.mark.parametrize('starts', [True, False])
def test_attachment_filter_and_sacrifice_origin_use_current_row(starts):
    graph, rows, triggered = linked(starts)
    attach = edge(graph, ATTACH)
    sacrifice = edge(graph, SAC)
    for typ, zone, expected in [
        ('Creature', 'battlefield', True),
        ('Artifact', 'battlefield', False),
        ('Creature', 'exile', False),
        (None, 'battlefield', None),
    ]:
        now = rows | {'1': dict(rows['1'], type_line=typ, zone=zone)}
        proposal = Observation(
            ATTACH,
            {'actor': 'you', 'object': '1', 'attachment': '0', 'origin': 'battlefield'},
            now,
            now,
            trigger=triggered,
            participants=None if starts else choice(attach),
        )
        assert graph.replace_pending(attach, proposal, ()).permitted is expected
        leave = Observation(
            LEAVE, {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'destination': 'graveyard'}, rows
        )
        proposal = Observation(
            SAC,
            {'actor': 'you', 'object_controller': 'you', 'object': '1', 'origin': 'battlefield'},
            now,
            now,
            trigger=leave,
        )
        assert graph.replace_pending(sacrifice, proposal, ()).permitted is (zone == 'battlefield')


def test_spell_route_rechecks_same_target_on_entry_and_initial_attachment():
    graph = build(card('Bond', 'Enchantment — Aura', GRAVE), dict(EMPTY, keywords=[keyword('enchant', GRAVE, 1)]))
    rows = {'0': graph.cards[0], 'first': {'type_line': 'Creature'}, 'other': {'type_line': 'Creature'}}
    (native,) = [p for a, p in graph.native if p.event == ENTER]
    (initial,) = [p for a, p in graph.supplies if p.event == ATTACH]
    chosen = {
        'object': 'first',
        'actor': 'you',
        'targeting_source': '0',
        'targeting_kind': 'spell',
        'targeting_cast': True,
        'origin': 'graveyard',
        'token': False,
    }
    for recipient, zone, source, expected in [
        ('first', 'graveyard', '0', True),
        ('other', 'graveyard', '0', False),
        ('first', 'exile', '0', False),
        ('first', 'graveyard', '2', False),
        ('first', 'graveyard', None, None),
    ]:
        target = Observation('became-target', dict(chosen, origin=zone, targeting_source=source), rows)
        entry_obs = Observation(
            ENTER,
            {'actor': 'you', 'object': '0', 'source': '0', 'cast': True, 'attached_to': recipient, 'origin': 'stack'},
            rows,
            trigger=target,
        )
        attach = Observation(
            ATTACH,
            {'actor': 'you', 'attachment': '0', 'object': recipient, 'origin': 'graveyard'},
            rows,
            trigger=target,
        )
        assert entry_obs.check(native, holder='0', producer=True) is expected
        assert attach.check(initial, holder='0', producer=True) is expected
    for who, expected in [('you', True), ('opponent', False), (None, None)]:
        source = Observation(
            MOVE,
            {'actor': 'you', 'object': '0', 'destination': 'battlefield', 'cast': False, 'attached_to': 'first'},
            rows,
            completed=True,
        )
        attach = Observation(
            ATTACH,
            {'actor': who, 'attachment': '0', 'object': 'first', 'origin': 'graveyard', 'token': False},
            rows,
            trigger=source,
        )
        assert attach.check(initial, holder='0', producer=True) is expected


def test_noncast_entry_rechecks_the_proposed_attachment():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, ref

    source, raw = entry(True)
    source['oracle_text'] += '\n' + GRAVE
    raw['keywords'] = [keyword('enchant', GRAVE, 2)]
    slot = named(
        'chosen',
        targeting=True,
        eligible=dict(OBJ, fragment='t:enchantment', zone='graveyard', destination='battlefield'),
    )
    return_aura = dict(
        RESULT,
        event=MOVE,
        subject=ref('chosen'),
        destination='battlefield',
        tapped=None,
        entry_controller='you',
        conditions=['under your control'],
    )
    spell = dict(SPELL, targets=[slot], effects=[return_aura])
    graph = deck(
        (source, Extraction.model_validate(issue(raw))),
        (
            card(
                'Recover',
                'Sorcery',
                'Return target enchantment card from a graveyard to the battlefield under your control.',
            ),
            Extraction.model_validate(issue(dict(EMPTY, abilities=[spell]))),
        ),
        (card('First', 'Creature'), packet()),
        (card('Second', 'Land'), packet()),
    )
    (producer,) = graph.select(Selector(1, MOVE))
    for key, zone, expected in [('2', 'graveyard', True), ('3', 'graveyard', False), ('2', 'exile', False)]:
        rows = {str(i): dict(c, zone=zone) for i, c in enumerate(graph.cards)}
        facts = {
            'object': '0',
            'actor': 'you',
            'origin': 'graveyard',
            'destination': 'battlefield',
            'cast': False,
            'token': False,
            'attached_to': key,
        }
        out = graph.replace_pending(producer, Observation(MOVE, facts, rows, rows), ())
        assert out.permitted is expected
        assert bool(out.observed) is expected
        assert graph.matches_outcome(edge(graph, MOVE), out) is expected
