"""A damage listener excludes its victim before counting the remaining players."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

LINE = 'Whenever this creature deals combat damage to a player, it deals 1 damage to each other opponent.'
PLAYER = {'kind': 'player', 'player': 'opponent', 'guards': []}
RECIPIENT = dict(SOURCE, slot='recipient', fragment='', bind=[{'fact': 'kind', 'op': 'eq', 'value': 'player'}])
HIT = Member('first', 'player')
OTHER = Member('second', 'player')
THIRD = Member('third', 'player')


@pytest.fixture(params=['reader', 'direct'], autouse=True)
def builder(monkeypatch, request):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)


def document(event='combat-damage-dealt', *, entry=None, eligible=PLAYER, exclude=True, source=None):
    fields = {'amount': None} if event == 'damage-dealt' else {}
    incoming = entry or dict(
        trigger(event, subject='self', actor='either', guards=[RECIPIENT], **fields), role='source'
    )
    slot = named('others', eligible=eligible, count={'kind': 'each'})
    if exclude:
        slot['distinct_from'] = ['trigger']
    effect = dict(RESULT, event='damage-dealt', source=source or ref('self'), recipient=ref('others'), amount=1)
    return packet(dict(TRIGGER, triggers=[incoming], targets=[slot], effects=[effect]))


def bound(edge, **facts):
    """The producing action can instruct the listener itself to deal damage."""
    observed = {
        'object': 'first',
        'actor': 'opponent',
        'victim_type': 'player',
        'dealer': edge.object_id,
        'dealer_controller': 'you',
        'source': 'spell',
    }
    return Observation(edge.trigger.event, {**observed, **facts}, {}, action=edge.source_id)


@pytest.mark.parametrize('event', ['combat-damage-dealt', 'damage-dealt'])
def test_projected_result_keeps_both_damage_roles_and_citation(event):
    doc = document(event)
    line = LINE if event == 'combat-damage-dealt' else LINE.replace('combat ', '')
    raw = compile_abilities(doc, [line], source_name='Echo')
    assert not raw.diagnostics
    (branch,) = raw.compile().branches
    listener = watcher('damage-dealt', subject='player', actor='opponent', amount=None)
    graph = deck((card('Echo', 'Creature', line), doc), listener)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    assert edge.declaration == doc.abilities[0] and edge.result_index == 0
    assert edge.source_id.position == 0 and edge.source_id.line == 1
    assert edge.trigger == branch.trigger and edge.output == branch.output
    assert edge.trigger and edge.trigger.event == event and edge.trigger.subject == 'player'
    assert edge.output and edge.output.actor == 'opponent' and edge.output.subject == 'player'
    assert not graph.select(Selector(0, 'became-target'))
    traversal = graph.traverse()
    assert not any(p.source == edge and p.target.position == 1 for p in traversal.paths)
    assert any(p.source == edge and p.target.position == 1 for p in traversal.unresolved)
    assert bound(edge).check(edge.trigger, holder=edge.object_id) is True
    assert bound(edge, dealer='spell').check(edge.trigger, holder=edge.object_id) is False

    def check(identity, incoming, dealer=edge.object_id):
        assert edge.output
        facts = {
            'object': identity,
            'actor': 'opponent',
            'victim_type': 'player',
            'source': edge.object_id,
            'dealer': dealer,
        }
        result = Observation('damage-dealt', facts, {}, trigger=incoming)
        return result.check(edge.output, holder=edge.object_id, producer=True)

    assert check('second', bound(edge)) is True
    assert check('first', bound(edge)) is False
    assert check('second', bound(edge), 'spell') is False
    assert check('second', None) is None
    assert check('second', bound(edge, object=None)) is None


def test_follow_up_keeps_the_trigger_dealer_and_excludes_only_the_victim():
    line = 'Whenever a creature deals combat damage to an opponent, it deals 1 damage to each other opponent.'
    entry = trigger('combat-damage-dealt', subject='player', actor='opponent', guards=[SOURCE, RECIPIENT])
    doc = document(entry=entry, source=ref('trigger', 'source'))
    graph = deck((card('Echo', 'Enchantment', line), doc))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    hit = replace(bound(edge, dealer='body'), objects={'body': {'type_line': 'Creature'}})
    assert edge.trigger and hit.check(edge.trigger, holder=edge.object_id) is True

    def deals(dealer, victim):
        assert edge.output
        facts = {
            'actor': 'opponent',
            'object': victim,
            'victim_type': 'player',
            'dealer': dealer,
            'source': edge.object_id,
        }
        return Observation('damage-dealt', facts, hit.objects, trigger=hit).check(
            edge.output, holder=edge.object_id, producer=True
        )

    assert deals('body', 'second') is True
    assert deals('body', 'first') is False
    assert deals(edge.object_id, 'second') is False
    assert deals('spell', 'second') is False
    assert deals(None, 'second') is None


def test_each_counts_only_eligible_opponents_on_this_trigger():
    graph = deck((card('Echo', 'Creature', LINE), document()))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    incoming = bound(edge)

    def assign(
        selected,
        witness: Observation | None = incoming,
        members=(HIT, OTHER, THIRD),
        complete=True,
        uses=None,
        action=None,
    ):
        context = Observation('damage-dealt', {}, {}, trigger=witness, action=action).context()
        pool = CandidatePool(members, complete=complete)
        return graph.participants(
            edge, {'others': selected}, pools={'others': pool}, context=context, actor='me', uses=uses
        ).possible

    selected = (OTHER, THIRD)
    assert assign(selected, uses={(0, 'recipient'): ('second', 'third')}) is True
    assert assign(selected, uses={(0, 'recipient'): ('first',)}) is False
    assert assign((HIT, OTHER, THIRD)) is False
    assert assign((OTHER,)) is False
    assert assign((OTHER,), complete=False) is False
    assert assign(selected, complete=False) is None
    assert assign((), members=(HIT,)) is True
    assert assign(selected, bound(edge, object='second')) is False
    assert assign(selected, replace(incoming, event='damage-dealt')) is False
    assert assign(selected, bound(edge, victim_type='creature')) is False
    assert assign(selected, bound(edge, dealer='spell')) is False
    assert assign(selected, bound(edge, dealer_controller='opponent')) is False
    assert assign(selected, bound(edge, dealer_controller=None)) is None
    assert assign(selected, bound(edge, object='player')) is None
    assert assign(selected, replace(incoming, action=edge.source_id._replace(line=2))) is False
    assert assign(selected, action=edge.source_id._replace(position=1)) is False
    assert assign(selected, None) is None
    assert assign(selected, bound(edge, victim_type=None)) is None
    assert assign(selected, bound(edge, object=None)) is None
    assert assign((), None, members=()) is None
    assert assign(selected) is True


@pytest.mark.parametrize(
    'change',
    [
        {'entry': trigger('draw-a-card', subject='player')},
        {'entry': trigger('damage-dealt', subject='any', amount=None)},
        {'eligible': {'one_of': {'player': PLAYER, 'permanent': OBJ}}},
    ],
)
def test_exclusion_rejects_non_damage_non_player_and_mixed_domains(change):
    doc = document(**change)
    graph = deck((card('Echo', 'Creature', LINE), doc))
    assert graph.gaps and not graph.select(Selector(0, 'damage-dealt'))


def test_player_selection_without_exclusion_still_includes_the_trigger_recipient():
    graph = deck((card('Echo', 'Creature', LINE.replace('other ', '')), document(exclude=False)))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    pool = {'others': CandidatePool((HIT, OTHER), complete=True)}
    context = Observation('damage-dealt', {}, {}, trigger=bound(edge)).context()
    assert graph.participants(edge, {'others': (HIT, OTHER)}, actor='me', context=context, pools=pool).possible is True
    assert graph.participants(edge, {'others': (OTHER,)}, actor='me', context=context, pools=pool).possible is False


def test_incoming_opponent_label_cannot_contradict_the_recipient(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    entry = trigger('combat-damage-dealt', subject='player', actor='opponent')
    graph = deck((card('Echo', 'Creature', LINE), document(entry=entry)))
    (edge,) = graph.select(Selector(0, 'damage-dealt'))
    context = Observation('damage-dealt', {}, {}, trigger=bound(edge, object='me')).context()
    assert (
        graph.participants(
            edge,
            {'others': (OTHER,)},
            pools={'others': CandidatePool((OTHER,), complete=True)},
            actor='me',
            context=context,
        ).possible
        is False
    )
