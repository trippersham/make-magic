"""A later step keeps the spell's selection, while the step itself selects no card."""

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.ability_contract import Step, TriggeredAbility
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    BASE,
    CREATURE,
    DRAW,
    OBJ,
    RESULT,
    SLOT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_rules import Cost

STEP = 'at the beginning of the next end step'
OWNER = "under its owner's control"
CLAUSE = f'Return that card to the battlefield tapped {OWNER} {STEP}.'
TEXT = f'Exile target creature. {CLAUSE}'
EXILE = dict(RESULT, event='card-exiled', subject=ref('body'), result_id='gone')
CAST = dict(SPELL, id='move', targets=[CREATURE], effects=[EXILE])
ENTER = 'creature-enters-battlefield'
RETURN = dict(RESULT, event=ENTER, subject=ref('gone'), tapped=True, conditions=[OWNER])
LATER = dict(
    TRIGGER,
    occurrence=2,
    created_by=ref('move', 'action'),
    source_clause=CLAUSE,
    conditions=[STEP],
    triggers=[{'step': 'end-step', 'player': 'either'}],
    effects=[RETURN],
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def test_scheduled_return_checks_the_original_target_without_an_exile_listener():
    shroud = dict(BASE, keyword={'name': 'shroud', 'clause': 'Shroud', 'value': None, 'mana': None, 'land_type': None})

    def run(spell):
        return deck(
            (card('Delay', 'Instant', TEXT), packet(spell, LATER)),
            (card('Body', 'Creature'), packet()),
            (card('Hidden', 'Creature', 'Shroud'), packet(keywords=[shroud])),
            (card('Rock', 'Artifact'), packet()),
            watcher(ENTER, origin='exile'),
        )

    graph = run(CAST)
    assert not graph.gaps
    (target,) = graph.select(Selector(0, 'became-target'))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (entry,) = graph.select(Selector(0, ENTER, origin='exile', kind='delayed', clause=CLAUSE, occurrence=2))
    assert entry.action_id != exile.action_id == target.action_id
    assert graph.dependency_roles(exile) == {'subject': (target,)}
    assert graph.dependency_roles(entry) == {'subject': (exile,)}
    assert entry.trigger is None and entry.tapped and entry.conditions == (STEP, OWNER)
    assert entry.output and any(g.condition == 'event.object_owner == event.actor' for g in entry.output.guards)
    assert [p.position for p in graph.traverse().paths if p.source == entry] == [1]
    assert not run(dict(CAST, effects=[dict(EXILE, subject=ref('absent'))])).select(Selector(0, ENTER))
    assert run(CAST).select(Selector(0, ENTER)) == (entry,)


@pytest.mark.parametrize(
    'changes',
    [
        {'created_by': None},
        {'created_by': ref('unrelated')},
        {'source_clause': CLAUSE.removeprefix('Return ')},
        {'source_clause': CLAUSE.replace('tapped ', '')},
        {'conditions': ['at the beginning of your next end step']},
        {'triggers': [{'step': 'end-step', 'player': 'you'}]},
        {'triggers': [{'step': 'draw-step', 'player': 'either'}]},
        {'effects': [dict(RETURN, tapped=False)]},
        {'effects': [dict(RETURN, subject=ref('self'))]},
        {'effects': [DRAW]},
    ],
)
def test_schedule_cannot_substitute_another_command_time_or_participant(changes):
    graph = deck((card('Delay', 'Instant', TEXT), packet(CAST, LATER | changes)))
    assert graph.gaps and not graph.select(Selector(0, kind='delayed'))
    assert graph.select(Selector(0, 'card-exiled'))


def test_the_named_exile_must_belong_to_the_creating_spell():
    other = dict(CAST, line=2, id='other', effects=[dict(EXILE, result_id='elsewhere')])
    later = dict(LATER, effects=[dict(RETURN, subject=ref('elsewhere'))])
    graph = deck((card('Delay', 'Instant', TEXT + '\nExile target creature.'), packet(CAST, other, later)))
    assert len(graph.select(Selector(0, 'card-exiled'))) == 2
    assert graph.gaps and not graph.select(Selector(0, ENTER))


def test_return_keeps_investigate_separate_from_the_named_exile():
    """Isolate the trailing schedule with one unconditional exile and one conditional sibling."""
    owner = "under their owners' control"
    clause = f'Return the exiled cards to the battlefield tapped {owner} {STEP}.'
    source = card('Inquiry', 'Instant', f'Exile X target creatures, then investigate X times. {clause}')
    investigate = dict(
        RESULT,
        rule='investigate',
        participant={'kind': 'player', 'player': 'you', 'guards': []},
        conditions=['investigate X times'],
        quantity=None,
    )
    slot = dict(CREATURE, minimum=0, destination='exile')
    spell = dict(CAST, targets=[slot], effects=[EXILE, investigate])
    later = dict(LATER, source_clause=clause, effects=[dict(RETURN, conditions=[owner])])
    graph = deck((source, packet(spell, later)))
    assert not graph.gaps
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (clue,) = graph.select(Selector(0, 'token-created'))
    (entry,) = graph.select(Selector(0, ENTER, kind='delayed'))
    assert clue.rule == 'clue' and clue.action_id == exile.action_id != entry.action_id
    assert graph.dependency_roles(entry) == {'subject': (exile,)}
    assert (
        entry.output
        and entry.tapped
        and any(g.condition == 'event.object_owner == event.actor' for g in entry.output.guards)
    )


GROUP_OWNER = "under their owners' control"
GROUP_CLAUSE = f'Return the exiled cards to the battlefield tapped {GROUP_OWNER} {STEP}.'
GROUP_ENTRY = 'permanent-enters-battlefield'


def group_declarations(*, schedule=None, result=None, snapshot='objects'):
    """A named X group and the investigation share a cast, but only the exile supplies the return."""
    text = f'Exile X target creatures, then investigate X times. {GROUP_CLAUSE}'
    source = card('Inquiry', 'Instant', text, mana_cost='{X}{U}') | {'cmc': 1}
    slot = named(
        'body',
        targeting=True,
        count={'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}},
        eligible=dict(OBJ, zone='battlefield', destination='exile', fragment='t:creature', controller='either'),
    )
    investigate = dict(
        RESULT, rule='investigate', participant=ref('you'), quantity=None, conditions=['investigate X times']
    )
    amount = {
        'kind': 'event-quantity',
        'clause': 'investigate X times',
        'amount': {'from': 'action', 'property': 'effective_x'},
        'result_index': 1,
    }
    spell = dict(CAST, targets=[slot], effects=[EXILE, investigate, dict(RESULT, provision=amount)])
    guard = {
        'slot': 'object',
        'snapshot': snapshot,
        'fragment': '',
        'condition': 'event.object_controller == event.object_owner',
    }
    entry = dict(RETURN, event=GROUP_ENTRY, conditions=[GROUP_OWNER], guards=[guard]) | (result or {})
    later = dict(LATER, source_clause=GROUP_CLAUSE, conditions=[], effects=[entry]) | (schedule or {})
    tapped = dict(guard, condition='event.tapped', snapshot='objects')
    return source, spell, later, tapped


def _group_return(**changes):
    source, spell, later, tapped = group_declarations(**changes)
    return deck(
        (source, packet(spell, later)),
        (card('Body', 'Creature'), packet()),
        (card('Rock', 'Artifact'), packet()),
        watcher(GROUP_ENTRY, origin='exile', guards=[tapped]),
    )


@pytest.mark.parametrize(
    ('quotes', 'snapshot', 'role'),
    [([], 'objects', None), ([STEP], 'resolution', 'subject'), ([STEP + '.'], 'objects', None)],
)
def test_typed_return_keeps_one_schedule_and_checks_each_owner(quotes, snapshot, role):
    graph = _group_return(schedule={'conditions': quotes}, result={'subject': ref('gone', role)}, snapshot=snapshot)
    assert not graph.gaps
    (target,) = graph.select(Selector(0, 'became-target'))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (entry,) = graph.select(Selector(0, GROUP_ENTRY, kind='delayed', origin='exile', clause=GROUP_CLAUSE, occurrence=2))
    assert graph.dependency_roles(entry) == {'subject': (exile,)}
    assert graph.dependency_roles(exile) == {'subject': (target,)}
    assert isinstance(entry.declaration, TriggeredAbility)
    assert entry.declaration.triggers == [Step(step='end-step', player='either')]
    assert entry.declaration.conditions == quotes
    assert entry.trigger is None and entry.tapped and entry.conditions == (STEP, GROUP_OWNER)
    assert entry.output and any(
        g.condition == 'event.object_controller == event.object_owner' and g.snapshot == snapshot
        for g in entry.output.guards
    )
    assert [p.position for p in graph.traverse().paths if p.source is entry] == [1]

    def permits(**changes):
        facts = {'object': 'a', 'origin': 'exile', 'actor': 'you', 'object_owner': 'you'} | changes
        return graph.bind_pending(entry, Observation(GROUP_ENTRY, facts, {'a': graph.cards[1]}))[0]

    assert permits() is True
    assert permits(object_owner='opponent') is False
    assert permits(object_controller='opponent') is False
    assert permits(object_owner=None) is None
    assert permits(origin='graveyard') is False
    assert permits(actor='opponent', object_owner='opponent') is True
    assert permits() is True


def test_an_additional_guard_cannot_replace_or_bypass_the_owner_on_entry():
    guard = {'slot': 'object', 'snapshot': 'objects', 'fragment': '', 'condition': 'event.object_owner == "opponent"'}
    graph = _group_return(result={'guards': [guard]})
    assert not graph.gaps
    (entry,) = graph.select(Selector(0, GROUP_ENTRY, kind='delayed'))
    assert not any(p.source is entry for p in graph.traverse().paths)
    for actor, owner, expected in [('you', 'you', False), ('you', 'opponent', False), ('opponent', 'opponent', True)]:
        facts = {'object': 'a', 'origin': 'exile', 'actor': actor, 'object_owner': owner}
        assert graph.bind_pending(entry, Observation(GROUP_ENTRY, facts, {'a': graph.cards[1]}))[0] is expected


def test_scheduled_group_uses_the_announced_targets_and_keeps_investigate_x():
    graph = _group_return()
    assert not graph.gaps
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (clue,) = graph.select(Selector(0, 'token-created'))
    (entry,) = graph.select(Selector(0, GROUP_ENTRY, kind='delayed'))
    assert clue.rule == 'clue' and clue.action_id == exile.action_id != entry.action_id
    use = action_values(graph, exile, identity='cast', actor='you', chosen_x=2)
    context = values.ValueContext(exile.source_id, action=use, resolves=True)
    members = tuple(Member(key, 'object', 1, zone='battlefield') for key in ('a', 'b'))
    proposal = values.propose(graph, exile, context, {'body': members})
    assert proposal.possible is True and proposal.values[0].amount == 2
    assert proposal.values[0].result_index == clue.result_index
    for invalid in (members[:1], (members[0], members[0])):
        assert values.propose(graph, exile, context, {'body': invalid}).possible is False
    objects: dict[str, dict] = dict.fromkeys(('a', 'b', 'unselected'), graph.cards[1])
    for key, expected in [('a', True), ('unselected', False), ('b', True)]:
        facts = {'actor': 'you', 'object': key, 'cast_id': 'cast', 'origin': 'battlefield', 'token': False}
        pending = Observation(
            'card-exiled',
            facts,
            objects,
            resolution=objects,
            announcement=use,
            participants=proposal.selection.evidence,
        )
        assert graph.bind_pending(exile, pending)[0] is expected


@pytest.mark.parametrize(
    ('schedule', 'result'),
    [
        ({'conditions': ['the next end step']}, {}),
        ({'conditions': [STEP, GROUP_OWNER]}, {}),
        ({'triggers': [{'step': 'draw-step', 'player': 'either'}]}, {}),
        ({'triggers': [{'step': 'end-step', 'player': 'opponent'}]}, {}),
        ({'created_by': ref('gone', 'action')}, {}),
        ({'occurrence': 1, 'conditions': [STEP]}, {}),
        ({'source_clause': GROUP_CLAUSE.replace('next ', '')}, {}),
        ({}, {'subject': ref('body')}),
        ({}, {'conditions': []}),
        ({}, {'tapped': False}),
    ],
)
def test_typed_step_cannot_replace_the_exact_return_instruction(schedule, result):
    graph = _group_return(schedule=schedule, result=result)
    assert graph.gaps and not graph.select(Selector(0, GROUP_ENTRY))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (target,) = graph.select(Selector(0, 'became-target'))
    assert graph.dependencies(exile) == (target,)


def test_unconfirmed_selection_cannot_supply_the_delayed_move():
    spell = dict(CAST, targets=[dict(CREATURE, zone=None)])
    graph = deck((card('Delay', 'Instant', TEXT), packet(spell, LATER)))
    assert graph.gaps and not graph.select(Selector(0, ENTER))


def test_a_second_exile_cannot_stand_in_for_an_ambiguous_return():
    other = dict(EXILE, result_id='other', subject=ref('second'), conditions=['you may exile another target creature'])
    spell = dict(CAST, targets=[CREATURE, dict(CREATURE, id='second')], effects=[EXILE, other])
    source = card('Delay', 'Instant', f'Exile target creature. You may exile another target creature. {CLAUSE}')
    graph = deck((source, packet(spell, LATER)))
    assert len(graph.select(Selector(0, 'card-exiled'))) == 2
    assert graph.gaps and not graph.select(Selector(0, ENTER))


def test_spending_mana_cannot_be_replaced_by_an_ordinary_cast_trigger():
    clause = 'When you spend this mana to cast an instant spell, you may exile that spell as it resolves.'
    permission = 'You may cast any number of spells from among cards exiled with this artifact.'
    source = card('Vessel', 'Artifact', f'{{T}}: Add {{U}}. {clause}\n{{3}}, {{T}}: {permission}')
    mana = dict(RESULT, event='mana-produced', subject=ref('self'), symbol='U', quantity=1, spell_filter=None)
    activation = dict(ACT, id='produce', cost=Cost(tap=True).model_dump(), effects=[mana])
    spend = dict(
        TRIGGER,
        occurrence=2,
        created_by=ref('produce', 'action'),
        source_clause=clause,
        conditions=[clause.partition(', ')[0]],
        triggers=[trigger('spell-cast', fragment='t:instant')],
        effects=[dict(RESULT, event='card-exiled', subject=ref('trigger'))],
    )
    stored = {'kind': 'spell', 'fragment': '', 'controller': 'you', 'guards': [], 'zone': 'exile'}
    cast = dict(RESULT, line=2, event='spell-cast', subject=stored, conditions=[permission])
    price = Cost(mana='{3}', tap=True)
    use = dict(ACT, line=2, cost=price.model_dump(), effects=[cast])
    graph = deck((source, packet(activation, spend, use)), (card('Other', 'Instant'), packet()))
    (production,) = graph.select(Selector(0, 'mana-produced'))
    assert production.cost == Cost(tap=True)
    assert graph.gaps and not graph.select(Selector(0, trigger='spell-cast'))
    assert not graph.select(Selector(0, 'card-exiled'))
    (tap,) = graph.select(Selector(0, 'became-tapped', line=2))
    assert tap.cost == price and not graph.select(Selector(0, 'spell-cast', line=2))


def test_the_target_spells_controller_is_not_an_independent_draw_recipient():
    timing = "at the beginning of the next turn's upkeep"
    clause = f'Its controller may draw up to two cards {timing}.'
    source = card('Postpone', 'Instant', 'Counter target spell. ' + clause)
    slot = dict(SLOT, id='target', kind='spell', controller='either', zone='stack', fragment='', guards=[])
    counter = dict(RESULT, event='spell-countered', subject=ref('target'), unrestricted=True)
    spell = dict(SPELL, id='cast', targets=[slot], effects=[counter])
    draw = dict(DRAW, subject=ref('target', via='controller'), conditions=['may draw up to two cards'], quantity=None)
    later = dict(
        TRIGGER,
        occurrence=2,
        created_by=ref('cast', 'action'),
        source_clause=clause,
        conditions=[timing],
        triggers=[trigger('upkeep-begins', actor='either', subject='player')],
        effects=[draw],
    )
    graph = deck((source, packet(spell, later)))
    assert graph.select(Selector(0, 'spell-countered'))
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))


def _continuation(*, after=None, parent=None, actor='either', player='you', count=1, text='a card', origin='main'):
    timing = "at the beginning of the next turn's upkeep"
    clause = f'You draw {text} {timing}.'
    source = card('Delayed draw', 'Sorcery', f'You gain 2 life.\n{after or clause}')
    gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=2)
    spell = dict(SPELL, id='main', effects=[gain]) | (parent or {})
    draw = dict(DRAW, subject={'kind': 'player', 'player': player, 'guards': []}, quantity=count)
    later = dict(
        TRIGGER,
        line=2,
        moves_library=True,
        created_by=ref(origin, 'action'),
        source_clause=clause,
        triggers=[trigger('upkeep-begins', actor=actor, subject='player')],
        conditions=[timing],
        effects=[draw],
    )
    return deck((source, packet(spell, later)))


@pytest.mark.parametrize('count,text', [(1, 'a card'), (2, 'two cards')])
def test_delayed_draw_keeps_the_creating_spell_and_upkeep(count, text):
    graph = _continuation(count=count, text=text)
    (draw,) = graph.select(Selector(0, 'draw-a-card', line=2, trigger='upkeep-begins', actor='you'))
    assert not graph.gaps and draw.kind == 'delayed' and draw.quantity == count
    assert draw.trigger and draw.trigger.actor == 'either'
    assert draw.conditions == ("at the beginning of the next turn's upkeep",)


@pytest.mark.parametrize(
    'changes',
    [
        {'after': 'You draw a card.'},
        {'after': "An opponent draws a card at the beginning of the next turn's upkeep."},
        {'actor': 'you'},
        {'player': 'opponent'},
        {'count': 2},
        {'origin': 'missing'},
        {'parent': {'effects': [dict(DRAW, subject=ref('missing'))]}},
    ],
)
def test_unverified_continuation_does_not_supply_a_free_draw(changes):
    graph = _continuation(**changes)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card', line=2))
