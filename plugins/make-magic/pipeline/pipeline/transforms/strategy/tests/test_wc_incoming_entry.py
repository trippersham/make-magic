"""The incoming entry identifies the object changed by the static ability."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, EMPTY, RESULT, card, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_entry_bindings import issue

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical static entry selectors')
CREATURE = 'creature-enters-battlefield'
LAND = 'land-enters-battlefield'


def counters(kind, n, subject='self'):
    return dict(RESULT, event='counter-placed', subject=ref(subject), counter_kind=kind, quantity=n, placer=None)


def incoming(selector, *results):
    saved = dict(EMPTY, abilities=[dict(ACTION, kind='static', modifies=selector, effects=list(results))])
    original = deepcopy(saved)
    wire = issue(saved)
    assert saved == original and issue(wire) == wire
    assert 'modifies' not in wire['abilities'][0]
    return wire


def test_other_nonhuman_entry_keeps_that_entrant_for_the_counter():
    grumgully = card(
        'Grumgully, the Generous',
        'Legendary Creature — Goblin Shaman',
        'Each other non-Human creature you control enters with an additional +1/+1 counter on it.',
    )
    selector = trigger(CREATURE, subject='other', fragment='t:creature -t:human')
    wire = incoming(selector, counters('+1/+1', 1, 'trigger'))
    graph = deck(
        (grumgully, Extraction.model_validate(wire)),
        (card('Llanowar Elves', 'Creature — Elf Druid'), Extraction.model_validate(EMPTY)),
        (card('Benalish Hero', 'Creature — Human Soldier'), Extraction.model_validate(EMPTY)),
    )
    assert not graph.gaps
    target = Selector(0, 'counter-placed', trigger=CREATURE)

    def reach(n):
        return observe(graph, Selector(n, CREATURE, line=0), target, participant=n)

    assert [reach(i).status for i in (1, 2, 0, 1)] == ['supported', 'incompatible', 'incompatible', 'supported']
    (edge,) = graph.select(target)
    assert edge.relation == 'same' and edge.quantity == 1 and edge.counter_kind == '+1/+1'
    assert edge.trigger
    assert (
        Observation(CREATURE, {'object': '1'}, {'1': graph.cards[1]}).check(edge.trigger, holder=edge.object_id) is None
    )
    altered = deepcopy(wire)
    altered['abilities'][0]['effects'][0]['subject'] = ref('self')
    with pytest.raises(ValidationError):
        Extraction.model_validate(altered)


@pytest.mark.parametrize(
    'name,line,event,actor,fragment,tapped',
    [
        ('Spelunking', 'Lands you control enter untapped.', LAND, 'you', 't:land', False),
        (
            'Authority of the Consuls',
            'Creatures your opponents control enter tapped.',
            CREATURE,
            'opponent',
            't:creature',
            True,
        ),
    ],
)
def test_matched_entry_has_one_controller_and_state(name, line, event, actor, fragment, tapped):
    effect = dict(RESULT, event=event, subject=ref('trigger'), tapped=tapped)
    wire = incoming(trigger(event, actor=actor, fragment=fragment), effect)
    g = deck((card(name, 'Enchantment', line), Extraction.model_validate(wire)))
    assert not g.gaps
    (e,) = g.abilities
    assert e.trigger and e.output and e.trigger.actor == actor and e.relation == 'same'
    assert e.trigger.event == e.output.event == event and e.tapped is tapped

    port = e.trigger

    def fits(who):
        return Observation(
            event, {'object': '1', 'actor': who}, {'1': card('Dryad Arbor', 'Land Creature — Forest Dryad')}
        ).check(port, holder=e.object_id)

    assert (fits(actor), fits('you' if actor == 'opponent' else 'opponent'), fits(None), fits(actor)) == (
        True,
        False,
        None,
        True,
    )
    wire['abilities'][0]['effects'][0]['event'] = LAND if event == CREATURE else CREATURE
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)


def test_counters_with_and_without_a_tapped_entry():
    for name, line, kind, n, tapped in [
        ('Diamond City', 'This land enters with a shield counter on it.', 'shield', 1, False),
        ('Remote Farm', 'This land enters tapped with two depletion counters on it.', 'depletion', 2, True),
    ]:
        effects = [dict(RESULT, event=LAND, subject=ref('self'), tapped=True)] if tapped else []
        wire = incoming(trigger(LAND, subject='self'), *effects, counters(kind, n))
        graph = deck((card(name, 'Land', line), Extraction.model_validate(wire)))
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'counter-placed', trigger=LAND))
        assert edge.trigger and edge.trigger.subject == 'self' and edge.quantity == n and edge.counter_kind == kind
        assert len({e.action_id for e in graph.abilities}) == 1
        assert sum(e.tapped is True for e in graph.abilities) == int(tapped)


def test_unsupported_choice_does_not_erase_entry_or_invent_a_color():
    tapped = dict(RESULT, event=LAND, subject=ref('self'), tapped=True)
    missing = dict(RESULT, unavailable='Choose a color other than black.')
    wire = incoming(trigger(LAND, subject='self'), tapped, missing)
    graph = deck(
        (
            card('Thriving Moor', 'Land', 'This land enters tapped. As it enters, choose a color other than black.'),
            Extraction.model_validate(wire),
        )
    )
    assert graph.gaps
    (entry,) = graph.select(Selector(0, LAND, trigger=LAND))
    assert entry.tapped and entry.trigger and entry.trigger.subject == 'self'


def test_receipt_for_a_player_is_required_only_on_the_elected_entry():
    entry = dict(
        RESULT,
        event=LAND,
        subject=ref('self'),
        tapped=True,
        result_id='arrival',
        optional=True,
        conditions=['You may have this land enter tapped.'],
    )
    rad: dict = counters('rad', 2)
    rad.update(subject={'kind': 'player', 'player': 'you', 'guards': []}, after=[ref('arrival', 'action')])
    wire = incoming(trigger(LAND, subject='self'), entry, rad)
    line = 'You may have this land enter tapped. If you do, you get two rad counters.'
    graph = deck((card('Mariposa Military Base', 'Land', line), Extraction.model_validate(wire)))
    assert not graph.gaps
    (supplier,) = graph.select(Selector(0, LAND, trigger=LAND))
    (result,) = graph.select(Selector(0, 'counter-placed', trigger=LAND))
    assert supplier.optional and result.quantity == 2 and graph.requires(result) == (supplier,)
    wire['abilities'][0]['effects'][1]['requires'] = []
    with pytest.raises(ValidationError):
        Extraction.model_validate(wire)


def test_archived_tapped_entry_cannot_supply_a_missing_sibling_selector():
    # Remote Farm. On old documents the incoming selector is independent evidence.
    entry = dict(RESULT, event=LAND, subject=ref('self'), tapped=True)
    effects = [entry, counters('depletion', 2)]
    old = dict(ACTION, kind='static', effects=effects, modifies=None)
    with pytest.raises(ValueError, match='/abilities/0/modifies'):
        issue(dict(EMPTY, abilities=[old]))
    assert incoming(trigger(LAND, subject='self'), *effects)


def test_archived_entry_failure_reports_its_existing_owner():
    from tools.whole_card_locations import failure_locations

    entry = dict(RESULT, event=LAND, subject=ref('self'), tapped=True)
    player = {'kind': 'player', 'player': 'you', 'guards': []}
    unbound = dict(counters('rad', 2), subject=player)
    old = dict(ACTION, kind='static', effects=[entry, unbound], modifies=trigger(LAND, subject='self'))
    document = dict(EMPTY, abilities=[old])
    with pytest.raises(ValidationError) as failure:
        Extraction.model_validate(issue(document))
    assert failure_locations(document, failure.value, version=34) == [
        {'pointer': '/abilities/0', 'code': 'value_error'}
    ]
