"""Equivalent declarations of the acting player must keep their original evidence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.cleave_rules import Cleave
from pipeline.transforms.strategy.delayed_draws import Upkeep
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests import test_wc_cleave as cleave
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_delayed_draws import LIMIT, OFFER, WHEN
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pregame_selection import compile_setup, setup_action
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

YOU = {'kind': 'player', 'player': 'you', 'guards': []}
ACTORS = [YOU, ref('you'), ref('you', 'subject')]
GUARD = {'slot': 'object', 'fragment': '', 'snapshot': 'resolution', 'condition': 'event.actor == "you"'}
OTHER = [
    dict(YOU, player='opponent'),
    dict(YOU, player='either'),
    dict(YOU, guards=[GUARD]),
    ref('trigger'),
    ref(['you', 'trigger']),
    ref('you', 'source'),
    ref('you', via='owner'),
    ref('you', via='controller'),
    ref('you', via='controller-before-move'),
    ref('self', via='controller'),
]


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def delayed(subject, via='controller-before-move'):
    """Only the offer follows the target. The second draw belongs to the caster."""
    clause = f'Its controller {OFFER} {WHEN}.'
    own = f'You draw a card {WHEN}.'
    source = card('Wait', 'Instant', f'Counter target spell. {clause}\n{own}')
    spell = {'kind': 'spell', 'controller': 'either', 'fragment': '', 'guards': [], 'zone': 'stack'}
    target = named('chosen', targeting=True, eligible=spell)
    counter = dict(RESULT, event='spell-countered', subject=ref('chosen'), unrestricted=True, optional=False)
    cast = dict(SPELL, id='cast', targets=[target], effects=[counter])
    later = dict(
        TRIGGER,
        created_by=ref('cast', 'action'),
        conditions=[WHEN],
        moves_library=True,
        triggers=[trigger('upkeep-begins', actor='either', subject='player')],
    )
    offer = dict(DRAW, subject=ref('chosen', via=via), conditions=[OFFER], quantity=LIMIT, optional=True)
    first = dict(later, occurrence=2, source_clause=clause, effects=[offer])
    second = dict(later, line=2, source_clause=own, effects=[dict(DRAW, subject=subject, optional=False)])
    return deck((source, packet(cast, first, second)), watcher('draw-a-card', subject='player', actor='either'))


@pytest.mark.parametrize('subject', ACTORS)
def test_delayed_recipient_does_not_borrow_the_controller_of_the_target(subject):
    graph = delayed(subject)
    assert not graph.gaps
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    target = Member('chosen', 'spell', owner='you', controller='opponent', zone='stack')
    upkeep = Upkeep(creator, 1, 1, True, target, True, stack_identity='cast')
    offer, own = graph.delayed_draws(upkeep)
    assert offer.matches('opponent') is True and own.matches('you') is True
    assert own.ability.printed_result is not None
    assert own.ability.printed_result.model_dump()['subject'] == subject
    assert graph.dependency_roles(own.ability) == {'created-by': (creator,)}
    assert [p.participant for p in graph.traverse(upkeep=upkeep).paths if not p.source.position] == [
        ('player', 'opponent'),
        ('player', 'you'),
    ]
    unknown = replace(upkeep, target=replace(target, controller=None))
    assert [d.possible for d in graph.delayed_draws(unknown)] == [None, True]
    assert [d.possible for d in graph.delayed_draws(replace(upkeep, legal=False))] == [False, False]


@pytest.mark.parametrize('subject', OTHER)
def test_delayed_draw_cannot_replace_the_caster_with_another_binding(subject):
    graph = delayed(subject)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card', line=2))
    assert graph.select(Selector(0, 'draw-a-card', line=1))


@pytest.mark.parametrize('via', ['owner', 'controller', None])
def test_missing_last_controller_does_not_cancel_the_casters_draw(via):
    graph = delayed(ref('you'), via)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card', line=1))
    (own,) = graph.select(Selector(0, 'draw-a-card', line=2))
    assert own.output and own.output.actor == 'you' and not own.unresolved_actor


@pytest.mark.parametrize('subject', ACTORS)
def test_untargeted_spell_supplies_the_same_recipient_to_both_builders(subject, monkeypatch):
    clause = f'You draw a card {WHEN}.'
    lines = ['You gain 2 life.', clause]
    gain = dict(DRAW, event='lifegain', quantity=2)
    cast = dict(SPELL, id='main', effects=[gain])
    later = dict(
        TRIGGER,
        line=2,
        moves_library=True,
        created_by=ref('main', 'action'),
        source_clause=clause,
        triggers=[trigger('upkeep-begins', actor='either', subject='player')],
        conditions=[WHEN],
        effects=[dict(DRAW, subject=subject)],
    )
    doc = packet(cast, later)
    graph = deck((card('Gift', 'Sorcery', '\n'.join(lines)), doc))
    assert not graph.gaps
    (creator,) = graph.select(Selector(0, 'lifegain'))
    (draw,) = graph.delayed_draws(Upkeep(creator, 1, 1, True))
    assert draw.matches('you') is True and draw.matches('opponent') is False

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    result = compile_abilities(doc, lines, source_name='Gift')
    assert not result.unsupported and result.declaration == doc
    _, delayed_draw = result.compile().branches
    assert delayed_draw.kind == 'delayed' and delayed_draw.output == draw.ability.output


def search(subject, owner):
    source, doc = cleave.study()
    wire = doc.model_dump()
    wire['abilities'][0]['effects'][0].update(subject=subject, library_owner=owner)
    return deck((source, Extraction.model_validate(wire)))


@pytest.mark.parametrize('subject', ACTORS)
@pytest.mark.parametrize('owner', ACTORS)
def test_searcher_and_owner_bind_independently_on_both_prices(subject, owner):
    graph = search(subject, owner)
    assert not graph.gaps
    (rule,) = graph.discover_regulations(cleave.proposal())
    assert isinstance(rule, Cleave) and rule.search.printed_result is not None
    result = rule.search.printed_result.model_dump()
    assert (result['subject'], result['library_owner']) == (subject, owner)
    assert cleave.check(graph, rule, cleave.LAND) is True
    assert cleave.check(graph, rule, cleave.OTHER) is False
    assert cleave.check(graph, rule, cleave.OTHER, elected=True) is True
    assert cleave.check(graph, rule, replace(cleave.LAND, resolution=None)) is None
    for elected in (False, True):
        wrong = replace(cleave.LAND, owner='Bob', controller='Ada')
        assert cleave.check(graph, rule, wrong, elected=elected) is False
        assert cleave.check(graph, rule, replace(wrong, owner=None), elected=elected) is None


@pytest.mark.parametrize('other', [*OTHER, None])
def test_search_cannot_grant_cleave_without_the_same_library_owner(other):
    graph = search(ref('you'), other)
    assert graph.gaps and not graph.discover_regulations(cleave.proposal())


def test_owner_guard_does_not_prove_an_unguarded_hand_controller():
    controlled = compile_setup(setup_action())
    action = setup_action()
    guard = dict(GUARD, condition='event.object_owner == event.actor')
    action['targets'][0]['eligible'].update(controller='either', guards=[guard], snapshot='resolution')
    owned = compile_setup(action)
    assert not controlled.gaps and controlled.provisions
    assert not owned.gaps and owned.provisions

    def eligible(graph, owner, controller):
        # Check the same entry with independent ownership and control facts.
        (entry,) = graph.select(Selector(0, 'artifact-enters', optional=True))
        member = Member('other', 'object', owner=owner, controller=controller, zone='hand', token=False)
        pool = CandidatePool((member,), complete=True)
        return graph.participants(entry, {'other_card': (member,)}, pools={'other_card': pool}, actor='Ada').possible

    assert eligible(owned, 'Ada', 'Bob') is True and eligible(controlled, 'Ada', 'Bob') is False
    assert eligible(owned, 'Bob', 'Ada') is False and eligible(controlled, 'Bob', 'Ada') is True
    assert eligible(owned, None, 'Ada') is None and eligible(controlled, 'Ada', None) is None
