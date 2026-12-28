"""An adapted Tale's End selection must qualify each domain through the same counter."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

ABILITY = {'kind': 'ability', 'fragment': '', 'controller': 'either', 'guards': []}
LEGEND = {**ABILITY, 'kind': 'spell', 'zone': 'stack', 'fragment': 't:legendary'}
EVENT = 'spell-or-ability-countered'


def counter(options):
    slot = named('focus', targeting=True, eligible={'one_of': options})
    effect = dict(RESULT, event=EVENT, subject=ref('focus'), unrestricted=True, optional=False)
    source = card('Intervene', 'Instant', 'Counter target activated ability, triggered ability, or legendary spell.')
    return deck(
        (source, packet(dict(SPELL, targets=[slot], effects=[effect]))),
        (card('Common', 'Creature'), packet()),
        (card('Legend', 'Legendary Creature'), packet()),
    )


@pytest.mark.parametrize('options', [[ABILITY, LEGEND], [LEGEND, ABILITY]])
def test_one_stack_member_has_its_own_qualifications(monkeypatch, options):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = counter(options)
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, EVENT))

    def check(*members, stack: str | None = 'cast', claimed=None):
        uses = {} if claimed is None else {(0, 'subject'): (claimed,)}
        return graph.participants(edge, {'focus': members}, stack_identity=stack, uses=uses).possible

    ability = Member('activated', 'ability', 1, zone='stack')
    trigger = Member('trigger', 'ability', 1, zone='stack')
    spell = Member('spell', 'spell', 2, zone='stack')
    assert check(ability) is check(trigger) is check(spell) is True
    assert check(ability, claimed='spell') is False
    assert check(spell, claimed='spell') is True
    assert check() is check(ability, spell) is False
    assert check(replace(spell, position=1)) is False
    assert check(replace(spell, position=None)) is None
    assert check(replace(ability, kind='object')) is False
    assert check(replace(ability, zone='battlefield')) is False
    assert check(replace(ability, facts={'ability_kind': 'static'})) is False
    assert check(replace(ability, facts={'ability_kind': 'activated', 'mana_ability': True})) is False
    assert check(replace(ability, facts={'ability_kind': 'triggered'})) is True
    assert check(replace(spell, zone='hand')) is False
    assert check(spell, stack='spell') is False
    assert check(spell, stack=None) is None
    assert check(replace(spell, identity='copy'), stack='spell') is True

    # The bare Event must also retain the spell restriction in a traversal.
    assert edge.output and edge.output.origin == 'stack'
    (guard,) = edge.output.guards
    facts = {'object': 'selected', 'kind': 'spell'}
    objects = {'selected': graph.cards[1]}
    assert guard.check(facts, objects) is False
    assert guard.check(dict(facts, kind='ability'), objects) is True
    assert guard.check({'object': 'selected'}, objects) is None
    assert guard.check(facts, {'selected': graph.cards[2]}) is True


def test_control_belongs_only_to_its_stack_alternative(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = counter([dict(ABILITY, controller='opponent'), dict(LEGEND, controller='you')])
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, EVENT))
    assert edge.output
    (guard,) = edge.output.guards
    for kind in ('spell', 'ability'):
        expected = kind == 'spell'
        for actor, answer in [('A', expected), ('B', not expected), (None, None)]:
            member = Member(
                'subject', 'spell' if kind == 'spell' else 'ability', position=2, controller=actor, zone='stack'
            )
            result = graph.participants(edge, {'focus': (member,)}, stack_identity='a', actor='A')
            assert result.possible is answer
            side = None if actor is None else 'you' if actor == 'A' else 'opponent'
            assert (
                guard.check({'object': 'subject', 'kind': kind, 'object_controller': side}, {'subject': graph.cards[2]})
                is answer
            )


@pytest.mark.parametrize(
    ('kind', 'mana', 'expected'),
    [
        ('activated', False, True),
        ('triggered', None, True),
        ('static', False, False),
        ('activated', True, False),
        ('triggered', True, False),
    ],
)
def test_stack_ability_evidence_is_checked_before_listener_dispatch(monkeypatch, kind, mana, expected):
    from pipeline.transforms.strategy.event_evidence import Observation

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = counter([ABILITY, LEGEND])
    (edge,) = graph.select(Selector(0, EVENT))
    facts = {'object': 'other', 'kind': 'ability', 'origin': 'stack', 'ability_kind': kind, 'mana_ability': mana}
    outcome = graph.replace_pending(edge, Observation(EVENT, facts, {}), ())
    assert outcome.permitted is expected
    assert (outcome.observed is not None) is expected
