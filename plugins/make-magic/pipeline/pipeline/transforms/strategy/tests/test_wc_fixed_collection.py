"""A later use of a complete untargeted group keeps its original members."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import HASTE, OBJ, RESULT, TRIGGER, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_characteristics import creature
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical group membership')


def group(disjunction):
    def option(condition):
        guard = {'fragment': '', 'condition': condition, 'slot': 'object', 'snapshot': 'resolution'}
        return dict(
            OBJ, fragment='t:creature', controller='either', zone='battlefield', snapshot='resolution', guards=[guard]
        )

    union = {'one_of': [option('event.suspected'), option('event.goaded')]}
    if not disjunction:
        union = option('event.goaded || event.suspected')
    slot = named('chosen', count={'kind': 'each'}, eligible=union)
    text = (
        'At the beginning of combat on your turn, untap all goaded and/or suspected creatures. '
        'They gain haste until end of turn.'
    )
    action = dict(
        TRIGGER,
        targets=[slot],
        triggers=[{'step': 'beginning-of-combat', 'player': 'you'}],
        effects=[dict(RESULT, event='untap', subject=ref('chosen')), dict(HASTE, subject=ref('chosen'))],
    )
    return deck((card('Group', 'Enchantment', text), declaration(action)))


@pytest.mark.parametrize('disjunction', [True, False])
@pytest.mark.parametrize('event', ['untap', 'ability-granted'])
@pytest.mark.parametrize(
    'original, latest, identity, complete, expected',
    [
        (True, False, 'body', True, True),
        (True, True, 'late', True, False),
        (False, True, 'body', True, False),
        (None, True, 'body', True, None),
        (True, True, 'body', False, None),
    ],
)
def test_group_use_keeps_original_membership(
    monkeypatch, disjunction, event, original, latest, identity, complete, expected
):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = group(disjunction)
    assert not graph.gaps
    (edge,) = (e for e in graph.abilities if e.output and e.output.event == event)
    member = creature(
        position=None, facts={'suspected': False, **({'goaded': original} if original is not None else {})}
    )
    late = creature('late', position=None, facts={'suspected': False, 'goaded': False})
    pool = CandidatePool((member, late), complete=complete)
    selection = ParticipantEvidence(edge, {'chosen': (member,)}, {'chosen': pool}, 'p0')
    objects = {key: {'type_line': 'Artifact Creature — Elf Construct'} for key in ('body', 'late')}
    proposal = Observation(
        event,
        {
            'object': identity,
            'origin': 'battlefield',
            'actor': 'you',
            'tapped': True,
            'goaded': latest,
            'suspected': False,
        },
        objects,
        objects,
        participants=selection,
    )
    outcome = graph.replace_pending(edge, proposal, [])
    assert outcome.permitted is expected
    if expected:
        assert outcome.observed and outcome.observed.facts['goaded'] is latest
