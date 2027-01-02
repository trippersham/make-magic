"""A chosen permanent supplies one copiable face on the entrant and subsequent copies."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import myriad_rules, provision_copies
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, HASTE, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_myriad import attack, maker

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical copy-values relationship')


@pytest.fixture
def copies():
    source, document = candidate_graph('entry')
    first = card('One', 'Creature — Bird', power='2', toughness='5')
    second = card('Two', 'Creature — Bear', power='4', toughness='1')
    vessel = card('Boat', 'Artifact — Vehicle')
    tool = card('Mirror', 'Artifact — Equipment', 'Equipped creature has myriad.')
    grant = dict(HASTE, subject=ref('self', via='equipped'), granted_keyword='myriad', until='while-source-applies')
    doc = declaration(dict(ACTION, kind='static', moves_library=False, modifies=None, effects=[grant]))
    return deck((tool, doc), (source.cards[0], document), (first, packet()), (second, packet()), (vessel, packet()))


def choice(graph, pos, *, accept=True, holder='1'):
    (entry,) = [e for e in graph.select(Selector(1, 'creature-copied')) if not e.granted_by]
    values = next(p for p in graph.provisions if isinstance(p.rule, provision_copies.EntryCopyValues))
    face = graph.cards[pos]
    if pos == 4:
        face = dict(face, type_line='Artifact Creature — Vehicle')
    context = Observation(entry.trigger.event, {'object': holder, 'actor': 'you'}, {str(pos): face})
    return provision_copies.copy_values(
        values,
        graph,
        entry,
        entrant=Member(holder, 'object', 1),
        original=Member(str(pos), 'object', pos, controller='opponent', zone='battlefield'),
        accept=accept,
        actor='you',
        context=context.context(),
    )


def test_pending_copy_checks_one_original_and_only_the_claimed_values(copies):
    graph = copies
    selected = choice(graph, 2)
    assert selected.possible and selected.copied.trigger
    rows = {str(i): c for i, c in enumerate(graph.cards)}
    rows['2'].update(power='6', counters=1, tapped=True)
    incoming = Observation(selected.copied.trigger.event, {'object': '1', 'actor': 'you'}, rows)
    facts = {'object': '1', 'actor': 'you', 'original': selected.original_identity, 'counters': 0, 'tapped': False}
    face = graph.cards[2]

    def check(row, **changes):
        event = Observation('creature-copied', facts | changes, rows, {'1': row}, trigger=incoming)
        return graph.replace_pending(selected.copied, event, ()).permitted

    assert check(face) is True
    assert check(dict(face, power='6')) is False
    assert check(dict(face, toughness='1')) is False
    assert check(dict(face, type_line=graph.cards[3]['type_line'])) is False
    assert check(face, counters=1) is False
    assert check(face, tapped=True) is False
    assert check(face, original='3') is False
    assert check(face, original=None) is None
    assert check(face, original='1') is False
    assert check(graph.cards[4], original='4') is False
    rows['2']['controller'] = 'you'
    assert check(face) is False
    rows['2']['controller'] = 'opponent'
    assert check(face) is True
    incoming.facts['object'] = '2'
    assert check(face) is False
    incoming.facts['object'] = '1'
    assert check(graph.cards[3], original='3') is True
    assert check(face) is True


def test_myriad_uses_the_accepted_face_and_retains_the_elected_bearer(copies):
    graph = copies
    edge = maker(graph)

    def elect(proof, current, zone):
        body = dict(current, zone='battlefield', power='9', tapped=True, counters=3)
        declared = attack()
        offered = replace(declared, objects=declared.objects | {'1': body}, resolution={'1': dict(current, zone=zone)})
        return myriad_rules.evidence(
            graph,
            edge,
            offered,
            chooser='Ben',
            opponents=frozenset(('Ada', 'Cy')),
            choices=(myriad_rules.Choice('Cy', 'T'),),
            copied=proof,
        )

    for pos, zone in ((2, 'battlefield'), (3, 'graveyard'), (2, 'battlefield')):
        proof = choice(graph, pos)
        face = graph.cards[pos]
        result = elect(proof, face, zone)
        assert result.possible
        (entry,) = result.entries
        assert entry.producer_key == edge.key and entry.facts['source'] == '1'
        child = entry.objects['T']
        assert child['name'] == face['name'] and child['power'] == face['power']
        assert proof.ability in child['abilities'] and 'counters' not in child
        assert entry.facts['attacking'] is True
        assert 'myriad' not in child.get('keywords', ())
        wrong = replace(choice(graph, pos, holder='other'), identity='1')
        assert elect(wrong, face, zone).possible is False
        assert elect(replace(proof, original_identity='other'), face, zone).possible is False
        assert elect(replace(proof, ability='unrelated'), face, zone).possible is False
        assert elect(proof, {}, zone).possible is None
        assert elect(choice(graph, pos, holder='other'), face, zone).possible is False
        assert elect(choice(graph, pos, accept=False), face, zone).possible is False
        assert elect(choice(graph, pos), graph.cards[5 - pos], zone).possible is False
    (grant,) = graph.select(Selector(1, 'ability-granted'))
    partial = replace(graph, abilities=tuple(e for e in graph.abilities if e is not grant))
    assert provision_copies.copied_face(partial, choice(graph, 2), '1')[0] is None
    vessel = choice(graph, 4)
    assert vessel.possible
    current = dict(graph.cards[4], type_line='Artifact Creature — Vehicle')
    result = elect(vessel, current, 'battlefield')
    assert result.possible and result.entries[0].facts['attacking'] is False
    assert 'attack_target' not in result.entries[0].facts
    hidden = replace(graph, _withheld=frozenset({grant.key}))
    assert provision_copies.copied_face(hidden, choice(graph, 2), '1')[0] is None
