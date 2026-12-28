"""Synthetic reviewed inputs through the installed whole-card consumer."""

import json

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE, SPELL
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_wc_current import store
from pipeline.transforms.strategy.tests.test_wc_inventory import evidence
from tools.whole_card_behavior import replay
from tools.whole_card_inventory import inventory
from tools.whole_card_observation import Ref, operation

PAIR = {
    'name': 'East // West',
    'oracle_id': 'pair',
    'type_line': 'Sorcery // Land',
    'card_faces': [
        dict(SOURCE, name='East', mana_cost='{1}{G}', colors=['G']),
        {'name': 'West', 'type_line': 'Land', 'oracle_text': 'Unrepresented.'},
    ],
}
DOCUMENT = dict(REPLY, unsupported=[{'line': 2, 'reason': 'unknown mechanic'}])
LINK = dict(SOURCE, name='Support', oracle_id='other')
HOLD = dict(SOURCE, name='Pending', oracle_id='pending')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def study(root, first=DOCUMENT, pair=PAIR):
    evidence(
        root,
        certified={'a': card_input(pair), 'b': card_input(SOURCE)},
        supplement={'b': card_input(SOURCE), 'c': card_input(HOLD)},
        documents={'a': first, 'b': REPLY},
        linked=card_input(LINK),
        drafts={'c': REPLY},
    )
    cards = {'a': pair, 'b': SOURCE, 'linked': LINK, 'c': HOLD}
    return inventory(root), {
        'catalogs': [store(root, 'cards.json', cards)],
        'linked_document': store(root, 'support.json', REPLY),
    }


def test_complete_record_binds_each_face_without_promoting_a_hold_or_link(tmp_path):
    panel, pins = study(tmp_path)
    result = replay(tmp_path, panel, **pins)
    assert tuple(result.certified) == ('a', 'b')
    assert result.held == {'c': 'pending'}
    assert result.linked.record is not None
    assert result.linked.record.oracle_id == 'other'
    first = result.certified['a']
    assert first.record is not None and first.admission is not None
    assert first.record.lines == ['East | Draw two cards.', 'West | Unrepresented.']
    assert first.admission.gaps == (2,)
    east, west = first.faces
    assert east.graph is not None and west.graph is not None
    assert east.graph.cards[0]['mana_cost'] == '{1}{G}'
    assert 'mana_cost' not in west.graph.cards[0]
    assert east.graph.sources[0].lines == (1,)
    assert west.graph.sources[0].lines == (2,)
    assert not east.graph.gaps and west.graph.gaps[0].reason == 'unsupported'
    assert operation(east.graph, Ref('pair', 'East', 1, 'draw-a-card')).status == 'compatible'
    assert operation(west.graph, Ref('pair', 'East', 1, 'draw-a-card')).status == 'missing'
    assert east.traversal is not None and west.traversal is not None
    report = json.loads(json.dumps(result.report()))
    assert report['held'] == {'c': 'pending'}
    assert report['linked']['oracle_id'] == 'other'
    assert report['certified']['a']['faces'][1]['gaps'][0]['lines'] == [2]
    assert report['certified']['b']['admission']['status'] == 'admitted'


@pytest.mark.parametrize(('bad', 'stage'), [({}, 'migration'), (dict(DOCUMENT, ignored=[1]), 'compiler')])
def test_rejection_keeps_source_faces_and_independent_results(tmp_path, bad, stage):
    panel, pins = study(tmp_path, first=bad)
    result = replay(tmp_path, panel, **pins)
    failure = result.certified['a'].failure
    assert failure and failure['stage'] == stage
    assert [face.name for face in result.certified['a'].faces] == ['East', 'West']
    assert all(face.graph is None for face in result.certified['a'].faces)
    sibling = result.certified['b'].faces[0].graph
    linked = result.linked.faces[0].graph
    assert sibling and sibling.sources[0].face == 'Study'
    assert linked and linked.sources[0].face == 'Support'


def test_drift_and_duplicate_characteristics_fail_closed(tmp_path, monkeypatch):
    panel, pins = study(tmp_path)
    with pytest.raises(ValueError, match='duplicate'):
        replay(tmp_path, panel, **(pins | {'catalogs': pins['catalogs'] * 2}))
    (tmp_path / 'cards.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='digest'):
        replay(tmp_path, panel, **pins)
    monkeypatch.delenv('MAKE_MAGIC_GRAPH_BUILDER')
    with pytest.raises(ValueError, match='direct'):
        replay(tmp_path, panel, **pins)


def test_flat_faces_keep_shared_numbering_and_do_not_borrow_missing_names(tmp_path):
    flat = {
        'name': 'East // West',
        'type_line': 'Sorcery // Sorcery',
        'oracle_id': 'pair',
        'oracle_text': 'Draw two cards.\n//\nDraw two cards.',
    }
    both = dict(REPLY, abilities=[SPELL, dict(SPELL, line=3, effects=[dict(SPELL['effects'][0], line=3)])], ignored=[2])
    panel, pins = study(tmp_path, first=both, pair=flat)
    result = replay(tmp_path, panel, **pins)
    east, west = result.certified['a'].faces
    assert east.graph and west.graph
    assert east.graph.sources[0].lines == (1,)
    assert west.graph.sources[0].lines == (3,)
    assert operation(west.graph, Ref('pair', 'West', 3, 'draw-a-card')).status == 'compatible'
    assert result.report()['inventory'] == panel.digest
    assert result.report()['catalogs'] == [pins['catalogs'][0]['sha256']]
    assert result.report()['linked_document'] == pins['linked_document']['sha256']
    panel, pins = study(tmp_path, first=both, pair=dict(flat, name='East'))
    broken = replay(tmp_path, panel, **pins).certified['a']
    (face,) = broken.faces
    assert face.failure and face.failure['stage'] == 'face'
    assert face.graph and face.graph.gaps[0].reason == 'face'
    assert face.traversal is None


def test_failure_of_one_traversal_keeps_graph_and_next_face(tmp_path, monkeypatch):
    from pipeline.transforms.strategy.graph_observation import CompiledGraph

    normal = CompiledGraph.traverse

    def broken(graph):
        if graph.sources[0].face == 'East':
            raise RuntimeError('private material')
        return normal(graph)

    panel, pins = study(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(CompiledGraph, 'traverse', broken)
        result = replay(tmp_path, panel, **pins)
    east, west = result.certified['a'].faces
    assert east.graph is not None and east.traversal is None
    assert east.failure and east.failure['stage'] == 'traverse' and west.traversal is not None
    assert 'private material' not in json.dumps(result.report())
    assert replay(tmp_path, panel, **pins).certified['a'].faces[0].traversal is not None


@pytest.mark.parametrize('change', ['crossed', 'missing', 'wrong-link', 'swapped-face', 'missing-link'])
def test_even_fresh_catalog_pins_must_agree_with_inventory(tmp_path, change):
    panel, pins = study(tmp_path)
    cards = json.loads((tmp_path / 'cards.json').read_bytes())
    match change:
        case 'crossed':
            cards['a'] = SOURCE
        case 'missing':
            del cards['b']
        case 'wrong-link':
            cards['linked'] = HOLD
        case 'swapped-face':
            cards['a']['card_faces'].reverse()
        case 'missing-link':
            del cards['linked']
    pins['catalogs'] = [store(tmp_path, 'new.json', cards)]
    with pytest.raises(ValueError, match='characteristics'):
        replay(tmp_path, panel, **pins)
