"""A stopping card is eligible for the permission. Other cards moved along with it are not."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, OBJ, RESULT, SLOT, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost


def _exile(
    *,
    types='instant or sorcery',
    fragment='(t:instant or t:sorcery)',
    name='cards',
    actor='opponent',
    owner='opponent',
    caster='You',
    ref_name='cards',
    omitted=False,
    changed=False,
):
    article = 'an' if types[0] in 'aeiou' else 'a'
    take = f'Target opponent exiles cards from the top of their library until they exile {article} {types} card.'
    permission = f'{caster} may cast that card without paying its mana cost.'
    text = f'{{T}}: {take} {permission}'
    slot = dict(SLOT, kind='player', player=owner, id='slot', guards=[])
    subject = dict(OBJ, zone='library', destination='exile', controller=actor)
    move = dict(RESULT, event='card-exiled', subject=subject, conditions=[take], result_id=name)
    guard = {'fragment': fragment, 'bind': [], 'slot': 'object', 'snapshot': 'objects', 'mv_above': None}
    check = {'participant': ref(ref_name), 'guard': guard}
    use = dict(
        RESULT, event='spell-cast', subject=ref('cards'), conditions=[permission], check=[] if omitted else [check]
    )
    action = dict(ACT, cost=Cost(tap=True).model_dump(), moves_library=True, targets=[slot], effects=[move, use])
    if changed:
        action['effects'] = [use, move]
    return deck(
        (card('Relay', 'Artifact', text), packet(action)),
        watcher('spell-cast', actor='you', origin='exile'),
        (card('Quick', 'Instant'), packet()),
        (card('Slow', 'Sorcery'), packet()),
        (card('Body', 'Creature'), packet()),
    )


CAST = Selector(0, 'spell-cast', actor='you', origin='exile')


@pytest.mark.parametrize(
    'types,fragment,eligible',
    [
        ('instant or sorcery', '(t:instant or t:sorcery)', {2, 3}),
        ('creature', 't:creature', {4}),
    ],
)
def test_only_the_stopping_card_can_be_cast(monkeypatch, types, fragment, eligible):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = _exile(types=types, fragment=fragment)
    (move,) = view.select(Selector(0, 'card-exiled', actor='opponent'))
    (cast,) = view.select(CAST)
    assert view.dependencies(cast) == (move,) and cast.cost and cast.cost.tap
    assert move.output and not move.output.fragment
    assert {
        i for i in range(2, 5) if observe(view, CAST, Selector(1, 'draw-a-card'), participant=i).witnesses
    } == eligible


@pytest.mark.parametrize(
    'changes',
    [
        {'fragment': 't:creature'},
        {'fragment': ''},
        {'omitted': True},
        {'actor': 'you'},
        {'owner': 'you'},
        {'caster': 'They'},
        {'changed': True},
        {'ref_name': 'different'},
        {'name': 'other'},
    ],
)
def test_wrong_card_side_or_evidence_cannot_authorize_a_cast(monkeypatch, changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    assert not _exile(**changes).select(Selector(0, 'spell-cast'))
