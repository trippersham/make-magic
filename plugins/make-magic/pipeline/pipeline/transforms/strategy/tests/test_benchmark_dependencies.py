"""Check evidence that the Basic and Linked recall projections cannot distinguish."""

from dataclasses import replace

from pipeline.transforms.strategy import benchmark_contract as grade
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, packet, trigger
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end
from pipeline.transforms.strategy.tests.test_trigger_links import record


def test_discard_requires_the_optional_draw(tmp_path):
    """A reference to the draw must survive on every route to discard."""
    source = card(
        'Riddlesmith',
        'Creature — Human Artificer',
        'Whenever you cast an artifact spell, you may draw a card. If you do, discard a card.',
    )
    ability = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        targets=False,
        trigger=end('spell-cast', 'any', 't:artifact'),
    )
    ability['effects'].append(
        {
            'output': end('discard', 'deck', origin='hand'),
            'relation': 'independent',
            'conditions': ['If you draw a card this way.'],
        }
    )
    records = replay_card_edges([source], backend=Author(Riddlesmith=[ability]), model_id='test', store_dir=tmp_path)
    deck = inspect_card(source, records[source['oracle_id']], set(load_assets().events))
    prior = Selector(0, 'draw-a-card', line=1, trigger='spell-cast')
    result = Selector(0, 'discard', line=1, trigger='spell-cast')
    (draw,) = deck.select(prior)
    (discard,) = deck.select(result)

    # Isolate the grader by supplying the success dependency on the compiled result.
    required = replace(discard, after=(draw.branch,))
    linked = replace(deck, abilities=(draw, required))
    bypass = replace(deck, abilities=(draw, required, discard))
    assert grade.project(deck) == grade.project(linked) == grade.project(bypass)
    assert grade.dependency(linked, result, prior) == 'supported'
    assert grade.dependency(linked, result, replace(prior, line=2)) == 'mismatch'
    assert grade.dependency(deck, result, prior) == 'mismatch'
    assert grade.dependency(bypass, result, prior) == 'mismatch'
    assert grade.dependency(replace(linked, abilities=(required,)), result, prior) == 'unknown'
    assert grade.dependency(replace(linked, abilities=(draw,)), result, prior) == 'missing'


def test_death_must_belong_to_the_equipped_creature(monkeypatch):
    """Remove just attachment identity and check the decision on the same death."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    equipment = card('Skullclamp', 'Artifact — Equipment', 'Whenever equipped creature dies, draw two cards.')
    objects = {'0': equipment, '1': card('First', 'Creature'), '2': card('Second', 'Creature')}
    result = Selector(0, 'draw-a-card', line=1, trigger='permanent-dies')

    def build(guards):
        death = trigger('permanent-dies', actor='either', fragment='t:creature', origin='battlefield', guards=guards)
        ability = dict(TRIGGER, triggers=[death], effects=[dict(DRAW, quantity=2)])
        return inspect_card(equipment, record(equipment, packet(ability)), set(load_assets().events))

    def accepts(deck, equipped):
        facts = {'source': '1', 'object': '1', 'actor': 'you', 'origin': 'battlefield'}
        if equipped is not None:
            facts['attached_to'] = equipped
        death = Observation('permanent-dies', facts, objects)

        def applies(ability):
            assert ability.trigger is not None
            return death.check(ability.trigger, holder='0', producer=False)

        return grade.restriction(deck, result, applies)

    guarded = build(
        [
            {
                'fragment': '',
                'slot': 'object',
                'snapshot': 'objects',
                'mv_above': None,
                'bind': [{'fact': 'attached_to', 'op': 'eq', 'value': '$object'}],
            }
        ]
    )
    unrestricted = build([])
    assert grade.project(guarded) == grade.project(unrestricted)
    assert accepts(guarded, '1') == 'supported'
    assert accepts(guarded, '2') == 'mismatch'
    assert accepts(guarded, None) == 'unknown'
    assert accepts(unrestricted, '2') == 'supported'
