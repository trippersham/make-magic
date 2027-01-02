"""Intrinsic Saga operations need an actual holder and independent chapter evidence."""

import pytest

from pipeline.transforms.strategy import combat_events
from pipeline.transforms.strategy.chapter_grants import intrinsic_operations
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_wc_chapter_controller import chapters as chapters
from pipeline.transforms.strategy.tests.test_wc_flying_block import BRUNA, DRUID, KODAMA

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical graph')


def test_flying_prohibition():
    check = combat_events.flying_prohibition
    assert check(BRUNA, DRUID) is True
    assert check(BRUNA, KODAMA) is False
    assert check(BRUNA, BRUNA) is False
    assert check(BRUNA, {'type_line': 'Creature'}) is None
    assert check(DRUID, DRUID) is False
    assert check(BRUNA, DRUID) is True


@pytest.mark.parametrize('position', [0, 1])
def test_saga_lore(chapters, position):
    holder = str(position)
    card: dict = dict(chapters.cards[position], keywords=[])
    sources = [
        (e, p)
        for e, p in intrinsic_operations(
            card, position, list(chapters.abilities), lines={1: card['oracle_text']}, complete=True
        )
        if p.event == 'counter-placed'
    ]
    assert len(sources) == 2
    for edge, port in sources:
        assert edge.counter_kind == 'lore' and edge.quantity == 1 and not edge.trigger

        def check(edge=edge, port=port, **changes):
            facts = {
                'object': holder,
                'source': holder,
                'actor': 'you',
                'object_controller': 'you',
                'counter_kind': 'lore',
                'amount': 1,
            }
            if edge.branch == 'counter-placed':
                facts.update(destination='battlefield')
            else:
                facts.update(own_main_phase=True, priority=False)
            return Observation(port.event, facts | changes, {holder: chapters.cards[position]}).check(
                port, holder=holder, producer=True
            )

        assert check() is True
        assert check(object='other') is False
        assert check(actor='opponent') is False
        assert check(object_controller='opponent') is False
        assert check(counter_kind='charge') is False
        assert check(amount=2) is False
        assert check(actor=None) is None
        if edge.branch == 'counter-placed':
            assert check(destination='graveyard') is False
        else:
            assert check(own_main_phase=False) is False
            assert check(own_main_phase=None) is None
        assert check() is True


def test_precombat_and_retirement_bind_the_same_saga(chapters):
    from pipeline.transforms.strategy import chapter_grants
    from pipeline.transforms.strategy.ability_contract import Step

    def check(event, **window):
        facts = {
            'actor': 'you',
            'object': '0',
            'object_controller': 'you',
            'counter_kind': 'lore',
            'amount': 1,
            'counters': 2,
            'own_main_phase': True,
            'priority': False,
            'origin': 'battlefield',
        }
        return chapter_grants.bind_intrinsic(chapters, 0, Observation(event, facts, {'0': chapters.cards[0]}), **window)

    assert check('counter-placed', step=Step(step='precombat-main', player='you')) is True
    assert check('counter-placed', step=Step(step='postcombat-main', player='you')) is False
    assert check('counter-placed', step=Step(step='precombat-main', player='opponent')) is False
    assert check('counter-placed') is None
    sacrifice = 'permanent-sacrificed'
    assert check(sacrifice, outstanding=()) is True
    own, other = [next(e for e in chapters.abilities if e.position == p and e.trigger) for p in (0, 1)]
    assert check(sacrifice, outstanding=(own,)) is False
    assert check(sacrifice, outstanding=(other,)) is True
    assert check(sacrifice) is None
    assert check(sacrifice, outstanding=()) is True


def test_independent_saga_sources(chapters):
    """A missing keyword list cannot establish ordinary entry. An omitted chapter cannot set a final number."""
    card = dict(chapters.cards[0], keywords=[])

    def native(body, *, edges=chapters.abilities, complete=True):
        return [
            edge.branch
            for edge, _ in intrinsic_operations(body, 0, list(edges), lines={1: body['oracle_text']}, complete=complete)
        ]

    ordinary = ['counter-placed', 'precombat-main', 'permanent-sacrificed']
    assert native(card) == ordinary
    assert native(dict(card, keywords=['Read Ahead'])) == ordinary[1:]
    assert native(dict(card, keywords=None)) == ordinary[1:]
    assert native(card, edges=()) == ordinary[:1]
    assert native(card, complete=False) == ordinary[:2]
    assert native(dict(card, type_line='Enchantment')) == []
    assert native(card) == ordinary


def saga_graph(omitted: bool = False):
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.ability_migration import migrate_costs
    from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY
    from pipeline.transforms.strategy.tests.test_chapter_and_face import chapter
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_entry_bindings import issue
    from pipeline.transforms.strategy.tests.test_wc_saga_evidence import search_chapter

    card, issuer, use, _ = chapter()
    archive, search = search_chapter()
    card.update(oracle_text=card['oracle_text'] + '\n' + archive['oracle_text'], keywords=[])
    search['line'] = 2
    raw = dict(EMPTY, abilities=[issuer, use] if omitted else [issuer, use, search], ignored=[2] if omitted else [])
    return deck((card, Extraction.model_validate(issue(migrate_costs(raw)))))


def test_ignored_chapter_cannot_lower_final_number():
    for omitted in (False, True, False):
        graph = saga_graph(omitted)
        assert not graph.gaps
        sources = {a.branch for a, _ in graph.native}
        assert {'counter-placed', 'precombat-main'} <= sources
        assert ('permanent-sacrificed' in sources) is not omitted


def test_saga_proposals_keep_native_cause_controller_and_holder():
    from dataclasses import replace

    from pipeline.transforms.strategy.ability_contract import Step
    from pipeline.transforms.strategy.chapter_grants import bind_intrinsic

    chapters = saga_graph()
    cards = {'0': chapters.cards[0]}
    facts = {
        'actor': 'you',
        'object': '0',
        'source': '0',
        'object_controller': 'you',
        'counter_kind': 'lore',
        'amount': 1,
    }
    entry = Observation('permanent-enters-battlefield', dict(facts, origin='stack'), cards)
    placement = Observation('counter-placed', dict(facts, origin='stack', destination='battlefield'), cards)
    main = Observation('counter-placed', dict(facts, own_main_phase=True, priority=False), cards)
    sacrifice = Observation('permanent-sacrificed', dict(facts, origin='battlefield', counters=3), cards)
    step = Step(step='precombat-main', player='you')
    other = chapters.abilities[-1]
    for event, check in (
        (entry, lambda e: bind_intrinsic(chapters, 0, placement, entry=e)),
        (placement, lambda e: bind_intrinsic(chapters, 0, e, entry=entry)),
        (main, lambda e: bind_intrinsic(chapters, 0, e, step=step)),
        (sacrifice, lambda e: bind_intrinsic(chapters, 0, e, outstanding=())),
    ):
        assert check(event) is True
        for change in ({'object_controller': 'opponent'}, {'source_controller': 'opponent'}, {'origin': 'graveyard'}):
            assert check(replace(event, facts=event.facts | change)) is False
        assert check(replace(event, producer_key=other.key)) is False
        assert check(replace(event, action=other.source_id)) is False
        assert check(replace(event, cause=other.source_id)) is False
        assert check(replace(event, objects={'0': dict(cards['0'], oracle_id='other')})) is False
        assert check(replace(event, objects={'0': dict(cards['0'], zone='graveyard')})) is False
        assert check(replace(event, facts=dict(event.facts, actor=None))) is None
        assert check(event) is True
