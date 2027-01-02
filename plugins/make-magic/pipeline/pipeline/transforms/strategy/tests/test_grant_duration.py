"""A keyword grant's lifetime qualifies that result independently of issuing or using it."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import HASTE, RESULT, TRIGGER, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_price import STATIC
from pipeline.transforms.strategy.tests.test_restrictions import END, MANA
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_fabricate_quantity import issuer
from pipeline.transforms.strategy.tests.test_wc_predicate_equivalence import LOSSES, PRINTED


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def combat(**changes):
    """Pair an immediate untap with a temporary keyword under one intervening condition."""
    text = (
        f'At the beginning of combat on your turn, {LOSSES}, untap target creature. It gains haste until end of turn.'
    )
    rule = {'kind': 'players-lost', 'clause': LOSSES, 'condition': PRINTED}
    action = dict(
        TRIGGER,
        conditions=[LOSSES],
        requires=[rule],
        triggers=[{'step': 'beginning-of-combat', 'player': 'you'}],
        targets=[named(targeting=True)],
        effects=[dict(RESULT, event='untap', subject=ref('chosen')), dict(HASTE, subject=ref('chosen'), **changes)],
    )
    return deck((card('Combat', 'Enchantment', text), declaration(action)), (card('Runner', 'Creature'), packet()))


def test_cleanup_limits_haste_without_changing_the_trigger_or_untap():
    graph = combat()
    assert not graph.gaps
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (untap,) = graph.select(Selector(0, 'untap'))
    issue = RestrictionFacts(grant.source_id, grant.object_id, lost_at_trigger=2, lost_at_resolution=2)
    assert graph.check_restrictions(grant, issue).possible is True
    for cleanup, expected in [(False, True), (True, False), (None, None), (0, None), (False, True)]:
        facts = replace(issue, cleanup_reached=cleanup, source_remained=False)
        check = graph.check_restrictions(grant, facts)
        assert check.at_trigger is True and check.possible is expected
        assert graph.check_restrictions(untap, facts).possible is True
    unknown = replace(issue, cleanup_reached=None)
    assert graph.check_restrictions(grant, replace(unknown, lost_at_resolution=1)).possible is False
    expired = replace(issue, lost_at_trigger=None, cleanup_reached=True)
    assert graph.check_restrictions(grant, expired).possible is False


def test_unverified_duration_cannot_replace_the_typed_grant_lifetime():
    graph = combat(requires=[END])
    assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
    assert graph.select(Selector(0, 'untap'))


def test_continuous_grant_checks_the_issuer_without_revoking_an_entry_trigger():
    graph = deck(issuer('Guide', 1), (card('Maker', 'Creature'), packet()))
    assert not graph.gaps
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    (placed,) = graph.select(Selector(1, 'counter-placed', grant=grant.key))
    facts = RestrictionFacts(grant.source_id, grant.object_id, cleanup_reached=True)
    for remained, expected in [(True, True), (False, False), (None, None), (1, None), (True, True)]:
        check = graph.check_restrictions(grant, replace(facts, source_remained=remained))
        assert check.possible is expected and check.at_trigger is None
    present = replace(facts, source_remained=True)
    assert graph.check_restrictions(grant, replace(present, holder=placed.object_id)).possible is False
    with pytest.raises(ValueError, match='another ability'):
        graph.check_restrictions(grant, replace(present, source=placed.source_id))
    for field, zone in [('zone_at_trigger', 'hand'), ('zone_at_resolution', 'graveyard')]:
        assert graph.check_restrictions(grant, replace(present, **{field: zone})).possible is False
    pending = RestrictionFacts(placed.source_id, placed.object_id, source_remained=False)
    assert graph.check_restrictions(placed, pending).possible is True


def test_continuous_self_grant_keeps_the_mana_threshold_and_checks_supplied_source_evidence():
    rule = {'kind': 'unspent-mana', 'condition': 'event.unspent_mana >= 4', 'clause': MANA}
    result = dict(HASTE, subject=ref('self'), until='while-source-applies', conditions=[MANA])
    source = card('Runner', 'Creature', f'Runner has haste {MANA}.')
    graph = deck((source, declaration(dict(STATIC, effects=[result], requires=[rule]))))
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    pool = RestrictionFacts(grant.source_id, grant.object_id, controller='p', pool_owner='p', unspent=('R',) * 4)
    assert graph.check_restrictions(grant, pool).possible is True
    assert graph.check_restrictions(grant, replace(pool, source_remained=False)).possible is False
    assert graph.check_restrictions(grant, replace(pool, source_remained=None)).possible is None
    assert graph.check_restrictions(grant, replace(pool, zone_at_resolution='hand')).possible is False
    assert graph.check_restrictions(grant, replace(pool, zone_at_resolution='battlefield')).possible is True
    short = replace(pool, unspent=('R',) * 3, source_remained=True)
    assert graph.check_restrictions(grant, short).possible is False
