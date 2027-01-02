"""CR 702.9b. A proposed blocker can be barred by flying independently of other rules."""

from dataclasses import replace

from pipeline.transforms.strategy.tests.test_wc_flying_block import BRUNA, DRUID, GISELA, KODAMA, PAIR, proposed


def test_flying_restriction_needs_effective_attacker_and_blocker():
    pair = proposed(BRUNA, DRUID)
    assert pair.flying_restriction() is True
    assert pair.check(PAIR, holder=None) is False
    assert proposed(BRUNA, GISELA).flying_restriction() is False
    assert proposed(BRUNA, KODAMA).flying_restriction() is False
    assert proposed(KODAMA, DRUID).flying_restriction() is False
    assert proposed(DRUID, BRUNA).flying_restriction() is False
    assert replace(pair, completed=True).flying_restriction() is None
    assert replace(pair, event='creature-attacks').flying_restriction() is None
    assert replace(pair, facts=dict(pair.facts, second=None)).flying_restriction() is None
    assert replace(pair, facts=dict(pair.facts, attacker='other')).flying_restriction() is None
    del pair.objects['b']['keywords']
    assert pair.flying_restriction() is None
    assert pair.check(PAIR, holder=None) is None
