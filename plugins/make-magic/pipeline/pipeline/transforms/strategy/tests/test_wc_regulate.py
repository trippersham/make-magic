"""A price and its consequences share one restriction on their owning operation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import TurnUses
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_restrictions import LIMIT, TIMING, activation, facts

TEXT = 'Activate only once each turn.'
CAP = {'kind': 'activation-limit', 'clause': TEXT, 'maximum': 1, 'reset': 'turn'}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('timed', [False, True])
def test_one_use_per_source_includes_payment_and_effect(timed):
    graph = activation(CAP, *([LIMIT] if timed else []), text=(TIMING + ' ' if timed else '') + TEXT)
    assert not graph.gaps
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (paid,) = graph.payments
    (policy,) = [r for r in graph.regulations if r.rule.kind == 'activation-limit']
    assert policy.edge.source_id == draw.source_id == paid.source_id
    assert all(len(graph.regulations_on(edge)) == 1 for edge in [draw, paid])
    for edge in [draw, paid]:
        before = facts(edge, turn='window', priority='p', main_phase=True, turn_player='p', empty_stack=True)
        assert graph.check_restrictions(edge, before).possible is None
        usage = TurnUses(edge.source_id, 'window', 0)
        valid = replace(before, uses=usage)
        assert graph.check_restrictions(edge, valid).possible is True
        assert graph.check_restrictions(edge, replace(valid, uses=replace(usage, count=1))).possible is False
        assert graph.check_restrictions(edge, replace(valid, uses=replace(usage, turn='other'))).possible is False
        assert graph.check_restrictions(edge, replace(valid, holder='another')).possible is False
        assert graph.check_restrictions(edge, replace(valid, empty_stack=False)).possible is (not timed)
        assert graph.check_restrictions(edge, valid).possible is True
    with pytest.raises(ValueError):
        activation(CAP, text=TEXT).regulations_on(draw)


def test_uncited_maximum_is_withheld_but_omission_requires_source_fidelity_review():
    graph = activation(dict(CAP, clause='Another unrelated source.'), text=TEXT)
    assert graph.gaps and not graph.payments
    missing = activation(text=TEXT)
    assert not missing.gaps and not missing.regulations
    assert len(missing.select(Selector(0, 'draw-a-card'))) == 1


def test_repeated_proof_is_not_another_activation_or_cast():
    from pipeline.transforms.strategy.regulations import compatible_uses
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, source

    graph = deck(grant('A'))
    (route,) = graph.regulations
    action = cast()
    one = route.bind(graph, action, source(route))
    again = route.bind(graph, action, source(route))
    assert compatible_uses(graph, [one, again]) is True
    assert compatible_uses(graph, [one, route.bind(graph, cast(), source(route))]) is False


def test_scope_excludes_foreign_activation_and_keeps_unknown_window():
    from pipeline.transforms.strategy.regulations import Activate, Source

    graph = activation(CAP, text=TEXT)
    (cap,) = graph.regulations
    ident = cap.edge.source_id
    a = Activate(kind='activate', actor='payer', subject=cap.edge.object_id, ability=ident, mana_ability=False)
    assert graph.regulations_for(a) == (cap,)
    assert not graph.regulations_for(a.model_copy(update={'ability': ident._replace(line=ident.line + 1)}))
    source = Source(holder=cap.edge.object_id, controller='payer', active=None)
    assert cap.bind(graph, a, source).applicable is None
    with pytest.raises(ValueError):
        cap.bind(graph, a.model_copy(update={'subject': 'another'}), source)
    with pytest.raises(ValueError):
        cap.bind(graph, a, source).permits(prior=-1)


def test_cap_survives_a_cold_and_warm_read(tmp_path):
    from pipeline.transforms.strategy import card_extraction
    from pipeline.transforms.strategy.conditional_edges import compile_graph
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, card, live_reply, packet
    from pipeline.transforms.strategy.tests.test_wc_validation import Replies
    from pipeline.transforms.strategy.token_rules import Cost

    c = card('Bell', 'Artifact', '{T}: Draw a card. ' + TEXT)
    declaration = dict(
        ACT, cost=Cost(tap=True).model_dump(), moves_library=True, conditions=[], requires=[CAP], effects=[DRAW]
    )
    output = live_reply(packet(declaration))
    for provider in [Replies(output), None]:
        records = card_extraction.materialize_card_edges([c], backend=provider, model_id='offline', store_dir=tmp_path)
        graph = compile_graph([c], records, {'became-tapped', 'draw-a-card'})
        assert not graph.gaps
        (cap,) = graph.regulations
        assert cap.rule.clause == TEXT
        (paid,) = graph.payments
        assert graph.regulations_on(paid) == (cap,)


def test_all_new_terms_teach_their_authoritative_example_and_fields():
    from pipeline.transforms.strategy import provision_regulation, provision_x
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
    from pipeline.transforms.strategy.tests.test_ability_compiler import card

    prompt = ability_prompt(card_input(card('Clock', 'Artifact', '{T}: Draw a card. ' + TEXT)))
    for model in (
        provision_regulation.ActivationLimit,
        provision_regulation.CastRule,
        provision_regulation.ActivationRule,
        provision_x.Rule,
    ):
        schema = model.model_json_schema()
        for example in schema['examples']:
            assert model.model_validate(example).model_dump_json() in prompt
        for name in ('timing', 'eligibility'):
            if name in schema['properties']:
                assert schema['properties'][name]['description'] in prompt
    assert '{{' not in prompt
