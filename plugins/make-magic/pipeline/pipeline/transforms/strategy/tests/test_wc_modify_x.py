"""A resolved cast trigger modifies one spell's X, independent of its price."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.provision_x import Resolution, apply
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

RULE = {'kind': 'multiply-x', 'clause': 'double the value of X', 'scope': 'spell-mana-cost', 'factor': 2}
TEXT = 'Whenever you cast a permanent spell with a mana cost that contains {X}, double the value of X.'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def multiplier(name='Unbound Flourishing', *, rule=RULE, heard=None, text=TEXT):
    heard = heard or trigger('spell-cast', fragment='is:permanent')
    declaration = dict(TRIGGER, triggers=[heard], effects=[dict(RESULT, provision=rule)])
    return card(name, 'Enchantment', text, mana_cost='{2}{G}'), packet(declaration)


def spells(*extra):
    return deck(
        multiplier(),
        (card('Stonecoil Serpent', 'Artifact Creature — Snake', mana_cost='{X}'), packet()),
        (card('Walking Ballista', 'Artifact Creature — Construct', mana_cost='{X}{X}'), packet()),
        (card('Whir of Invention', 'Instant', mana_cost='{X}{U}{U}{U}'), packet()),
        (card('Fixed cost', 'Creature', mana_cost='{3}'), packet()),
        *extra,
    )


def native(graph, position):
    (cast,) = (e for e, port in graph.native if e.position == position and port.event == 'spell-cast')
    return cast


@pytest.mark.parametrize('position', [1, 2])
def test_resolving_one_trigger_scales_the_choice_once_per_spell(position):
    graph = spells()
    assert not graph.gaps
    (bound,) = graph.provisions
    assert bound.belongs_to(graph)
    assert bound.edge.trigger and bound.edge.trigger.event == 'spell-cast'

    cast = native(graph, position)
    proof = Resolution(bound, cast, 'a', 'you')

    def resolve(resolved, choice: int | None = 3):
        return apply(graph, cast, identity='a', actor='you', chosen_x=choice, resolved=resolved)

    assert resolve(()) == (3, ())
    assert resolve((proof,)) == (6, (bound,))
    assert resolve((proof,), 0) == (0, (bound,))
    assert resolve((proof,), None)[0] is None
    assert resolve(None) == (None, ())
    assert resolve((replace(proof, identity=None),)) == (None, ())
    assert resolve((replace(proof, actor=None),)) == (None, ())
    for invalid in (True, -1):
        with pytest.raises(ValueError):
            resolve((proof,), invalid)
    for decoy in (
        replace(proof, identity='b'),
        replace(proof, identity='b', actor=None),
        replace(proof, cast=native(graph, 3 - position)),
        replace(proof, actor='opponent'),
        replace(proof, actor='opponent', identity=None),
    ):
        assert resolve((decoy,)) == (3, ())
    assert resolve((proof,)) == (6, (bound,))


def test_only_the_cast_faces_printed_x_and_the_trigger_selector_qualify():
    graph = spells(
        multiplier(
            'Narrow',
            heard=trigger('spell-cast', fragment='t:artifact c:r'),
            text=TEXT.replace('a permanent', 'a red artifact'),
        )
    )
    assert not graph.gaps
    broad, narrow = graph.provisions

    def resolve(position, bound, actor='you'):
        cast = native(graph, position)
        proof = Resolution(bound, cast, 'a', actor)
        return apply(graph, cast, identity='a', actor=actor, chosen_x=3, resolved=(proof,))

    assert resolve(3, broad) == (3, ())
    assert resolve(4, broad) == (None, ())
    assert resolve(1, narrow) == (None, ())
    assert resolve(1, broad, 'opponent') == (3, ())
    assert resolve(1, broad) == (6, (broad,))


def test_distinct_sources_stack_but_a_duplicate_or_unbound_rule_cannot_supply_x():
    triple = dict(RULE, factor=3, clause='triple the value of X')
    graph = spells(multiplier('Another source', rule=triple, text=TEXT.replace('double', 'triple')))
    first, second = graph.provisions
    cast = native(graph, 1)

    def resolve(*proofs):
        return apply(graph, cast, identity='a', actor='you', chosen_x=3, resolved=proofs)

    one = Resolution(first, cast, 'a', 'you')
    two = replace(one, bound=second)
    assert resolve(one, two) == (18, (first, second))
    assert resolve(two) == (9, (second,))
    for decoy in (
        replace(one, bound=graph.provisions[0]),
        replace(one, bound=spells().provisions[0]),
        replace(one, bound=replace(second, position=first.position)),
        replace(one, bound=replace(first, rule=second.rule)),
        replace(one, cast=replace(cast)),
    ):
        with pytest.raises(ValueError):
            resolve(one, decoy)
    assert resolve(one, two) == (18, (first, second))


@pytest.mark.parametrize('change', [{'factor': True}, {'factor': 1}, {'scope': 'activation'}, {'effective_x': 6}])
def test_schema_rejects_untyped_multipliers_and_precomputed_results(change):
    with pytest.raises(ValidationError):
        multiplier(rule=RULE | change)


def test_wrong_owner_or_listener_and_uncited_rule_never_enter_the_graph():
    for pair in (
        (card('Cast', 'Sorcery', TEXT), packet(dict(SPELL, effects=[dict(RESULT, provision=RULE)]))),
        multiplier(heard=trigger('spell-copied')),
        multiplier(rule=dict(RULE, clause='an unrelated result')),
    ):
        graph = deck(pair)
        assert graph.gaps and not graph.provisions


@pytest.mark.parametrize(('position', 'spent'), [(1, 3), (2, 6)])
def test_only_the_resolved_action_can_use_the_larger_mana_value_ceiling(position, spent):
    from pipeline.transforms.strategy.cel_program import compile_condition
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    graph = spells()
    (bound,) = graph.provisions
    cast = native(graph, position)
    payment = CastPaymentTotal('a', cast.object_id, 'you', spent)
    proof = Resolution(bound, cast, 'a', 'you')
    ceiling = compile_condition('candidate.resolution.mana_value <= action.effective_x')
    from pipeline.transforms.strategy.action_values import action_values

    def check(resolved, expected, sources):
        use = action_values(graph, cast, identity='a', actor='you', chosen_x=3, payment=payment, resolved=resolved)
        assert use.chosen_x == 3 and use.payment == payment
        assert use.effective_x == expected and use.modifiers == sources
        return ceiling.evaluate(use.context(object_id='candidate', resolution={'candidate': {'cmc': 5}}))

    assert check(None, None, ()) is None
    assert check((), 3, ()) is False
    assert check((proof,), 6, (bound,)) is True
    assert check((replace(proof, identity='b'),), 3, ()) is False
    assert check((proof,), 6, (bound,)) is True


def test_the_author_example_admits_a_real_trigger():
    from pipeline.transforms.strategy.provision_x import Rule

    (example,) = Rule.model_json_schema().get('examples', [])
    graph = deck(multiplier(rule=example))
    assert not graph.gaps
    (bound,) = graph.provisions
    assert bound.rule == Rule.model_validate(example)
