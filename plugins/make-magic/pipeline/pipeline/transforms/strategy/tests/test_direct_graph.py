"""Build from a provider response with the instruction reader unavailable."""

import pytest

from pipeline.transforms.strategy import ability_compiler, instructions
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.card_rules import Branch
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, inspect_card
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.tests.test_ability_compiler import live_reply
from pipeline.transforms.strategy.tests.test_trigger_links import (
    BODY,
    RELIC,
    activation,
    packet,
    reaction,
    record,
)


def disable_reader(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Direct construction entered the instruction reader')

    for attr in ('raw', 'extraction'):
        monkeypatch.setattr(CardRecord, attr, property(forbidden))
    for module, attr in (
        (ability_compiler, 'resolve_card'),
        (ability_compiler, 'derive_events'),
        (instructions, 'derive_events'),
        (ability_compiler.ResolvedCard, 'compile'),
    ):
        monkeypatch.setattr(module, attr, forbidden)
    for cls in (instructions.Action, instructions.Instruction, Branch):
        for method in ('__init__', 'model_construct', 'model_validate'):
            monkeypatch.setattr(cls, method, forbidden)


def test_direct_author_to_graph_cold_warm_and_reader_replay(monkeypatch, tmp_path):
    events = set(load_assets().events)
    from pipeline.transforms.strategy.ability_contract import Extraction

    original = Extraction.model_validate_json(live_reply(packet(activation(), reaction())))
    source = original

    class Author:
        calls = 0

        def generate(self, prompt, *, schema):
            self.calls += 1
            return live_reply(source)

    author = Author()

    def load(*, force=False):
        return materialize_card_edges([RELIC, BODY], backend=author, model_id='test', store_dir=tmp_path, force=force)

    with monkeypatch.context() as patch:
        patch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
        disable_reader(patch)
        for records in (load(), load()):
            graph = compile_graph([RELIC, BODY], records, events)
            assert not graph.gaps
            (exile,) = graph.select(Selector(0, 'card-exiled'))
            (counter,) = graph.select(Selector(0, 'counter-placed'))
            assert counter.declaration == source.abilities[1]
            assert graph.dependency_roles(counter)['trigger'] == (exile,)
            assert any(p.source == exile and p.target == counter for p in graph.traverse().paths)
        source = packet(reaction())
        with pytest.raises(ValueError, match='Incomplete evidence'):
            load(force=True)
        assert load()[RELIC['oracle_id']].packet == original
    monkeypatch.delenv('MAKE_MAGIC_GRAPH_BUILDER', raising=False)
    assert compile_graph([RELIC, BODY], load(), events).traverse().paths
    assert author.calls == 2


def test_direct_isolates_payment_and_selection(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    for docs, count in (
        (packet(activation(), reaction()), 1),
        (packet(reaction()), 0),
        (packet(activation(name=None), reaction()), 0),
    ):
        graph = inspect_card(RELIC, record(RELIC, docs), set(load_assets().events))
        assert len(graph.select(Selector(0, 'counter-placed'))) == count
        assert bool(graph.gaps) == (count == 0)


def test_config_rejects_unrecognized_builder(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'driect')
    with pytest.raises(ValueError, match='MAKE_MAGIC_GRAPH_BUILDER'):
        compile_graph([], {}, set())


def test_direct_excludes_archived_instruction_packets(monkeypatch):
    from pipeline.transforms.strategy.instructions import Instructions

    original = record(RELIC, packet(activation(), reaction()))
    saved = original.model_copy(update={'packet': Instructions(instructions=[], unsupported=[1])})
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    with pytest.raises(ValueError, match='structured declaration'):
        inspect_card(RELIC, saved, set(load_assets().events))


def test_reviewed_absence_uses_final_ability_and_its_own_gap(monkeypatch):
    from pipeline.transforms.strategy.target_verification import verify_target
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, watcher
    from pipeline.transforms.strategy.tests.test_target_verification import SWEEP

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    source = card('Sweep', 'Sorcery', "This spell can't be countered.\nDestroy all creatures.")
    hero, observes = watcher('became-target', subject='self')
    destruction = dict(
        RESULT, event='permanent-destroyed', subject=dict(OBJ, fragment='t:creature', zone='battlefield')
    )

    def verdict(line):
        answer = packet(
            dict(SPELL, line=2, effects=[destruction]), unsupported=[{'line': line, 'reason': 'unverified'}]
        )
        docs = {source['oracle_id']: record(source, answer), hero['oracle_id']: record(hero, observes)}
        graph = compile_graph([source, hero], docs, set(load_assets().events)).traverse()
        return verify_target(graph, docs, (0, 2), (1, 1), expected=False, closed=SWEEP)

    assert verdict(1) == 'absence'
    assert verdict(2) == 'unknown'


def test_switch_reuses_the_declaration_without_reusing_the_other_builders_edges(monkeypatch, tmp_path):
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, TRIGGER, card, ref, trigger

    source = card(
        'Return',
        'Creature',
        "Whenever a creature you control becomes blocked, you may return it to its owner's hand.",
    )
    event = trigger('creature-becomes-blocked', fragment='t:creature')
    effect = dict(RESULT, event='permanent-returned', subject=ref('trigger', 'subject'))
    doc = packet(dict(TRIGGER, triggers=[event], effects=[effect]))

    class Author:
        calls = 0

        def generate(self, prompt, *, schema):
            self.calls += 1
            return live_reply(doc)

    author = Author()
    observed = {}
    for builder in ('reader', 'direct', 'reader', 'direct'):
        with monkeypatch.context() as patch:
            patch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
            if builder == 'direct':
                disable_reader(patch)
            records = materialize_card_edges([source], backend=author, model_id='offline', store_dir=tmp_path)
            snapshot = compile_graph([source], records, set(load_assets().events))
            assert snapshot.select(Selector(0, 'permanent-returned'))
            leaves = snapshot.select(Selector(0, 'permanent-leaves-battlefield'))
            if builder == 'direct':
                assert leaves
            assert observed.setdefault(builder, leaves) == leaves
            assert author.calls == 1


def test_forced_refresh_cannot_silently_replace_a_trigger_on_the_same_source(monkeypatch, tmp_path):
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, trigger

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    source = card('Scout', 'Creature', 'Whenever this creature attacks, draw a card.')

    def answer(event):
        return packet(dict(TRIGGER, triggers=[trigger(event, subject='self')], effects=[DRAW]))

    class Author:
        def generate(self, prompt, *, schema):
            return reply.model_dump_json(by_alias=True)

    def refresh(force=True):
        return materialize_card_edges([source], backend=Author(), model_id='test', store_dir=tmp_path, force=force)[
            'Scout'
        ]

    reply = answer('creature-attacks')
    before = refresh(False)
    assert refresh() == before
    reply = answer('creature-becomes-blocked')
    with pytest.raises(ValueError, match='trigger'):
        refresh()
    assert refresh(False) == before
    source['oracle_text'] = 'Whenever this creature becomes tapped, draw a card.'
    reply = answer('became-tapped')
    assert refresh().packet == reply
