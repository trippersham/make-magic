"""Keep independent adversarial declaration controls on the real offline graph."""

from dataclasses import replace

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, packet, ref
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_participant_assignments import A, built
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_typed_guards import operand, predicate


def test_if_possible_unknown_candidate_cannot_prove_empty(monkeypatch):
    graph, edge = built(monkeypatch, named(count={'kind': 'if-possible', 'amount': 1}))
    assert graph.participants(edge, {'chosen': ()}, pools={'chosen': CandidatePool((), complete=True)}).possible is True
    unknown = replace(A, position=None)
    assert (
        graph.participants(edge, {'chosen': ()}, pools={'chosen': CandidatePool((unknown,), complete=True)}).possible
        is None
    )


def test_earlier_participant_is_not_a_numeric_result_supplier(monkeypatch):
    first = named('first')
    second = named('second', count={'kind': 'exact', 'amount': {'from': 'result', 'property': 'first'}})
    doc = packet(dict(SPELL, targets=[first, second], effects=[dict(RESULT, event='untap', subject=ref('second'))]))
    raw = compile_abilities(
        doc, ['Choose a creature. Untap a number of creatures equal to that number.'], source_name='Choice'
    )
    assert raw.diagnostics, 'Compiler accepted a participant identity as a numeric result supplier'


def test_self_exclusion_uses_occurrence_identity_not_catalog_position(monkeypatch):
    chosen = named()
    chosen['distinct_from'] = ['self']
    graph, edge = built(monkeypatch, chosen)
    # No printed position is needed to prove an exact object identity inequality.
    # The empty fragment lets this probe isolate identity from missing catalog data.
    broad = named(eligible=dict(OBJ, zone='battlefield'))
    broad['distinct_from'] = ['self']
    graph, edge = built(monkeypatch, broad)
    same = Member(edge.object_id, 'object', zone='battlefield')
    other = Member('other-occurrence', 'object', zone='battlefield')
    assert graph.participants(edge, {'chosen': (same,)}).possible is False
    assert graph.participants(edge, {'chosen': (other,)}).possible is True


def test_explicit_actor_binds_typed_player_predicate(monkeypatch):
    rule = predicate(operand('candidate', 'controller'), 'eq', operand('actor', 'identity'))
    slot = named(eligible=dict(OBJ, zone='battlefield', fragment='t:creature', guards=[authored_guard(rule)]))
    graph, edge = built(monkeypatch, slot)
    assert graph.participants(edge, {'chosen': (A,)}, actor='p1').possible is True
    assert graph.participants(edge, {'chosen': (A,)}, actor='p2').possible is False


def test_result_uses_cannot_change_the_selected_alternative_kind(monkeypatch):
    # One mixed player/permanent identity. A role narrowed to object cannot reuse
    # the same string under a player assignment as if it were an object.
    slot = named(
        eligible={
            'one_of': {
                'player': {'kind': 'player', 'player': 'either', 'guards': []},
                'permanent': dict(OBJ, zone='battlefield', fragment='t:creature'),
            }
        }
    )
    effect = dict(RESULT, event='untap', subject=ref('chosen'))
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    effect = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('chosen'), amount=1)
    graph = deck(
        (
            card('Mixed', 'Instant', 'Mixed deals 1 damage to any target.'),
            packet(dict(SPELL, targets=[dict(slot, targeting=True)], effects=[effect])),
        ),
        (card('Body', 'Creature'), packet()),
    )
    assert not graph.gaps
    branches = graph.select(Selector(0, 'damage-dealt'))
    assert all(e.output is not None for e in branches)
    assert {e.output.subject for e in branches if e.output} == {'player', 'deck'}
    edge = next(e for e in branches if e.output and e.output.subject == 'deck')
    assert graph.participants(edge, {'chosen': (A,)}, uses={(0, 'recipient'): ('a',)}).possible is True
    assert (
        graph.participants(edge, {'chosen': (Member('p1', 'player'),)}, uses={(0, 'recipient'): ('p1',)}).possible
        is False
    )


def test_zero_participant_count_cannot_supply_a_graph_observation(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, watcher
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')

    def paths(amount):
        chosen = named(count={'kind': 'exact', 'amount': amount}, targeting=True)
        doc = packet(dict(SPELL, targets=[chosen], effects=[dict(RESULT, event='untap', subject=ref('chosen'))]))
        view = deck(
            (card('Choose', 'Instant', f'Untap {amount} target creatures.'), doc),
            (card('Body', 'Creature'), packet()),
            watcher('untap', actor='either'),
        )
        assert not view.gaps
        return [p for p in view.traverse().paths if p.source.position == 0 and p.event == 'untap']

    assert paths(1)
    assert not paths(0), 'Known zero selected participants supplied an untap observation'


def test_token_holder_self_exclusion_must_admit_its_maker(monkeypatch):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, MAKE, SPIRIT, card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.token_rules import Cost

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = '{T}: Untap another target creature.'
    chosen = named(targeting=True)
    chosen['distinct_from'] = ['self']
    inner = dict(
        ACT,
        cost=Cost(tap=True).model_dump(),
        targets=[chosen],
        effects=[dict(RESULT, event='untap', subject=ref('chosen'))],
    )
    token = dict(SPIRIT, lines=[text], abilities=[inner])
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    graph = deck((card('Maker', 'Creature', f'Create two Spirit creature tokens with "{text}"'), doc))
    assert not graph.gaps
    edge = next(e for e in graph.select(Selector(0, 'untap')) if e.holder)
    assert edge.object_id != '0'
    maker = Member('0', 'object', position=0, zone='battlefield')
    assert graph.participants(edge, {'chosen': (maker,)}).possible is True


def test_typed_source_characteristic_uses_token_holder_not_maker(monkeypatch):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, MAKE, SPIRIT, card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.token_rules import Cost

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = "{T}: Untap target creature with mana value less than or equal to this creature's power."
    rule = predicate(operand('candidate', 'mana_value', 'objects'), 'lte', operand('source', 'power', 'objects'))
    chosen = named(
        targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:creature', guards=[authored_guard(rule)])
    )
    inner = dict(
        ACT,
        cost=Cost(tap=True).model_dump(),
        targets=[chosen],
        effects=[dict(RESULT, event='untap', subject=ref('chosen'))],
    )
    token = dict(SPIRIT, lines=[text], abilities=[inner], power=1)
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    maker = dict(card('Maker', 'Creature', f'Create two Spirit creature tokens with "{text}"'), power='10')
    body = dict(card('Body', 'Creature'), cmc=2)
    graph = deck((maker, doc), (body, packet()))
    assert not graph.gaps
    edge = next(e for e in graph.select(Selector(0, 'untap')) if e.holder)
    selected = Member('body', 'object', position=1, zone='battlefield')
    assert graph.participants(edge, {'chosen': (selected,)}).possible is False


def test_predicate_source_cannot_be_rebound_to_an_unrelated_object(monkeypatch):
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    rule = predicate(operand('candidate', 'mana_value', 'objects'), 'lte', operand('source', 'power', 'objects'))
    slot = named(eligible=dict(OBJ, zone='battlefield', fragment='t:creature', guards=[authored_guard(rule)]))
    graph, edge = built(monkeypatch, slot)
    # This action holder has no power; another supplied object cannot supply it.
    context = PredicateContext({'source': 'unrelated'}, {'unrelated': {'power': '100'}})
    assert graph.participants(edge, {'chosen': (A,)}, context=context).possible is None


def test_selected_token_uses_its_own_domain_not_its_makers(monkeypatch):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, MAKE, SPIRIT, card
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.token_rules import Cost

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    text = '{T}: Untap target Dwarf.'
    chosen = named(targeting=True, eligible=dict(OBJ, zone='battlefield', fragment='t:dwarf'))
    inner = dict(
        ACT,
        cost=Cost(tap=True).model_dump(),
        targets=[chosen],
        effects=[dict(RESULT, event='untap', subject=ref('chosen'))],
    )
    first = dict(SPIRIT, lines=[text], abilities=[inner])
    second = dict(SPIRIT, type_line='Creature — Elf')
    doc = packet(
        dict(SPELL, effects=[MAKE, dict(MAKE, definition='elf', result_id='other')]),
        tokens=[{'definition': 'spirit', 'token': first}, {'definition': 'elf', 'token': second}],
    )
    graph = deck(
        (
            card(
                'Maker',
                'Creature — Dwarf',
                f'Create two Spirit creature tokens with "{text}". Create two Elf creature tokens.',
            ),
            doc,
        )
    )
    assert not graph.gaps
    edge = next(e for e in graph.select(Selector(0, 'untap')) if e.holder)
    other = next(holder for holder, data in graph._subjects.items() if 'Elf' in data.get('type_line', ''))
    selected = Member(f'token:{other}', 'object', position=0, zone='battlefield', token=True)
    assert graph.participants(edge, {'chosen': (selected,)}).possible is False
