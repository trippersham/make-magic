"""Resolution choices and special actions depend on a particular prior graph operation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import selected_face, target_responses
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import SPELL, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_directed_response import redirector
from pipeline.transforms.strategy.tests.test_face_down_entry import triggered
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_response_shapes import DIRECTED, SOURCE, responding


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_redirect_belongs_to_the_resolving_activation():
    """CR 608.2c-d. The opposing caster and the source's current controller are independent."""
    document = packet(responding(DIRECTED)) if CANONICAL else redirector()[1]
    bounce = card('Unsummon', 'Instant', "Return target creature to its owner's hand.")
    target_slot = named('body', targeting=True)
    move = effect(event='permanent-returned', subject=ref('body'))
    cast = spell([target_slot], move) if CANONICAL else dict(SPELL, targets=[target_slot], effects=[move])
    graph = deck((SOURCE, document), (bounce, packet(cast)), (SOURCE, document))
    (original,) = graph.select(Selector(1, 'became-target'))
    (response,) = graph.select(Selector(0, 'became-target'))
    assert graph.traverse().response(response, original, target=2, replacement=0).possible is True
    target = Member('bounce', 'spell', 1, 'B', zone='stack')
    proof = ParticipantEvidence(response, {'selected': (target,)}, {}, 'A')
    facts = {
        'source': '0',
        'object': '0',
        'origin': 'battlefield',
        'actor': 'B',
        'redirected': True,
        'targeting_controller': 'B',
        'targeting_source': 'bounce',
        'activation_id': 'use',
        'stack_identity': 'use',
    }
    proposed = Observation(
        'became-target', facts, {'0': dict(SOURCE, controller='C')}, action=response.source_id, participants=proof
    )
    resolving = Member('use', 'ability', 0, 'A', zone='stack')
    assert graph.replace_pending(response, proposed, ()).permitted is True

    def ask(who: str | None = 'A', activation=resolving, change=proposed):
        return target_responses.redirect_choice(graph, response, change, resolving=activation, chooser=who)

    assert [ask(player) for player in ('A', 'B', 'C', None, 'A')] == [True, False, False, None, True]
    for wrong in ({'identity': 'other'}, {'kind': 'spell'}, {'zone': 'graveyard'}, {'position': 2}):
        assert ask(activation=replace(resolving, **wrong)) is False
    assert ask(activation=replace(resolving, controller=None)) is None
    assert ask('B', replace(resolving, controller='B')) is False
    assert ask(change=replace(proposed, participants=None)) is None
    assert ask(change=replace(proposed, facts=dict(facts, activation_id='other'))) is False
    assert ask(change=replace(proposed, facts=dict(facts, targeting_source='elsewhere'))) is False
    assert ask(activation=replace(resolving, facts={'ability_kind': 'triggered'})) is False
    assert ask(activation=replace(resolving, facts={'mana_ability': True})) is False
    assert ask(change=replace(proposed, facts=dict(facts, redirected=False))) is False
    assert ask() is True


def conceal(event, face):
    """Use the same top-card choice for manifest and cloak."""
    slot = library_slot(top=1)
    slot['eligible']['destination'] = 'battlefield'
    move = effect(event=event, subject=ref('selected'))
    if event == 'card-manifested':
        source = card('Soul Summons', 'Sorcery', 'Manifest the top card of your library.')
        action = spell([slot], move)
    else:
        source = card(
            'Cryptic Coat',
            'Artifact — Equipment',
            'When this Equipment enters, cloak the top card of your library, then attach this Equipment to it.',
        )
        action = triggered(trigger('permanent-enters-battlefield', subject='self'), move)
        action['participants'] = [slot]
    if not CANONICAL:
        template = SPELL if event == 'card-manifested' else dict(TRIGGER, triggers=action['triggers'])
        action = dict(template, moves_library=True, targets=[slot], effects=[move])
    graph = deck((source, packet(action)), (face, packet()), (face, packet()))
    (producer,) = graph.select(Selector(0, event))
    top = Member('chosen', 'object', 1, owner='you', zone='library', token=False, facts={'library_rank': 1})
    proof = ParticipantEvidence(producer, {'selected': (top,)}, {}, 'you')
    data = {
        'object': 'chosen',
        'actor': 'you',
        'object_owner': 'you',
        'origin': 'library',
        'destination': 'battlefield',
        'token': False,
        'cast': False,
        'library_rank': 1,
    }
    pending = Observation(event, data, {'chosen': face}, action=producer.source_id, participants=proof)
    outcome = graph.replace_pending(producer, pending, ())
    assert outcome.observed and outcome.observed.event == event
    current = replace(top, controller='A', zone='battlefield', facts={'face_up': False})
    return graph, outcome, current


def turn(graph, outcome, current, **changes):
    proposal: dict = {
        'actor': 'A',
        'priority': True,
        'shown_to_all': 'chosen',
        'units': ('C', 'G'),
        'uses_stack': False,
        'remained_face_down': True,
    }
    return selected_face.can_turn_face_up(graph, outcome, current, **(proposal | changes))


@pytest.mark.parametrize('event', ['card-manifested', 'card-cloaked'])
def test_only_the_current_controller_can_show_and_pay_for_the_same_permanent(event):
    face = card('Grizzly Bears', 'Creature — Bear', mana_cost='{1}{G}')
    graph, outcome, current = conceal(event, face)
    assert turn(graph, outcome, current) is True
    for change in (
        {'actor': 'B'},
        {'priority': False},
        {'uses_stack': True},
        {'shown_to_all': 'other'},
        {'units': ('G', 'W')},
    ):
        assert turn(graph, outcome, current, **change) is False
    for change in (
        {'actor': None},
        {'priority': None},
        {'shown_to_all': None},
        {'units': None},
        {'units': ('C', None)},
    ):
        assert turn(graph, outcome, current, **change) is None
    for change in (
        {'position': 2},
        {'identity': 'other'},
        {'kind': 'spell'},
        {'facts': {'face_up': True}},
        {'zone': 'hand'},
    ):
        assert turn(graph, outcome, replace(current, **change)) is False
    for change in ({'controller': None}, {'facts': {}}, {'position': None}):
        assert turn(graph, outcome, replace(current, **change)) is None
    assert turn(graph, outcome, replace(current, token=True)) is False
    assert turn(graph, outcome, replace(current, controller='B'), actor='B') is True
    assert turn(graph, outcome, current) is True


@pytest.mark.parametrize(
    ('face', 'units', 'possible'),
    [
        (card('Rebuff the Wicked', 'Instant', mana_cost='{W}'), ('W',), False),
        (card('Dryad Arbor', 'Land Creature — Forest Dryad', mana_cost=''), (), False),
        (card('Ornithopter', 'Artifact Creature — Thopter', mana_cost='{0}'), (), True),
        (card('Grizzly Bears', 'Creature — Bear'), (), None),
    ],
)
def test_turn_up_cost_comes_from_the_card_under_the_face_down_permanent(face, units, possible):
    graph, outcome, current = conceal('card-manifested', face)
    assert turn(graph, outcome, current, units=units) is possible


def test_entry_supplies_the_underlying_printing_and_occurrence():
    face = card('Grizzly Bears', 'Creature — Bear', mana_cost='{1}{G}')
    graph, entry, current = conceal('card-manifested', face)
    assert entry.observed and entry.producer
    removed = replace(graph, abilities=tuple(a for a in graph.abilities if a is not entry.producer))
    assert turn(removed, entry, current) is None
    assert turn(graph, replace(entry, observed=replace(entry.observed, participants=None)), current) is None
    for detail in (
        {'objects': {'chosen': card('Rebuff the Wicked', 'Instant', mana_cost='{W}')}},
        {'facts': dict(entry.observed.facts, destination='exile')},
        {'facts': dict(entry.observed.facts, object='other')},
        {'completed': False},
    ):
        crossed = replace(entry, observed=replace(entry.observed, **detail))
        assert turn(graph, crossed, current) is False
    other = replace(entry.proposed, facts=dict(entry.proposed.facts, object='other'))
    assert turn(graph, replace(entry, proposed=other), current) is False
    assert turn(graph, entry, current) is True


def test_turning_face_down_again_does_not_restore_the_manifest_permission():
    face = card('Grizzly Bears', 'Creature — Bear', mana_cost='{1}{G}')
    graph, entry, current = conceal('card-manifested', face)
    assert [turn(graph, entry, current, remained_face_down=stayed) for stayed in (True, False, None, True)] == [
        True,
        False,
        None,
        True,
    ]


def test_creator_chooses_between_distinct_eligible_static_token_multipliers():
    from pipeline.transforms.strategy import replacement_rules
    from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT
    from pipeline.transforms.strategy.tests.test_pending_replacement import static
    from pipeline.transforms.strategy.tests.test_wc_pending_contract import MULTIPLY, TOKEN_MATCH, document

    clause = (
        'If an effect would create one or more tokens under your control, '
        'it creates twice that many of those tokens instead.'
    )
    rule = document(static(clause, TOKEN_MATCH, MULTIPLY))
    goblin = dict(SPIRIT, type_line='Creature — Goblin', colors=['R'])
    creation = document(
        dict(SPELL, effects=[dict(MAKE, definition='goblin')]), tokens=[{'definition': 'goblin', 'token': goblin}]
    )
    graph = deck(
        (card('Dragon Fodder', 'Sorcery', 'Create two 1/1 red Goblin creature tokens.'), creation),
        (card('Anointed Procession', 'Enchantment', clause), rule),
        (card('Parallel Lives', 'Enchantment', clause), rule),
    )
    (maker,) = graph.select(Selector(0, 'token-created'))
    first, second = graph.modifiers
    holders = {m.object_id: {'zone': 'battlefield', 'controller': 'you'} for m in graph.modifiers}
    facts = {'actor': 'you', 'object': 'goblins', 'token': True, 'object_controller': 'you'}
    pending = Observation('token-created', facts, {'goblins': goblin, **holders})

    def check(chooser: str | None = 'you', proposal=pending, pair=(first, second)):
        return replacement_rules.token_creation_choice(graph, maker, proposal, *pair, chooser=chooser)

    for order in ((first, second), (second, first)):
        outcome = graph.replace_pending(maker, pending, order)
        assert outcome.observed and outcome.observed.facts['amount'] == 8
        assert outcome.applied == tuple(m.key for m in order)
        assert [check(who, pair=order) for who in ('you', 'opponent', None, 'you')] == [True, False, None, True]
        assert check(proposal=outcome.observed) is False
    assert check(pair=(first, first)) is False
    for controller, result in [('opponent', False), (None, None), ('you', True)]:
        objects = dict(pending.objects)
        objects[first.object_id] = dict(holders[first.object_id], controller=controller)
        assert check(proposal=replace(pending, objects=objects)) is result
    assert check(proposal=replace(pending, producer_key=second.key)) is False
    assert check(proposal=replace(pending, facts=dict(facts, object_controller=None))) is None
    assert check(proposal=replace(pending, facts=dict(facts, object_owner='opponent'))) is False
    for zone, result in [('graveyard', False), (None, None), ('battlefield', True)]:
        state = dict(pending.objects)
        state[second.object_id] = dict(holders[second.object_id], zone=zone)
        assert check(proposal=replace(pending, objects=state)) is result
    assert check() is True


@pytest.mark.parametrize('event', ['card-manifested', 'card-cloaked'])
def test_turn_up_restores_normal_values_on_the_same_permanent(event):
    face = dict(card('Grizzly Bears', 'Creature — Bear', mana_cost='{1}{G}', power='2', toughness='2'), cmc=2)
    graph, entry, permanent = conceal(event, face)
    current = replace(permanent, facts=dict(permanent.facts, tapped=True, counters={'charge': 1}))

    def ask(subject=current, **changes):
        proposal = {
            'actor': 'A',
            'priority': True,
            'uses_stack': False,
            'remained_face_down': True,
            'shown_to_all': 'chosen',
            'units': ('C', 'G'),
            'unmodified': True,
        }
        return selected_face.turned_face_up(graph, entry, subject, **(proposal | changes))

    after = ask()
    assert isinstance(after, Member)
    assert after.identity == current.identity and after.position == current.position
    assert after.facts == dict(current.facts, face_up=True)
    assert after.zone == current.zone == 'battlefield'
    assert after.resolution and after.resolution['name'] == 'Grizzly Bears'
    assert after.resolution['type_line'] == 'Creature — Bear'
    assert after.resolution['mana_cost'] == '{1}{G}'
    assert current.facts['face_up'] is False and current.resolution is None
    assert ask(unmodified=None) is None
    assert ask(unmodified=False) is None
    assert ask(replace(current, facts=dict(current.facts, copy=True))) is None
    assert ask(replace(current, facts=dict(current.facts, face_down=False))) is None
    revealed = ask(replace(current, facts=dict(current.facts, face_down=True)))
    assert revealed and revealed.facts['face_down'] is False and revealed.facts['face_up'] is True
    assert ask(uses_stack=True) is None
    assert ask(units=None) is None
    assert ask() == after
