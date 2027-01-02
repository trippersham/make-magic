"""Partial declarations still need every eligibility test on the path being proposed."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    MAKE,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    TRIGGER,
    archived_packet,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import record

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
MISSING = {
    'fragment': '',
    'slot': 'object',
    'snapshot': 'objects',
    'condition': None,
    'unavailable': 'Eligible subtype unresolved',
}
VOYAGER = card(
    'South Pole Voyager',
    'Creature — Human Scout Ally',
    'Whenever this creature or another Ally you control enters, you gain 1 life. '
    'If this is the second time this ability has resolved this turn, draw a card.',
)
ALLY = card('Wartime Protestors', 'Creature — Human Rebel Ally')
OTHER = card('Firebrand Archer', 'Creature — Human Archer')


def voyager(fragment, guards):
    gain = dict(RESULT, event='lifegain', quantity=1, subject=ref('you'), optional=False)
    own = trigger('permanent-enters-battlefield', subject='self')
    other = trigger('permanent-enters-battlefield', subject='other', fragment=fragment, guards=guards)
    return archived_packet(dict(TRIGGER, triggers=[own, other], effects=[gain]))


def issued(doc):
    wire = checked_document(doc.model_dump_json(by_alias=True).encode(), Extraction.model_json_schema())
    restored = Extraction.model_validate_json(wire)
    assert restored == doc
    return restored


def test_an_unresolved_alternative_keeps_the_other_trigger_and_issues_its_own_gap():
    reply = issued(voyager('', [MISSING]))
    data = card_input(VOYAGER)
    unit = compile_card(reply, data['lines'], data, 0)
    (diagnostic,) = [d for d in unit.diagnostics if d.code == 'unresolved-guard']
    assert diagnostic.pointer == '/abilities/0/triggers/1/match/guards/0'
    assert diagnostic.reason == MISSING['unavailable'] and unit.gaps == {1}
    saved = record(VOYAGER, reply)
    assert type(saved).model_validate_json(saved.model_dump_json(by_alias=True)).packet == reply
    graph = deck((VOYAGER, reply), (ALLY, packet()), (OTHER, packet()))
    assert graph.incomplete == (0,)
    for i, event in enumerate(
        ('creature-enters-battlefield', 'permanent-enters-battlefield', 'permanent-enters-battlefield')
    ):
        result = observe(graph, Selector(i, event), Selector(0, 'lifegain', trigger=event), participant=i)
        result.verify()
        assert result.status == ('unknown' if i else 'supported')
        assert bool(result.unresolved) == bool(i)
    assert 'unavailable' in ability_prompt(data)


def test_known_exclusion_still_wins_and_no_guard_still_means_unrestricted():
    for fragment, guards, want in [
        ('', [], [True, True]),
        ('t:ally', [], [True, False]),
        ('t:ally', [MISSING], [None, False]),
    ]:
        graph = deck((VOYAGER, voyager(fragment, guards)))
        (edge,) = graph.select(Selector(0, 'lifegain', trigger='permanent-enters-battlefield'))

        def eligible(candidate, edge=edge):
            assert edge.trigger
            hit = Observation(
                edge.trigger.event, {'actor': 'you', 'object': '1', 'source': '1', 'token': False}, {'1': candidate}
            )
            return hit.check(edge.trigger, holder=edge.object_id)

        assert [eligible(c) for c in (ALLY, OTHER)] == want


def test_unknown_target_qualification_reaches_derived_death_and_listener():
    spell = card('Putrefy', 'Instant', "Destroy target artifact or creature. It can't be regenerated.")
    land = card('Forest', 'Basic Land — Forest')
    witness = card(
        'Titania, Protector of Argoth',
        'Legendary Creature — Elemental',
        'Whenever a land you control is put into a graveyard from the battlefield, '
        'create a 5/3 green Elemental creature token.',
    )
    listener = archived_packet(
        dict(
            TRIGGER,
            triggers=[trigger('permanent-dies', fragment='t:land')],
            effects=[dict(MAKE, definition='elemental', quantity=1)],
        ),
        tokens=[
            {
                'definition': 'elemental',
                'token': dict(SPIRIT, type_line='Creature — Elemental', colors=['G'], power=5, toughness=3),
            }
        ],
    )
    for fragment, guards, possible in [('', [MISSING], None), ('(t:creature or t:artifact)', [MISSING], False)]:
        selection = named(
            targeting=True,
            eligible=dict(OBJ, fragment=fragment, guards=guards, zone='battlefield', controller='either'),
        )
        destroy = dict(RESULT, event='permanent-destroyed', subject=ref('chosen'))
        reply = issued(archived_packet(dict(SPELL, targets=[selection], effects=[destroy])))
        g = deck((spell, reply), (land, packet()), (witness, listener))
        (target,) = g.select(Selector(0, 'became-target'))
        case = Member('forest', 'object', 1, zone='battlefield', controller='you')
        assert g.participants(target, {'chosen': (case,)}, actor='you').possible is possible
        verdict = observe(g, Selector(0, 'permanent-dies'), Selector(2, 'token-created'), participant=1)
        assert verdict.status == 'unknown' and not verdict.witnesses
        assert bool(verdict.unresolved) == (possible is None)
        assert bool(verdict.excluded) == (possible is False)


def test_unavailable_guard_cannot_be_blank_or_hide_an_invalid_cel_condition():
    for bad in (dict(MISSING, unavailable=' '), dict(MISSING, condition='event.missing == true')):
        with pytest.raises(ValidationError):
            voyager('', [bad])


def test_same_line_refresh_cannot_silently_add_a_new_unresolved_restriction():
    from pipeline.transforms.strategy.extraction_repair import review_evidence

    gap = {'line': 1, 'reason': 'Draw on the second resolution remains unavailable'}

    def with_gap(d):
        return Extraction.model_validate(dict(d.model_dump(by_alias=True), unsupported=[gap]))

    before = with_gap(voyager('t:ally', []))
    after = with_gap(voyager('t:ally', [MISSING]))
    review = review_evidence(card_input(VOYAGER), before, after)
    assert not review.new_gaps and review.review_required
    (omission,) = review.new_author_omissions
    assert omission.reason == MISSING['unavailable']
    assert not review_evidence(card_input(VOYAGER), after, after).review_required


def test_prompt_demonstrates_an_executable_gap_without_discarding_the_operation():
    import json

    from pipeline.transforms.strategy.ability_participants import UnresolvedGuard

    prompt = ability_prompt(card_input(VOYAGER))
    (example,) = [
        json.loads(line) for line in prompt.splitlines() if line.startswith('{"fragment":') and '"unavailable"' in line
    ]
    assert UnresolvedGuard.model_validate(example).as_guard().check({}, {}) is None
    assert 'random discard' in prompt


def test_eligibility_uncertainty_is_separate_from_a_known_timing_rule():
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts

    source = card(
        'Hermit of the Natterknolls',
        'Creature — Human Werewolf',
        'Whenever an opponent casts a spell during your turn, draw a card.',
    )
    turn = dict(MISSING, condition='event.own_turn == true')

    def hermit(guards):
        from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW

        cast = trigger('spell-cast', actor='opponent', guards=guards)
        return archived_packet(dict(TRIGGER, triggers=[cast], effects=[DRAW]))

    with pytest.raises(ValidationError):
        hermit([turn])
    window = {k: v for k, v in turn.items() if k != 'unavailable'}
    g = deck((source, hermit([window, MISSING])))
    (edge,) = g.abilities
    assert g.check_restrictions(edge, RestrictionFacts(edge.source_id, edge.object_id, 'A', 'B')).at_trigger is False
    hit = Observation('spell-cast', {'actor': 'opponent', 'object': 'spell', 'own_turn': True}, {})
    assert edge.trigger
    assert hit.check(edge.trigger, holder=edge.object_id) is None


def test_payment_scope_survives_the_other_permanent_exclusion():
    from pipeline.transforms.strategy.tests.test_wc_offer_guards import SAC, offer

    graph = offer('activated', 'another creature', MISSING)
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert price.payment_id and price.payment_id == draw.payment_id
    objects = {'a': {'type_line': 'Creature'}, 'b': {'type_line': 'Land'}, '0': {'type_line': 'Creature'}}
    for obj, expected in [('a', None), ('b', False), ('0', False)]:
        facts = {'source': '0', 'actor': 'you', 'object': obj, 'object_controller': 'you', 'origin': 'battlefield'}
        payment = Observation(SAC, facts, objects, producer_key=price.key)
        effect = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
        paid = graph.replace_pending(draw, effect, [], payments=[payment])
        assert graph.bind_pending(price, payment)[0] is expected
        assert paid.permitted is expected and paid.observed is None


@pytest.mark.parametrize('where,expected', [('found', 'supported'), ('operation', 'unknown'), ('player', 'unknown')])
def test_a_search_can_succeed_without_a_find_but_still_needs_the_searchers_eligibility(where, expected):
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

    source = card(
        'Gamble',
        'Sorcery',
        'Search your library for a card, put that card into your hand, discard a card at random, then shuffle.',
    )
    found = dict(
        OBJ,
        zone='library',
        destination='hand',
        fragment='',
        token=False,
        snapshot='resolution',
        controller=None,
        guards=[],
    )
    search = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        found=found,
        maximum=1,
        optional=False,
        result_id='searched',
        guards=[],
    )
    scope = search['found'] if where == 'found' else search
    scope['guards'].append(dict(MISSING, slot='player' if where == 'player' else 'object'))
    graph = deck(
        (source, issued(packet(spell([], search)))), watcher('search-library', subject='player', destination=None)
    )
    (op,) = graph.select(Selector(0, 'search-library'))
    assert op.output
    facts = {'actor': 'you', 'object': 'L', 'origin': 'library', 'object_owner': 'you', 'token': False}
    proposed = Observation('search-library', facts, {}, resolution={'L': {'type_line': 'Basic Land — Forest'}})
    assert proposed.check(op.output, holder='0', producer=True) is None
    result = observe(graph, Selector(0, 'search-library'), Selector(1, 'draw-a-card'), participant='you')
    result.verify()
    assert result.status == expected
    assert len(result.witnesses) == int(expected == 'supported')


@pytest.mark.parametrize(
    'test,eligible,expected',
    [
        (None, True, 'supported'),
        (MISSING, None, 'unknown'),
        ('event.paid', None, 'unknown'),
        ('event.actor == "opponent"', False, 'incompatible'),
        ('event.actor == "you"', True, 'supported'),
    ],
)
def test_a_mana_supply_inherits_eligibility_from_the_original_player(test, eligible, expected):
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
    from pipeline.transforms.strategy.tests.test_wc_mana_quantity import ACTIVATE, BASE, TAP, effect

    source = card('Doubling Cube', 'Artifact', '{3}, {T}: Double the amount of each type of unspent mana you have.')
    # Perturb only the eligibility evidence. The printed result and payment are unchanged.
    guard = {'slot': 'player', 'fragment': '', 'snapshot': 'objects', 'condition': None}
    guards = (
        [] if test is None else [dict(guard, condition=test) if isinstance(test, str) else dict(test, slot='player')]
    )
    result = effect(event='mana-doubled', subject=ref('you'), guards=guards)
    action = dict(ACTIVATE, participants=[], cost=dict(BASE, mana='{3}', events=[TAP]), effects=[result])
    graph = deck((source, packet(action)), watcher('mana-produced'))
    (cube,) = graph.select(Selector(0, 'mana-doubled'))
    assert cube.output
    (alias,) = [p for e, p in graph.supplies if e is cube and p.event == 'mana-produced']
    for port, subject in ((cube.output, 'you'), (alias, '0')):
        proposal = Observation(port.event, {'actor': 'you', 'object': subject, 'source': '0'}, {})
        assert proposal.check(port, holder='0', producer=True) is eligible
    view = observe(graph, Selector(0, 'mana-produced'), Selector(1, 'draw-a-card'), participant=0)
    view.verify()
    assert view.status == expected
    assert len(view.witnesses) == int(eligible is True)


def test_unresolved_player_subset_preserves_the_independent_discard():
    source = card(
        "Kroxa, Titan of Death's Hunger",
        'Legendary Creature — Elder Giant',
        'Whenever Kroxa enters or attacks, each opponent discards a card, then each opponent '
        "who didn't discard a nonland card this way loses 3 life.",
    )
    owner = {
        'slot': 'object',
        'snapshot': 'resolution',
        'fragment': '',
        'condition': 'event.object_owner == "opponent"',
    }
    discarded = named(
        'discarded_cards',
        eligible=dict(
            OBJ, controller='either', zone='hand', token=False, fragment='', guards=[owner], snapshot='resolution'
        ),
        count={'kind': 'if-possible', 'amount': 1},
        group_by='owner',
    )
    unresolved = dict(MISSING, slot='player', snapshot='resolution', unavailable='No nonland discarded this way')
    affected = named(
        'losing_opponents',
        eligible={'kind': 'player', 'player': 'opponent', 'guards': [unresolved]},
        count={'kind': 'each'},
    )
    loss = dict(RESULT, event='life-loss-drain', quantity=3, optional=False, subject=ref('losing_opponents'))
    discard = dict(RESULT, event='discard', optional=False, subject=ref('discarded_cards'), quantity=1)
    triggers = [trigger(event, subject='self') for event in ('permanent-enters-battlefield', 'creature-attacks')]
    document = issued(
        archived_packet(dict(TRIGGER, triggers=triggers, targets=[discarded, affected], effects=[discard, loss]))
    )
    graph = deck((source, document))
    assert graph.incomplete == (0,)
    discards = graph.select(Selector(0, 'discard'))
    assert len(discards) == 2
    for edge in discards:
        assert edge.output
        for actor, verdict in [('opponent', True), ('you', False), (None, None)]:
            facts = {
                'actor': actor,
                'object': 'card',
                'object_owner': 'opponent',
                'source': '0',
                'origin': 'hand',
                'destination': 'graveyard',
                'token': False,
            }
            offer = Observation('discard', facts, {}, {})
            assert offer.check(edge.output, holder=edge.object_id, producer=True) is verdict
            assert graph.bind_pending(edge, offer)[0] is verdict
    losses = graph.select(Selector(0, 'life-loss-drain'))
    assert len(losses) == 2
    for edge in losses:
        assert edge.output
        for player, want in [('opponent', None), ('you', False)]:
            hit = Observation('life-loss-drain', {'object': player, 'actor': player, 'amount': 3}, {})
            assert hit.check(edge.output, holder=edge.object_id, producer=True) is want
            proof = graph.participants(edge, {'losing_opponents': (Member(player, 'player'),)}, actor='you')
            assert proof.participants['losing_opponents'] is want


def test_voyager_can_enable_life_gain_without_proving_the_conditional_draw():
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, watcher

    missing = dict(MISSING, slot='action', snapshot='resolution', unavailable='Requires second resolution in this turn')
    gain = dict(RESULT, event='lifegain', quantity=1, subject=ref('you'), optional=False)
    draw = dict(DRAW, optional=False, guards=[missing])
    triggers = [
        trigger('permanent-enters-battlefield', subject='self'),
        trigger('permanent-enters-battlefield', subject='other', fragment='t:ally'),
    ]
    action = dict(TRIGGER, triggers=triggers, effects=[gain, draw])
    graph = deck((VOYAGER, issued(archived_packet(action))), (ALLY, packet()), watcher('draw-a-card', subject='player'))
    for i, event in enumerate(('creature-enters-battlefield', 'permanent-enters-battlefield')):
        entry = Selector(i, event)
        life = observe(graph, entry, Selector(0, 'lifegain', trigger=event), participant=i)
        unresolved = observe(graph, entry, Selector(0, 'draw-a-card', trigger=event), participant=i)
        assert life.status == 'supported' and len(life.witnesses) == 1
        assert unresolved.status == 'unknown' and len(unresolved.unresolved) == 1
        assert not unresolved.witnesses
        downstream = observe(
            graph, Selector(0, 'draw-a-card', trigger=event), Selector(2, 'draw-a-card'), participant='you'
        )
        assert not downstream.witnesses and downstream.unresolved


def test_a_shared_trigger_gap_limits_outgoing_credits_only_on_that_alternative():
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    graph = deck((VOYAGER, voyager('t:ally', [MISSING])), watcher('lifegain', subject='player'))
    for trigger_event, status in [
        ('creature-enters-battlefield', 'supported'),
        ('permanent-enters-battlefield', 'unknown'),
    ]:
        result = observe(
            graph, Selector(0, 'lifegain', trigger=trigger_event), Selector(1, 'draw-a-card'), participant='you'
        )
        assert result.status == status
        assert bool(result.unresolved) == (status == 'unknown')


@pytest.mark.parametrize('guards,expected', [([], 'supported'), ([MISSING], 'unknown')])
def test_an_unresolved_part_of_a_shared_payment_limits_the_dependent_mana_only(guards, expected):
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
    from pipeline.transforms.strategy.tests.test_wc_mana_quantity import BASE, TAP, mana
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, activate, sacrifice

    source = card('Evendo Brushrazer', 'Creature — Insect Warrior', '{T}, Sacrifice a land: Add {R}{R}.')
    forest = card('Forest', 'Basic Land — Forest')
    cost = dict(BASE, events=[TAP, sacrifice(*guards, fragment='t:land')])
    graph = deck((source, accept(activate(cost, mana('R', 2)))), watcher('mana-produced'), (forest, packet()))
    trigger = Selector(1, 'draw-a-card')
    for position, want in ((0, expected), (2, 'supported')):
        path = observe(graph, Selector(position, 'mana-produced'), trigger, participant=position)
        path.verify()
        assert path.status == want
        assert bool(path.witnesses) == (want == 'supported')
        assert bool(path.unresolved) == (want == 'unknown')
