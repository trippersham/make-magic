"""An issued grant binds one payload to its recipient, duration and definition."""

import json
import os
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_events import GrantResult
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    EMPTY,
    OBJ,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_inherited_activations import DONORS, RECIPIENTS
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_trigger_links import CLAUSE, EXILE
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, STATIC, effect, spell

type Row = dict[str, Any]

INHERIT = {
    'kind': 'activated',
    'source': ref('self'),
    'eligible': dict(OBJ, zone='exile', fragment='t:creature', token=False, controller='either'),
}
ACTIVATE = dict(ACTION, kind='activated', cost=dict(BASE, events=[TAP]))


def grant(payload: Row, **changes: Any) -> Row:
    return effect(event='ability-granted', subject=ref('self'), until='while-source-applies', grant=payload) | changes


def check_wire() -> None:
    """Exercise both decoders and the generated provider schema on the same whole card."""
    schema = Extraction.model_json_schema()

    def check(result: Row, valid: bool) -> None:
        raw = dict(EMPTY, abilities=[dict(STATIC, effects=[result])])
        wire = json.dumps(raw)
        if valid:
            doc = Extraction.model_validate_json(checked_document(wire.encode(), schema))
            assert doc == Extraction.model_validate(raw)
            assert json.loads(doc.model_dump_json()) == raw
        else:
            with pytest.raises(GenerationError):
                checked_document(wire.encode(), schema)
            with pytest.raises(ValidationError):
                Extraction.model_validate(raw)
            with pytest.raises(ValidationError):
                Extraction.model_validate_json(wire)

    plain = grant({'keyword': 'haste'})
    for name in ('haste', 'first-flight', 'crew-chief', 'fabricates', 'firebending2'):
        check(grant({'keyword': name}), True)
        check(grant({'keyword': name, 'amount': 3}), False)
    for name in ('fabricate', 'crew', 'firebending', 'toxic'):
        check(grant({'keyword': name}), False)
        check(grant({'keyword': name, 'amount': 1}), True)
    for value in (0, -1, True, None, '1', 1.5):
        check(grant({'keyword': 'fabricate', 'amount': value}), False)
    check(grant({'keyword': 'ward'}), True)
    check(grant({'keyword': 'ward', 'amount': 2}), True)
    check(grant({'keyword': 'ward', 'amount': 0}), False)
    check(dict(plain, grant=None), False)
    check(grant({'ability': 'produce'}, until=None), True)
    check(grant({'inherit': INHERIT}), True)
    for missing in INHERIT:
        check(grant({'inherit': {k: v for k, v in INHERIT.items() if k != missing}}), False)
    for payload in (
        {},
        {'keyword': 'bad slug'},
        {'keyword': 'haste', 'amount': None},
        {'ability': None},
        {'ability': 'produce', 'keyword': 'haste'},
        {'inherit': INHERIT, 'ability': 'produce'},
        {'keyword': 'haste', 'inherit': INHERIT},
        {'inherit': None},
    ):
        check(grant(payload), False)
    for missing in ('grant', 'subject', 'until'):
        check({k: v for k, v in plain.items() if k != missing}, False)
    check(dict(plain, until='forever'), False)
    check(dict(plain, subject=None), False)
    old = {'granted_keyword': 'haste', 'grant_amount': None, 'granted_ability': None, 'inherit': None}
    check({k: v for k, v in (plain | old).items() if k != 'grant'}, False)
    for key in old:
        check(plain | {key: None}, False)
        check({key: None} | plain, False)


def check_recipient() -> None:
    """Duration and a selected target survive even when the grant carries no number."""
    for targeting, keyword in ((True, 'haste'), (False, 'haste'), (True, 'first-flight')):
        text = 'Target creature gains' if targeting else 'Choose a creature. It gains'
        source = card('Rush', 'Instant', f'{text} {keyword} until end of turn.')
        result = grant({'keyword': keyword}, subject=ref('chosen'), until='end-of-turn', result_id='speed')
        doc = packet(spell([named(targeting=targeting)], result))
        graph = deck((source, doc), (card('Body', 'Creature'), packet()))
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'ability-granted'))
        assert edge.targets is targeting and bool(graph.select(Selector(0, 'became-target'))) is targeting
        assert edge.output and edge.output.granted_keyword == keyword and edge.output.grant_amount is None
        assert isinstance(edge.printed_result, GrantResult)
        assert edge.printed_result.model_dump(mode='json') == result


def check_parameters() -> None:
    """Removing a grant loses just its own parameter and derived alternatives."""
    guide = card('Guide', 'Artifact', 'Nontoken creatures you control have fabricate 2 and ward {1}.')
    body = card('Body', 'Creature'), packet()
    holder = dict(OBJ, zone='battlefield', controller='you', token=False, fragment='t:creature')
    make = grant({'keyword': 'fabricate', 'amount': 2}, subject=holder)
    ward = grant({'keyword': 'ward', 'amount': 1}, subject=holder)
    for effects in ([make, ward], [ward], [ward, make]):
        graph = deck((guide, packet(dict(STATIC, effects=effects))), body)
        assert not graph.gaps
        grants = graph.select(Selector(0, 'ability-granted'))
        assert len(grants) == len(effects)
        assert any(a.output and a.output.granted_keyword == 'ward' and a.output.grant_amount == 1 for a in grants)
        tokens = graph.select(Selector(1, 'token-created'))
        counters = graph.select(Selector(1, 'counter-placed'))
        if make not in effects:
            assert not tokens and not counters
            continue
        (issuer,) = [a for a in grants if a.output and a.output.granted_keyword == 'fabricate']
        (creation,) = tokens
        (placement,) = counters
        assert creation.granted_by == placement.granted_by == issuer.key
        assert creation.quantity == 2 and creation.mode != placement.mode

    # Two copies of the grantor confer two independent sets of choices on the same holder.
    doc = packet(dict(STATIC, effects=[make, ward]))
    both = deck((guide, doc), body, (guide, doc))
    assert not both.gaps
    issuers = {a.key for a in both.abilities if a.output and a.output.granted_keyword == 'fabricate'}
    assert len(issuers) == 2
    for event in ('token-created', 'counter-placed'):
        choices = both.select(Selector(1, event))
        assert len(choices) == 2 and {a.granted_by for a in choices} == issuers


def check_definition() -> None:
    """A local ID identifies the quoted action. Without it the issuer cannot supply mana."""
    source = card('Mantle', 'Artifact — Equipment', 'Equipped creature has "{T}: Add one mana of any color."')
    mana = effect(event='mana-produced', subject=ref('self'), symbol='any-color', spell_filter=None, quantity=1)
    for name, present in (('produce', True), ('produce', False), ('renew', True)):
        result = grant({'ability': name}, subject=ref('self', via='equipped'))
        actions: list[Row] = [dict(STATIC, effects=[result])]
        if present:
            actions.append(dict(ACTIVATE, id=name, occurrence=2, participants=[], effects=[mana]))
        graph = deck((source, packet(*actions)))
        if not present:
            assert graph.gaps and not graph.select(Selector(0, 'ability-granted'))
            continue
        assert not graph.gaps
        (issuer,) = graph.select(Selector(0, 'ability-granted'))
        assert issuer.mana and issuer.mana.cost.tap
        assert not graph.select(Selector(0, 'mana-produced'))


def check_reflexive_chooser(graph, move) -> None:
    """The activation receipt controls targeting after the permanent changes hands."""
    from dataclasses import replace

    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence

    (place,) = graph.select(Selector(0, 'counter-placed', trigger='card-exiled'))
    (target,) = graph.select(Selector(0, 'became-target', trigger='card-exiled'))
    cards = {str(i): card for i, card in enumerate(graph.cards)}
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    (slot,) = move.declaration.targets

    def activate(actor, occurrence):
        chosen = Member('1', 'object', 1, owner='Ben', zone='graveyard', token=False)
        selected = ParticipantEvidence(move, {slot.id: (chosen,)}, {}, actor)
        cost = Observation(
            'became-tapped',
            {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'tapped': False, 'activation_id': occurrence},
            cards,
            producer_key=tap.key,
        )
        proposal = Observation(
            move.output.event,
            {
                'object': '1',
                'object_owner': 'Ben',
                'actor': 'Ben',
                'origin': 'graveyard',
                'destination': 'exile',
                'activation_id': occurrence,
                'token': False,
            },
            cards,
            cards,
            participants=selected,
        )
        outcome = graph.replace_pending(move, proposal, (), payments=[cost])
        assert graph.matches_outcome(place, outcome) is True
        assert outcome.observed
        assert outcome.observed.facts.get('source_controller') == actor
        assert 'source_controller' not in proposal.facts
        return outcome.observed

    def choose(edge, actor, witness):
        body = Member('2', 'object', 2, actor, actor, 'battlefield', False)
        context = Observation(edge.output.event, {'source_controller': 'Ben'}, cards, trigger=witness).context()
        return graph.participants(edge, {target.selection_id: (body,)}, actor=actor, context=context).possible

    receipt = activate('Ada', 'first')
    second = activate('Ben', 'second')
    for edge in (target, place):
        assert choose(edge, 'Ada', receipt) is True
        assert choose(edge, 'Ben', receipt) is False
        assert choose(edge, 'Ada', replace(receipt, producer_key=target.key)) is False
        assert choose(edge, 'Ada', replace(receipt, completed=False)) is None
        assert choose(edge, 'Ada', replace(receipt, facts={'source': '0'})) is None
        assert choose(edge, 'Ada', replace(receipt, facts=receipt.facts | {'source': '2'})) is False
        assert choose(edge, 'Ada', replace(receipt, action=target.source_id)) is False
        assert choose(edge, 'Ben', second) is True
        assert choose(edge, 'Ada', second) is False
        assert choose(edge, 'Ada', receipt) is True


def inheritance_parts():
    """A continuous linked grant, its exile activation and its separate counter trigger."""
    source = card('Relic', 'Artifact', f'{RECIPIENTS} have all activated abilities of {DONORS}.\n{EXILE} {CLAUSE}')
    counter = guard('event.has_counter && event.counter_kind == "+1/+1"')
    holder = dict(OBJ, zone='battlefield', controller='you', fragment='t:creature', guards=[counter])
    target = named(targeting=True, eligible=dict(OBJ, zone='graveyard', destination='exile', controller='either'))
    move = effect(event='card-exiled', subject=ref('chosen'), result_id='gone')
    exile = dict(ACTIVATE, line=2, id='move', participants=[target], effects=[move])
    entry = trigger('card-exiled', fragment='t:creature', origin='graveyard')
    entry.update(role='subject', same_as=ref('gone', 'subject'))
    recipient = named(targeting=True, eligible=dict(OBJ, zone='battlefield', controller='you', fragment='t:creature'))
    placement = effect(event='counter-placed', subject=ref('chosen'), counter_kind='+1/+1', quantity=1, placer=None)
    response = dict(
        ACTION,
        kind='triggered',
        line=2,
        occurrence=2,
        source_clause=CLAUSE,
        created_by=ref('move'),
        triggers=[entry],
        missing_trigger=None,
        participants=[recipient],
        effects=[placement],
    )
    return source, holder, exile, entry, response


def check_inheritance() -> None:
    """The inherited definition must belong to the same holder as the exile."""
    source, holder, exile, entry, response = inheritance_parts()
    donor = (
        card('Scribe', 'Creature', '{T}: Draw a card.'),
        packet(dict(ACTIVATE, participants=[], effects=[effect(DRAW)])),
    )
    ally = card('Ally', 'Creature'), packet()
    for origin in ('self', 'trigger', 'self'):
        result = grant({'inherit': dict(INHERIT, source=ref(origin))}, subject=holder)
        graph = deck((source, packet(dict(STATIC, effects=[result]), exile, response)), donor, ally)
        routes = graph.traverse().inherited_activations
        (supplier,) = graph.select(Selector(0, 'card-exiled'))
        grants = graph.select(Selector(0, 'ability-granted'))
        if origin != 'self':
            assert graph.gaps and not grants and not routes
            continue
        assert not graph.gaps
        (issuer,) = grants
        (route,) = routes
        assert route.grant == issuer and route.exile == supplier
        assert route.donor.position == 1 and route.donor.cost and route.donor.cost.tap
        assert route.recipient.participant == ('printed', 2)
        assert isinstance(issuer.printed_result, GrantResult) and issuer.printed_result.inherit
        assert issuer.printed_result.inherit.model_dump(mode='json') == INHERIT

    # A card owned by another player can supply this activation's trigger.
    linked = dict(response, triggers=[dict(entry, match=dict(entry['match'], actor='either'))])
    linked_grant = grant({'inherit': INHERIT}, subject=holder)
    other = deck((source, packet(dict(STATIC, effects=[linked_grant]), exile, linked)), donor, ally)
    (move_edge,) = other.select(Selector(0, 'card-exiled'))
    check_reflexive_chooser(other, move_edge)

    # Agatha's Soul Cauldron grants to every qualifying creature, without targeting.
    recipients = named('recipients', eligible=holder, count={'kind': 'each'})
    bound = grant({'inherit': INHERIT}, subject=ref('recipients'))

    def from_group(slot):
        action = dict(STATIC, participants=[slot], effects=[bound])
        return deck((source, packet(action, exile, response)), donor, ally)

    for broken in [
        dict(recipients, count={'kind': 'exact', 'amount': 1}),
        dict(recipients, eligible=dict(holder, controller='opponent')),
        dict(recipients, eligible=dict(holder, guards=[])),
        dict(recipients, eligible=dict(holder, guards=[guard('event.has_counter && event.counter_kind == "charge"')])),
        dict(recipients, id='someone_else'),
    ]:
        bad = from_group(broken)
        assert bad.gaps and not bad.traverse().inherited_activations
    restored = from_group(recipients)
    assert not restored.gaps
    (inherited,) = restored.traverse().inherited_activations
    assert inherited.recipient.participant == route.recipient.participant
    assert inherited.donor.cost == route.donor.cost
    assert inherited.grant.output == route.grant.output
    assert inherited.grant.requires == route.grant.requires
    assert inherited.exile.position == route.exile.position


def test_legacy_each_does_not_start_supplying_an_inherited_activation(monkeypatch):
    from pipeline.transforms.strategy.tests.test_inherited_activations import draw, relic

    if CANONICAL:
        check_inheritance()
        return
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source, doc = relic()
    donor = draw('Archivist')
    ally = card('Ally', 'Creature'), packet()
    assert len(deck((source, doc), donor, ally).traverse().inherited_activations) == 1
    data = doc.model_dump(mode='json', by_alias=True)
    ability = data['abilities'][0]
    grant = ability['effects'][0]
    ability['targets'] = [named('allies', eligible=grant['subject'], count={'kind': 'each'})]
    grant['subject'] = ref('allies')
    group = Extraction.model_validate(data)
    assert not deck((source, group), donor, ally).traverse().inherited_activations


def test_grant_shapes() -> None:
    """Load the opt-in author before importing any models, including in the default suite."""
    if CANONICAL:
        check_wire()
        check_recipient()
        check_parameters()
        check_definition()
        check_inheritance()
    else:
        fields = GrantResult.model_fields
        assert (
            'grant' not in fields and {'granted_keyword', 'granted_ability', 'grant_amount', 'inherit'} <= fields.keys()
        )
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        result = subprocess.run([sys.executable, '-B', __file__], env=env, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr


if __name__ == '__main__':
    assert CANONICAL
    test_grant_shapes()
