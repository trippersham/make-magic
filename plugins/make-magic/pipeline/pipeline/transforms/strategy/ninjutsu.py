"""CR 702.49. One paid activation puts the revealed holder into combat."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import compare_values

if TYPE_CHECKING:
    from pipeline.transforms.strategy.combat_events import EntryEvidence
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation

EVENTS: dict[str, str] = {}
VARIANTS = ('ninjutsu', 'commander-ninjutsu')
KEYWORDS = {'Ninjutsu': 'Include the full mana cost.', 'Commander ninjutsu': 'Include the full mana cost.'}
TERMS = dict.fromkeys(
    KEYWORDS, ('ability-activated', 'card-revealed', 'permanent-returned', 'creature-enters-battlefield')
)


def resolve(term: str, clause: str, line: int) -> dict:
    """Check the whole keyword price after the caller has verified the printed list member."""
    label, _, price = clause.rpartition(' ')
    if term not in KEYWORDS or label.casefold() != term.casefold():
        raise ValueError('Expected the exact ninjutsu variant and mana price')
    mana_symbols(price)
    holder = {'subject': 'self', 'actor': 'you', 'fragment': '', 'origin': 'hand' if term == 'Ninjutsu' else None}
    return {
        'line': line,
        'kind': 'activated',
        'targets': False,
        'moves_library': False,
        'cost': {'mana': price, 'return_permanent': 't:creature', 'return_count': 1},
        'conditions': ['Reveal this card until the ability leaves the stack.'],
        'effects': [
            {'output': dict(event='card-revealed', **holder)},
            {'output': dict(event='creature-enters-battlefield', **holder), 'tapped': True},
        ],
    }


def qualify(edges: list[Ability]) -> list[Ability]:
    """The reveal pays for the entry. Only the unblocked creature can supply the return."""
    result = []
    for edge in edges:
        port = edge.output
        if port and port.event == 'permanent-returned':
            eligible = Guard(condition='event.attacking && !event.blocked && event.object_controller == "you"')
            port = port.model_copy(update={'guards': [*port.guards, eligible], 'destination': 'hand'})
            edge = replace(edge, output=port)
        elif port and port.event == 'card-revealed':
            edge = replace(edge, payment_component=2)
        result.append(edge)
    return result


def _grant_rule(grant: Ability) -> dict | None:
    """Verify the typed hand grant and its complete price citation before expansion."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_events import GrantResult
    from pipeline.transforms.strategy.corpus_rules import _printed

    port = grant.output
    if not (
        port
        and port.granted_keyword == 'ninjutsu'
        and port.grant_amount is None
        and isinstance(grant.declaration, ac.StaticAbility)
        and not grant.declaration.modifies
        and isinstance(grant.printed_result, GrantResult)
        and grant.printed_result.until == 'while-source-applies'
        and not grant.printed_result.optional
        and not (grant.conditions or grant.requires or grant.trigger or grant.holder or grant.granted_by)
        and port.subject == 'deck'
        and port.fragment == 't:creature'
        and port.actor == 'you'
        and port.token is False
        and port.origin == 'hand'
    ):
        return None
    # GrantResult has no mana field. Only this complete citation attests the
    # price on the declared grant. A keyword mention cannot supply a grant.
    try:
        body = _printed(grant.evidence)
        prefix = 'Each creature card in your hand has '
        if not body.startswith(prefix) or not body.endswith('.'):
            return None
        clause = body[len(prefix) : -1]
        return dict(resolve('Ninjutsu', clause, grant.line), source_clause=clause)
    except ValueError:
        return None


def unsupported_grant(edge: Ability) -> bool:
    """Distinguish an unexpandable declaration from a grant with no eligible cards."""
    return bool(edge.output and edge.output.granted_keyword in VARIANTS and _grant_rule(edge) is None)


def granted(abilities: Sequence[Ability], cards: list[dict], rule_edges: Callable[..., list[Ability]]) -> list[Ability]:
    """Bind a continuous hand grant to eligible cards, keeping the price on each recipient."""
    from pipeline.transforms.strategy.event_evidence import Observation

    result = []
    for grant in abilities:
        port = grant.output
        if not port or not (row := _grant_rule(grant)):
            continue
        for pos, card in enumerate(cards):
            if pos == grant.position or not card.get('name'):
                continue
            facts = {'source': grant.object_id, 'object': str(pos), 'actor': 'you', 'origin': 'hand', 'token': False}
            recipient = Observation(port.event, facts, {grant.object_id: cards[grant.position], str(pos): card})
            if recipient.check(port, holder=grant.object_id, producer=True) is not True:
                continue
            # The admitted issuer owns the citation. Its battlefield face
            # can differ from the front used to test a recipient in hand.
            # Expand this one verified line and retain its source numbering.
            edges = rule_edges(
                dict(row, line=1),
                [grant.evidence],
                card,
                pos,
                1,
                keyword='ninjutsu',
                occurrence=grant.occurrence,
            )
            for edge in edges:
                result.append(
                    replace(
                        edge,
                        branch=f'grant@{grant.key}-{edge.branch}',
                        line=grant.line,
                        granted_by=grant.key,
                        action_id=(grant.key, pos),
                        payment_id=(grant.key, pos),
                    )
                )
    return result


@dataclass(frozen=True)
class Evidence:
    """A paid activation and its separate resolution. Losing the defender cannot undo payment."""

    activated: bool | None
    returned_to: str | None
    entry: EntryEvidence


def _issuer(graph: CompiledGraph, edge: Ability) -> bool:
    """An active-grant assertion cannot restore a removed or different supplier."""
    return edge.granted_by is None or any(
        issuer.key == edge.granted_by
        and issuer.evidence == edge.evidence
        and issuer.occurrence == edge.occurrence
        and issuer.output is not None
        and issuer.output.granted_keyword == edge.keyword_rule
        and not unsupported_grant(issuer)
        for issuer in graph.abilities
    )


def _holder(edge: Ability, facts: dict) -> bool | None:
    """The hand or command-zone card remains the activating player's own card."""
    origin = facts.get('origin')
    origins = ('hand', 'command') if edge.keyword_rule == 'commander-ninjutsu' else ('hand',)
    return conjunction(
        (
            origin in origins if origin is not None else None,
            compare_values('eq', facts.get('object_owner', 'you'), 'you'),
            compare_values('eq', facts.get('owner', 'you'), 'you'),
            compare_values('eq', facts.get('token', False), False),
        )
    )


def _defending_side(facts: dict) -> bool | None:
    """CR 508.4 and 508.5. This role names the defending player, including a battle's protector."""
    return compare_values('eq', facts.get('attack_target_actor', 'opponent'), 'opponent')


def bound_part(graph: CompiledGraph, edge: Ability, event: Observation) -> bool | None:
    """Apply the same CR 702.49 restrictions to a proposal and to a witnessed use."""
    from pipeline.transforms.strategy.combat_events import _identity, attack_evidence

    facts = event.facts
    if not _issuer(graph, edge):
        return False
    checks = [
        compare_values('eq', facts.get('source_controller', 'you'), 'you'),
        *(type(facts[k]) is int and compare_values('eq', facts[k], 1) for k in ('amount', 'quantity') if k in facts),
    ]
    if event.event == 'permanent-returned':
        checks.extend(
            (
                compare_values('eq', facts.get('declared_blockers'), 0, strict=True),
                compare_values('eq', facts.get('destination_player'), _identity(facts.get('object_owner'))),
                attack_evidence(facts, declaration=None),
                _defending_side(facts),
            )
        )
    elif event.event == 'card-revealed':
        checks.extend((_holder(edge, facts), compare_values('eq', facts.get('revealed_until_leaves_stack'), True)))
    elif event.event == 'creature-enters-battlefield':
        checks.extend(
            (
                _holder(edge, facts),
                compare_values('eq', facts.get('object_controller'), 'you'),
                compare_values('eq', facts.get('cast', False), False),
                compare_values('eq', facts.get('destination', 'battlefield'), 'battlefield'),
                compare_values('eq', facts.get('tapped'), edge.tapped),
            )
        )
    return conjunction(checks)


def _attacking(attacker: dict, facts: dict) -> bool | None:
    """CR 702.49c. The return fixes the defender, even if it is gone at resolution."""
    from pipeline.transforms.strategy.combat_events import _identity, attack_evidence

    defender = _identity(attacker.get('attack_target'))
    kind = attacker.get('attack_target_kind')
    combat = _identity(attacker.get('occurrence'))
    same_combat = compare_values('eq', _identity(facts.get('occurrence')), combat)
    if 'occurrence' not in attacker and 'occurrence' not in facts:
        same_combat = True
    return conjunction(
        (
            same_combat,
            kind in ('player', 'battle', 'planeswalker') if kind is not None else None,
            compare_values('eq', facts.get('attack_target_kind'), kind),
            compare_values('eq', _identity(facts.get('attack_target')), defender),
            compare_values('eq', facts.get('defender_present'), True),
            compare_values('eq', facts.get('attacking'), True),
            compare_values('eq', facts.get('blocked'), False),
            compare_values('eq', facts.get('declared'), False),
            attack_evidence(facts, declaration=False),
            _defending_side(facts),
        )
    )


def pending_payment(edge: Ability, entry: Observation, payments: Sequence[Observation]) -> bool | None:
    """Join keyed components to one use without claiming proof of mana expenditure."""
    from pipeline.transforms.strategy.combat_events import _identity

    facts = entry.facts
    instance = _identity(facts.get('activation_id'))
    checks: list[bool | None] = []
    for event in ('permanent-returned', 'card-revealed'):
        part = next((p for p in payments if p.event == event), None)
        if part is None:
            checks.append(None)
            continue
        checks.append(compare_values('eq', _identity(part.facts.get('activation_id')), instance))
        if event == 'card-revealed':
            checks.append(compare_values('eq', part.facts.get('origin'), facts.get('origin')))
        elif facts.get('attacking') is True:
            checks.append(_attacking(part.facts, facts))
        elif facts.get('attacking') is False:
            # A lost defender permits a plain entry. Any supplied destination
            # or combat must still refer to the returned attacker's combat.
            checks.append(compare_values('eq', facts.get('defender_present'), False))
            for key in ('attack_target', 'attack_target_kind', 'occurrence'):
                if facts.get(key) is not None:
                    checks.append(compare_values('eq', facts[key], part.facts.get(key)))
    if edge.granted_by:
        checks.append(compare_values('eq', facts.get('grant_active'), True))
    return conjunction(checks)


def _same_use(edge: Ability, event: Observation, activation_id: str | None) -> bool | None:
    """Both the source citation and the dynamic use must agree, including any grant."""
    from pipeline.transforms.strategy.combat_events import _identity

    return conjunction(
        (
            event.cause == edge.source_id if event.cause is not None else None,
            event.action in (None, edge.source_id),
            compare_values('eq', _identity(event.facts.get('activation_id')), activation_id),
            compare_values('eq', event.facts.get('source'), edge.object_id),
            compare_values('eq', event.facts.get('actor'), 'you'),
            compare_values('eq', event.facts.get('source_controller', 'you'), 'you'),
        )
    )


def evidence(
    graph: CompiledGraph,
    edge: Ability,
    *,
    activation: Observation,
    returned: Observation,
    reveal: Observation,
    entry: Observation,
) -> Evidence:
    """Check observations for one paid use without creating an attack declaration.

    Supply the entry edge and four occurrences with the same cause and activation_id.
    mana_paid records the paid cost in printed symbols, not a count or a mana pool.
    Controller roles are relative to the activating player. The attacked object and
    the recipient of the return use identities, never the generic opponent role.
    """
    from pipeline.transforms.strategy.combat_events import EntryEvidence, _identity

    if not (
        any(item is edge for item in graph.abilities)
        and edge.keyword_rule in VARIANTS
        and edge.kind == 'activated'
        and edge.payment_id
        and edge.cost
        and edge.tapped
        and edge.output
        and edge.output.event == 'creature-enters-battlefield'
        and not edge.holder
    ):
        raise ValueError('Expected the admitted ninjutsu entry on its actual holder')
    payments = {
        e.output.event: e
        for e in graph.payment_components
        if e.payment_id == edge.payment_id and e.source_id == edge.source_id and e.output
    }
    if set(payments) != {'permanent-returned', 'card-revealed'}:
        raise ValueError('The return and reveal must pay for this activation')

    return_edge, reveal_edge = payments['permanent-returned'], payments['card-revealed']
    assert return_edge.output and reveal_edge.output
    use = activation.facts
    instance = _identity(use.get('activation_id'))
    origin = use.get('origin')
    attacker = returned.facts
    owner = _identity(attacker.get('object_owner'))
    activated = conjunction(
        (
            *(_same_use(edge, event, instance) for event in (activation, reveal, returned)),
            activation.event == 'ability-activated',
            activation.producer_key in (None, return_edge.key),
            returned.producer_key in (None, return_edge.key),
            reveal.producer_key in (None, reveal_edge.key),
            compare_values('eq', use.get('object'), edge.object_id),
            compare_values('eq', use.get('keyword'), edge.keyword_rule),
            compare_values('eq', use.get('object_owner'), 'you'),
            compare_values('eq', use.get('priority'), True),
            compare_values('eq', use.get('mana_ability', False), False),
            _holder(edge, use),
            compare_values('eq', use.get('blockers_declared', True), True),
            compare_values('eq', use.get('mana_paid'), edge.cost.mana),
            compare_values('eq', use.get('grant_active'), True) if edge.granted_by else True,
            reveal.check(reveal_edge.output, holder=edge.object_id, producer=True),
            compare_values('eq', reveal.facts.get('origin'), origin),
            bound_part(graph, reveal_edge, reveal),
            returned.check(return_edge.output, holder=edge.object_id, producer=True),
            bound_part(graph, return_edge, returned),
        )
    )
    facts = entry.facts
    enters = conjunction(
        (
            activated,
            _same_use(edge, entry, instance),
            entry.producer_key in (None, edge.key),
            entry.check(edge.output, holder=edge.object_id, producer=True),
            compare_values('eq', facts.get('origin'), origin),
            bound_part(graph, edge, entry),
        )
    )
    defender = _identity(attacker.get('attack_target'))
    combat = _identity(attacker.get('occurrence'))
    attacking = conjunction((enters, _attacking(attacker, facts)))
    assignment = EntryEvidence(enters, attacking, defender if attacking else None, edge.object_id, combat)
    return Evidence(activated, owner if activated else None, assignment)
