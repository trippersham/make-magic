"""Shared evidence for a printed or copied ability and one observed Event."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple

from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.card_rules import (
    BATTLEFIELD_ENTRY_EVENTS,
    RESULT_ZONE,
    Endpoint,
    PaymentBindings,
    RequiredEvent,
    StackResponse,
    TargetPlayer,
    graveyard_exile,
)
from pipeline.transforms.strategy.casting_costs import CastingCost
from pipeline.transforms.strategy.combat_events import COMBAT_GROUPS, _identity, attack_evidence, member_evidence
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.mana_rules import ManaProduction, SourceKind
from pipeline.transforms.strategy.token_rules import Cost, Mana, TokenSpec

if TYPE_CHECKING:
    from pipeline.transforms.strategy import ability_contract, ability_events
    from pipeline.transforms.strategy.ability_permissions import Permission
    from pipeline.transforms.strategy.ability_resolution import PlayerLink
    from pipeline.transforms.strategy.ability_restrictions import ChapterCrossing, OnceOwnTurn
    from pipeline.transforms.strategy.action_values import ActionValues, SearchWitness
    from pipeline.transforms.strategy.collection_evidence import Graveyard
    from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence, Population
    from pipeline.transforms.strategy.payment_selection import PaymentRoles
    from pipeline.transforms.strategy.typed_guards import AnnouncedValue
from pipeline.transforms.strategy.replacement_rules import ReplacementEvidence

type AbilityKey = tuple[int, int, str]
type ManaUnit = tuple[AbilityKey, str]
type ActionId = tuple[int | AbilityKey, int]


def ability_key(position: int, line: int, branch: str, holder: AbilityKey | None) -> AbilityKey:
    """Scope a branch to its maker, including when the maker is itself a token."""
    return position, line, f'{branch}@{holder}' if holder else branch


def after_parent(
    position: int, branch: str, grant: AbilityKey | None, command_source: AbilityKey | None
) -> AbilityKey | None:
    """Only an explicit parent can supply an ordered dependency outside the local scope."""
    for key in (grant, command_source):
        if key and key[0] == position and key[2] == branch:
            return key
    return None


class PaidCast(Endpoint):
    """A cast filter that also requires a verified allocation from the creating activation."""


class DoubledMana(Endpoint):
    """The producing permanent and the player whose mana doubles have different bindings."""

    doubling: Endpoint


class SourceAbilityId(NamedTuple):
    """A citation in one deck snapshot. Face lines are numbered across the entire card."""

    position: int
    holder: AbilityKey | None
    grant: AbilityKey | None
    line: int
    clause: str | None
    occurrence: int = 1


@dataclass(frozen=True)
class Ability:
    """One branch on a specific holder. Two instances with the same Oracle ID stay distinct."""

    card: str
    position: int
    line: int
    branch: str
    evidence: str
    oracle_id: str | None
    trigger: Endpoint | None = None
    output: Endpoint | None = None
    conditions: tuple[str, ...] = ()
    relation: str | None = None

    rule: str | None = None
    added_ability: str | None = None
    quantity: int | None = None
    tapped: bool | None = None
    cost: Cost | None = None
    mana: Mana | None = None
    production: ManaProduction | None = None
    kind: SourceKind | None = None
    is_mana_ability: bool | None = None
    keyword_rule: str | None = None
    printed_number: ability_contract.NumberedKeyword | None = None
    property_name: str | None = None
    investigate: bool = False
    ability_line: int | None = None
    mode: str | None = None
    holder: AbilityKey | None = None
    command_source: AbilityKey | None = None
    template: AbilityKey | None = None
    # A granted instruction belongs to the recipient. Its cited line belongs to the grantor.
    granted_by: AbilityKey | None = None
    # A re-bound action needs the copy operation even if a projected graph loses its proof.
    copy_origin: AbilityKey | None = None
    counter_kind: str | None = None
    # A token's local action numbers have a separate scope from those of its maker.
    payment_id: ActionId | None = None
    # Only the price itself has an ordinal. Its effects share the payment ID.
    payment_component: int | None = None
    token_card: TokenSpec | None = None
    casting: CastingCost | None = None
    base_mana: str | None = None
    action_id: ActionId | None = None
    source_clause: str | None = None
    roll_range: tuple[int, int | None] | None = None
    activation: Endpoint | None = None
    occurrence: int = 1
    created_by: AbilityKey | None = None
    # The reflexive listener and the prevention it cites are different
    # occurrences on the same printed line, including on a token holder.
    prevention_from: int | None = None
    # A resolution supplies this schedule, independently of its result succeeding.
    next_upkeep_from: str | None = None
    requires: tuple[RequiredEvent, ...] = ()
    unqualified_target: bool = False
    targets: bool | None = None
    single_target: bool | None = None
    target_player: TargetPlayer | None = None
    response: StackResponse | None = None
    from_results: tuple[str, ...] = ()
    trigger_from: tuple[str, ...] = ()
    player_link: PlayerLink | None = None
    permission: Permission | None = None

    # The declaration is source evidence. Only the qualified edge and its
    # checked dependencies authorize traversal, never a sibling in this list.
    declaration: ability_contract.Ability | None = None
    result_index: int | None = None
    selection_id: str | None = None
    route_index: int | None = None
    # An intrinsic operation can be known without a witness for the affected player.
    unresolved_actor: bool = False
    # Success of an earlier operation need not select this operation's participant.
    after: tuple[str, ...] = ()
    # A required decision has a supplier even if its Event is replaced.
    choice_from: str | None = None
    after_filters: tuple[Guard, ...] = ()
    counted_exile: str | None = None
    # Populated only by the activation verifier. A condition string or an
    # arbitrary observed discard cannot establish a whole-hand payment.
    payment_evidence: PaymentBindings | None = None
    replacement: ReplacementEvidence | None = None
    restrictions: tuple[ability_events.Restriction | OnceOwnTurn | ChapterCrossing, ...] = ()
    linked_face: bool = False
    starting_deck: ability_contract.StartingDeckCondition | None = None
    # A single alternative price can remove restrictions on several exact results.
    bracketed: tuple[AbilityKey, ...] = ()
    # Only a projection from a paid cast carries the occurrence that earned it.
    cast_payment: CastPaymentTotal | None = None

    @cached_property
    def exile_port(self) -> Endpoint | None:
        """Observe a declared graveyard exit by destination without creating a second action."""
        move = self.output
        if not move or not graveyard_exile(move.event, move.origin, move.destination) or self.unresolved_actor:
            return None
        # Exile is implicit on this Event. Keep the source zone, object filter and actor.
        return move.model_copy(update={'event': 'card-exiled', 'destination': None})

    def result_port(self, event: str | None) -> Endpoint | None:
        """Look up a name for this one result, without admitting a separate action."""
        if self.output and event in (None, self.output.event):
            return self.output
        if CANONICAL and event == 'card-exiled':
            return self.exile_port
        return None

    @property
    def printed_result(self) -> ability_events.Effect | None:
        if self.declaration is None or self.result_index is None:
            # A verified keyword carries its own result without an authored action.
            if self.keyword_rule == 'prowess' and self.output and self.output.event == 'power-toughness-changed':
                from pipeline.transforms.strategy.corpus_triggers import prowess_change

                return prowess_change()
            return None
        return self.declaration.effects[self.result_index]

    @property
    def trigger_amount(self) -> ability_events.Incoming | None:
        """Keep the symbolic read on its own result, independent of a known number."""
        from pipeline.transforms.strategy import ability_events as ev

        return ev.incoming_value(self.printed_result, event=self.output.event) if self.output else None

    @property
    def optional(self) -> bool | None:
        """Whether the printed result itself is elective, independently of its costs."""
        result = self.printed_result
        if result is None or result.optional is None:
            return None
        return result.optional is not False

    @property
    def optional_choice(self) -> tuple[SourceAbilityId, str | int] | None:
        """Identify a shared choice on this source without assuming it was made."""
        result = self.printed_result
        if not result or self.result_index is None or not result.optional:
            return None
        if result.optional is True:
            return self.source_id, result.result_id or self.result_index
        return self.source_id, result.optional.origin

    @property
    def payment_choice(self) -> tuple[SourceAbilityId, str] | None:
        """An optional result accepted as a price, even if its Event changes."""
        result = self.printed_result
        if self.choice_from and result and result.payment and not self.optional:
            return self.source_id, result.payment
        return None

    def controller_on_entry(self, actor: str | None) -> str | None:
        """Resolve an explicit entry controller without asserting who controls the object later."""
        from pipeline.transforms.strategy.ability_events import ControlledReturnToPlay

        unearth = self.keyword_rule == 'unearth' and self.output is not None and self.output.is_battlefield_entry
        if (unearth or isinstance(self.printed_result, ControlledReturnToPlay)) and actor and actor != 'either':
            return actor
        return None

    @property
    def dealer_from(self) -> tuple[str, ...]:
        """A damage source can require its own selection in addition to the victim's."""
        if not self.output or self.output.event != 'damage-dealt':
            return ()
        from pipeline.transforms.strategy.ability_lowering import DealerEndpoint

        return self.output.dealer_from if isinstance(self.output, DealerEndpoint) else ()

    @property
    def source_id(self) -> SourceAbilityId:
        """Alternatives share a source. A separate casting cost retains its own citation."""
        header = self.ability_line if self.mode or self.roll_range else None
        if self.declaration and not self.casting:
            header = self.declaration.line
        return SourceAbilityId(
            self.position,
            self.holder or self.command_source,
            self.granted_by,
            header or self.line,
            self.source_clause,
            self.occurrence,
        )

    @property
    def trigger_source_id(self) -> SourceAbilityId:
        """Resolve an explicit same-line prevention supplier on the bound holder."""
        if self.prevention_from is not None:
            return self.source_id._replace(occurrence=self.prevention_from)
        return self.source_id

    @property
    def object_id(self) -> str:
        """The object with this ability can be distinct from the printed source."""
        if self.command_source:
            return f'command:{self.command_source}'
        if self.linked_face:
            return f'linked:{self.holder}'
        return f'token:{self.holder}' if self.holder else str(self.position)

    def subject(self, cards: list[dict], tokens: dict[AbilityKey, dict]) -> dict:
        """Use the same effective characteristics for Event guards and supporting actions."""
        if self.command_source:
            return {}
        return tokens[self.holder] if self.holder else cards[self.position]

    @property
    def requires_creature_tap(self) -> bool:
        """A selected creature pays this keyword independently of a tap symbol on its holder."""
        return CANONICAL and self.keyword_rule in ('crew', 'station')

    @property
    def spends_holder(self) -> bool:
        """A permanent consumed by the payment cannot be moved a second time."""
        price = self.cost
        return bool(price and (price.sacrifice_self or price.exile_self_from_graveyard or price.exile_self_from_hand))

    @property
    def requires_spent_mana(self) -> bool:
        """A delayed cast listener needs the exact unit from its creating activation."""
        return isinstance(self.trigger, PaidCast)

    @property
    def requires_commander_type(self) -> bool:
        return bool(
            self.trigger
            and any(g.requirements.get('shares_creature_type_with') == 'commander' for g in self.trigger.guards)
        )

    @property
    def binds_mana_source(self) -> bool:
        return bool(self.trigger and self.trigger.tapped_for_mana and self.binds_input)

    @property
    def needs_trigger_witness(self) -> bool:
        """Bind results on a tapped mana source to the actual producer of that Event."""
        return bool(self.trigger_from or self.binds_mana_source)

    @property
    def binds_input(self) -> bool:
        """A selected spell is the implicit original unless the branch selects independently."""
        if self.relation:
            return self.relation != 'independent'
        return bool(
            self.trigger
            and self.trigger.event in ('spell-on-stack', 'spell-cast', 'spell-copied')
            and self.output
            and self.output.event == 'spell-copied'
            and self.output.subject == 'deck'
        )

    @property
    def key(self) -> tuple[int, int, str]:
        """Identity within this deck, independent of endpoint payloads."""
        return ability_key(self.position, self.line, self.branch, self.holder)


# CR 700.4, 701.21a and 701.9a define the origin as part of the action.
# The destination of a replaced sacrifice or discard is a different question.
_ORIGIN = {'permanent-dies': 'battlefield', 'permanent-sacrificed': 'battlefield', 'discard': 'hand'}


@dataclass(frozen=True)
class CastPaymentTotal:
    """Actual total on the consuming cast, distinct from a single mana contribution."""

    cast_id: str
    spell: str
    caster: str
    mana_spent: int | None

    def matches(self, *, spell: str | None, cast_id: str | None, caster: str | None) -> bool:
        """The receipt can supply omitted occurrence IDs, never override conflicting evidence.

        The caster is a player identity. An actor such as 'you' expresses a
        relation to the source and is not itself a player identity.
        """
        return (
            all(isinstance(value, str) and value.strip() for value in (self.cast_id, self.caster, self.spell))
            and spell in (None, self.spell)
            and cast_id in (None, self.cast_id)
            and caster in (None, self.caster)
            and (self.mana_spent is None or (type(self.mana_spent) is int and self.mana_spent >= 0))
        )


@dataclass(frozen=True)
class ManaFunding:
    """One output and the flat set of identified units spent along its production path."""

    unit: ManaUnit
    inputs: frozenset[ManaUnit]


@dataclass
class Observation:
    """One bound Event. The caller chooses the listener for each branch independently.

    A supplied occurrence can carry characteristics at resolution or additional
    participant slots. The static deck walk only supplies facts it can establish.
    """

    event: str
    facts: dict[str, Any]
    objects: dict[str, dict]
    resolution: dict[str, dict] | None = None

    cause: SourceAbilityId | None = None
    action: SourceAbilityId | None = None
    trigger: Observation | None = None
    cast_payment: CastPaymentTotal | None = None
    # Sibling results can share a source citation. A committed outcome cannot
    # be offered again to a replacement as if it were a new pending Event.
    producer_key: AbilityKey | None = None
    completed: bool = False
    # Supplied damage can have no producer key. Keep its pending form
    # distinct from a separately supplied observation even after rebinding.
    pending_damage: bool = False
    announcement: AnnouncedValue | ActionValues | None = None
    selection: SearchWitness | None = None
    participants: ParticipantEvidence | None = None
    payment_roles: PaymentRoles | None = None
    # Only a completed production with its mana and Event payments may
    # be allocated. A legal output in isolation can still be observed.
    funded_by: ManaFunding | None = None
    # The entrant's own rule can read a different collection from the effect putting it into play.
    population: Population | None = None
    graveyard: Graveyard | None = None

    def guard_facts(self) -> dict:
        """Use the payment's participant frame only for predicate evaluation."""
        return self.payment_roles.project(self.facts) if self.payment_roles else self.facts

    def context(self):
        """Keep the incoming occurrence and both snapshots together."""
        from pipeline.transforms.strategy.typed_guards import PredicateContext

        return PredicateContext(
            self.guard_facts(),
            self.objects,
            self.resolution,
            self.cause,
            self.action,
            self.trigger.context() if self.trigger else None,
            event=self.event,
            announcement=self.announcement,
            completed_key=self.producer_key if self.completed else None,
        )

    def _dealer_facts(self, facts: dict) -> dict:
        """Resolve local source characteristics on the dealer alone, never on the holder."""
        dealer = facts.get('dealer')
        if not isinstance(dealer, str) or not dealer.strip():
            return {**facts, 'controller': None, 'commander': None}
        role = self.objects.get(dealer, {}).get('role')
        commander = role == 'commander' if role in ('main', 'commander') else facts.get('dealer_commander')
        return {**facts, 'controller': facts.get('dealer_controller'), 'commander': commander}

    def _cast_objects(self) -> dict[str, dict]:
        """Fill a missing stack value from this cast's printed X, never from mana spent."""
        from pipeline.transforms.strategy.casting_costs import SelectedCost
        from pipeline.transforms.strategy.regulations import announced_face
        from pipeline.transforms.strategy.typed_guards import _citation, supply

        action = _citation(self.action)
        obj = self.facts.get('object')
        if (
            not action
            or action.holder is not None
            or action.grant is not None
            or not isinstance(obj, str)
            or obj != str(action.position)
            or self.facts.get('source') != obj
            or self.facts.get('zone') != 'stack'
            or (self.cause is not None and _citation(self.cause) != action)
        ):
            return self.objects
        face = self.objects.get(obj, {})
        mana = face.get('mana_cost')
        if 'cmc' in face or not isinstance(mana, str) or '{X}' not in mana or face.get('card_faces'):
            return self.objects
        try:
            x = supply(frozenset({'announcement.X'}), self.context()).get('announcement.X')
            if type(x) is not int:
                return self.objects
            base = SelectedCost(base_mana=mana.replace('{X}', '{0}'), modes=(), additional=()).total_mana
            if base is None:
                return self.objects
            current = announced_face(dict(face, cmc=base), x)
        except (ValueError, OverflowError):
            return self.objects
        return {**self.objects, obj: current}

    def flying_restriction(self) -> bool | None:
        """CR 702.9b. Check only flying on a proposed pair, before the block happens."""
        if self.event != 'creature-becomes-blocked' or self.completed:
            return None
        first, second = (_identity(self.facts.get(name)) for name in ('object', 'second'))
        if not first or not second or first == second or self.facts.get('attacker', first) != first:
            return None
        attacker, blocker = self.objects.get(first, {}), self.objects.get(second, {})
        if attacker.get('attacking') is not True or blocker.get('blocking') is not True:
            return None
        from pipeline.transforms.strategy.combat_events import flying_prohibition

        return flying_prohibition(attacker, blocker)

    def check(self, port: Endpoint, *, holder: str | None, producer: bool = False) -> bool | None:
        """Return True only when all predicates hold on the same subject."""
        matched = self._check_predicates(port, holder=holder, producer=producer)
        if isinstance(port, DoubledMana) and port.doubling.guards:
            # The original guard must see the player, never the source
            # permanent's characteristics. The action evidence is shared.
            facts = dict(self.facts, object=self.facts.get('actor'))
            original = replace(self, event=port.doubling.event, facts=facts)
            return conjunction((matched, original.check(port.doubling, holder=holder, producer=producer)))
        # Even complete Event facts cannot identify the activation that paid.
        return conjunction((matched, None)) if isinstance(port, PaidCast) else matched

    def _check_predicates(self, port: Endpoint, *, holder: str | None, producer: bool = False) -> bool | None:
        """Evaluate the participant filters independently of a cast's allocation."""
        if self.event == 'creature-attacks' and not producer and port.event == 'became-tapped':
            # CR 508.1f. Only the declaration can cause this tap. Project
            # the transition on the attacker, keeping the same occurrence.
            from pipeline.transforms.strategy.cel_predicates import compare_values

            attacker = _identity(self.facts.get('object'))
            face = self.objects.get(attacker, {}) if attacker else {}
            tap = replace(self, event=port.event, facts=dict(self.facts, tapped=True), trigger=self)
            return conjunction(
                (
                    attack_evidence(self.facts, declaration=True),
                    compare_values('eq', self.facts.get('declared'), True, strict=True),
                    compare_values('eq', face.get('tapped'), False, strict=True),
                    compile_fragment('t:creature -kw:vigilance')(face),
                    tap.check(port, holder=holder),
                )
            )
        entry = None
        # A specialized entry is also a permanent entering. The reverse
        # projection needs the entrant's effective characteristics.
        if COMBAT_GROUPS.get(port.event, port.event) != self.event and (
            producer or port.event != 'permanent-enters-battlefield' or self.event not in BATTLEFIELD_ENTRY_EVENTS
        ):
            from pipeline.transforms.strategy.conditional_edges import PermanentEntry

            if producer or not isinstance(port, PermanentEntry):
                return False
            entry = port
        from pipeline.transforms.strategy.cel_predicates import compare_values, disjunction
        from pipeline.transforms.strategy.typed_guards import PredicateContext

        # A grouped listener can see a qualifying member, never an authored
        # group payload. Only the graph can count the distinct occurrences.
        results: list[bool | None] = []
        supplied = self.facts
        if producer and port.event == 'ability-activated' and self.participants:
            from pipeline.transforms.strategy.ability_contract import ActivatedAbility
            from pipeline.transforms.strategy.ability_selection import is_targeting, slot_bounds

            proof = self.participants
            edge = proof.edge
            if edge.object_id != holder or self.action not in (None, edge.source_id):
                return False
            if isinstance(edge.declaration, ActivatedAbility):
                slots = edge.declaration.targets
            elif (
                edge.declaration is None
                and edge.keyword_rule
                and edge.kind == 'activated'
                and edge.output is not None
                and edge.output.event == self.event
                and edge.targets is False
                and not proof.assignments
                and not proof.pools
            ):
                # An intrinsic, untargeted activation still binds its player.
                # A supplied seat does not create a selection.
                slots = []
            else:
                return False
            if self.action is None:
                results.append(None)
            # The port has no graph for checking participant characteristics.
            # Check only the declared bounds and the reported number selected.
            count = 0
            for slot in slots:
                if not is_targeting(slot) or slot.mode not in (None, edge.mode):
                    continue
                group = proof.assignments.get(slot.id)
                if group is None:
                    results.append(None)
                    continue
                lower, upper = slot_bounds(slot)
                if (lower is not None and len(group) < lower) or (upper is not None and len(group) > upper):
                    return False
                count += len(group)
            if 'target_count' in supplied and None not in results:
                results.append(compare_values('eq', supplied['target_count'], count, strict=True))
        if entry:
            entrant = _identity(supplied.get('object'))
            results.append(entry.accepts_entry(self.event, self.objects.get(entrant, {}) if entrant else {}))
        if producer and self.event == 'spell-cast' and 'target_count' in supplied:
            from pipeline.transforms.strategy.conditional_edges import AuraCast

            # CR 115.1b. Multiple enchant clauses restrict the same target.
            if isinstance(port, AuraCast):
                results.append(compare_values('eq', supplied['target_count'], 1, strict=True))
        if self.event == 'became-target' and (
            (port.origin and supplied.get('kind') == 'player')
            or (port.subject == 'player' and supplied.get('origin') is not None)
        ):
            # A player cannot occupy a zone, whether the zone comes from the selector or the proposal.
            return False
        if port.event == 'creature-attacks':
            results.append(attack_evidence(supplied, declaration=True))
            # CR 302.6. Only a proposed declaration needs readiness evidence.
            # Haste belongs to the effective attacker at this declaration.
            if producer and not self.completed and 'entered_this_turn' in supplied:
                attacker = _identity(supplied.get('object'))
                before = self.objects.get(attacker, {}) if attacker else {}
                results.append(
                    disjunction(
                        (
                            compare_values('eq', supplied['entered_this_turn'], False, strict=True),
                            compile_fragment('kw:haste')(before),
                        )
                    )
                )
            # CR 508.1f and 702.20. A proposed tap at declaration belongs
            # to this attacker. Listening to a completed attack needs no tap.
            if producer and not self.completed and 'tapped' in supplied and self.resolution is not None:
                attacker = _identity(supplied.get('object'))
                before = self.objects.get(attacker, {}) if attacker else {}
                after = self.resolution.get(attacker, {}) if attacker else {}
                results.extend(
                    (
                        compare_values('eq', before.get('tapped'), False, strict=True),
                        compare_values('eq', after.get('tapped'), supplied['tapped'], strict=True),
                        compare_values(
                            'eq', compile_fragment('-kw:vigilance')(before), supplied['tapped'], strict=True
                        ),
                    )
                )
        if port.event in COMBAT_GROUPS or port.event == 'creature-unblocked':
            if producer:
                return False
            eligible, supplied = member_evidence(port, self)
            results.append(eligible)
        if self.payment_roles:
            supplied = self.payment_roles.project(supplied)
        facts = {**supplied, 'listener': holder}
        if CANONICAL and producer and self.event == 'discard':
            # CR 400.3, 701.9a. The discarding player owns the card in
            # hand, regardless of who instructed the discard. As for a
            # payment, compare relative sides here, never a seat to a side.
            for key in ('owner', 'object_owner'):
                if facts.get(key) in ('you', 'opponent'):
                    results.append(compare_values('eq', facts[key], facts.get('actor')))
        if (
            self.event == 'became-target'
            and facts.get('actor') is not None
            and facts.get('targeting_controller') is not None
        ):
            # Both fields identify the targeting action's controller. The
            # target's controller and a player changing targets are independent.
            results.append(compare_values('eq', facts['actor'], facts['targeting_controller'], strict=True))
        if producer and self.event == 'became-target' and 'target_count' in facts:
            from pipeline.transforms.strategy.targeting import AuraTarget

            if isinstance(port, AuraTarget):
                results.append(compare_values('eq', facts['target_count'], 1, strict=True))
        if producer and port.is_battlefield_entry:
            from pipeline.transforms.strategy.attachment_rules import AuraEntry

            if isinstance(port, AuraEntry):
                results.append(port.accepts_recipient(self))
        if self.event == 'card-enters-graveyard' and port.subject == 'self' and not port.origin and not producer:
            # A from-anywhere observation names the graveyard's owner. A
            # supplied former controller cannot override that assignment.
            for name in ('owner', 'object_owner'):
                if facts.get(name) is not None:
                    results.append(compare_values('eq', facts[name], facts.get('actor')))
        if self.event == 'damage-prevented':
            # A prevention attempt is not an Event. CR 615.12 permits
            # applying a shield to unpreventable damage with zero prevented.
            amount = facts.get('amount')
            results.append(None if amount is None else type(amount) is int and compare_values('gt', amount, 0))
            if port.amount is not None:
                results.append(compare_values('eq', amount, port.amount, strict=True))
            from pipeline.transforms.strategy.damage_rules import recipient

            results.append(recipient(self))
            dealer = facts.get('dealer')
            if not isinstance(dealer, str) or not dealer.strip() or dealer == 'player':
                results.append(None)
            if port.subject == 'player':
                results.append(compare_values('eq', facts.get('victim_type'), 'player'))
            elif port.subject != 'any' or port.fragment:
                results.append(compare_values('ne', facts.get('victim_type'), 'player'))
        if producer and self.event == 'land-enters-battlefield' and port.subject == 'self' and port.origin == 'hand':
            # The ordinary hand play is a special action (CR 305.1). A listener
            # on land entry alone makes no assertion about how the land arrived.
            results.append(compare_values('eq', facts.get('cast', False), False, strict=True))
        if producer and (port.is_battlefield_entry or self.event == 'life-total-set'):
            role = 'attack_target' if port.is_battlefield_entry else 'object'
            if any('event.trigger_destination' in g.names for g in port.guards):
                # Only the incoming attack can bind this role. A side or a
                # value supplied by the result itself cannot identify a seat.
                trigger = self.trigger
                facts['trigger_destination'] = None
                facts[role] = _identity(facts.get(role))
                if trigger:
                    if self.action and trigger.action and self.action != trigger.action:
                        return False
                    event = 'creature-attacks' if port.is_battlefield_entry else 'creature-unblocked'
                    attack = Endpoint(event=event, subject='self', actor='you', fragment='')
                    results.append(trigger.check(attack, holder=facts.get('source')))
                    results.append(compare_values('eq', trigger.facts.get('attack_target_kind'), 'player'))
                    if port.is_battlefield_entry:
                        results.append(compare_values('eq', trigger.facts.get('attack_target_actor'), 'opponent'))
                    facts['trigger_destination'] = _identity(trigger.facts.get('attack_target'))
        if producer and self.event == 'damage-dealt':
            # Only the incoming occurrence can supply a referenced dealer.
            if any('event.trigger_dealer' in g.names for g in port.guards):
                if self.trigger and self.action and self.trigger.action and self.trigger.action != self.action:
                    return False
                dealer = self.trigger.facts.get('dealer') if self.trigger else None
                facts['trigger_dealer'] = dealer if isinstance(dealer, str) else None
                facts['trigger_event'] = self.trigger.event if self.trigger else None
            # An effect that deals damage never produces the combat damage Event (CR 120.2).
            if facts.get('combat') is True:
                return False
            player = facts.get('victim_type') == 'player'
            if facts.get('victim_type') and player != (port.subject == 'player'):
                return False
            if (
                port.amount is not None
                and 'amount' in facts
                and compare_values('eq', facts['amount'], port.amount, strict=True) is not True
            ):
                return False
        if origin := _ORIGIN.get(self.event):
            if facts.get('origin') not in (None, origin):
                return False
            facts['origin'] = origin
        # Check the observed move even on a port with an implicit destination.
        # A replaced discard or sacrifice can still occur with a different destination.
        implied = RESULT_ZONE.get(self.event)
        if implied and self.event not in ('discard', 'permanent-sacrificed'):
            if facts.get('destination') not in (None, implied):
                return False
            # CEL sees the same destination on direct and derived ports.
            facts['destination'] = implied
        destination = port.destination
        if destination and facts.get('destination') is None:
            # A producer declares its own move. A listener needs independent
            # evidence for any destination the Event itself does not imply.
            facts['destination'] = destination if producer else implied
        # A token that left the battlefield cannot move again, including
        # via an entry port rather than a move-from-exile port (CR 111.8).
        if facts.get('token') is True and (
            self.event == 'card-moved-from-exile'
            or (port.is_battlefield_entry and (facts.get('origin') or port.origin) in ('exile', 'graveyard'))
        ):
            return False
        obj = facts.get('object')
        if (
            producer
            and port.subject == 'player'
            and (
                self.event in ('search-library', 'library-shuffled')
                or (self.event == 'draw-a-card' and 'source_controller' in facts)
            )
        ):
            # A side alone cannot name a seat. The caster need not still control the spell.
            if obj in ('you', 'opponent'):
                results.append(compare_values('eq', obj, facts.get('actor')))
            elif obj != 'player' and port.actor == 'you' and (holder is not None or 'source_controller' in facts):
                # A holder-free port check can test the declared side alone.
                controller = _identity(facts.get('source_controller'))
                results.append(compare_values('eq', _identity(obj), None if controller == 'you' else controller))
        if port.guards and port.subject != 'player' and isinstance(obj, str) and obj.strip():
            # The actor of an entry is the entrant's controller. Targeting has
            # separate actors for the selecting spell and the selected permanent.
            if port.is_battlefield_entry and facts.get('actor') in ('you', 'opponent'):
                if facts.get('object_controller', facts['actor']) != facts['actor']:
                    return False
                facts['object_controller'] = facts['actor']
            # Both guard spellings refer to the same object, including in $references.
            if self.event == 'counter-placed' and facts.get('object_controller') is not None:
                controller = facts['object_controller']
                if 'controller' in facts and compare_values('eq', facts['controller'], controller) is not True:
                    return False
                facts['controller'] = controller
            object_owner = facts.get('object_owner', facts.get('owner'))
            if object_owner is not None:
                if facts.get('owner', object_owner) != object_owner:
                    return False
                facts['owner'] = facts['object_owner'] = object_owner
        if producer and self.trigger and self.event in ('permanent-attached', 'permanent-enters-battlefield'):
            from pipeline.transforms.strategy.attachment_roles import AuraPort

            if isinstance(port, AuraPort):
                results.append(port.matches(self, holder))
        if producer and port.origin == 'library':
            from pipeline.transforms.strategy.library_evidence import LibraryEndpoint

            if isinstance(port, LibraryEndpoint):
                results.append(port.move_matches(self))
        if port.subject in ('self', 'other'):
            owner = facts.get('source') if producer else holder
            results.append(
                compare_values('eq' if port.subject == 'self' else 'ne', obj, owner)
                if isinstance(obj, str) and isinstance(owner, str)
                else None
            )
        for key, required in (
            ('actor', port.actor),
            ('origin', port.origin),
            ('destination', destination),
            ('ordinal', port.ordinal),
            ('token', port.token),
        ):
            if required is None or required == 'either':
                continue
            actual = facts.get(key)
            results.append(compare_values('eq', actual, required, strict=True))
        objects = self._cast_objects() if self.event == 'spell-cast' and self.announcement else self.objects
        snapshot = self.resolution if port.snapshot == 'resolution' else objects
        subject = (snapshot or {}).get(obj, {}) if isinstance(obj, str) else {}
        results.append(compile_fragment(port.fragment)(subject))
        # CR 702.9b. Only a proposed pair binds a blocker. A listener on the
        # attacker alone or a completed block says nothing about declaration legality.
        if (
            self.event == 'creature-becomes-blocked'
            and not self.completed
            and port.snapshot == 'objects'
            and any(g.slot == 'second' and g.snapshot == 'objects' for g in port.guards)
        ):
            second = _identity(facts.get('second'))
            blocker = self.objects.get(second, {}) if second else {}
            if subject.get('attacking') is True and blocker.get('blocking') is True:
                if 'attacker' in facts:
                    results.append(compare_values('eq', facts['attacker'], obj))
                results.append(compare_values('eq', self.flying_restriction(), False))
        # Typed source references name the holder of the checked ability.
        # The Event's immediate producing ability has a separate cause operand.
        incoming = self.trigger.context() if self.trigger else None
        if producer and self.event == 'damage-dealt' and self.resolution and incoming:
            from pipeline.transforms.strategy.damage_rules import PreventionReceipt

            if isinstance(self.trigger, PreventionReceipt):
                incoming = replace(incoming, facts=self.trigger.controller_facts(self.resolution))
        context = PredicateContext(
            {**facts, 'source': facts.get('source') if producer else holder},
            objects,
            self.resolution,
            self.cause,
            self.action,
            incoming,
            event=self.event,
            announcement=self.announcement,
        )
        for guard in port.guards:
            bound = facts
            if (
                guard.slot == 'dealer'
                and self.event in ('damage-dealt', 'combat-damage-dealt', 'damage-prevented')
                and guard.names.intersection({'event.commander', 'event.controller'})
            ):
                bound = self._dealer_facts(facts)
            results.append(guard.check(bound, objects, self.resolution, context=context))
        return conjunction(results)


def graveyard_listener_facts(facts: dict) -> dict:
    """A self trigger from anywhere sees the owner as its actor (CR 400.3, 603.3a)."""
    from pipeline.transforms.strategy.targeting import relative

    owner = facts.get('object_owner', facts.get('owner'))
    view = dict(facts, actor=owner)
    if owner == 'opponent':
        # A borrowed card's own "you" is relative to its owner in the graveyard.
        for key in (
            'actor',
            'owner',
            'object_owner',
            'controller',
            'object_controller',
            'object_controller_before_move',
        ):
            if (seat := view.get(key)) and seat in ('you', 'opponent'):
                view[key] = relative(seat, True)
    return view
