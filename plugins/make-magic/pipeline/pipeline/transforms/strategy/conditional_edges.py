"""Join Event producers to listeners on the same participant, without a board or model.

The rows are static *possibilities*. An edge says what a card can supply
under the cited conditions. It never asserts that a spell resolved, an
activation was paid for, or a strategy is reachable in a particular game.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

from pipeline.transforms.strategy import replacement_rules
from pipeline.transforms.strategy.ability_inheritance import InheritedActivation, inherited_grant
from pipeline.transforms.strategy.ability_permissions import PermissionBranch
from pipeline.transforms.strategy.assets import StrategyAssets, load_assets
from pipeline.transforms.strategy.attachment_roles import (
    Participant,
    attached_role,
    aura_entries,
    bind_aura_ports,
    check_port,
    linked_role,
    participants,
)
from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.branch_coverage import counter_kind, entry_status
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS, card_input, fresh
from pipeline.transforms.strategy.card_rules import (
    BATTLEFIELD_ENTRY_EVENTS,
    FACE_DOWN_ENTRIES,
    Branch,
    Endpoint,
    RequiredEvent,
)
from pipeline.transforms.strategy.casting_costs import SelectedCost
from pipeline.transforms.strategy.cel_program import Program, search_condition
from pipeline.transforms.strategy.combat_events import COMBAT_GROUPS, COMBAT_PROJECTIONS
from pipeline.transforms.strategy.copy_holders import CopySource, bind_actions
from pipeline.transforms.strategy.derive_card_attributes import derive_full_card_attributes
from pipeline.transforms.strategy.enablement import Enablement, counter_goal, enablements
from pipeline.transforms.strategy.event_evidence import Ability as Ability
from pipeline.transforms.strategy.event_evidence import (
    AbilityKey,
    ActionId,
    DoubledMana,
    ManaFunding,
    after_parent,
    graveyard_listener_facts,
)
from pipeline.transforms.strategy.event_evidence import Observation as Observation
from pipeline.transforms.strategy.fragments import PERMANENT as _PERMANENT
from pipeline.transforms.strategy.fragments import compile_fragment, has_positive_type
from pipeline.transforms.strategy.graph_builder import CANONICAL, direct_enabled
from pipeline.transforms.strategy.instructions import CardRecord, Instructions
from pipeline.transforms.strategy.named_counters import PLAYER_COUNTERS, declared_counter_kind, placement_alias
from pipeline.transforms.strategy.provision_exchange import JointOutcome
from pipeline.transforms.strategy.rule_departures import Departure, DepartureEvidence, departure
from pipeline.transforms.strategy.selected_face import bind_transform_value, present_face
from pipeline.transforms.strategy.targeting import (
    Targeting,
    assignments,
    legal_target,
    relative,
    selected_attachment,
    selected_result,
    selections,
)
from pipeline.transforms.strategy.token_card import TokenCard
from pipeline.transforms.strategy.token_derivation import Death, Token, expand_tokens, token_mana_abilities
from pipeline.transforms.strategy.token_rules import definitions, token_type_line
from pipeline.transforms.strategy.trigger_links import TriggerWitnesses, matches_trigger
from pipeline.transforms.strategy.trigger_links import result_key as _result_key

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Step
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.ability_restrictions import RestrictionCheck, RestrictionFacts
    from pipeline.transforms.strategy.casting_payments import Assessment, Unit
    from pipeline.transforms.strategy.combat_events import CombatMatches, EntryEvidence, TriggerMatches
    from pipeline.transforms.strategy.copy_holders import EntryChoice
    from pipeline.transforms.strategy.counted_choices import CountProposal
    from pipeline.transforms.strategy.damage_rules import NextPrevention
    from pipeline.transforms.strategy.delayed_draws import DelayedDraw, Upkeep
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.participant_assignments import (
        AssignmentResult,
        CandidatePool,
        Member,
        Population,
        PopulationValue,
    )
    from pipeline.transforms.strategy.payment_selection import PaymentRoles
    from pipeline.transforms.strategy.radiation import Radiation
    from pipeline.transforms.strategy.regulation_discovery import Proposal, Route
    from pipeline.transforms.strategy.regulations import Action, Regulation
    from pipeline.transforms.strategy.regulations import Source as RegulationSource
    from pipeline.transforms.strategy.ring_bearer import RingBearer
    from pipeline.transforms.strategy.target_responses import ResponseResult
    from pipeline.transforms.strategy.trigger_quantities import QuantityEvidence
    from pipeline.transforms.strategy.typed_guards import PredicateContext

# These restrictions belong to the Event regardless of which ability supplies it.
_NATIVE_EVENTS = {
    'land-enters-battlefield': 't:land',
    'creature-enters-battlefield': 't:creature',
    'artifact-enters': 't:artifact',
    'creature-attacks': 't:creature',
    'spell-cast': '-t:land',
}
_FACE_DOWN = FACE_DOWN_ENTRIES
_EVENT_TYPES = {
    **_NATIVE_EVENTS,
    'spell-copied': '-t:land',
    'spell-on-stack': '-t:land',
    'became-target': _PERMANENT,
    **dict.fromkeys(
        (
            'became-tapped',
            'untap',
            'permanent-enters-battlefield',
            'permanent-sacrificed',
            'permanent-destroyed',
            'permanent-returned',
            'permanent-leaves-battlefield',
            'permanent-dies',
        ),
        _PERMANENT,
    ),
}


@dataclass(frozen=True)
class Path:
    """The subject can be a fetched land, the holder itself, a player or a new token."""

    source: Ability
    target: Ability
    event: str
    subject: str
    position: int | None
    producer: Endpoint
    listener: Endpoint
    support: Ability | None = None
    origin_support: Ability | None = None
    player_role: str | None = None
    linked: Participant | None = None
    attachment_routes: tuple[Ability, ...] = ()
    inherited: Participant | None = None
    targeting: Targeting | None = None
    targeting_action: AbilityKey | None = None
    prerequisite: RequiredEvent | None = None
    result_binds_input: bool = False
    # A player can be identified by the last controller of a particular
    # permanent. Keep that earlier participant distinct from the player.
    prior_object: tuple[Literal['printed'], int] | tuple[Literal['token', 'linked'], AbilityKey] | None = None

    delayed_draw: DelayedDraw | None = None
    # A follow-up keeps its exact incoming Event and explicitly supplied snapshot.
    trigger_observation: Observation | None = field(default=None, repr=False)
    resolution: dict[str, dict] | None = field(default=None, repr=False)

    @property
    def participant(self) -> tuple | None:
        if self.player_role and self.producer.subject == 'player':
            return ('player', self.player_role)
        if self.position is not None:
            return ('printed', self.position)
        if self.producer.subject == 'created':
            return ('token', self.source.created_by or self.source.key)
        if self.support and self.support.output and self.support.output.is_battlefield_entry:
            return ('linked', self.support.key)
        if self.support and self.support.output and self.support.output.event == 'token-created':
            return ('token', self.support.key)
        return None

    @property
    def follows_dealer(self) -> bool:
        return self.producer.event == 'damage-dealt' and any(
            g.links('dealer', 'trigger_dealer') for g in self.producer.guards
        )

    def continues_to(self, step: Path) -> bool:
        """Keep the required participants and their provenance across this branch."""
        if not replacement_rules.compatible(self.target, step.source):
            return False
        if self.prerequisite or step.prerequisite:
            return False
        if step.targeting_action is not None and step.targeting_action != self.source.key:
            return False
        if step.follows_dealer and (
            self.target.key != step.source.key
            or not self.linked
            or self.linked.role != 'dealer'
            or self.linked != step.linked
            or not step.trigger_observation
            or step.trigger_observation.event != self.event
            or step.trigger_observation.cause != self.source.source_id
        ):
            return False
        if step.inherited is not None and step.inherited != self.linked:
            return False
        if not self.target.binds_input and not step.result_binds_input:
            return True
        if self.targeting and step.player_role:
            return self.targeting.controller == step.player_role
        return self.participant is not None and step.participant == self.participant

    @property
    def conditions(self) -> tuple[str, ...]:
        """Additional prerequisites travel with a possible interaction."""
        extra = ()
        if self.origin_support:
            extra = (
                *self.origin_support.conditions,
                f'Apply {self.origin_support.card} ({self.origin_support.branch}) in the source zone.',
            )
        if self.support and self.support is not self.source:
            extra = (*extra, *self.support.conditions, f'Apply {self.support.card} ({self.support.branch}) first.')
        if self.producer.event == 'permanent-sacrificed' and self.event in ('permanent-dies', 'card-enters-graveyard'):
            extra += ('The sacrificed permanent must reach the graveyard.',)
        if self.producer.event == 'power-doubled' and self.event == 'power-toughness-changed':
            extra += ('The power being doubled must be nonzero.',)
        if self.source.output and self.source.output.event == 'mana-doubled' and self.event == 'mana-produced':
            extra += ('The player must already have mana of the specified type.',)
        for ability, port in ((self.source, self.producer), (self.target, self.listener)):
            if role := attached_role(port):
                if role == 'object':
                    extra += (f'{ability.card} must be attached to {self.subject}.',)
                elif self.linked and self.linked.role == role:
                    extra += (f'{ability.card} must be attached to {self.linked.card}.',)
        if self.source.property_name == 'enchant':
            extra += (f'{self.source.card} enters attached to {self.subject}.',)
        if self.targeting and self.targeting.external:
            extra += ('An original spell or ability must be able to change a target to this permanent.',)
        return (*self.source.conditions, *extra, *self.target.conditions)


@dataclass(frozen=True)
class RequirementSupport:
    """A potential supplier is evidence for one prerequisite, never another trigger."""

    target: Ability
    requirement: RequiredEvent
    witnesses: tuple[Path, ...]
    unresolved: tuple[Path, ...]


@dataclass(frozen=True)
class ConditionalGraph:
    """Keep positive evidence separate from unresolved membership and missing source data."""

    paths: tuple[Path, ...] = ()
    unresolved: tuple[Path, ...] = ()
    incomplete: tuple[int, ...] = ()
    abilities: tuple[Ability, ...] = ()
    enablements: tuple[Enablement, ...] = ()
    tokens: tuple[Token, ...] = ()
    token_cards: tuple[TokenCard, ...] = ()
    requirements: tuple[RequirementSupport, ...] = ()

    # Keep the selected faces only when there is a response to evaluate.
    # An on-demand check avoids enumerating every pair of possible targets.
    _cards: tuple[dict, ...] = field(default=(), repr=False)
    _opposing: frozenset[int] = field(default_factory=frozenset, repr=False)
    source_gaps: tuple[Gap, ...] = ()

    _subjects: dict[AbilityKey, dict] = field(default_factory=dict, repr=False)
    _rules: AttachmentRules | None = field(default=None, repr=False, compare=False)
    _receipts: _Receipts | None = field(default=None, repr=False, compare=False)

    @property
    def inherited_activations(self) -> tuple[InheritedActivation, ...]:
        """Possible assignments of linked activated abilities to their qualified recipients."""
        from pipeline.transforms.strategy.ability_inheritance import inherited_activations

        return tuple(inherited_activations(self))

    def response(
        self,
        response: Ability,
        action: Ability,
        *,
        target: int | Literal['you', 'opponent'] | None = None,
        replacement: int | Member | None = None,
    ) -> ResponseResult:
        """Check one target of the original action. A token redirect names its holder by Member.

        Supply the holder's object_id, kind 'object', token=True and controller without a deck position.
        """
        from pipeline.transforms.strategy.target_responses import evaluate

        return evaluate(self, response, action, target, replacement)

    def with_property(self, slug: str, position: int | None = None) -> tuple[Ability, ...]:
        """A deck position selects its printed properties. The full inventory includes other holders."""
        return tuple(
            a
            for a in self.abilities
            if a.property_name == slug and (position is None or (a.position == position and not a.holder))
        )

    def action_branches(self, branch: Ability) -> tuple[Ability, ...]:
        """Return all payment and effect branches of one instruction on this holder."""
        if branch.action_id is None:
            return (branch,)
        return tuple(a for a in self.abilities if a.action_id == branch.action_id)

    def casting_cost(
        self, position: int, modes: Sequence[str] = (), *, pay_optional: bool | None = None, choice: str | None = None
    ) -> SelectedCost:
        """Price one proposed cast with a documented additional cost, before external modifiers."""
        for ref in self.abilities:
            if ref.position == position and ref.casting and not ref.holder:
                return ref.casting.select(ref.base_mana, modes, pay_optional=pay_optional, choice=choice)
        raise ValueError('No additional casting cost established for this position')

    @cached_property
    def _outgoing(self) -> dict[tuple[int, int, str], list[Path]]:
        index = defaultdict(list)
        for path in self.paths:
            index[path.source.key].append(path)
        for path in self.unresolved:
            if _reads_trigger(path):
                index[path.source.key].append(path)
        return dict(index)

    def downstream(self, path: Path, *, resolution: dict[str, dict] | None = None) -> tuple[Path, ...]:
        """Recheck a linked result against this incoming Event, never a sibling entrant.

        Printed characteristics cannot supply a resolution snapshot. Unresolved
        requirements remain unresolved even when an incoming Event is available.
        """
        steps = [step for step in self._outgoing.get(path.target.key, ()) if path.continues_to(step)]
        if not any(_reads_trigger(step) for step in steps):
            return tuple(steps)
        cards = list(self._cards)
        subject = _path_subject(path, cards, self._subjects)
        if subject is None or self._rules is None:
            return tuple(step for step in steps if not _reads_trigger(step))
        receipts = deepcopy(self._receipts)
        incoming: list[Observation] = []
        bound = replace(path, resolution=resolution if resolution is not None else path.resolution)
        _qualifies(bound, subject, cards, self._subjects, rules=self._rules, receipts=receipts, observations=incoming)
        result = []
        for step in steps:
            if not _reads_trigger(step):
                result.append(step)
                continue
            candidate = _path_subject(step, cards, self._subjects)
            if candidate is None:
                continue
            for observed in incoming:
                linked = replace(step, trigger_observation=observed, resolution=bound.resolution)
                if _qualifies(linked, candidate, cards, self._subjects, rules=self._rules, receipts=receipts) is True:
                    result.append(linked)
        return tuple(result)


def _reads_trigger(path: Path) -> bool:
    """Defer only the typed predicates with an explicit incoming supplier."""

    def reads(guard: Guard) -> bool:
        # Dealer continuations already carry an exact incoming observation.
        # Attaching that same witness again nests a cycle on every walk.
        bound = {'event.trigger_dealer', 'event.trigger_event'} if path.follows_dealer else set()
        return any(key.startswith(('trigger.', 'event.trigger_')) for key in guard.names - bound) or any(
            reads(nested) for branch in guard.any_of for nested in branch
        )

    return path.source.trigger_amount is not None or any(reads(guard) for guard in path.producer.guards)


def _path_subject(path: Path, cards: list[dict], subjects: dict[AbilityKey, dict]) -> dict | None:
    """Recover the same printed object or token used by the original candidate."""
    participant = path.participant
    if path.position is not None:
        return cards[path.position] if path.position < len(cards) else None
    if participant and participant[0] in ('token', 'linked'):
        return subjects.get(participant[1])
    if path.producer.subject == 'player':
        return {'name': path.player_role or path.producer.actor}
    return None


class AuraCast(Endpoint):
    """The printed Aura spell has one target, including when it enchants a player."""


def _native(card: dict, position: int) -> Iterator[tuple[Ability, Endpoint]]:
    """Normal use of a printed object. A search or a stack copy is a different producer."""
    types = card.get('type_line') or ''
    if '//' in types or card.get('card_faces'):
        return
    for event, fragment in {**_NATIVE_EVENTS, 'permanent-enters-battlefield': _PERMANENT}.items():
        if compile_fragment(fragment)(card):
            port = AuraCast if event == 'spell-cast' and compile_fragment('t:aura')(card) else Endpoint
            yield (
                Ability(card['name'], position, 0, event, types, card.get('oracle_id')),
                port(
                    event=event,
                    subject='self',
                    actor='you',
                    fragment='',
                    origin='hand' if event in ('spell-cast', 'land-enters-battlefield') else None,
                ),
            )


def candidate_events(output: Endpoint, *, native: bool = False) -> tuple[str, ...]:
    """Identify potential listeners. Each projection still needs its own participant evidence."""
    if projection := COMBAT_PROJECTIONS.get(output.event):
        return output.event, projection
    if output.event in ('spell-cast', 'spell-copied'):
        return output.event, 'spell-on-stack'
    if output.event == 'permanent-sacrificed':
        return output.event, 'permanent-dies', 'permanent-leaves-battlefield', 'card-enters-graveyard'
    if output.event == 'permanent-dies':
        return output.event, 'card-enters-graveyard'
    if output.event == 'card-exiled' and output.origin == 'battlefield':
        return output.event, 'permanent-leaves-battlefield'
    if output.event == 'power-doubled':
        return output.event, 'power-toughness-changed'
    if output.event in _FACE_DOWN:
        return output.event, 'creature-enters-battlefield', 'permanent-enters-battlefield'
    if output.event in BATTLEFIELD_ENTRY_EVENTS:
        # Native play already supplies one port per printed type. A placement
        # supplies one port and can satisfy several listeners on the same object.
        if native:
            return (output.event,)
        # Visit the declared event first to retain the order of existing witnesses.
        return (output.event, *(event for event in BATTLEFIELD_ENTRY_EVENTS if event != output.event))
    if output.event == 'token-created' or output.is_battlefield_entry:
        return (output.event, *BATTLEFIELD_ENTRY_EVENTS)
    return (output.event,)


def event_accepts(
    event: str,
    subject: dict,
    projection: str | None = None,
    *,
    token: bool | None = None,
    listener: Endpoint | None = None,
) -> bool | None:
    """The same participant must qualify for both the source Event and its projection."""
    if token and projection == 'card-enters-graveyard':
        return False  # A token can die but is never a card (CR 111.6).
    if event in _FACE_DOWN and projection and projection != event:
        subject = _face_down_card(event)
    restrictions = [_EVENT_TYPES.get(event, '')]
    if projection and projection != event:
        restrictions.append(_EVENT_TYPES.get(projection, ''))
        if event == 'permanent-sacrificed' and projection == 'permanent-dies':
            # CR 700.4 defines the battlefield-to-graveyard move. Use the
            # departing object's explicit type filter when the listener
            # supplies one. Bare projections retain the creature restriction.
            if (
                listener
                and listener.event == projection
                and listener.origin == 'battlefield'
                and listener.snapshot == 'objects'
                and has_positive_type(listener.fragment)
            ):
                restrictions.append(listener.fragment)
            else:
                restrictions.append('t:creature')
    return conjunction(compile_fragment(fragment)(subject) for fragment in restrictions)


def _face_down_card(event: str) -> dict:
    """Entry characteristics only. The producer still selects the original card."""
    return {
        'type_line': 'Creature',
        'power': '2',
        'toughness': '2',
        'colors': [],
        'cmc': 0,
        'name': '',
        'mana_cost': '',
        'oracle_text': 'Ward {2}' if event == 'card-cloaked' else '',
    }


def _occurrence(path: Path, subject: dict) -> dict:
    """Facts explicitly supplied by the instruction, never an assumed board state."""
    if path.producer.subject == 'created':
        from pipeline.transforms.strategy.battle_cry import entry_facts

        return entry_facts(path.source)
    if path.source.tapped is not None and path.producer.is_battlefield_entry:
        return {'tapped': path.source.tapped}
    if path.source.keyword_rule == 'battle-cry' and path.producer.event == 'power-toughness-changed':
        # The conditional route retains this requirement. Only a supplied resolution proves a recipient.
        return {'attacking': True}
    if path.event in ('mana-produced', 'ability-activated'):
        source = path.source
        return {
            # A card may have several activations. Only the activated ability supplies its keyword.
            'keyword': source.keyword_rule if path.event == 'ability-activated' else None,
            'mana_ability': source.is_mana_ability,
            'tapped_for_mana': source.is_mana_ability
            if source.kind == 'activated' and source.cost and source.cost.tap
            else False,
        }
    if path.event == 'damage-dealt' and path.producer.amount is not None:
        return {'amount': path.producer.amount}
    if path.event in ('counter-placed', 'counter-removed'):
        return {'counter_kind': path.source.counter_kind}
    if (
        path.event == 'draw-a-card'
        and path.source.trigger
        and path.source.trigger.event in ('combat-damage-dealt', *COMBAT_GROUPS)
    ):
        return {'first_in_own_draw_step': False}
    if path.producer.is_battlefield_entry:
        if (status := entry_status(path.source.evidence)) is not None:
            return {'tapped': status}
        if any(
            line.lower() in ('this land enters tapped.', 'this artifact enters tapped.', 'this creature enters tapped.')
            for line in (subject.get('oracle_text') or '').splitlines()
        ):
            return {'tapped': True}
    return {}


def _path_evidence(path: Path, receipts: _Receipts | None) -> bool | None:
    """Check required bindings outside the two ports joined by this occurrence."""
    if receipts and receipts.unresolved_payments:
        for edge in (path.source, path.target):
            if edge.payment_id and edge.payment_id in receipts.unresolved_payments:
                return None
    # Never evaluate a source trigger or a subsequent result on the
    # joining subject. A declared gap still limits the whole route.
    for endpoint in (path.source.trigger, path.target.output):
        if endpoint and any(g.needs_evidence for g in endpoint.guards):
            return None
    return True


def _qualifies(
    path: Path,
    subject: dict[str, Any],
    cards: list[dict],
    holders: dict[AbilityKey, dict],
    death: Observation | None = None,
    rules: AttachmentRules | None = None,
    evidence: list[Ability] | None = None,
    receipts: _Receipts | None = None,
    matches: list[_Match] | None = None,
    absent_grants: Sequence[Ability] = (),
    observations: list[Observation] | None = None,
) -> bool | None:
    """Use one witness for both ends. Either denotes a domain of possible actors."""
    out, need = path.producer, path.listener
    if not receipts and any(a.after or a.after_filters or a.counted_exile for a in (path.source, path.target)):
        return None
    if path.target.binds_mana_source and (
        path.source.spends_holder or (receipts and path.source.payment_id in receipts.returned_holders)
    ):
        return False
    if receipts and any(
        a.holder in receipts.creators and not receipts.creators[a.holder]
        for a in (path.source, path.target)
        if a.holder
    ):
        return False
    if not path.prerequisite and not matches_trigger(path.source, path.target, out, path.target.trigger_from):
        return False
    holder_kind = 'linked' if path.target.linked_face else 'token'
    if path.target.holder and need.subject == 'self' and path.participant != (holder_kind, path.target.holder):
        return False
    # Native use establishes a potential attacker, never a declaration or
    # destination. Only combat_triggers can bind the actual player and group.
    if path.event in COMBAT_GROUPS:
        return None
    # An unrestricted dealer trigger observes damage even when the victim is a player.
    any_victim = (
        out.event == 'damage-dealt'
        and out.subject == 'player'
        and need.subject == 'any'
        and not need.fragment
        and attached_role(need) == 'dealer'
    )
    if (out.subject == 'player') != (need.subject == 'player') and not any_victim:
        return False
    if path.event in ('spell-cast', 'spell-copied', 'spell-on-stack') and '{X}' in (subject.get('mana_cost') or ''):
        subject = {**subject, 'cmc': None}
    face_down = out.event in _FACE_DOWN and path.event != out.event
    if face_down and path.position == path.target.position and not path.target.holder:
        # A face-down card cannot listen through a printed ability (CR 701.40a, 701.58a).
        return False
    participant = path.participant
    token = participant is not None and participant[0] == 'token'
    # Creator, holder and affected object have distinct identities even on the same Oracle line.
    key = (
        f'{participant[0]}:{participant[1]}'
        if participant and participant[0] in ('token', 'linked')
        else str(path.position)
        if path.position is not None
        else out.subject
    )
    # A supplied movement binds one object on one branch, including for
    # prerequisites without a listener. Never lend its snapshot to a sibling.
    movement = receipts.movements.get(path.source.key) if receipts and out is path.source.output else None
    if movement:
        succeeded, member = movement
        if succeeded is not True:
            return succeeded
        if member is None:
            return None
        if token or member.token:
            if not token or not participant or member.identity != f'token:{participant[1]}':
                return False
        elif path.position != member.position:
            return False
        if member.resolution is not None:
            subject = member.resolution
            path = replace(path, resolution={key: subject})
    # A graveyard target is a card of any eligible type, outside battlefield protection rules.
    if out.event == 'became-target' and out.origin == 'graveyard':
        base = not token
    else:
        base = event_accepts(out.event, subject, path.event, token=token, listener=need)
    if base is False:
        return False
    if (
        path.source.cost
        and path.source.cost.additional
        and path.source.cost.additional.requires_x_limit(path.source.line)
    ):
        base = None
    source = path.source.object_id
    listener = '' if path.target is _RECEIPT else path.target.object_id
    objects = {source: path.source.subject(cards, holders)}
    if listener:
        objects[listener] = path.target.subject(cards, holders)
    objects[key] = subject
    owner = 'either'
    if path.support and path.support.output and path.support.output.event == 'token-created':
        owner = path.support.output.actor
    if receipts:
        out = receipts.holder_port(path.source, out)
        need = receipts.holder_port(path.target, need)
    if path.event != 'permanent-dies':
        death = None
    if death:
        if key != death.facts['object']:
            return False
        objects.update(death.objects)
    occurrence = _occurrence(path, subject)
    linked = path.linked
    if linked and linked.object_id not in objects:
        if linked.object_id.isdecimal():
            objects[linked.object_id] = cards[int(linked.object_id)]
        elif path.trigger_observation and linked.object_id in path.trigger_observation.objects:
            objects[linked.object_id] = path.trigger_observation.objects[linked.object_id]
        else:
            return None

    def witness(actor: str) -> bool | None:
        if path.source.needs_trigger_witness and (
            not receipts or not receipts.triggers.allows(path.source, participant, actor)
        ):
            return False
        if path.targeting and actor != path.targeting.controller:
            return False
        controlling = path.targeting.object_controller if path.targeting else actor
        if owner not in ('either', controlling) or (death and death.facts.get('actor', actor) != actor):
            return False
        facts = {
            **(death.facts if death else {}),
            'actor': actor,
            'origin': out.origin,
            'destination': out.destination,
            'token': token,
            'ordinal': out.ordinal,
            'object': key,
            'object_name': subject.get('name'),
            'source': source,
        }
        if movement:
            # Both members must be owned and controlled by the acting player.
            facts.update(object_owner=actor, object_controller=actor)
        # This producer is the cost itself. Its verified scope allows a
        # card in hand to participate, independent of hand size or timing.
        if out.event == 'discard' and path.source.payment_evidence and path.source.payment_evidence.discard_hand:
            facts['discard_hand'] = True
        if out.event == 'damage-dealt' and out.subject == 'player':
            facts['victim_type'] = 'player'
        # A printed card keeps its deck owner through control changes (CR 108.3, 110.2).
        # A spell copy uses the original position only for provenance (CR 112.2).
        if participant and participant[0] == 'printed' and out.event != 'spell-copied':
            facts.setdefault('object_owner', facts.get('owner', 'you'))
        if path.event in BATTLEFIELD_ENTRY_EVENTS:
            # Under the native cast route a nonland can enter by resolving
            # as its own spell. Putting it onto the battlefield directly is
            # a different route, even when the result is the same permanent.
            if path.source.line == 0 and out.event in BATTLEFIELD_ENTRY_EVENTS:
                facts['cast'] = compile_fragment('-t:land')(subject)
            elif out.subject == 'created' or out.is_battlefield_entry:
                facts['cast'] = False
        # A sacrifice selects a permanent the payer controls (CR 701.21a).
        if path.source.payment_component and out.event == 'permanent-sacrificed':
            facts.setdefault('object_controller', actor)
        # A typed placement constrains the producer as well as the listener.
        if path.source.payment_component and out.event == 'counter-placed':
            facts.update(counter_kind=path.source.counter_kind, amount=path.source.quantity, object_controller=actor)
        elif path.source.declaration and (out.event == 'counter-placed' or out.event in PLAYER_COUNTERS):
            facts['counter_kind'] = path.source.counter_kind
        for key_fact in ('tapped', 'attacking', 'declared'):
            if key_fact in occurrence:
                facts[key_fact] = occurrence[key_fact]
        if linked:
            # One permanent can deal damage to itself, but cannot have two
            # different controllers at that instant (CR 110.2).
            same = linked.object_id == key
            if same and linked.controller and linked.controller != actor:
                return False
            facts[linked.role] = linked.object_id
            facts[linked.role + '_controller'] = actor if same else linked.controller
        if inherited := path.inherited:
            if inherited.object_id != key or (inherited.controller and inherited.controller != actor):
                return False
            facts[inherited.role] = key
            facts[inherited.role + '_controller'] = actor
        # One Aura cannot be on two different permanents in the same occurrence.
        if (
            source == listener
            and (left := attached_role(out))
            and (right := attached_role(need))
            and facts.get(left)
            and facts.get(right)
            and facts[left] != facts[right]
        ):
            return False
        legal: bool | None = True
        if path.targeting:
            facts.update(path.targeting.facts(source))
            legal = (
                legal_target(rules, path.targeting, path.source, objects[source], subject, key, token, zone=out.origin)
                if rules
                else None
            )
        elif out.event == 'permanent-attached':
            if (
                rules
                and (path.source.keyword_rule == 'equip' or path.source.property_name == 'enchant')
                and not rules.targeted_allowed(key)
            ):
                return False
            facts.update(recipient=key, recipient_controller=actor)
            # The action can have a third-party source. Its holder need not be the attachment.
            legal = (
                rules.legal(
                    linked.object_id,
                    objects[linked.object_id],
                    None if out.subject == 'player' else subject,
                    recipient_id=key,
                    actor=('you' if actor == linked.controller else 'opponent') if linked.controller else None,
                    token=token,
                )
                if rules and linked
                else None
            )
            if rules and linked:
                legal = conjunction((legal, selected_attachment(rules, path.source, out, facts, objects)))

        elif out.is_battlefield_entry and rules:
            if linked and linked.role == 'recipient':
                # Here the Aura enters. It is the main object and its recipient
                # is the second participant (CR 303.4i).
                legal = rules.legal(
                    key,
                    subject,
                    objects[linked.object_id],
                    recipient_id=linked.object_id,
                    actor=('you' if linked.controller == actor else 'opponent') if linked.controller else None,
                    token=False,
                )
            elif rules.attachment_entry(path.source, subject):
                # Separate results in one action do not establish a common object.
                legal = None

        def apply_support(ability: Ability, zone: str | None) -> bool | None:
            port = ability.output
            if not port:
                return False
            participant = ability.object_id
            context = Observation(
                port.event,
                {
                    **facts,
                    'source': participant,
                    'origin': zone,
                    'ordinal': port.ordinal,
                    'actor': controlling if port.event == 'token-created' else actor,
                },
                {**objects, participant: ability.subject(cards, holders)},
            )
            if port.subject == 'created':
                from pipeline.transforms.strategy.battle_cry import entry_facts

                # Creation precedes this selection. Only its own facts can witness its guards.
                context.facts.pop('attacking', None)
                context.facts.pop('declared', None)
                context.facts.update(entry_facts(ability))
            eligible = context.check(port, holder=listener, producer=True)
            # A definition is not a creation witness. Use the maker's own
            # assignment, never the target or controller of this later action.
            if receipts and ability.key in receipts.creators:
                role = receipts.creators[ability.key].get(controlling, False) if controlling is not None else None
                return conjunction((eligible, role))
            if not ability.from_results:
                return eligible
            support_path = replace(path, source=ability, producer=port, event=port.event, targeting=None)
            selected, _ = _selection(support_path, receipts, rules, context.facts, context.objects)
            return conjunction((eligible, selected))

        def characteristics(support: Ability | None) -> dict:
            # Crew already supplied the card type at attack declaration.
            if not support or not support.output or not support.output.granted_type or support.keyword_rule == 'crew':
                return objects
            line = subject['type_line']
            line += (' ' if '—' in line else ' — ') + support.output.granted_type
            return {**objects, key: {**subject, 'type_line': line}}

        # The search and entry can see different characteristics of the same card.
        effective = characteristics(path.support)
        producer_facts = facts
        if path.targeting and path.targeting.opposing_source:
            producer_facts = {
                **facts,
                **{
                    k: relative(facts[k], True)
                    for k in ('actor', 'targeting_controller', 'object_controller')
                    if facts[k] is not None
                },
            }
            if 'object_owner' in facts:
                producer_facts['object_owner'] = relative(facts['object_owner'], True)
        producer = Observation(
            out.event,
            producer_facts,
            characteristics(path.origin_support),
            path.resolution,
            cause=path.source.source_id,
            action=path.source.source_id,
            trigger=path.trigger_observation,
        )
        # A symbolic requirement keeps both alternatives available. A
        # contradiction on this occurrence rules out that particular path.
        if path.source.replacement and replacement_rules.enabled(path.source, producer) is False:
            return False
        if out.event != path.event:
            origin = out.origin if out.is_battlefield_entry or face_down else None
            if path.event in ('permanent-leaves-battlefield', 'card-enters-graveyard'):
                origin = 'battlefield'
            facts = {**facts, 'ordinal': None, 'origin': origin}
            # A sacrifice uses the controller. A from-anywhere trigger on
            # the resulting graveyard move observes its owner's graveyard.
            # Keep the original proposal intact for the producer check.
            if path.event == 'card-enters-graveyard' and path.listener.subject == 'self' and not path.listener.origin:
                facts = graveyard_listener_facts(facts)
        if face_down:
            effective = {**objects, key: _face_down_card(out.event)}
            facts['object_name'] = ''
        # CR 701.66a adds Creature after targeting. Only the listener for
        # this placement sees the new type. The card and its returns keep theirs.
        if (
            path.event == 'counter-placed'
            and path.source.from_results
            and path.source.branch.endswith('-earthbend-counter-placed')
            and compile_fragment('t:land -t:creature')(effective[key])
        ):
            types, dash, subtypes = effective[key]['type_line'].partition('—')
            line = f'{types.rstrip()} Creature {dash}{subtypes}'.rstrip()
            effective = {**effective, key: {**effective[key], 'type_line': line}}
        facts = {**facts, **occurrence}
        support = True
        if path.support and participant and participant[0] == 'linked':
            # A linked card enters only on a route with both moves already verified.
            support = controlling == 'you'
        elif path.support:
            zone = 'battlefield' if path.support.output and path.support.output.granted_type else None
            support = apply_support(path.support, zone)
        before = apply_support(path.origin_support, out.origin) if path.origin_support else True
        # A single continuous ability cannot be switched off in the other
        # zone to satisfy a negated type filter. Its recipient may differ.
        for omitted in absent_grants:
            applies = apply_support(omitted, out.origin if path.support else 'battlefield')
            if applies is True:
                return False
            if applies is None:
                support = conjunction((support, None))
        if path.targeting and path.target.keyword_rule == 'ward' and controlling == 'opponent':
            # A token the opponent creates reads "opponent" from its own side.
            relative_actor = relative(actor, True)
            facts = {**facts, 'actor': relative_actor, 'targeting_controller': relative_actor}
        # A delayed trigger may refer to the earlier target while its own
        # result selects a different object. Only bind the trigger's object
        # after rechecking the original selection, including protection.
        trigger_target = True
        if rules and path.target.kind == 'delayed' and any(g.links('object', 'target') for g in need.guards):
            prior = rules.prior_target(path.target)
            if prior and prior.output and prior.output.origin in (None, 'battlefield'):
                original = {
                    k: facts[k] for k in ('object', 'object_owner', 'object_name', 'actor', 'token') if k in facts
                }
                original['source'] = prior.object_id
                trigger_target = selected_result(rules, prior, prior.output, original, objects)
                if trigger_target:
                    facts = {**facts, 'target': key}
            else:
                trigger_target = None
        observed = Observation(
            path.event,
            facts,
            effective,
            path.resolution,
            cause=path.source.source_id,
            action=path.target.source_id,
            trigger=path.trigger_observation,
        )
        routes: list[Ability] = []
        selected, binds_input = _selection(path, receipts, rules, facts, objects)
        actor_match = None if path.source.unresolved_actor and path.producer is path.source.output else True
        if receipts and receipts.draws:
            if draw := receipts.draws.get(path.source.key):
                actor_match = draw.matches(actor)
            if listener_draw := receipts.draws.get(path.target.key):
                selected = conjunction((selected, listener_draw.triggers))
        result = conjunction(
            (
                base,
                _path_evidence(path, receipts),
                # Check known exclusions on both sides before deferring
                # eligibility to the allocation of a specific mana unit.
                None if path.source.requires_spent_mana else True,
                None if path.targeting and path.target.unqualified_target else True,
                actor_match,
                receipts.holder_match(path.source, path.producer, actor) if receipts else True,
                receipts.holder_match(path.target, path.listener, actor) if receipts else True,
                selected,
                receipts.prerequisite(path.source, cards, path.participant) if receipts else True,
                trigger_target,
                support,
                before,
                legal,
                check_port(producer, out, path.source, rules, listener=listener, producer=True, evidence=routes),
                check_port(observed, need, path.target, rules, listener=listener, evidence=routes),
            )
        )

        # The trigger can match while a later result still awaits a search
        # witness. Check that prerequisite both here and on every outgoing
        # path, so missing resolution evidence stays unknown.
        if receipts and result is not False:
            ready = receipts.prerequisite(path.target, cards)
            if result and path.target.needs_trigger_witness and (ready or (ready is None and path.target.trigger_from)):
                receipts.triggers.record(path.target, participant, actor)
            if ready is not True:
                result = ready

        if result and observations is not None:
            # Entry establishes control, independently of the card's owner.
            normalized = dict(facts)
            if out.event == 'damage-dealt' and out.subject == 'player':
                # The static player domain cannot establish a victim's identity.
                normalized['object'] = None
            if out.is_battlefield_entry or path.targeting:
                normalized['object_controller'] = controlling
            observations.append(replace(observed, facts=normalized))
        if result and evidence is not None:
            evidence.extend(routes)
        if matches is not None and result is not False:
            # A move ends the previous assignment. Entry establishes the new
            # permanent's controller for subsequent results on this action.
            in_place = out.origin in (None, 'battlefield') and out.event in _IN_PLACE
            enters = out.is_battlefield_entry or out.event == 'token-created'
            controller = controlling if path.targeting or in_place or enters else None
            matches.append(_Match(result, binds_input, controller, facts.get('object_owner'), actor))
        return result

    if path.targeting:
        return witness(path.targeting.controller)
    if path.player_role:
        return witness(path.player_role)
    if out.actor != 'either':
        return witness(out.actor)
    if need.actor != 'either':
        return witness(need.actor)
    outcomes = (witness('you'), witness('opponent'))
    return True if True in outcomes else None if None in outcomes else False


class PermanentEntry(Endpoint):
    """A generic self listener indexed by its printed type for discovery."""

    def accepts_entry(self, event: str, face: dict) -> bool | None:
        """An observed entry can supply a different effective permanent type."""
        if event not in BATTLEFIELD_ENTRY_EVENTS or self.subject != 'self':
            return False
        return compile_fragment(_NATIVE_EVENTS.get(event, _PERMANENT))(face)


def _self_entry(trigger: Endpoint | None, card: dict) -> Endpoint | None:
    """Use the single printed entry kind when a permanent listens for its own entry.

    A multi-type permanent or an external listener must retain the broader predicate.
    Normalize only after face selection, before matching against native entry sources.
    """
    if not trigger or trigger.event != 'permanent-enters-battlefield' or trigger.subject != 'self':
        return trigger
    kinds = [
        event
        for event in ('land-enters-battlefield', 'creature-enters-battlefield', 'artifact-enters')
        if compile_fragment(_EVENT_TYPES[event])(card) is True
    ]
    if len(kinds) != 1:
        return trigger
    return PermanentEntry.model_validate(trigger.model_dump()).model_copy(update={'event': kinds[0]})


def _counter_kind(branch: Branch | Ability, card: dict, evidence: str) -> str | None:
    from pipeline.transforms.strategy import corpus_actions, corpus_properties, corpus_spells, corpus_triggers

    if branch.payment_component and branch.cost and branch.output:
        if branch.output.event == 'counter-placed':
            return branch.cost.put_counter
        if branch.output.event == 'counter-removed':
            return branch.cost.remove_counter
    if CANONICAL and isinstance(branch, Ability) and branch.output and branch.output.event == 'counter-removed':
        from pipeline.transforms.strategy.ability_events import PlacementResult

        removal = branch.printed_result
        if isinstance(removal, PlacementResult) and removal.event == branch.output.event:
            return removal.counter_kind
    declared = declared_counter_kind(branch) if isinstance(branch, Ability) else None
    if isinstance(branch, Ability) and branch.declaration and branch.output and branch.output.subject == 'player':
        return declared
    counter = None
    if branch.output and branch.output.event == 'counter-placed':
        if branch.cost and (branch.cost.put_counter or branch.cost.remove_counter):
            # A named price cannot identify the kind placed by its result.
            body = branch.source_clause or evidence
            _, colon, effect = body.partition(':')
            if colon:
                evidence = effect
        counter = (
            definitions()['fabricate'].counter_kind if branch.keyword_rule == 'fabricate' else counter_kind(evidence)
        )
        counter = (
            corpus_triggers.counter_kind(branch, card)
            or corpus_actions.counter_kind(branch)
            or corpus_spells.COUNTER_KINDS.get(branch.keyword_rule or '')
            or corpus_properties.COUNTER_KINDS.get(branch.keyword_rule or '')
            or counter
        )
    # Keep deterministic object evidence authoritative. A conflicting declaration
    # still has to pass its own kind guard on the producer.
    return counter or declared


def _extend_direct(
    edges: list[Ability],
    lines: set[int],
    events: set[str],
    card: dict,
    abilities: list[Ability],
    causes: dict[AbilityKey, Ability],
    commander_colors: frozenset[str] | None,
) -> None:
    """Attach face-specific facts and deterministic consequences to already bound edges."""
    from pipeline.transforms.strategy import corpus_triggers

    for edge in edges:
        for port in (edge.trigger, edge.output, *(r.endpoint for r in edge.requires)):
            if port and port.event not in events:
                raise ValueError(f'Unknown Event {port.event!r}')
        if edge.line not in lines or (edge.ability_line and edge.ability_line not in lines):
            continue
        if edge.keyword_rule:
            edge = corpus_triggers.bind_holder(edge, card)
        if edge.cost and edge.cost.life == 'commander-colors' and commander_colors is not None:
            # The same price applies to every sibling. Paying zero life produces no loss Event.
            debit = edge.payment_component and edge.output and edge.output.event == 'life-loss-drain'
            if debit and not commander_colors:
                continue
            count = len(commander_colors)
            cost = edge.cost.model_copy(update={'life': count or None})
            edge = replace(edge, cost=cost, quantity=count if debit else edge.quantity)
        primary = replace(
            edge,
            trigger=_self_entry(edge.trigger, card),
            counter_kind=_counter_kind(edge, card, edge.evidence),
        )
        if goal := counter_goal(primary):
            primary = replace(primary, requires=(*primary.requires, goal))
        abilities.extend(_expanded(primary, card, causes))


def _expanded(primary: Ability, card: dict, causes: dict[AbilityKey, Ability]) -> Iterator[Ability]:
    """Expand a bound action once, retaining its actual holder on every consequence."""
    for result in replacement_rules.expand(primary):
        if result is not primary:
            result = replace(result, counter_kind=_counter_kind(result, card, result.evidence))
            causes[result.key] = primary
        yield result


def _bind(
    branch: Branch, pos: int, card: dict, evidence: str, trigger: Endpoint | None, maker: Ability | None = None
) -> Ability:
    """Bind one instruction to its printed position or to a particular token creation route."""

    holder = maker.key if maker else None
    counter = _counter_kind(branch, card, evidence)
    bound = Ability(
        card['name'],
        pos,
        branch.line,
        branch.branch,
        evidence,
        card.get('oracle_id'),
        trigger,
        branch.output,
        tuple(branch.conditions),
        branch.relation,
        from_results=branch.from_results,
        rule=maker.rule if maker else branch.rule,
        added_ability=branch.added_ability,
        counter_kind=counter,
        cost=branch.cost,
        payment_id=(holder or pos, branch.payment) if branch.payment else None,
        payment_component=branch.payment_component,
        action_id=(holder or pos, branch.action) if branch.action else None,
        source_clause=branch.source_clause,
        roll_range=branch.roll_range,
        activation=branch.activation,
        mana=branch.mana,
        production=branch.production,
        kind=branch.kind,
        is_mana_ability=branch.is_mana_ability,
        keyword_rule=branch.keyword_rule,
        occurrence=branch.occurrence,
        requires=branch.requires,
        unqualified_target=branch.unqualified_target,
        targets=branch.targets,
        single_target=branch.single_target,
        target_player=branch.target_player,
        response=branch.response,
        property_name=branch.property_name,
        permission=branch.permission if isinstance(branch, PermissionBranch) else None,
        investigate=branch.investigate,
        quantity=branch.quantity,
        tapped=branch.tapped,
        ability_line=branch.ability_line,
        mode=branch.mode,
        holder=holder,
        token_card=branch.token_card,
        casting=branch.casting,
        base_mana=card.get('mana_cost') if branch.casting else None,
    )
    if goal := counter_goal(bound):
        return replace(bound, requires=(*bound.requires, goal))
    return bound


def _granted_mana_quantity(grant: Ability, record: CardRecord) -> int | None:
    """Read the quantity of the verified local definition, independently of the token maker."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_compiler import simple_mana
    from pipeline.transforms.strategy.ability_events import GrantResult

    result = grant.printed_result
    if isinstance(result, GrantResult) and result.granted_ability and isinstance(record.packet, ac.Extraction):
        for action in record.packet.abilities:
            if action.id == result.granted_ability and len(action.effects) == 1:
                effect = simple_mana(action, action.effects[0])
                return effect.quantity if effect and isinstance(effect.quantity, int) else None
    return None


def _needs_creator(maker: Ability) -> bool:
    """These makers need a creation witness before their holders can act."""
    return bool(maker.trigger_from or maker.player_link or maker.after or maker.unresolved_actor)


def _token_abilities(
    token: Token, definition: TokenCard, maker: Ability, card: dict, gaps: set[int]
) -> Iterator[Ability]:
    """The definition supplies the text. The creation route supplies the controller and provenance."""

    def relative(port: Endpoint | None) -> Endpoint | None:
        # Keep a benefit relative to the holder until traversal supplies
        # the creator. Self operations use the holder's actual controller.
        if not port or token.actor == 'you' or port.actor == 'either':
            return port
        if port.subject != 'self' and _needs_creator(maker):
            return port
        actor = token.actor if port.actor == 'you' else 'either'
        return port.model_copy(update={'actor': actor})

    if direct_enabled():
        from pipeline.transforms.strategy.direct_tokens import holder_edges

        for edge in holder_edges(definition, maker, card):
            trigger = edge.trigger
            if trigger and edge.kind == 'triggered':
                try:
                    trigger = trigger.for_trigger_holder()
                except ValueError:
                    gaps.add(maker.position)
                    continue
            yield replace(
                edge, trigger=relative(trigger), output=relative(edge.output), activation=relative(edge.activation)
            )
        return

    from pipeline.transforms.strategy.ability_compiler import ReaderToken

    for branch in definition.branches():
        trigger = branch.trigger
        if trigger and branch.kind == 'triggered':
            # Binding changes neither the catalog key nor another maker's
            # copy. A conflicting trigger only invalidates its own route.
            try:
                trigger = trigger.for_trigger_holder()
            except ValueError:
                gaps.add(maker.position)
                continue
        action = _bind(branch, maker.position, card, definition.lines[branch.line - 1], relative(trigger), maker)
        if isinstance(maker.token_card, ReaderToken):
            action = maker.token_card.cite(action, branch.action)
        yield replace(action, output=relative(action.output), activation=relative(action.activation))


class _SearchGuard(Guard):
    """Keep the cited condition while evaluating only the searcher's conjuncts."""

    @property
    def program(self) -> Program | None:
        return search_condition(self.condition) if self.condition else None


def _searcher(selection: Endpoint) -> Endpoint:
    """CR 701.23. Searching happens once even when no eligible card is found.

    The fragment and name select a card. Preserve restrictions on the
    searching player and leave any unknown external guards unresolved.
    """
    guards = []
    for guard in selection.guards:
        if guard.slot != 'object':
            guards.append(guard)
            continue
        if guard.any_of:
            guards.append(guard.model_copy(update={'fragment': ''}))
        elif guard.condition:
            projected = _SearchGuard.model_validate(guard.model_dump() | {'fragment': ''})
            if projected.program:
                guards.append(projected)
    return Endpoint(
        event='search-library',
        subject='player',
        actor=selection.actor,
        fragment='',
        origin='library',
        ordinal=selection.ordinal,
        guards=guards,
    )


def conditional_graph(
    cards: list[dict],
    records: dict[str, CardRecord],
    events: set[str],
    *,
    death: Death | None = None,
    assets: StrategyAssets | None = None,
    opposing_targeters: frozenset[int] = frozenset(),
) -> ConditionalGraph:
    """Bind cached abilities and join matching Event buckets.

    For a targeting comparison only, a caller may specify which positions
    supply opposing actions. A normal deck walk never lends an opponent
    one's own targeting spells. This option does not simulate control changes.
    """
    if not any(c.get('oracle_id') in records for c in cards):
        return ConditionalGraph(incomplete=tuple(range(len(cards))))

    return compile_graph(
        cards, records, events, death=death, assets=assets, opposing_targeters=opposing_targeters
    ).traverse()


def _payment_events(abilities: Sequence[Ability]) -> Iterator[Ability]:
    """Return the original components once in declaration order within each payment.

    The shared price can appear on many effects. Neither their port shapes nor
    their position in a filtered list can establish a missing component.
    """
    groups: dict[ActionId, dict[int, Ability]] = defaultdict(dict)
    for edge in abilities:
        if edge.payment_id and edge.payment_component and edge.cost and edge.output:
            groups[edge.payment_id].setdefault(edge.payment_component, edge)
    for group in groups.values():
        for index in sorted(group):
            yield group[index]


type Port = tuple[Ability, Endpoint]


@dataclass(frozen=True)
class Source:
    """The selected face keeps the identity and numbering of its complete printed source."""

    position: int
    oracle_id: str | None
    fingerprint: str | None
    face: str | None
    lines: tuple[int, ...] = ()


@dataclass(frozen=True)
class Gap:
    """A missing source or rule is distinct from an unsupported printed line."""

    position: int
    reason: Literal['unnamed', 'missing', 'stale', 'face', 'unsupported', 'token']
    lines: tuple[int, ...] = ()
    holder: AbilityKey | None = None


@dataclass(frozen=True)
class CompiledGraph:
    """Bound evidence before any listener joins. Each port retains its actual owning Ability."""

    sources: tuple[Source, ...]
    gaps: tuple[Gap, ...]
    abilities: tuple[Ability, ...]
    payments: tuple[Ability, ...]
    tokens: tuple[Token, ...]
    token_cards: tuple[TokenCard, ...]
    _ordinary: tuple[Port, ...] = field(repr=False)
    _causes: dict[AbilityKey, Ability] = field(repr=False)
    _crew: tuple[tuple[Ability, Endpoint, Ability, dict], ...] = field(repr=False)
    _cards: tuple[dict, ...] = field(repr=False)
    _subjects: dict[AbilityKey, dict] = field(repr=False)
    _makers: dict[AbilityKey, Ability] = field(repr=False)
    _missing_enchant: frozenset[str] = field(repr=False)
    _observed: Observation | None = field(repr=False)
    _opposing: frozenset[int] = field(repr=False)
    _commander_colors: frozenset[str] | None = field(default=None, repr=False)
    _outside_stack: Mapping[int, dict] = field(default_factory=dict, repr=False)
    _withheld: frozenset[AbilityKey] = field(default=frozenset(), repr=False)
    _movements: Mapping[AbilityKey, tuple[bool | None, Member | None]] = field(default_factory=dict, repr=False)
    _movement_offers: Mapping[AbilityKey, AbilityKey] = field(default_factory=dict, repr=False)

    # Preserve the admitted component edges even when a later view withholds
    # an operation. The payment ID alone does not establish a complete price.
    _admitted_payments: tuple[Ability, ...] = field(default=(), repr=False)

    copies: Mapping[str, CopySource] = field(default_factory=dict, repr=False)

    def copy_entry(
        self,
        supplier: Ability,
        original: Member | None,
        *,
        actor: str | None,
        accept: bool,
        context: PredicateContext | None = None,
    ) -> EntryChoice:
        """Qualify one proposed copy and expose a graph scoped to that choice."""
        from pipeline.transforms.strategy.copy_holders import choose_entry

        return choose_entry(self, supplier, original, actor=actor, accept=accept, context=context)

    def complete_payment(self, price: ActionId, components: Sequence[Ability]) -> bool:
        if not CANONICAL:
            return True
        expected = tuple(p for p in self._admitted_payments if p.payment_id == price)
        return len(expected) == len(components) and all(
            actual is verified and actual.key not in self._withheld and any(actual is edge for edge in self.abilities)
            for actual, verified in zip(components, expected, strict=True)
        )

    def is_token_identity(self, identity: object) -> bool:
        """Only a known creation route can establish a graph token's identity."""
        return (
            isinstance(identity, str)
            and identity.startswith('token:')
            and any(identity == f'token:{t.maker}' for t in self.tokens)
        )

    def card_at_rest(self, position: int) -> dict:
        """The casting choice must not change the same card in a library or hand."""
        if type(position) is not int or not 0 <= position < len(self._cards):
            raise IndexError('Card position outside this graph')
        return self._outside_stack.get(position, self._cards[position])

    @property
    def payment_components(self) -> tuple[Ability, ...]:
        """The ordered price alone. Payments also expose the consequences it produces."""
        return tuple(_payment_events(self.payments))

    @property
    def cards(self) -> tuple[dict, ...]:
        """Return isolated effective characteristics so inspection cannot change traversal."""
        return deepcopy(self._cards)

    @property
    def provisions(self) -> tuple[BoundProvision, ...]:
        """Admitted changes to actions or objects with exact owning route and source."""
        from pipeline.transforms.strategy.ability_provisions import bound
        from pipeline.transforms.strategy.provision_prices import GrantedKeywordPrice
        from pipeline.transforms.strategy.provision_values import QuantityValue, StatValue

        items = bound(self.abilities)
        if not CANONICAL:
            return items

        def supplied(item: BoundProvision) -> bool:
            if isinstance(item.rule, GrantedKeywordPrice):
                role = 'grant'
            elif isinstance(item.rule, (StatValue, QuantityValue)):
                role = 'quantity'
            else:
                return True
            (supplier,) = self.dependency_roles(item.edge)[role]
            return supplier is not None and self._available(item.edge) and self._available(supplier)

        return tuple(item for item in items if supplied(item))

    @property
    def regulations(self) -> tuple[Regulation, ...]:
        """Discover rules without exercising a grant or producing a cast."""
        from pipeline.transforms.strategy.regulations import bound

        return bound(self)

    def discover_regulations(
        self, action: Proposal | None = None, *, source: Ability | None = None
    ) -> tuple[Route, ...]:
        """Find all candidates. Use regulations_for for rules that accept the common decision inputs."""
        from pipeline.transforms.strategy.regulation_discovery import discover

        return discover(self, action, source)

    def regulations_for(self, action: Action) -> tuple[Regulation, ...]:
        """Read the same rules from the side of the proposed action."""
        from pipeline.transforms.strategy.provision_regulation import ActivationLimit
        from pipeline.transforms.strategy.regulations import Activate

        return tuple(
            r
            for r in self.regulations
            if (
                isinstance(action, Activate)
                and (
                    r.edge.source_id == action.ability
                    or (action.ability is None and action.subject == r.edge.object_id)
                )
                if isinstance(r.rule, ActivationLimit)
                else r.rule.operation == action.kind
            )
        )

    def regulations_on(self, edge: Ability) -> tuple[Regulation, ...]:
        """Payments and effects inherit their own Ability's activation limit."""
        if not any(e is edge for e in self.abilities):
            raise ValueError('Unbound regulation source')
        return tuple(r for r in self.regulations if r.edge.source_id == edge.source_id)

    @property
    def incomplete(self) -> tuple[int, ...]:
        return tuple(sorted({gap.position for gap in self.gaps}))

    @cached_property
    def _missing_taps(self) -> frozenset[AbilityKey]:
        """A projected view can retain a keyword port after losing its price or its grant."""
        if not CANONICAL:
            return frozenset()
        return frozenset(
            edge.key
            for edge, _ in self._ordinary
            if edge.requires_creature_tap and (not any(edge is a for a in self.abilities) or not self._available(edge))
        )

    @property
    def supplies(self) -> tuple[Port, ...]:
        """Crew ports require the granted type even when no listener is present."""
        view = _traversal_view(self) if self._missing_taps else self
        return view._ordinary + tuple((a, port) for a, port, _, _ in view._crew)

    def derived_from(self, result: Ability) -> Ability | None:
        """The operation expanded by a shared action rule, distinct from an earlier selected object."""
        return self._causes.get(result.key)

    @property
    def native(self) -> tuple[Port, ...]:
        return tuple((a, p) for a, p in self.supplies if not a.line)

    @property
    def secondary(self) -> tuple[Port, ...]:
        """Alternate participants and consequences, including activation and keyword selection."""
        return tuple((a, p) for a, p in self.supplies if a.line and p is not a.output)

    def select(self, query: Selector) -> tuple[Ability, ...]:
        """Inspect declared results, including partial evidence. Only supplies can reach listeners."""
        return tuple(a for a in self.abilities if query.matches(a, a.result_port(query.event)))

    def check_restrictions(self, edge: Ability, facts: RestrictionFacts) -> RestrictionCheck:
        """Check the restrictions on this exact operation, independently of resolution."""
        from pipeline.transforms.strategy.ability_restrictions import evaluate

        return evaluate(self, edge, facts)

    def attacking_entry(self, edge: Ability, entrant: Member, *, entry: Observation | None = None) -> EntryEvidence:
        """Check a possible shared defender, or verify the supplied entry and its attack trigger."""
        from pipeline.transforms.strategy.combat_events import attacking_entry

        if not any(edge is a for a in self.abilities):
            raise ValueError('Entry must belong to this graph')
        return attacking_entry(self, edge, entrant, entry)

    def damage_listener(self, edge: Ability, occurrence: Observation) -> bool | None:
        """Test one observed hit or prevention against its own listening ability.

        Bind the listener independently of the immediate cause. A source
        identity predicate can constrain prevention to this exact ability.
        """
        from pipeline.transforms.strategy.ability_resolution import _DAMAGE

        if not any(edge is a for a in self.abilities) or not edge.trigger or edge.trigger.event not in _DAMAGE:
            raise ValueError('Expected a damage listener in this graph')
        from pipeline.transforms.strategy.damage_rules import listens

        return listens(self, edge, occurrence)

    def ring_bearer(
        self,
        source: Ability,
        proposal: Observation,
        selected: Member | None,
        *,
        level: int | None,
        designated: bool | None,
        restrictions: RestrictionFacts | None = None,
    ) -> RingBearer:
        """Check a proposed temptation and the creature chosen at that resolution.

        Use the ring-tempts edge and its player proposal, including any original
        targets and trigger. Supply the choice snapshot in selected.resolution.
        Level is the supplied temptation count at the inquiry. Designated says
        whether that election still holds, independently of current control.
        """
        from pipeline.transforms.strategy.ring_bearer import bind

        return bind(self, source, proposal, selected, level=level, designated=designated, restrictions=restrictions)

    def occurrence_triggers(self, edge: Ability, observations: Sequence[Observation]) -> TriggerMatches:
        """Match supplied graveyard arrivals or combat members on one admitted listener.

        Supply a shared occurrence ID and distinct object IDs in the observation facts.
        A partial group can prove a match. It cannot prove an exact population.
        """
        from pipeline.transforms.strategy.combat_events import occurrence_triggers

        if not any(edge is a for a in self.abilities):
            raise ValueError('Listener must belong to this graph')
        return occurrence_triggers(edge, observations, graph=self)

    def combat_triggers(self, edge: Ability, observations: Sequence[Observation]) -> CombatMatches:
        """Resolve an admitted listener against declarations, unblocked attackers or simultaneous hits."""
        from pipeline.transforms.strategy.combat_events import combat_triggers

        if not any(edge is a for a in self.abilities):
            raise ValueError('Combat listener must belong to this graph')
        return combat_triggers(edge, observations, graph=self)

    def requires(self, result: Ability) -> tuple[RequiredEvent | Ability | None, ...]:
        """Present Event prerequisites and exact result dependencies as requires edges.

        A RequiredEvent accepts a qualifying occurrence within its own window.
        An Ability names the specific operation whose success is required. None
        marks a missing supplier. This is a view of the existing dependencies,
        not evidence of success. Traversal checks their witnesses.
        """
        if not any(result is edge for edge in self.abilities):
            raise ValueError('A requirement must belong to this graph')
        return (*result.requires, *self.dependency_roles(result).get('after', ()))

    def dependency_roles(self, result: Ability) -> dict[str, tuple[Ability | None, ...]]:
        """Each required role accepts any one of its suppliers. None marks an unresolved reference."""
        from pipeline.transforms.strategy.ability_provisions import local_dependency
        from pipeline.transforms.strategy.provision_meld import suppliers

        owner = self.derived_from(result) or result
        roles = suppliers(owner, self.abilities)
        if dependency := local_dependency(owner, self.abilities):
            # A copied edge can share every field with the original admitted operation.
            role, supplier = dependency
            if supplier is not None and not any(edge is supplier for edge, _ in self._ordinary):
                supplier = None
            roles[role] = (supplier,)
        if result.requires_spent_mana and result.output:
            roles['created-by'] = (next((e for e in self.abilities if e.key == result.created_by), None),)
        if result.next_upkeep_from:
            roles['created-by'] = (self._results.get(_result_key(result, result.next_upkeep_from)),)
        if result.trigger_from:
            roles['trigger'] = tuple(self._results.get(_result_key(result, ref)) for ref in result.trigger_from)
        if result.from_results:
            primary = 'recipient' if result.output and result.output.event == 'damage-dealt' else 'subject'
            if result.player_link:
                primary = result.player_link.role
            roles[primary] = tuple(self._results.get(_result_key(result, ref)) for ref in result.from_results)
        if result.choice_from:
            role = 'payment' if result.payment_choice else 'choice'
            roles[role] = (self._results.get(_result_key(result, result.choice_from)),)
        if result.after:
            roles['after'] = tuple(self._after_source(result, ref) for ref in result.after)
        if refs := result.dealer_from:
            selectors = (self._results.get(_result_key(result, ref)) for ref in refs)
            roles['dealer'] = tuple(a if a and _dealer_target(result, a) else None for a in selectors)
        return roles

    def _after_source(self, result: Ability, ref: str) -> Ability | None:
        # A grant belongs to its issuer. An emblem can be created by a provision
        # without an Event output. Neither is a result of the child's action.
        parent = after_parent(result.position, ref, result.granted_by, result.command_source)
        if parent:
            return next((a for a in self.abilities if a.key == parent), None)
        return self._results.get(_result_key(result, ref))

    def dependencies(self, result: Ability) -> tuple[Ability | None, ...]:
        """Visit each supplier once. Keep unresolved roles visible for completeness checks."""
        suppliers: list[Ability | None] = []
        seen: set[AbilityKey] = set()
        for group in self.dependency_roles(result).values():
            for supplier in group:
                if supplier is not None:
                    if supplier.key in seen:
                        continue
                    seen.add(supplier.key)
                suppliers.append(supplier)
        return tuple(suppliers)

    @cached_property
    def _results(self) -> dict[_ResultKey, Ability]:
        return {_result_key(a, a.branch): a for a in self.abilities if a.output}

    def population_value(
        self,
        edge: Ability,
        population: Population | None = None,
        *,
        actor: str | None = None,
        trigger: Observation | None = None,
    ) -> PopulationValue:
        """Read a quantity, count condition or signed stat change on this exact result and holder."""
        from pipeline.transforms.strategy.participant_assignments import population_value

        return population_value(self, edge, population, actor, trigger)

    def delayed_draws(self, upkeep: Upkeep) -> tuple[DelayedDraw, ...]:
        """Test proposed upkeep evidence without making a draw decision."""
        from pipeline.transforms.strategy.delayed_draws import delayed_draws

        return delayed_draws(self, upkeep)

    def radiation(
        self,
        placement: replacement_rules.ReplacementOutcome | None,
        active: Member | None,
        step: Step | None,
        *,
        stack_identity: str | None = None,
        milled: Sequence[Observation] | None = None,
    ) -> Radiation:
        """Check rad stock on the active player at the trigger and again at resolution.

        Supply rad_counters in the player's facts and resolution snapshots.
        For exact consequences supply all completed card-milled observations
        with this stack_identity, the actor, the card's identity, owner,
        library origin, token flag and face. Use () for a known empty batch.
        """
        from pipeline.transforms.strategy.radiation import resolve

        return resolve(self, placement, active, step, stack_identity, milled)

    def propose_counts(self, *results: tuple[Ability, bool | None, int | None]) -> CountProposal:
        """Check (result, take, count) proposals for one action before replacements.

        Supply a shared election on any dependent result. None leaves a
        decision or amount unknown. A proposal is independent of trigger eligibility.
        """
        from pipeline.transforms.strategy.counted_choices import propose_counts

        return propose_counts(self, results)

    def trigger_quantity(
        self,
        edge: Ability,
        incoming: Observation | None,
        result: Observation,
        *,
        assignments: Mapping[str, tuple[Member, ...]] | None = None,
        pools: Mapping[str, CandidatePool] | None = None,
        actor: str | None = None,
    ) -> QuantityEvidence:
        """Bind one proposed result and its participants to the same incoming occurrence."""
        from pipeline.transforms.strategy.trigger_quantities import evaluate

        return evaluate(self, edge, incoming, result, assignments=assignments, pools=pools, actor=actor)

    def participants(
        self,
        edge: Ability,
        assignments: Mapping[str, tuple[Member, ...]],
        *,
        pools: Mapping[str, CandidatePool] | None = None,
        attackers: CandidatePool | None = None,
        scalars: Mapping[tuple[str, str], int] | None = None,
        uses: Mapping[tuple[int, str], tuple[str, ...]] | None = None,
        actor: str | None = None,
        affiliations: RegulationSource | None = None,
        context: PredicateContext | None = None,
        stack_identity: str | None = None,
    ) -> AssignmentResult:
        """Check original or changed targets against the stack occurrence choosing them.

        Supply the spell or ability's own occurrence ID, including for copies.
        The holder, cast and player identities are separate evidence.
        A controller roster qualifies opponent slots even in a pool of all seats.
        """
        from pipeline.transforms.strategy.participant_assignments import evaluate_participants

        return evaluate_participants(
            self,
            edge,
            assignments,
            pools=pools,
            attackers=attackers,
            scalars=scalars,
            uses=uses,
            stack_identity=stack_identity,
            actor=actor,
            affiliations=affiliations,
            context=context,
        )

    @cached_property
    def modifiers(self) -> tuple[Ability, ...]:
        """These abilities require a pending operation, so they never supply an Event themselves."""
        return tuple(a for a in self.abilities if a.replacement and a.replacement.role == 'modifier')

    def _available(self, edge: Ability) -> bool:
        """A receipt and a fresh proposal need the same surviving evidence.

        A selection rule requires an original even when a projection has
        removed the template link. Both token definitions and the maker
        must agree on that link. An index alone cannot establish membership.
        """
        if edge.key in self._withheld:
            return False
        if CANONICAL and edge.optional_choice and edge.printed_result and edge.printed_result.optional is not True:
            # A partial graph can retain the consequence while losing its offer.
            if not edge.choice_from:
                return False
            supplier = self._results.get(_result_key(edge, edge.choice_from))
            if (
                not supplier
                or supplier.key in self._withheld
                or supplier.action_id != edge.action_id
                or supplier.optional_choice != edge.optional_choice
                or not supplier.printed_result
                or supplier.printed_result.optional is not True
            ):
                return False
        proof = self.copies.get(edge.object_id) if self.copies else None
        if edge.copy_origin and (not proof or proof.supplier.key != edge.copy_origin):
            return False
        if proof and not proof.supported(self):
            return False
        # Cast assessment proposes a payment directly. It needs the same
        # admitted price as a dependent effect, including this exact port.
        if CANONICAL and (edge.payment_component is not None or edge.requires_creature_tap):
            parts = tuple(p for p in self.payment_components if p.payment_id == edge.payment_id)
            if not edge.payment_id or not self.complete_payment(edge.payment_id, parts):
                return False
            if edge.payment_component is not None and not any(edge is p for p in parts):
                return False
            if edge.requires_creature_tap and (
                len(parts) != 1
                or parts[0].source_id != edge.source_id
                or parts[0].printed_number != edge.printed_number
            ):
                return False
        if not edge.output or edge.output.event != 'token-created':
            return True
        rule = definitions().get(edge.rule or '')
        key = edge.template
        if key is None:
            return not (rule and rule.selection)
        if key in self._withheld or key not in self._subjects:
            return False
        maker = self._makers.get(key)
        if not maker or maker.key != key or not maker.output or maker.output.event != 'token-created':
            return False
        if not any(current is maker for current in self.abilities):
            return False
        # One intervening copy may itself be the selection. Verify its
        # own original and reject cycles or deeper, unadmitted chains.
        if maker.template is not None:
            root = self._makers.get(maker.template)
            if not root or root.template is not None or not self._available(maker):
                return False
        return (
            any(s.position == maker.position and s.oracle_id == maker.oracle_id for s in self.sources)
            and any(t.maker == key and not t.unresolved_rule for t in self.tokens)
            and any(t.maker == edge.key and t.original == key for t in self.tokens)
        )

    def can_pay_ward(self, ward: Ability, price: Observation, modifiers: Sequence[Ability]) -> bool | None:
        """Test a proposed Ward payment, independently of a decision to pay or the spell's counterability.

        Supply a pending counter placement with this Ward's source_id as its
        action. Use the targeting observation as its trigger and identify the
        same stack action in both. Other Ward prices remain unresolved.
        """
        if not any(ward is a for a in self.abilities):
            raise ValueError('Ward must belong to this graph')
        if any(not any(m is member for member in self.modifiers) for m in modifiers):
            raise ValueError('Each modifier must belong to this graph')
        if not CANONICAL or not self._available(ward):
            return None
        return replacement_rules.ward_payment(self, ward, price, modifiers)

    def bind_pending(
        self, producer: Ability, pending: Observation, *, upkeep: Upkeep | None = None
    ) -> tuple[bool | None, Observation]:
        """Check one graph occurrence and bind its original producer before any change."""
        return self._bind_pending(producer, pending, payment=None, upkeep=upkeep)

    def _bind_pending(
        self,
        producer: Ability,
        pending: Observation,
        *,
        payment: PaymentRoles | None,
        payments: Sequence[Observation] = (),
        upkeep: Upkeep | None = None,
        cast: Assessment | None = None,
    ) -> tuple[bool | None, Observation]:
        """Only a joint price can supply the payer and owners of sibling components."""
        if not any(producer is a for a in self.abilities):
            # A payment still listed on this graph can lose its producer in a partial view.
            if CANONICAL and producer.payment_component is not None and any(producer is p for p in self.payments):
                return None, pending
            raise ValueError('Producer must belong to this graph')
        if not self._available(producer):
            return None, pending
        if not producer.output or pending.completed:
            return False, pending
        from pipeline.transforms.strategy.adventure_rules import AdventureExit

        if isinstance(producer, AdventureExit):
            # A bare exile proposal supplies neither resolution nor a cast or copy.
            return None, pending
        obj = pending.facts.get('object')
        if self.is_token_identity(obj):
            # Keep the same participant on a secondary projection, including
            # death and sacrifice. A token can die but is never a card (CR 111.6).
            if pending.facts.get('token') is False:
                return False, pending
            pending = replace(pending, facts=pending.facts | {'token': True})
        if pending.event == 'token-created' and producer.output.token_type:
            if not isinstance(obj, str) or not obj:
                return None, pending
            if pending.facts.get('token') is False:
                return False, pending
            observed = pending.objects.get(obj, {})
            actual = observed.get('type_line')
            expected_type = producer.output.token_type
            known = self._subjects.get(producer.key, {})
            from pipeline.transforms.strategy.entrant_copy import CopyObservation, last_self, same_mana_value

            if isinstance(pending, CopyObservation) and replacement_rules.copied_source(producer) == producer.position:
                matched, known = last_self(producer, pending)
                if matched is not True:
                    return matched, pending
                expected_type = known['type_line']
            elif replacement_rules.ordinary_self(producer):
                from pipeline.transforms.strategy.entrant_copy import copy_details

                # The ordinary case uses the same comparison as a last-known
                # template. Types and numeric fields are checked below.
                if copy_details(self.card_at_rest(producer.position), observed) is False:
                    return False, pending
            if (
                actual
                and producer.rule == 'copy'
                and pending.trigger
                and producer.trigger
                and producer.trigger.event == 'permanent-dies'
                and any(t.maker == producer.key and t.original is None for t in self.tokens)
            ):
                from pipeline.transforms.strategy.token_derivation import death_copy_type

                # A graph compiled without a death can receive the same
                # victim on the pending creation instead.
                death = pending.trigger
                matched = death.check(producer.trigger, holder=producer.object_id)
                if matched is not True:
                    return matched, pending
                victim = death.facts.get('object')
                if not isinstance(victim, str) or victim not in death.objects:
                    return None, pending
                expected_type = death_copy_type(expected_type, death.objects[victim])
            if actual and token_type_line(actual) != token_type_line(expected_type):
                return False, pending
            # Observational evidence can narrow a token definition but
            # cannot replace its known characteristics with another token's.
            for name in ('cmc', 'power', 'toughness', 'colors'):
                observed_value, expected = observed.get(name), known.get(name)
                if observed_value is None or expected is None:
                    continue
                if name == 'colors':
                    if set(observed_value) != set(expected):
                        return False, pending
                elif name == 'cmc':
                    same = same_mana_value(observed_value, expected)
                    if same is not True:
                        return same, pending
                elif str(observed_value) != str(expected):
                    return False, pending
        if pending.event == 'ability-countered' or (
            pending.event == 'spell-or-ability-countered' and pending.facts.get('kind') == 'ability'
        ):
            from pipeline.transforms.strategy.participant_assignments import stack_ability

            if not stack_ability(pending.facts):
                return False, pending
        from pipeline.transforms.strategy import immediate_exile

        if immediate_exile.gated(producer):
            allowed = immediate_exile.bound_move(self, producer, pending)
            if allowed is not True:
                return allowed, pending
        if producer.output.token and producer.output.event in ('token-created', 'ability-granted', 'card-exiled'):
            from pipeline.transforms.strategy.entrant_copy import bound_copy

            allowed = bound_copy(self, producer, pending)
            if allowed is not True:
                return allowed, pending
        # A missing keyword must not turn an incomplete face into an ordinary spell.
        card = self._cards[producer.position]
        if card.get('split_costs') and not card.get('aftermath'):
            from pipeline.transforms.strategy import aftermath_rules

            eligible = aftermath_rules.target_evidence(self, producer, pending)
            if eligible is not True:
                return eligible, pending
        valid, occurrence = replacement_rules.bind_pending(
            self, producer, pending, payment=payment, payments=payments, upkeep=upkeep, cast=cast
        )
        if producer.keyword_rule == 'battle-cry' and producer.output.event == 'power-toughness-changed':
            from pipeline.transforms.strategy.battle_cry import bound_change

            valid = conjunction((valid, bound_change(producer, pending)))
        if producer.keyword_rule == 'myriad' and producer.output.event in ('token-created', 'creature-copied'):
            from pipeline.transforms.strategy.myriad_rules import bound_attack

            valid = conjunction((valid, bound_attack(self, producer, pending)))
        if producer.keyword_rule == 'myriad' and producer.output.event == 'card-exiled':
            from pipeline.transforms.strategy.myriad_rules import bound_exile

            valid = conjunction((valid, bound_exile(self, producer, pending)))
        if occurrence.event in ('damage-dealt', 'combat-damage-dealt'):
            from pipeline.transforms.strategy.damage_rules import qualify, selections

            valid = conjunction((valid, qualify(occurrence), selections(self, producer, occurrence)))
        return valid, occurrence

    def matches_replacement(self, modifier: Ability, producer: Ability, pending: Observation) -> bool | None:
        """Check both ends of a replace edge against the same proposed occurrence."""
        if not any(modifier is m for m in self.modifiers):
            raise ValueError('Modifier must belong to this graph')
        valid, occurrence = self.bind_pending(producer, pending)
        if not producer.output:
            return False
        return conjunction((valid, replacement_rules.matches_pending(modifier, producer, occurrence)))

    def replace_pending(
        self,
        producer: Ability,
        pending: Observation,
        modifiers: Sequence[Ability],
        *,
        payments: Sequence[Observation] = (),
        mana: Sequence[Unit] | None = None,
        preventions: Sequence[NextPrevention] = (),
        upkeep: Upkeep | None = None,
        cast: Assessment | None = None,
        exiles: Sequence[replacement_rules.ReplacementOutcome] | None = None,
        counter: replacement_rules.ReplacementOutcome | None = None,
        returned: replacement_rules.ReplacementOutcome | None = None,
    ) -> replacement_rules.ReplacementOutcome:
        """Check one proposed result under the supplied rules in the supplied order.

        Pass selected price objects as pending observations keyed by the
        corresponding graph payment. Do not supply completed payments.
        For a mana-producing activation, supply its input units in mana.
        Without its price the result can be observed but cannot be spent.
        For a linked return, exiles supplies the original move outcomes.
        Supply the completed Unearth return in returned to check its
        replacement on a proposed departure of the same permanent.
        A scheduled draw takes the creator's upkeep and a stack departure
        can carry its verified cast allocation. For a mana-linked result,
        pass the cast allocation, its spell as the trigger and the unit's
        activation_id on the result. Supply a counter receipt
        to test a result of that stack use independently of its payments.
        """
        outcome = self._replace_pending(
            producer, pending, modifiers, None, payments, preventions, upkeep, cast, exiles, counter, returned, mana
        )
        if CANONICAL and producer.payment_component and outcome.permitted:
            from pipeline.transforms.strategy.payment_receipts import snapshot

            # The caller can reuse its buffers. Only escaping receipts need a copy.
            return replace(
                outcome,
                proposed=snapshot(outcome.proposed),
                observed=snapshot(outcome.observed) if outcome.observed else None,
            )
        return outcome

    def _replace_pending(
        self,
        producer: Ability,
        pending: Observation,
        modifiers: Sequence[Ability],
        payment: PaymentRoles | None,
        payments: Sequence[Observation] = (),
        preventions: Sequence[NextPrevention] = (),
        upkeep: Upkeep | None = None,
        cast: Assessment | None = None,
        exiles: Sequence[replacement_rules.ReplacementOutcome] | None = None,
        counter: replacement_rules.ReplacementOutcome | None = None,
        returned: replacement_rules.ReplacementOutcome | None = None,
        mana: Sequence[Unit] | None = None,
    ) -> replacement_rules.ReplacementOutcome:
        """Use the same evidence and modifier checks for allocation and retained observations."""
        if any(not any(m is member for member in self.modifiers) for m in modifiers):
            raise ValueError('Each modifier must belong to this graph')
        valid, occurrence = self._bind_pending(
            producer, pending, payment=payment, payments=payments, upkeep=upkeep, cast=cast
        )
        if counter is not None:
            if not any(a is counter.producer for a in self.abilities):
                raise ValueError('Counter must belong to this graph')
            if producer.payment_component is not None:
                raise ValueError('A counter concerns resolution, never payment')
            excluded = counter.excludes_resolution(occurrence.facts.get('stack_identity'))
            valid = conjunction((valid, None if excluded is None else not excluded))
        if exiles is not None:
            valid = conjunction((valid, replacement_rules.exile_receipt(self, producer, occurrence, exiles)))
        if valid is False or not replacement_rules.distinct_modifiers(modifiers):
            return replacement_rules.ReplacementOutcome(producer, occurrence, None, False, (), 'rejected')
        allowed, blocked = replacement_rules.payment_permission(self, producer, occurrence, modifiers, payments)
        if allowed is False:
            return replacement_rules.ReplacementOutcome(
                producer, occurrence, None, False, blocked, 'prohibited' if blocked else 'rejected'
            )
        if allowed is None or valid is None:
            possible = replacement_rules.unresolved_result(producer, occurrence, modifiers)
            return replacement_rules.ReplacementOutcome(
                producer, occurrence, None, None, (), 'unknown', unresolved_result=possible
            )
        if CANONICAL and occurrence.event == 'mana-produced' and producer.kind == 'activated':
            from pipeline.transforms.strategy.casting_payments import allocate_ability_mana, can_pay_counter_cost

            # A permission-only check may omit prices. Only a full allocation
            # can fund the unit, even when no cast has claimed it yet.
            activation = occurrence.facts.get('activation_id')
            price = producer.cost.mana if producer.cost else None
            paid = True
            if price or mana is not None:
                paid = allocate_ability_mana(
                    self,
                    price or '{0}',
                    mana,
                    actor=occurrence.facts.get('actor'),
                    activating=(producer.source_id, activation) if isinstance(activation, str) else None,
                )
                if paid is False:
                    return replacement_rules.ReplacementOutcome(producer, occurrence, None, False, (), 'rejected')
            parts = {p.key: p for p in self.payment_components if p.payment_id == producer.payment_id}
            supplied = {item.producer_key: item for item in payments}
            funding = None
            if (
                paid is True
                and isinstance(activation, str)
                and bool(activation.strip())
                and parts.keys() == supplied.keys()
                and all(p.facts.get('activation_id') == activation for p in payments)
                and all(can_pay_counter_cost(part, supplied[key]) is True for key, part in parts.items())
            ):
                # Symbols are independent supplies. Keep only immutable receipts
                # from this allocation, never the caller's mutable observations.
                inputs = frozenset(
                    receipt
                    for unit in mana or ()
                    if isinstance(unit, Observation) and unit.funded_by is not None
                    for receipt in (unit.funded_by.unit, *unit.funded_by.inputs)
                )
                funding = ManaFunding((producer.key, activation), inputs)
            occurrence = replace(occurrence, funded_by=funding)
        if occurrence.event in ('damage-dealt', 'combat-damage-dealt'):
            from pipeline.transforms.strategy.damage_rules import resolve_damage

            return resolve_damage(self, producer, occurrence, modifiers, preventions=preventions)
        if cast is not None and not producer.requires_spent_mana:
            return replacement_rules.cast_departure(self, producer, occurrence, modifiers, cast)
        if returned is not None:
            return replacement_rules.returned_departure(self, producer, occurrence, modifiers, returned)
        return replacement_rules.apply_pending(producer, occurrence, modifiers)

    def external_damage(
        self, pending: Observation, modifiers: Sequence[Ability], *, preventions: Sequence[NextPrevention] = ()
    ) -> replacement_rules.ReplacementOutcome:
        """Check supplied damage, including combat, without inventing a printed ability.

        Use replace_pending for a compiled producer. The caller supplies the
        dealer, controller, recipient, side, kind, amount and combat status.
        """
        from pipeline.transforms.strategy.damage_rules import resolve_damage

        return resolve_damage(self, None, pending, modifiers, preventions=preventions)

    def departure(self, evidence: DepartureEvidence) -> Departure:
        """Check a supplied legend choice, Aura attachment or Aura spell target."""
        return departure(self, evidence)

    def matches_outcome(
        self, listener: Ability, outcome: replacement_rules.ReplacementOutcome | JointOutcome | Departure
    ) -> bool | None:
        """Check a listener against the surviving occurrence on this particular route."""
        if not any(listener is a for a in self.abilities) or (
            outcome.producer is not None and not any(outcome.producer is a for a in self.abilities)
        ):
            raise ValueError('Listener and producer must belong to this graph')
        if not self._available(listener) or (outcome.producer and not self._available(outcome.producer)):
            return None
        if isinstance(outcome, (JointOutcome, Departure)):
            return outcome.matches(self, listener)
        return replacement_rules.matches_outcome(self, listener, outcome)

    def modified_creation(
        self, producer: Ability, pending: Observation, modifiers: Sequence[Ability]
    ) -> replacement_rules.ModifiedOccurrence | None:
        """Check a proposed stack on one creation without choosing or enumerating replacement orders."""
        if not modifiers or pending.event != 'token-created':
            return None
        valid, bound = self.bind_pending(producer, pending)
        occurrence = replacement_rules.ModifiedOccurrence(producer, producer, ())
        for modifier in modifiers:
            if not any(modifier is m for m in self.modifiers):
                raise ValueError('Modifier must belong to this graph')
            if valid is not True or replacement_rules.matches_pending(modifier, producer, bound) is not True:
                return None
            step = replacement_rules.apply_modifier(modifier, occurrence.result, bound, applied=occurrence.applied)
            if step is None:
                return None
            occurrence = replace(step, producer=producer)
        return occurrence

    def traverse(
        self,
        *,
        on_failure: Callable[[Path, bool | None], None] | None = None,
        player: Literal['you', 'opponent'] | None = None,
        upkeep: Upkeep | None = None,
    ) -> ConditionalGraph:
        """Run the deck consumer. Only scoped inquiries need explicit player roles and failed routes."""
        draws = self.delayed_draws(upkeep) if upkeep else ()
        if upkeep and not draws:
            raise ValueError('No scheduled draw for the supplied creator')
        return _traverse(self, on_failure, player, draws)


def _activation_source(
    edge: Ability, records: dict[str, CardRecord], holders: dict[AbilityKey, Token], definitions: dict[str, TokenCard]
) -> Ability:
    """A price without payment Events still precedes every result-local condition."""
    from pipeline.transforms.strategy.ability_contract import ActivatedAbility
    from pipeline.transforms.strategy.ability_events import DurationRestriction
    from pipeline.transforms.strategy.ability_lowering import requirements

    if edge.payment_component or not edge.payment_id or edge.keyword_rule:
        return edge
    number = edge.payment_id[1]
    # Typed actions retain their declaration. Archived instruction numbers are
    # local to the printed card or the token definition on this creation route.
    record = records.get(edge.oracle_id or '')
    definition = definitions.get(holders[edge.holder].card_id or '') if edge.holder else None
    if isinstance(edge.declaration, ActivatedAbility):
        action = edge.declaration
    elif definition and 1 <= number <= len(definition.instructions):
        action = definition.instructions[number - 1]
    elif not edge.holder and record and isinstance(record.packet, Instructions):
        action = dict(record.packet.numbered()).get(number)
    else:
        return edge
    if not action or not any(effect.conditions or effect.requires for effect in action.effects):
        return edge

    if isinstance(action, ActivatedAbility):
        shared = requirements(action)
        conditions, required = shared['conditions'], shared['requires']
    else:
        conditions, required = action.conditions, action.requires
    lines = definition.lines if definition else record.lines if record and not edge.holder else ()
    evidence = lines[action.line - 1] if action.line <= len(lines) else edge.evidence
    # The grant precedes activation. A result's success dependencies do not.
    grant = edge.granted_by
    after = (grant[2],) if grant and grant[2] in edge.after else ()
    # Register an action citation, without adding a payment component or a result.
    return Ability(
        edge.card,
        edge.position,
        action.line,
        f'instruction-{number}-activation',
        evidence,
        edge.oracle_id,
        conditions=tuple(conditions),
        requires=(required,) if required else (),
        cost=edge.cost,
        payment_id=edge.payment_id,
        action_id=edge.action_id,
        kind=edge.kind,
        holder=edge.holder,
        command_source=edge.command_source,
        granted_by=grant,
        after=after,
        source_clause=edge.source_clause,
        occurrence=edge.occurrence,
        declaration=edge.declaration,
        route_index=edge.route_index,
        is_mana_ability=edge.is_mana_ability,
        restrictions=tuple(r for r in edge.restrictions if not isinstance(r, DurationRestriction)),
        targets=edge.targets,
        single_target=edge.single_target,
        target_player=edge.target_player,
    )


def compile_graph(
    cards: list[dict],
    records: dict[str, CardRecord],
    events: set[str],
    *,
    death: Death | None = None,
    assets: StrategyAssets | None = None,
    opposing_targeters: frozenset[int] = frozenset(),
) -> CompiledGraph:
    """Bind cached instructions, native actions and shared rules before choosing any listener."""
    from pipeline.transforms.strategy import mana_rules
    from pipeline.transforms.strategy.ability_compiler import ResolvedCard, target_relative

    direct = direct_enabled()
    cards = deepcopy(cards)
    identity = mana_rules.commander_colors(cards, opposing_targeters) if CANONICAL else None
    outside_stack: dict[int, dict] = {}
    supplies: list[tuple[Ability, Endpoint]] = []
    abilities = []
    citations = []
    causes: dict[AbilityKey, Ability] = {}
    missing: list[Gap] = []
    withheld: list[Ability] = []
    missing_enchant = set()
    for pos, card in enumerate(cards):
        citations.append(Source(pos, card.get('oracle_id'), None, None))
        if not card.get('name'):
            missing.append(Gap(pos, 'unnamed'))
            continue
        supplies.extend(_native(card, pos))
        record = records.get(card.get('oracle_id', ''))
        if record is None or not fresh(record, card_input(card)):
            missing.append(Gap(pos, 'missing' if record is None else 'stale'))
            # CR 305.6 needs only the current type line. Never use an unresolved face.
            if direct and CANONICAL and not card.get('card_faces'):
                abilities.extend(mana_rules.land_abilities(card, pos))
            continue
        normal = None
        lines = set(range(1, len(record.lines) + 1))
        if card.get('card_faces') or '//' in (card.get('type_line') or ''):
            if direct and card.get('layout') == 'split' and card.get('card_faces'):
                from pipeline.transforms.strategy.fuse_rules import select_split

                selection = select_split(card, record)
            else:
                selection = present_face(card, record.lines)
            if not selection:
                missing.append(Gap(pos, 'face'))
                continue
            from pipeline.transforms.strategy.selected_face import bind_front_value, card_at_rest

            if CANONICAL:
                from pipeline.transforms.strategy.selected_face import adventurer

                normal = adventurer(card, record.lines, selection[0])
            outside_stack[pos] = normal or card_at_rest(card)
            faces = card.get('card_faces') or []
            # CR 712. Selecting a transforming back face establishes its
            # battlefield abilities, never an ordinary play from hand.
            transforming = CANONICAL and card.get('layout') == 'transform' and len(faces) == 2
            if transforming and 'cmc' not in selection[0] and faces[0].get('cmc', card.get('cmc')) == card.get('cmc'):
                bind_front_value(faces[0].get('mana_cost'), card.get('cmc'), selection[0])
            card, lines = selection
            if CANONICAL and 'role' in cards[pos]:
                card = dict(card, role=cards[pos]['role'])
            cards[pos] = card
            back = transforming and card['name'] == faces[1]['name']
            supplies.extend((a, port) for a, port in _native(card, pos) if not back or port.event == 'creature-attacks')
        citations[pos] = Source(pos, record.oracle_id, record.fingerprint, card['name'], tuple(sorted(lines)))
        if direct:
            primary_edges, unsupported = record.direct_evidence(
                card=card, position=pos, opposing=pos in opposing_targeters
            )
            if pos in outside_stack:
                bind_transform_value(outside_stack[pos], card, record.lines, primary_edges)
            if card.get('layout') == 'split' and isinstance(card.get('selected_face'), tuple):
                from pipeline.transforms.strategy.fuse_rules import group_spell

                primary_edges = group_spell(primary_edges)
            if card.get('split_costs'):
                from pipeline.transforms.strategy import aftermath_rules

                # On a partial spell keep independently verified results for inspection.
                # Without its full announcement they cannot supply a listener or holder.
                incomplete = lines.intersection(unsupported)
                withheld.extend(
                    e for e in primary_edges if e.line in incomplete and (not e.ability_line or e.ability_line in lines)
                )
                primary_edges = [e for e in primary_edges if e.line not in unsupported]
                card.pop('aftermath', None)
                if any(e.line in lines and aftermath_rules.printed(e) for e in primary_edges):
                    card['aftermath'] = True
                    supplies = [(a, p) for a, p in supplies if a.position != pos or p.event != 'spell-cast']
            _extend_direct(primary_edges, lines, events | EXTRA_EVENTS, card, abilities, causes, identity)
            if CANONICAL:
                abilities.extend(mana_rules.land_abilities(card, pos))
            if normal:
                from pipeline.transforms.strategy.adventure_rules import departure_edge

                if departure := departure_edge(card, normal, lines, primary_edges):
                    abilities.append(departure)
            if CANONICAL and 'Saga' in (card.get('type_line') or '').split():
                from pipeline.transforms.strategy.chapter_grants import intrinsic_operations

                supplies.extend(
                    intrinsic_operations(
                        card,
                        pos,
                        primary_edges,
                        lines={n: record.lines[n - 1] for n in lines},
                        complete=not lines.intersection(unsupported),
                    )
                )
        else:
            extraction = record.extraction
            extraction.validate_source(record.lines, events | EXTRA_EVENTS)
            unsupported = set(extraction.unsupported)
        if gaps := lines.intersection(unsupported):
            from pipeline.transforms.strategy.corpus_rules import printed_members

            missing.append(Gap(pos, 'unsupported', tuple(sorted(gaps))))
            # An uncited Enchant restriction can only veto evidence. It
            # cannot supply a property or remove an unrelated ability.
            if any(item.startswith('enchant ') for line in gaps for item in printed_members(record.lines[line - 1])):
                missing_enchant.add(str(pos))
        if direct:
            continue
        for branch in record.extraction.supported_branches(
            record.lines,
            independent_effects=not record.replayed_branches,
            verified=record.raw.prices() if isinstance(record.raw, ResolvedCard) else None,
        ):
            if branch.line not in lines or (branch.ability_line and branch.ability_line not in lines):
                continue
            from pipeline.transforms.strategy import corpus_actions, corpus_triggers

            if branch.keyword_rule:
                branch = corpus_triggers.bind_holder(branch, card)
            trigger = branch.trigger if record.replayed_branches else _self_entry(branch.trigger, card)
            # Targeting translates selection guards at the time of selection. A
            # result on that object must use the same side in the listener's frame.
            if (
                pos in opposing_targeters
                and branch.output
                and branch.output.actor != 'either'
                and isinstance(record.raw, ResolvedCard)
                and target_relative(record.raw.evidence, branch.branch, branch.from_results)
            ):
                port = branch.output.model_copy(update={'actor': relative(branch.output.actor, True)})
                branch = branch.model_copy(update={'output': port})
            primary = _bind(branch, pos, card, record.lines[branch.line - 1], trigger)
            if isinstance(record.raw, ResolvedCard):
                from pipeline.transforms.strategy.library_evidence import qualify_ordered

                primary = record.raw.cite(primary, branch.action)
                if not primary.counter_kind and (kind := declared_counter_kind(primary)):
                    primary = replace(primary, counter_kind=kind)
                try:
                    primary = qualify_ordered(primary, abilities)
                except ValueError:
                    missing.append(Gap(pos, 'unsupported', (primary.line,)))
                    continue
            abilities.append(primary)
            if record.replayed_branches:
                continue
            for result in corpus_actions.expand(branch):
                if result is branch:
                    continue
                consequence = _bind(result, pos, card, record.lines[result.line - 1], _self_entry(result.trigger, card))
                consequence = replace(
                    consequence,
                    declaration=primary.declaration,
                    route_index=primary.route_index,
                    result_index=primary.result_index,
                    selection_id=primary.selection_id,
                    trigger_from=primary.trigger_from,
                    player_link=primary.player_link,
                    from_results=primary.from_results if primary.player_link else consequence.from_results,
                )
                causes[consequence.key] = primary
                abilities.append(consequence)

    from pipeline.transforms.strategy.corpus_properties import effective_characteristics, enchant_eligible

    properties: dict[int, list[Ability]] = defaultdict(list)
    for ability in abilities:
        if ability.property_name and not ability.holder:
            properties[ability.position].append(ability)
    for pos, group in properties.items():
        cards[pos] = effective_characteristics(cards[pos], group)

    from pipeline.transforms.strategy import myriad_rules, ninjutsu
    from pipeline.transforms.strategy.direct_graph import rule_edges

    if direct:
        hand = [outside_stack.get(i, c) for i, c in enumerate(cards)]
        abilities.extend(ninjutsu.granted(abilities, hand, rule_edges))
        abilities.extend(myriad_rules.granted(abilities, cards, rule_edges))
        from pipeline.transforms.strategy.token_derivation import granted_ward

        for ward in list(granted_ward(abilities, cards)):
            abilities.extend(_expanded(ward, cards[ward.position], causes))

    from pipeline.transforms.strategy.death_copy import DeathCopy, copy_event

    observed = death.observe(cards) if death else None
    token_cards: dict[str, TokenCard] = {}

    def bind_token(
        token: Token, definition: TokenCard, maker: Ability, card: dict, gaps: set[int]
    ) -> Iterator[Ability]:
        subject = definition.subject()
        for primary in _token_abilities(token, definition, maker, card, gaps):
            for edge in _expanded(primary, subject, causes):
                # A second holder cannot inherit the first maker's assignment,
                # even when creation is a consequence of another action.
                if edge.output and edge.output.event == 'token-created' and _needs_creator(maker):
                    gaps.add(maker.position)
                    continue
                yield edge

    abilities, derived, gaps = expand_tokens(abilities, cards, observed, token_cards=token_cards, bind=bind_token)
    holders = {token.maker: token for token in derived if not token.unresolved_rule}
    subjects = {
        key: token_cards[token.card_id].subject() if token.card_id else token.subject()
        for key, token in holders.items()
    }
    sources = {ref.key: ref for ref in abilities}
    makers = {key: sources[key] for key in holders}
    for key, maker in makers.items():
        if isinstance(out := maker.output, DeathCopy):
            abilities.append(copy_event(maker))
            activation = TokenCard.from_effect(out, out.activation, ())
            abilities.extend(bind_token(holders[key], activation, maker, cards[maker.position], gaps))
    missing.extend(Gap(pos, 'token') for pos in sorted(gaps))

    # A delayed effect belongs to the maker. It is neither an intrinsic
    # ability of every such token nor another way of creating that token.
    from pipeline.transforms.strategy.corpus_triggers import TOKEN_RESULTS

    for maker in makers.values():
        result = TOKEN_RESULTS.get(maker.keyword_rule or '')
        if result and maker.output and maker.output.event == 'token-created':
            event, condition = result
            delayed = event != 'permanent-attached'
            abilities.append(
                replace(
                    maker,
                    branch=f'{maker.branch}-{event}',
                    output=maker.output.model_copy(update={'event': event, 'origin': 'battlefield'}),
                    conditions=(*maker.conditions, condition),
                    created_by=maker.key,
                    tapped=None,
                    quantity=None,
                    trigger=None if delayed else maker.trigger,
                    action_id=None if delayed else maker.action_id,
                    kind='delayed' if delayed else maker.kind,
                )
            )

    if direct and CANONICAL:
        # CR 602.2a. Announcement identifies a hidden source before paying
        # its own discard. This shared disclosure is not a reveal cost.
        for part in tuple(abilities):
            if (
                part.kind == 'activated'
                and part.payment_component
                and part.action_id
                and part.output
                and part.output.event == 'discard'
                and part.output.subject == 'self'
                and part.output.origin == 'hand'
                and not part.holder
            ):
                reveal = replace(
                    part,
                    branch=f'{part.branch}-announce',
                    kind=None,
                    payment_id=None,
                    payment_component=None,
                    cost=None,
                    payment_evidence=None,
                    quantity=None,
                    activation=None,
                    output=Endpoint(
                        event='card-revealed', actor=part.output.actor, subject='self', fragment='', origin='hand'
                    ),
                )
                causes[reveal.key] = part
                abilities.append(reveal)

    # A payment and all its outcomes share one activation on the same holder.
    activations = {ref.payment_id for ref in abilities if ref.output and ref.output.event == 'ability-activated'}
    for ref in abilities:
        # Ward's subject is the actual targeting action. Generate its
        # consequences only after binding the trigger (CR 702.21a).
        # A restricted counter also needs its particular targeting action.
        if ref.output and ref.keyword_rule != 'ward' and not ref.response:
            if ref.keyword_rule == 'aftermath' and ref.output.origin == 'stack':
                # The replacement needs a pending departure of an actual cast.
                continue
            # Keep the activation, even if the identity supplies no proven color.
            if not ref.production or ref.production.symbol != 'commander-color' or identity:
                supplies.append((ref, ref.output))
            # Secondary ports describe the same action and retain its object and price.
            if direct and (alias := placement_alias(ref)):
                supplies.append((ref, alias))
            if direct and (exile := ref.exile_port):
                supplies.append((ref, exile))
            if ref.output.event == 'search-library' and ref.output.subject == 'deck' and ref.output.origin == 'library':
                supplies.append((ref, _searcher(ref.output)))
            if ref.output.event == 'mana-doubled':
                # CR 701.10f. This projection supplies no fixed amount. The source determines activation timing.
                port = DoubledMana(
                    event='mana-produced', subject='self', actor=ref.output.actor, fragment='', doubling=ref.output
                )
                supplies.append((ref, port))
            if ref.keyword_rule == 'cycling':
                if ref.output.event == 'discard':
                    supplies.append((ref, ref.output.model_copy(update={'event': 'card-cycled'})))
                elif ref.output.event == 'search-library':
                    supplies.append(
                        (ref, Endpoint(event='library-shuffled', subject='player', actor='you', fragment=''))
                    )
                    supplies.append(
                        (
                            ref,
                            Endpoint(
                                event='card-revealed',
                                subject='deck',
                                actor='you',
                                fragment=ref.output.fragment,
                                origin='library',
                            ),
                        )
                    )
            if ref.investigate:
                supplies.append(
                    (ref, Endpoint(event='investigate', subject='player', actor=ref.output.actor, fragment=''))
                )
        if ref.activation and ref.payment_id not in activations:
            activations.add(ref.payment_id)
            supplies.append((ref, ref.activation))
    action_sources = []
    for ref in abilities:
        if ref.kind not in ('activated', 'loyalty') or not ref.payment_id or ref.payment_id in activations:
            continue
        if ref.is_mana_ability and not (ref.output and ref.output.event in mana_rules.ADDS_MANA):
            continue
        activations.add(ref.payment_id)
        actor = holders[ref.holder].actor if ref.holder else 'you'
        zone = 'hand' if ref.keyword_rule in ('cycling', 'ninjutsu') else None
        # A redirect to the source permanent and an operation on the
        # equipped or enchanted object use a battlefield holder (CR 113.6).
        if (
            ref.output
            and ref.output.origin == 'battlefield'
            and (attached_role(ref.output) or (ref.response and ref.output.subject == 'self'))
        ):
            zone = 'battlefield'
        activation = Endpoint(event='ability-activated', subject='self', actor=actor, fragment='', origin=zone)
        source = _activation_source(ref, records, holders, token_cards)
        if source is not ref:
            action_sources.append(source)
        supplies.append((source, activation))
    abilities.extend(action_sources)

    if direct:
        from pipeline.transforms.strategy.direct_graph import exhaust_payment

        # Project the single activation, never its individual results or an isolated payment on a partial line.
        partial = {(gap.position, line) for gap in missing for line in gap.lines}
        explicit = {a.payment_id for a, p in supplies if p.event == 'exhaust-activated'}
        exhaust = [
            (a, p.model_copy(update={'event': 'exhaust-activated'}))
            for a, p in supplies
            if p.event == 'ability-activated'
            and p.subject == 'self'
            and (a.position, a.line) not in partial
            and (payment := exhaust_payment(a))
            and payment not in explicit
        ]
        supplies.extend(exhaust)

    # Grants belong to an external ability, independent of the token's intrinsic instructions.
    for ref in token_mana_abilities(holders.values(), sources, grants_only=True):
        if CANONICAL and ref.granted_by and ref.oracle_id:
            grant = sources[ref.granted_by]
            ref = replace(ref, quantity=_granted_mana_quantity(grant, records[ref.oracle_id]))
        assert ref.output and ref.cost and ref.holder
        ports = [ref.output, ref.output.model_copy(update={'event': 'ability-activated'})]
        if ref.cost.tap:
            ports.append(ref.output.model_copy(update={'event': 'became-tapped'}))
        if ref.cost.sacrifice_self:
            ports.append(ref.output.model_copy(update={'event': 'permanent-sacrificed'}))
        abilities.append(ref)
        supplies.extend((ref, port) for port in ports)
        if CANONICAL:
            # The listener ports describe the activation. Only a proposed payment
            # checks readiness, using the original prepayment snapshot.
            abilities.extend(mana_rules.mana_payments(ref))

    # A player can be targeted by an Aura spell without a permanent attachment port.
    player_auras = {
        ref.object_id for ref in abilities if ref.property_name == 'enchant' and enchant_eligible(ref, None)
    }
    supplies.extend(aura_entries(ref for ref in abilities if ref.object_id not in player_auras))
    # A spell with multiple Enchant clauses selects one recipient.
    object_auras = {
        ref.object_id for ref in abilities if ref.property_name == 'enchant' and not enchant_eligible(ref, None)
    }
    seen_auras: set[str] = set()
    for ref in abilities:
        if ref.property_name == 'enchant':
            if ref.object_id in seen_auras or ref.holder:
                continue
            if ref.object_id in player_auras and (ref.object_id in object_auras or ref.object_id in missing_enchant):
                continue
            seen_auras.add(ref.object_id)
        supplies.extend((ref, port) for port in selections(ref))

    bind_aura_ports(supplies, missing_enchant)
    if seen_auras:
        rules = AttachmentRules(abilities, missing_enchant=missing_enchant)
        for index, (source, port) in enumerate(supplies):
            if not source.line and port.is_battlefield_entry and source.object_id in seen_auras:
                supplies[index] = source, rules.native_entry(source.object_id, port)

    if withheld:
        # Retain token definitions, never the abilities or entries of an unproven holder.
        _, definitions, _ = expand_tokens(withheld, cards, None, token_cards=token_cards)
        derived.extend(definitions)

    # Derive once per distinct definition, with no otags inherited from the maker.
    catalog = assets or load_assets()
    definitions_with_attributes = tuple(
        replace(card_def, attributes=tuple(sorted(derive_full_card_attributes(card_def.subject(), catalog))))
        for card_def in token_cards.values()
    )
    from pipeline.transforms.strategy import immediate_exile, provision_meld

    movements = {
        a.key: (None, None)
        for edge in abilities
        for group in provision_meld.suppliers(edge, abilities).values()
        for a in group
        if a
    }
    from pipeline.transforms.strategy.adventure_rules import AdventureExit

    movements.update(
        (a.key, (None, None)) for a in abilities if immediate_exile.gated(a) or isinstance(a, AdventureExit)
    )
    payments = tuple(a for a in abilities if causes.get(a.key, a).payment_component is not None)
    graph = CompiledGraph(
        _admitted_payments=tuple(_payment_events(payments)) if CANONICAL else (),
        _movements=movements,
        _withheld=frozenset(e.key for e in withheld)
        | frozenset(e.key for e in abilities if e.cost and e.cost.life == 'commander-colors'),
        _commander_colors=identity,
        _outside_stack=outside_stack,
        sources=tuple(citations),
        gaps=tuple(missing),
        abilities=(*abilities, *withheld),
        _ordinary=tuple(supplies),
        _causes=causes,
        payments=payments,
        tokens=tuple(derived),
        token_cards=definitions_with_attributes,
        _crew=tuple(_crew_attacks(abilities, cards)),
        _cards=tuple(cards),
        _subjects=subjects,
        _makers=makers,
        _missing_enchant=frozenset(missing_enchant),
        _observed=observed,
        _opposing=opposing_targeters,
    )
    if graph._withheld:
        graph = _withhold_dependents(graph)
    if CANONICAL and observed:
        for key, token in holders.items():
            maker = makers[key]
            if isinstance(maker.output, DeathCopy):
                # Without a proposed death the route remains discoverable. Once a
                # death is supplied, only that exact witness can enable its holder.
                if not isinstance(token.original, int) or not graph._available(maker):
                    blocked = graph._withheld | {key} | {e.key for e in graph.abilities if e.holder == key}
                    graph = _withhold_dependents(replace(graph, _withheld=blocked))
                    continue
                evidence = tuple(
                    e
                    for e in graph.abilities
                    if e.created_by == maker.key and e.output and e.output.event == 'creature-copied'
                )
                if len(evidence) == 1 and graph._available(evidence[0]):
                    graph = bind_actions(graph, maker, str(token.original), token=token, dependencies=evidence)
    return graph


def _withhold_dependents(graph: CompiledGraph) -> CompiledGraph:
    """Keep declarations inspectable. Lose a role only when no supported supplier remains."""
    blocked = set(graph._withheld)
    positions = {key[0] for key in blocked}
    roles = {
        edge.key: [
            *({a.key for a in group if a} for group in graph.dependency_roles(edge).values()),
            *({key} for key in (edge.holder, edge.created_by) if key is not None),
        ]
        for edge in graph.abilities
        if edge.position in positions and edge.key not in blocked
    }
    # Propagate only from a known withheld supplier. Unresolved references
    # with no identified supplier keep their existing evidence policy.
    while True:
        lost = {
            key
            for key, groups in roles.items()
            if key not in blocked and any(group and group <= blocked for group in groups)
        }
        if not lost:
            break
        blocked.update(lost)
    return replace(
        graph,
        _withheld=frozenset(blocked),
        _ordinary=tuple(port for port in graph._ordinary if port[0].key not in blocked),
        _crew=tuple(port for port in graph._crew if port[0].key not in blocked and port[2].key not in blocked),
    )


def _joins(
    deck: CompiledGraph,
    rules: AttachmentRules,
    consumers: dict[str, list[Port]],
    receipts: _Receipts,
    player: str | None,
    *,
    preparing: bool = False,
) -> Iterator[tuple[Path, dict, bool | None, list[Ability]]]:
    """Use the same joins for local receipts, supporting tokens and observed paths."""
    cards = list(deck._cards)
    subjects, makers = deck._subjects, deck._makers
    observed, opposing_targeters = deck._observed, deck._opposing
    supplies = deck._ordinary
    holders = {token.maker: token for token in deck.tokens if not token.unresolved_rule}
    positions = {key[0] for key in receipts.creators}
    for source, out in supplies:
        if preparing and source.position not in positions:
            continue
        # Bind only the original output. Secondary ports such as the activation
        # or searching player cannot certify the result's object.
        listeners = consumers
        receipt = None
        if out is source.output and _result_key(source, source.branch) in receipts.selections:
            receipt = _Receipt(source)
            listeners = {**consumers, out.event: [*consumers.get(out.event, ()), (_RECEIPT, _receipt_port(out))]}
        relevant = [event for event in candidate_events(out, native=source.line == 0) if event in listeners]
        if not relevant:
            continue
        controller = holders[source.holder].actor if source.holder and not source.linked_face else 'you'
        for bound, subject in _candidates(
            source, out, controller, relevant, listeners, cards, subjects, makers, opposing_targeters, receipts
        ):
            if not replacement_rules.compatible(source, bound.target):
                continue
            if player and not bound.player_role and out.subject == bound.listener.subject == 'player':
                bound = replace(bound, player_role=player)
            if receipts.draws and (draw := receipts.draws.get(source.key)):
                bound = replace(bound, player_role=bound.player_role or draw.player, delayed_draw=draw)
            evidence: list[Ability] = []
            matches = [] if receipt or source.from_results else None
            if bound.target.requires_spent_mana and bound.target.requires_commander_type:
                from pipeline.transforms.strategy.mana_rules import shares_commander_type

                if shares_commander_type(deck, subject) is False:
                    yield bound, subject, False, evidence
                    continue
            result = _qualifies(bound, subject, cards, subjects, observed, rules, evidence, receipts, matches)
            if receipt and bound.target is _RECEIPT:
                if preparing and source.key in receipts.creators:
                    roles = receipts.creators[source.key]
                    for match in matches or ():
                        if match.controller and not roles.get(match.controller):
                            roles[match.controller] = match.eligible
                # A copy supplies the spell Event. Its position gives provenance
                # but cannot supply a physical card for a named result (CR 707.10).
                if out.event != 'spell-copied' and bound.participant is not None and matches:
                    receipt.matches[bound.participant].extend(matches)
                continue
            if result is True and source.from_results and matches and all(m.binds_input for m in matches if m.eligible):
                bound = replace(bound, result_binds_input=True)
            if not preparing:
                # Keep the path label stable. Eligibility uses the actual object name,
                # including the name derived from its subtypes under CR 111.4.
                participant = bound.participant
                if participant and participant[0] == 'token' and (token := holders.get(participant[1])):
                    bound = replace(bound, subject=token.name or token.type_line)
                yield bound, subject, result, evidence
        if receipt:
            # Declaration order makes chains finite. Publish only after all
            # participants were checked, so no result can serve as its own proof.
            receipts.selections[_result_key(source, source.branch)] = receipt


def _traversal_view(deck: CompiledGraph) -> CompiledGraph:
    """Recheck the evidence of a projected graph before joining any of its ports."""
    # A projected deck can retain the declaration and its cached ports
    # after losing a token maker. Apply the same test as receipt replay
    # before any local receipt, holder or listener can use that route.
    blocked = (
        deck._withheld
        | deck._missing_taps
        | {
            a.key
            for a in deck.abilities
            if ((a.output and a.output.event == 'token-created') or a.copy_origin) and not deck._available(a)
        }
    )
    for proof in deck.copies.values():
        if not proof.supported(deck):
            blocked = blocked | {e.key for e in proof.outputs}
    if not blocked:
        return deck
    view = _withhold_dependents(replace(deck, _withheld=blocked))
    # Other cards can select a token without listening to its creation.
    # Keep the declaration inspectable, but withhold its object as well.
    return replace(
        view,
        _subjects={k: v for k, v in view._subjects.items() if k not in view._withheld},
        _makers={k: v for k, v in view._makers.items() if k not in view._withheld},
    )


def _traverse(
    deck: CompiledGraph,
    on_failure: Callable[[Path, bool | None], None] | None,
    player: Literal['you', 'opponent'] | None,
    draws: tuple[DelayedDraw, ...] = (),
) -> ConditionalGraph:
    deck = _traversal_view(deck)
    cards = list(deck._cards)
    subjects, makers = deck._subjects, deck._makers
    observed, opposing_targeters = deck._observed, deck._opposing
    abilities = tuple(a for a in deck.abilities if a.key not in deck._withheld) if deck._withheld else deck.abilities
    # All dependent results share the exact price, including a component
    # whose eligibility was left unresolved by the author.
    unresolved_payments = frozenset(
        cost.payment_id
        for cost in deck.payment_components
        if cost.payment_id and cost.output and any(g.needs_evidence for g in cost.output.guards)
    )
    # Use the verified payment port. A selector for another land may
    # have exactly the same fragment as a return of the source itself.
    returned_holders = frozenset(
        cost.payment_id
        for cost in deck.payment_components
        if cost.payment_id
        and cost.output
        and cost.output.event == 'permanent-returned'
        and cost.output.subject == 'self'
    )
    # Crew requires the granted type on the attacker, never an ordinary attack by the printed Vehicle.
    supplies = deck._ordinary
    consumers: dict[str, list[Port]] = defaultdict(list)
    for ref in abilities:
        if ref.trigger:
            consumers[ref.trigger.event].append((ref, ref.trigger))
    holders = {token.maker: token for token in deck.tokens if not token.unresolved_rule}
    rules = AttachmentRules(
        abilities,
        missing_enchant=deck._missing_enchant,
        cards=cards,
        holders={k: t.actor for k, t in holders.items()},
        shrouded_tokens=(k for k, t in holders.items() if 'shroud' in t.keywords),
    )
    paths = []
    unresolved = []
    grants = [
        ref for ref, port in supplies if port.event == 'type-granted' and port.subject == 'deck' and not ref.trigger
    ]
    # A later action can consume a token even if no card listens for its
    # creation. Prove those routes first, independent of deck ordering.
    pending: dict[AbilityKey, dict[str, bool | None]] = {k: {} for k, a in makers.items() if _needs_creator(a)}
    selections: dict[_ResultKey, _Receipt | None] = {
        _result_key(a, branch): None for a in abilities for branch in (*a.from_results, *a.dealer_from, *a.after)
    }
    # An emblem is a command-zone operation with no Event port. Keep the
    # exact admitted issuer separate from ordinary selection receipts.
    emblems = {}
    if any(a.command_source for a in abilities):
        from pipeline.transforms.strategy.provision_exile import Emblem

        emblems = {
            p.edge.key: p.edge for p in deck.provisions if isinstance(p.rule, Emblem) and deck._available(p.edge)
        }
    # Named results and chapter grants need their own receipts even without listeners.
    for edge in abilities:
        if edge.player_link:
            for name in edge.player_link.results:
                selections[_result_key(edge, name)] = None
        if edge.kind == 'activated' and edge.granted_by and edge.after == (edge.granted_by[2],):
            selections[edge.position, None, None, edge.granted_by[2]] = None
    if pending:
        linked = {e: [(a, p) for a, p in pairs if a.trigger_from] for e, pairs in consumers.items()}
        linked = {e: pairs for e, pairs in linked.items() if pairs}
        relevant = {**selections, **{_result_key(makers[k], makers[k].branch): None for k in pending}}
        # Each role can advance from absent to unknown to verified. A cycle
        # without an independent input cannot seed itself.
        while True:
            previous = {key: roles.copy() for key, roles in pending.items()}
            trial = _Receipts(
                dict(relevant),
                creators=pending,
                emblems=emblems,
                movements=deck._movements,
                returned_holders=returned_holders,
                unresolved_payments=unresolved_payments,
            )
            for _ in _joins(deck, rules, linked, trial, None, preparing=True):
                pass
            if previous == pending:
                break
    receipts = _Receipts(
        selections,
        creators=pending,
        emblems=emblems,
        movements=deck._movements,
        draws={draw.ability.key: draw for draw in draws},
        returned_holders=returned_holders,
        unresolved_payments=unresolved_payments,
    )
    # A native input can precede the listener's prerequisite or mana
    # source in deck order. A reflexive supplier needs its own trigger
    # before it can witness a later success requirement on the same action.
    required = {_result_key(a, branch) for a in abilities for branch in a.after}
    inputs: dict[str, list[Port]] = defaultdict(list)
    for a in abilities:
        if a.trigger and (a.binds_mana_source or (a.trigger_from and _result_key(a, a.branch) in required)):
            inputs[a.trigger.event].append((a, a.trigger))
    if inputs or required:
        for _ in _joins(deck, rules, inputs, receipts, None):
            pass
    deferred_grants = any(grant.from_results for grant in grants)
    pending_entries = []
    for bound, subject, result, evidence in _joins(deck, rules, consumers, receipts, player):
        if result is True:
            paths.append(_with_routes(bound, evidence))
            continue
        if result is None:
            unresolved.append(bound)
        elif on_failure:
            on_failure(bound, False)
        if grants and bound.event == 'land-enters-battlefield' and bound.position is not None:
            if deferred_grants:
                pending_entries.append((bound, subject))
            else:
                paths.extend(
                    _granted_entries(bound, subject, cards, grants, subjects, rules, receipts, unresolved, on_failure)
                )
    # A supporting grant may be printed later in the deck than the entering land.
    for bound, subject in pending_entries:
        paths.extend(_granted_entries(bound, subject, cards, grants, subjects, rules, receipts, unresolved, on_failure))
    for step in list(_ward_results(paths, consumers, cards)):
        routes: list[Ability] = []
        assert step.position is not None
        outcome = _qualifies(
            step, cards[step.position], cards, subjects, rules=rules, evidence=routes, receipts=receipts
        )
        if outcome is True:
            paths.append(_with_routes(step, routes))
        elif outcome is None:
            unresolved.append(step)
        elif on_failure:
            on_failure(step, False)
    for source, out, grant, attacker in deck._crew:
        for target, need in (pair for event in candidate_events(out) for pair in consumers.get(event, ())):
            path = Path(source, target, need.event, grant.card, grant.position, out, need, support=grant)
            result = _qualifies(path, attacker, cards, subjects, rules=rules, receipts=receipts)
            if result is True:
                paths.append(path)
            elif result is None:
                unresolved.append(path)
            elif on_failure:
                on_failure(path, False)
    unresolved = _follow_participants(paths, unresolved, cards, subjects, observed, rules, receipts)
    bound = tuple(paths)
    return ConditionalGraph(
        bound,
        tuple(unresolved),
        deck.incomplete,
        abilities,
        enablements(abilities, bound, cards, tokens=subjects, rules=rules),
        deck.tokens,
        deck.token_cards,
        _requirements(abilities, supplies, cards, subjects, makers, rules, opposing_targeters, receipts, observed),
        tuple(deepcopy(cards))
        if any(
            ref.response
            or ref.trigger_amount
            or inherited_grant(ref)
            or any(g.condition for port in (ref.output, ref.trigger) if port for g in port.guards)
            for ref in abilities
        )
        else (),
        opposing_targeters,
        source_gaps=deck.gaps,
        _subjects=subjects,
        _rules=rules,
        _receipts=receipts,
    )


def _ward_results(
    paths: list[Path], consumers: dict[str, list[tuple[Ability, Endpoint]]], cards: list[dict]
) -> Iterator[Path]:
    """Bind each unpaid Ward outcome to the action that selected its holder."""
    for hit in paths:
        roles, ward = hit.targeting, hit.target
        if not roles or ward.keyword_rule != 'ward' or not ward.output:
            continue
        if roles.external or roles.counterable is not True or hit.source.holder:
            continue
        # A stack copy can be countered but is not a card (CR 707.10).
        if ward.output.event == 'card-enters-graveyard' and roles.cast is not True:
            continue
        pos = hit.source.position
        port = ward.output.model_copy(update={'actor': roles.controller})
        for receiver, need in consumers.get(port.event, ()):
            yield Path(ward, receiver, port.event, cards[pos]['name'], pos, port, need, targeting_action=hit.source.key)


def _requirements(
    abilities: tuple[Ability, ...],
    supplies: Sequence[Port],
    cards: list[dict],
    subjects: dict[AbilityKey, dict],
    makers: dict[AbilityKey, Ability],
    rules: AttachmentRules,
    opposing_targeters: frozenset[int],
    receipts: _Receipts,
    death: Observation | None,
) -> tuple[RequirementSupport, ...]:
    """Reuse the trigger join for eligibility only. Each requirement keeps its own time window.

    A missing supplier does not prove a condition impossible. A supplier might
    come from outside this deck. Neither result authorizes a step in downstream().
    """
    from pipeline.transforms.strategy.death_copy import damage_listener

    required = [(ref, r) for ref in abilities for r in ref.requires]
    if not required:
        return ()
    by_event = defaultdict(list)
    for source, out in supplies:
        for event in candidate_events(out, native=source.line == 0):
            by_event[event].append((source, out))
    results = []
    for target, requirement in required:
        need = damage_listener(target, requirement, death)
        if need is None:
            results.append(RequirementSupport(target, requirement, (), ()))
            continue
        if inherited_grant(target) and target.output:
            # The counter belongs to the recipient, not the source of the grant.
            need = need.model_copy(
                update={'subject': 'any', 'actor': target.output.actor, 'fragment': target.output.fragment}
            )
        consumers = {need.event: [(target, need)]}
        hits, unknown = [], []
        for source, out in by_event[need.event]:
            # This action's own consequences cannot establish an earlier
            # occurrence without a separate witness for the prior use.
            if source.action_id is not None and source.action_id == target.action_id:
                continue
            owner = makers[source.holder].output if source.holder and source.holder in makers else None
            for path, subject in _candidates(
                source,
                out,
                owner.actor if owner else 'you',
                [need.event],
                consumers,
                cards,
                subjects,
                makers,
                opposing_targeters,
                receipts,
            ):
                path = replace(path, prerequisite=requirement)
                routes: list[Ability] = []
                result = _qualifies(path, subject, cards, subjects, rules=rules, evidence=routes, receipts=receipts)
                if result is True:
                    hits.append(_with_routes(path, routes))
                elif result is None:
                    unknown.append(path)
        results.append(RequirementSupport(target, requirement, tuple(hits), tuple(unknown)))
    return tuple(results)


# A private, unrestricted endpoint lets the usual join check a result even
# when no card listens for its Event. It supplies no listener identity.
_RECEIPT = Ability('', -1, 0, 'result', '', None)
type _ResultKey = tuple[int, AbilityKey | None, AbilityKey | None, str]

_IN_PLACE = {'became-tapped', 'untap', 'counter-placed', 'counter-modified', 'type-granted', 'ability-granted'}


@dataclass(frozen=True)
class _Match:
    """Keep identity and control together for each possible source of a result."""

    eligible: bool | None
    binds_input: bool
    controller: str | None
    owner: str | None
    actor: str


@dataclass
class _Receipt:
    """One earlier branch can have several eligible controller assignments per participant."""

    source: Ability
    matches: dict[tuple, list[_Match]] = field(default_factory=lambda: defaultdict(list))


@dataclass
class _Receipts:
    """Evidence scoped to this walk, never cached on a card or shared across decks."""

    selections: dict[_ResultKey, _Receipt | None]
    unresolved_payments: frozenset[ActionId] = frozenset()
    returned_holders: frozenset[ActionId] = frozenset()
    triggers: TriggerWitnesses = field(default_factory=TriggerWitnesses)
    emblems: dict[AbilityKey, Ability] = field(default_factory=dict)
    creators: dict[AbilityKey, dict[str, bool | None]] = field(default_factory=dict)
    draws: dict[AbilityKey, DelayedDraw] = field(default_factory=dict)
    movements: Mapping[AbilityKey, tuple[bool | None, Member | None]] = field(default_factory=dict)

    def holder_port(self, ability: Ability, port: Endpoint) -> Endpoint:
        """Interpret an intrinsic role in the frame of this creation route alone."""
        if not ability.holder or port.actor == 'either' or not (roles := self.creators.get(ability.holder)):
            return port
        actor = 'either' if len(roles) > 1 else relative(port.actor, 'opponent' in roles)
        return port if actor == port.actor else port.model_copy(update={'actor': actor})

    def holder_match(self, ability: Ability, port: Endpoint, actor: str) -> bool | None:
        """A possible but unproved creation cannot authorize its holder's ability."""
        if not ability.holder or not (roles := self.creators.get(ability.holder)):
            return True
        if port.actor == 'either':
            return True if any(roles.values()) else None
        return roles.get(relative(actor, port.actor == 'opponent'), False)

    def player_result(self, source: Ability, selector: str, obj: tuple, controller: str | None) -> bool | None:
        """The named result must qualify for the very object that supplied the player."""
        if not source.player_link or not source.player_link.results or selector in source.player_link.results:
            return True
        unknown = False
        for name in source.player_link.results:
            if name in source.player_link.selectors:
                continue
            receipt = self.selections.get(_result_key(source, name))
            if receipt is None:
                unknown = True
                continue
            # The receipt already proves the intervening selections. The named
            # move can follow another result on the same object, such as a tap.
            if receipt.source.action_id != source.action_id:
                continue
            for match in receipt.matches.get(obj, ()):
                if match.actor != controller:
                    continue
                if match.eligible:
                    return True
                unknown = True
        return None if unknown else False

    def prerequisite(self, ability: Ability, cards: list[dict], selected: tuple | None = None) -> bool | None:
        """Filter the actual earlier witness. A shared selection cannot borrow a sibling."""
        if ability.command_source:
            issuer = self.emblems.get(ability.command_source)
            if not issuer or issuer.position != ability.position or ability.after[-1:] != (issuer.branch,):
                return None
            if issuer.unresolved_actor or issuer.payment_id in self.unresolved_payments or issuer.command_source:
                return None
            ready = self.prerequisite(issuer, cards)
            # Only the final link names the issuer. Check any earlier local
            # prerequisite against the child's own action below.
            if ready is not True or len(ability.after) == 1:
                return ready
        if not ability.after:
            return None if ability.counted_exile or ability.after_filters else True
        if ability.kind == 'activated' and ability.granted_by and ability.after == (ability.granted_by[2],):
            from pipeline.transforms.strategy.chapter_grants import supplies_activation

            receipt = self.selections.get((ability.position, None, None, ability.after[0]))
            if not receipt:
                return None
            if not supplies_activation(receipt.source, ability):
                return False
            matches = receipt.matches.get(('printed', ability.position), ())
            return True if any(m.eligible for m in matches) else None if matches else False
        receipt = self.selections.get(_result_key(ability, ability.after[0]))
        if receipt is None:
            return None
        if ability.action_id is None or receipt.source.action_id != ability.action_id:
            return False
        condition = ability.counted_exile
        if condition and not receipt.source.result_port('card-exiled'):
            return False
        filters = (*ability.after_filters, Guard(fragment=condition)) if condition else ability.after_filters
        unknown = False
        shared = ability.after[0] in ability.from_results
        for participant, matches in receipt.matches.items():
            if filters:
                if shared and selected is not None and selected != participant:
                    continue
                if participant[0] != 'printed':
                    unknown |= bool(ability.after_filters)
                    continue
                # This walk can establish printed characteristics and identity,
                # never dynamic modifications or a particular board state.
                key = str(participant[1])
                printed = {key: cards[participant[1]]}
                facts = {'object': key, 'source': ability.object_id}
                eligible = conjunction(g.check(facts, printed, printed) for g in filters)
                if eligible is not True:
                    unknown |= eligible is None
                    continue
            if any(m.eligible for m in matches):
                return True
            unknown |= any(m.eligible is None for m in matches)
        return None if unknown else False


def _direct_selection(path: Path) -> bool | None:
    """A card selected directly in another zone cannot also pay its battlefield cost."""
    out = path.producer
    if path.source.holder or path.position != path.source.position or out.origin not in ('graveyard', 'hand'):
        return True
    if out.subject == 'deck' and path.source.cost and path.source.cost.tap:
        return False
    trigger = path.source.trigger
    if out.origin == 'graveyard' and trigger and trigger.subject == 'self' and trigger.is_battlefield_entry:
        # Having entered does not put this object back into the graveyard.
        # Reuse needs evidence of another move, even when types match.
        return None
    return True


def _trigger_participant(source: Ability, trigger: Endpoint, facts: dict, objects: dict) -> bool | None:
    """Check the inherited object without borrowing the later Event's actor, zone or source."""
    shared = {k: facts[k] for k in ('object', 'object_name', 'object_owner', 'token') if k in facts}
    actors = ('you', 'opponent') if trigger.actor == 'either' else (trigger.actor,)
    outcomes = []
    for actor in actors:
        observation = Observation(
            trigger.event,
            dict(shared, actor=actor, origin=trigger.origin, destination=trigger.destination, ordinal=trigger.ordinal),
            objects,
        )
        outcomes.append(observation.check(trigger, holder=source.object_id))
    return conjunction(
        (
            event_accepts(trigger.event, objects[facts['object']], token=facts['token']),
            True if True in outcomes else None if None in outcomes else False,
        )
    )


def _dealer_target(source: Ability, selector: Ability) -> bool:
    """Only a selection on the damage action can supply its named dealer."""
    return (
        source.action_id is not None
        and selector.action_id == source.action_id
        and selector.output is not None
        and selector.output.event == 'became-target'
    )


def _dealer_selection(path: Path, receipts: _Receipts | None, recipient: str | None) -> bool | None:
    """Check the dealer against this choice of recipient receipt."""
    source = path.source
    if path.producer is not source.output or not source.dealer_from:
        return True
    dealer = path.linked
    if not receipts or not dealer or dealer.role != 'dealer' or not dealer.object_id.isdecimal():
        return None
    participant = ('printed', int(dealer.object_id))
    unknown = False
    for branch in source.dealer_from:
        # Reusing a selection reuses its object. Separate slots can have identical filters.
        if branch == recipient and participant != (path.prior_object or path.participant):
            continue
        receipt = receipts.selections.get(_result_key(source, branch))
        if receipt is None:
            unknown = True
            continue
        if not _dealer_target(source, receipt.source):
            continue
        for match in receipt.matches.get(participant, ()):
            if match.controller == dealer.controller:
                if match.eligible:
                    return True
                unknown = True
    return None if unknown else False


def _selection(
    path: Path, receipts: _Receipts | None, rules: AttachmentRules | None, facts: dict, objects: dict
) -> tuple[bool | None, bool]:
    """Return eligibility and whether every eligible alternative requires the trigger object."""
    source, out = path.source, path.producer
    # A second Event for the same movement must re-use the original
    # selection. Otherwise a named discard can exile an unrelated card.
    if out.event == 'card-exiled' and out is not source.output and out == source.exile_port:
        assert source.output
        path = replace(path, producer=source.output)
        out = source.output
    implicit = selected_result(rules, source, out, facts, objects) if rules and not path.targeting else True
    if (
        source.relation == 'same'
        and source.trigger
        and out == source.output
        and (
            (out.event == 'recursion-from-graveyard' and out.destination == 'exile')
            or (receipts and _result_key(source, source.branch) in receipts.selections)
        )
    ):
        # The receipt must also constrain direct paths when nobody supplies
        # the trigger in this deck. Later results inherit this same check.
        implicit = conjunction((implicit, _trigger_participant(source, source.trigger, facts, objects)))
    direct = conjunction((_direct_selection(path), implicit))
    # A secondary player or activation port does not select the result's card.
    if not source.from_results or (out != source.output and not (source.player_link and out.event == 'search-library')):
        return conjunction((direct, _dealer_selection(path, receipts, None))), source.binds_input
    if not receipts or path.participant is None:
        return None, False
    inherited_match = False
    unknown = False
    for branch in source.from_results:
        dealer = _dealer_selection(path, receipts, branch)
        if dealer is False:
            continue
        receipt = receipts.selections.get(_result_key(source, branch))
        if receipt is None:
            unknown = True
            continue
        same_action = source.action_id is not None and source.action_id == receipt.source.action_id
        prior = receipt.source.output
        selector = bool(prior and prior.event == 'became-target')
        graveyard_entry = out.origin == 'graveyard' and out.is_battlefield_entry
        if source.player_link:
            if not same_action or not selector or not path.prior_object:
                continue
            # A battlefield listener cannot observe a later result from exile.
            # A token definition alone cannot establish two distinct instances.
            if source.player_link.moved and path.target.kind != 'delayed':
                if path.target.holder and path.prior_object == (
                    'linked' if path.target.linked_face else 'token',
                    path.target.holder,
                ):
                    unknown = True
                    continue
                if not path.target.holder and path.prior_object == ('printed', path.target.position):
                    continue
            for match in receipt.matches.get(path.prior_object, ()):
                actor = match.owner if source.player_link.role == 'owner' else match.controller
                if actor is None:
                    unknown = True
                elif actor == facts['actor']:
                    if (
                        source.dealer_from
                        and branch in source.dealer_from
                        and path.linked
                        and match.controller != path.linked.controller
                    ):
                        continue
                    supplied = receipts.player_result(source, branch, path.prior_object, match.controller)
                    outcome = conjunction((match.eligible, dealer, direct, supplied))
                    if outcome is True:
                        return True, False
                    unknown |= outcome is None
            continue
        for match in receipt.matches.get(path.participant, ()):
            selected = direct
            inherited = same_action and match.binds_input
            if match.controller and same_action and not path.targeting:
                if out.origin in (None, 'battlefield'):
                    # A named chain already checked its selection. Repeating a
                    # type filter after entry must not retarget the new object
                    # under its previous controller.
                    entrant = prior and (prior.is_battlefield_entry or prior.event == 'token-created')
                    if selector or entrant or receipt.source.from_results:
                        selected = True
                    selected = conjunction((selected, match.controller == facts['actor']))
                elif selector and graveyard_entry:
                    # The action selected this permanent on the battlefield.
                    # Return after a later death makes no graveyard choice at payment.
                    selected = implicit
            if (
                not same_action
                and source.kind == 'delayed'
                and source.trigger
                and source.trigger.event == 'permanent-dies'
                and source.trigger.subject == 'any'
                and selector
                and graveyard_entry
            ):
                # A delayed return of the selected permanent needs its own death.
                # A separate holder leaving play is not this transition.
                inherited = True
                selected = conjunction((selected, _trigger_participant(source, source.trigger, facts, objects)))
            outcome = conjunction((match.eligible, selected, dealer))
            if outcome is True:
                if not inherited:
                    return True, False
                inherited_match = True
            elif outcome is None:
                unknown = True
    if inherited_match:
        return True, True
    return (None if unknown else False), False


def _receipt_port(out: Endpoint) -> Endpoint:
    """Check the original Event and zones without imposing another card's restrictions."""
    return Endpoint(
        event=out.event,
        subject='player' if out.subject == 'player' else 'deck',
        actor='either',
        fragment='',
        origin=out.origin,
        destination=out.destination,
        granted_type=out.granted_type,
    )


def _candidates(
    source: Ability,
    out: Endpoint,
    controller: str,
    relevant: list[str],
    consumers: dict[str, list[tuple[Ability, Endpoint]]],
    cards: list[dict],
    subjects: dict[AbilityKey, dict],
    makers: dict[AbilityKey, Ability],
    opposing_targeters: frozenset[int] = frozenset(),
    receipts: _Receipts | None = None,
) -> Iterator[tuple[Path, dict]]:
    """Expand a second role only for producers with a matching listener and an explicit selector."""
    for linked in participants(source, out, cards, controller if controller != 'either' else None):
        for pos, subject, support in _participants(source, out, cards, subjects, makers):
            for event in relevant:
                for target, need in consumers[event]:
                    path = Path(source, target, event, subject.get('name', ''), pos, out, need, support, linked=linked)
                    if event == 'became-target' and out.origin == 'graveyard' and source.property_name != 'enchant':
                        if pos != source.position and need.origin == 'graveyard':
                            yield path, subject
                    elif event == 'became-target':
                        # Printed holders are considered on our side. Other participants
                        # may have either controller, constrained by the same two guards.
                        if (source.kind == 'spell' or source.property_name == 'enchant') and (
                            (pos == source.position and not source.holder) or source.object_id == target.object_id
                        ):
                            # The spell on the stack is not also a permanent in play.
                            continue
                        owner = None
                        if support and support.output and support.output.actor != 'either':
                            owner = support.output.actor
                        elif pos is not None and (
                            (pos == source.position and not source.holder)
                            or (pos == target.position and not target.holder)
                        ):
                            owner = 'you'
                        opposing = source.position in opposing_targeters
                        if pos == source.position and opposing and not source.holder:
                            owner = 'opponent'
                        for roles in assignments(source, out, target, need, owner=owner, opposing=opposing):
                            if owner and roles.object_controller != owner:
                                continue
                            yield replace(path, targeting=roles), subject
                    elif source.player_link and (out is source.output or out.event == 'search-library'):
                        for bound in _controller_bindings(path, receipts):
                            yield bound, subject
                    else:
                        for bound in _player_bindings(path, receipts):
                            yield bound, subject


def _follow_dealers(
    paths: list[Path],
    unresolved: list[Path],
    cards: list[dict],
    subjects: dict[AbilityKey, dict],
    observed: Observation | None,
    rules: AttachmentRules,
    receipts: _Receipts,
) -> list[Path]:
    """Carry the incoming dealer and its evidence independently of the new victim."""
    follow: dict[AbilityKey, list[Path]] = defaultdict(list)
    for step in unresolved:
        if step.follows_dealer:
            follow[step.source.key].append(step)
    if not follow:
        return unresolved

    pending_dealers: list[Path] = []
    supplied = set()
    # Each new hit may supply another trigger. Reuse each assignment once
    # so a cycle can neither start itself nor expand without bound.
    for hit in paths:
        if hit.target.key not in follow or not hit.linked or hit.linked.role != 'dealer':
            continue
        key = (hit.target.key, hit.source.key, hit.linked, hit.participant)
        if key in supplied:
            continue
        subject = _path_subject(hit, cards, subjects)
        if subject is None:
            continue
        occurrences: list[Observation] = []
        _qualifies(hit, subject, cards, subjects, observed, rules, receipts=receipts, observations=occurrences)
        if not occurrences:
            continue
        supplied.add(key)
        for path in follow[hit.target.key]:
            candidate = _path_subject(path, cards, subjects)
            if candidate is None:
                pending_dealers.append(path)
                continue
            for occurrence in occurrences:
                step = replace(path, linked=hit.linked, trigger_observation=occurrence)
                if not hit.continues_to(step):
                    continue
                evidence = []
                result = _qualifies(step, candidate, cards, subjects, observed, rules, evidence, receipts)
                if result is True:
                    paths.append(_with_routes(step, evidence))
                elif result is None:
                    pending_dealers.append(step)
    matched = {key[0] for key in supplied}
    return [p for p in unresolved if not p.follows_dealer or p.source.key not in matched] + pending_dealers


def _follow_participants(
    paths: list[Path],
    unresolved: list[Path],
    cards: list[dict],
    subjects: dict[AbilityKey, dict],
    observed: Observation | None,
    rules: AttachmentRules,
    receipts: _Receipts,
) -> list[Path]:
    """Admit follow-ups that require the particular dealer or attachment of their trigger."""
    if not any(p.linked for p in paths):
        return unresolved
    unresolved = _follow_dealers(paths, unresolved, cards, subjects, observed, rules, receipts)
    incoming: dict[AbilityKey, set[Participant]] = defaultdict(set)
    for path in paths:
        if path.linked:
            incoming[path.target.key].add(path.linked)
    pending = []
    for path in unresolved:
        role = linked_role(path.producer, 'object', ('attachment', 'dealer'))
        if role is None or path.position is None or not path.source.trigger:
            pending.append(path)
            continue
        matches = [r for r in incoming.get(path.source.key, ()) if r.role == role and r.object_id == str(path.position)]
        if not matches:
            pending.append(path)
            continue
        for item in sorted(matches, key=lambda r: r.controller or ''):
            step = replace(path, inherited=item)
            evidence = []
            result = _qualifies(step, cards[path.position], cards, subjects, observed, rules, evidence, receipts)
            if result is True:
                paths.append(_with_routes(step, evidence))
            elif result is None:
                pending.append(step)
    return pending


def _with_routes(path: Path, routes: list[Ability]) -> Path:
    if not routes:
        return path
    return replace(path, attachment_routes=tuple({a.key: a for a in routes}.values()))


def _controller_bindings(path: Path, receipts: _Receipts | None) -> Iterator[Path]:
    """Keep the specific selected object, even if no card listens for targeting."""
    source = path.source
    for name in source.from_results:
        receipt = receipts.selections.get(_result_key(source, name)) if receipts else None
        if not receipt or receipt.source.action_id != source.action_id or not receipt.source.selection_id:
            continue
        for obj in receipt.matches:
            # An object created by this action cannot supply its own selector.
            if obj == ('token', source.key):
                continue
            for player in ('you', 'opponent'):
                yield replace(path, prior_object=obj, player_role=player)


def _player_bindings(path: Path, receipts: _Receipts | None) -> Iterator[Path]:
    """A continuing player must keep the same role across successive relays."""
    held = bool(receipts and path.source.holder and path.source.holder in receipts.creators)
    if path.producer.subject == path.listener.subject == 'player' and (
        held
        or path.target is _RECEIPT
        or path.source.from_results
        or path.source.binds_input
        or path.target.binds_input
    ):
        for role in ('you', 'opponent'):
            yield replace(path, player_role=role, subject=role if held else path.subject)
    else:
        yield path


def _crew_attacks(abilities: Sequence[Ability], cards: list[dict]) -> Iterator[tuple[Ability, Endpoint, Ability, dict]]:
    """Crew can enable a normal attack by its own Vehicle. Keep entry and payment separate."""
    for grant in abilities:
        port = grant.output
        if grant.keyword_rule != 'crew' or grant.holder or not port:
            continue
        if port.event != 'type-granted' or port.subject != 'self' or port.granted_type != 'Creature':
            continue
        pos = grant.position
        card = cards[pos]
        if not compile_fragment('t:artifact t:vehicle -t:creature')(card):
            continue
        if not grant.cost:
            continue
        threshold = grant.printed_number.value if grant.printed_number else grant.cost.crew_power
        if threshold is None:
            continue
        types, _, subtypes = card['type_line'].partition('—')
        attacker = {**card, 'type_line': f'{types.rstrip()} Creature — {subtypes.strip()}'}
        condition = f'Resolve Crew {threshold} before declaring this Vehicle as an attacker this turn.'
        source = Ability(
            grant.card, pos, 0, 'creature-attacks', card['type_line'], grant.oracle_id, conditions=(condition,)
        )
        out = Endpoint(event='creature-attacks', subject='self', actor='you', fragment='')
        yield source, out, grant, attacker


def _granted_entries(
    path: Path,
    subject: dict,
    cards: list[dict],
    grants: list[Ability],
    subjects: dict[AbilityKey, dict],
    rules: AttachmentRules,
    receipts: _Receipts,
    unresolved: list[Path],
    on_failure: Callable[[Path, bool | None], None] | None = None,
) -> Iterator[Path]:
    """Try the minimal support in each zone, then both scopes of one grant."""
    if not compile_fragment('t:land')(subject):
        return

    def eligible(candidate: Path, scoped: _Receipts, absent: Sequence[Ability] = ()) -> bool:
        result = _qualifies(candidate, subject, cards, subjects, rules=rules, receipts=scoped, absent_grants=absent)
        if result is None:
            unresolved.append(candidate)
        elif result is False and on_failure:
            on_failure(candidate, False)
        return result is True

    fields = [g for g in grants if g.output and g.output.origin in (None, 'battlefield')]
    zone = path.producer.origin
    origins = []
    if zone in ('library', 'graveyard', 'hand', 'exile'):
        for prior in grants:
            port = prior.output
            # An unscoped grant covers the battlefield only.
            if not port:
                continue
            elsewhere = any(
                guard.program
                and (
                    ('event.origin', '==', zone) in guard.program.mandatory
                    or ('event.origin', '!=', 'battlefield') in guard.program.mandatory
                )
                for guard in port.guards
            )
            if port.origin == zone or (not port.origin and elsewhere):
                origins.append(prior)

    # Check the complete route before dropping unnecessary evidence. If the
    # pair fails, a single scope can work only if the other does not apply.
    conflicts: dict[AbilityKey, list[Ability]] = defaultdict(list)
    paired = []
    singles = set()
    for prior in origins:
        before = replace(path, origin_support=prior)
        scoped = _granted_search(before, subject, cards, subjects, rules, receipts)
        for grant in fields:
            if not _same_grant(prior, grant):
                continue
            both = replace(before, support=grant)
            if eligible(both, scoped):
                paired.append((prior.key, grant.key, both))
            else:
                conflicts[prior.key].append(grant)
                conflicts[grant.key].append(prior)
        if eligible(before, scoped, conflicts[prior.key]):
            singles.add(prior.key)
            yield before
    for grant in fields:
        alternative = replace(path, support=grant)
        if eligible(alternative, receipts, conflicts[grant.key]):
            singles.add(grant.key)
            yield alternative
    for origin_key, field_key, both in paired:
        if origin_key not in singles and field_key not in singles:
            yield both


def _granted_search(
    path: Path,
    subject: dict,
    cards: list[dict],
    subjects: dict[AbilityKey, dict],
    rules: AttachmentRules,
    receipts: _Receipts,
) -> _Receipts:
    """Recheck each named selection under this origin grant, keeping other routes untouched."""
    participant = path.participant
    if participant is None:
        return receipts
    scoped = {}
    for branch in path.source.from_results:
        key = _result_key(path.source, branch)
        receipt = receipts.selections.get(key)
        if not receipt or not (port := receipt.source.output):
            continue
        if port.event != 'search-library' or port.origin != path.producer.origin or port.subject != 'deck':
            continue
        search = Path(
            receipt.source,
            _RECEIPT,
            port.event,
            path.subject,
            path.position,
            port,
            _receipt_port(port),
            origin_support=path.origin_support,
        )
        selected = _Receipt(receipt.source)
        matches = selected.matches[participant]
        _qualifies(search, subject, cards, subjects, rules=rules, receipts=receipts, matches=matches)
        scoped[key] = selected
    return replace(receipts, selections={**receipts.selections, **scoped}) if scoped else receipts


def _same_grant(prior: Ability, grant: Ability) -> bool:
    """Match distinct outputs of one cited action on the same holder and route."""
    return bool(
        prior.output
        and grant.output
        and prior.key != grant.key
        and prior.source_id == grant.source_id
        and prior.line == grant.line
        and prior.action_id == grant.action_id
        and prior.mode == grant.mode
        and prior.roll_range == grant.roll_range
        and prior.payment_id == grant.payment_id
        and prior.output.granted_type == grant.output.granted_type
    )


def _participants(
    source: Ability,
    out: Endpoint,
    cards: list[dict],
    holders: dict[AbilityKey, dict],
    makers: dict[tuple[int, int, str], Ability],
) -> Iterator[tuple[int | None, dict, Ability | None]]:
    """Use the same derived characteristics at entry and on subsequent use."""
    if source.key in holders and out.is_battlefield_entry:
        yield None, holders[source.key], source
    elif out.subject == 'self':
        if source.holder:
            yield None, holders[source.holder], makers[source.holder]
        else:
            yield source.position, cards[source.position], None
    elif out.subject == 'player':
        yield None, {'name': out.actor}, None
    elif out.subject == 'created':
        route = source.created_by or source.key
        if route in holders:
            yield None, holders[route], None
        else:
            # Legacy ports can refer directly to an already-created holder.
            yield (
                None,
                {
                    'name': out.token_type,
                    'type_line': out.token_type,
                    'colors': out.token_colors,
                    'power': out.token_power,
                    'toughness': out.token_toughness,
                },
                None,
            )
    elif out.subject == 'deck':
        for position, card in enumerate(cards):
            yield position, card, None
        token_use = out.event in (
            'became-target',
            'permanent-attached',
            'permanent-sacrificed',
            'permanent-returned',
            'card-exiled',
            'counter-placed',
            'permanent-destroyed',
            'permanent-dies',
            'permanent-leaves-battlefield',
            'damage-dealt',
        ) or (source.relation == 'same' and out.event in ('untap', 'became-tapped'))
        if source.keyword_rule == 'battle-cry' and out.event == 'power-toughness-changed':
            token_use = True
        # A named result may act on a token made on the same line. Check every
        # route against its receipt so an unrelated maker gets an explicit veto.
        named = bool(source.from_results) and out is source.output
        if (token_use or (named and out.event == 'ability-granted')) and out.origin in (None, 'battlefield'):
            for key, token in holders.items():
                # Amass selects an Army after its possible creation on this very action.
                created_first = (
                    source.branch.endswith('-amass-orcs-counter-placed')
                    and makers[key].branch.endswith('-amass-orcs-token-created')
                    and source.action_id is not None
                    and source.action_id == makers[key].action_id
                )
                # A grant cites the issuer's line, even when its recipient owns the token.
                same_line = key[:2] == source.key[:2] and makers[key].granted_by == source.granted_by
                if named or source.holder or not same_line or created_first:
                    yield None, token, makers[key]
