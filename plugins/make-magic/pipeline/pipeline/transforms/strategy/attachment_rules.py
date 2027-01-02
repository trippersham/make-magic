"""Static targeting and attachment restrictions on specific objects."""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.corpus_properties import enchant_eligible, enchant_guard, property_fragment
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, ActionId, Observation, SourceAbilityId
from pipeline.transforms.strategy.fragments import compile_fragment


def unshrouded(current: dict) -> bool | None:
    """An explicit resolution keyword list can supply Shroud gained by this occurrence."""
    return compile_fragment('-kw:shroud')(current) if 'keywords' in current else True


def _reconfigure(printed: dict | None, current: dict) -> bool | None:
    """CR 301.5c. Check the native ability and its retention on this Equipment separately."""
    keyword = compile_fragment('kw:reconfigure')
    active = keyword(current)
    if not printed:
        # A type-only pair tests the ordinary creature restriction. A tag
        # can raise the exception but cannot prove its source on its own.
        return None if active else False
    if active is not True:
        return active
    native = _identity(printed.get('oracle_id'))
    effective = _identity(current.get('oracle_id'))
    if not native or not effective:
        return None
    if native != effective:
        return False
    # An acquired keyword would need its own grant on this occurrence.
    return True if keyword(printed) is True else None


class AttachmentRules:
    """Index restrictions by object, keeping each token separate from its maker."""

    def __init__(
        self,
        abilities: Iterable[Ability],
        *,
        missing_enchant: Iterable[str] = (),
        cards: list[dict] | None = None,
        holders: Mapping[AbilityKey, str] | None = None,
        shrouded_tokens: Iterable[AbilityKey] = (),
        effective: Mapping[str, dict] | None = None,
    ):
        self._holders = holders or {}
        self._selectors: dict[tuple[ActionId, str | None, str], list[Endpoint]] = defaultdict(list)
        self._prior_targets: dict[SourceAbilityId, list[Ability]] = defaultdict(list)
        self._attach_actions: set[ActionId] = set()
        self._missing_enchant = set(missing_enchant)
        self._enchant: dict[str, list[Ability]] = defaultdict(list)
        self._attach: dict[str, list[Ability]] = defaultdict(list)
        self._protection: dict[str, list[Ability]] = defaultdict(list)
        # A token can carry a copiable keyword without a separate ability.
        # Each copy has its own maker key, even when it shares a definition.
        self._shroud = {f'token:{key}' for key in shrouded_tokens}
        self._printed_shroud: set[str] = set()
        self._hexproof: dict[str, bool] = {}
        # Resolved grants are supplied on the particular recipient. An
        # ability offering a keyword cannot protect every eligible creature.
        for identity, face in (effective or {}).items():
            protection = compile_fragment('kw:hexproof')(face)
            if protection is not False:
                self._hexproof[identity] = protection is True
        self._moves: list[Ability] = []
        self._movers: dict[str, dict] = {}
        for ability in abilities:
            if ability.property_name == 'shroud':
                self._shroud.add(ability.object_id)
                if ability.oracle_id and not ability.holder and not ability.granted_by:
                    self._printed_shroud.add(ability.oracle_id)
            if ability.property_name == 'hexproof':
                unconditional = (ability.source_clause or '').casefold() == 'hexproof' and not (
                    ability.conditions or ability.trigger or ability.granted_by
                )
                self._hexproof[ability.object_id] = self._hexproof.get(ability.object_id, False) or unconditional
            if ability.property_name == 'enchant':
                self._enchant[ability.object_id].append(ability)
            if ability.property_name == 'protection':
                self._protection[ability.object_id].append(ability)
            port = ability.output
            if port and port.event == 'became-target' and port.subject == 'deck' and ability.action_id is not None:
                self._selectors[ability.action_id, ability.mode, port.fragment].append(port)
                if ability.kind != 'delayed':
                    self._prior_targets[ability.source_id].append(ability)
            if port and port.event == 'permanent-attached':
                self._attach[ability.object_id].append(ability)
                if ability.action_id is not None:
                    self._attach_actions.add(ability.action_id)
                # Only independent actions with a selector on the attachment
                # can supply another object's ongoing relationship.
                if (
                    ability.kind in ('spell', 'activated')
                    and not (ability.trigger or ability.holder or ability.granted_by or ability.binds_input)
                    and (port.subject == 'deck' or (port.subject == 'self' and ability.kind == 'activated'))
                    and any(g.slot == 'attachment' and g.fragment and g.snapshot == 'objects' for g in port.guards)
                ):
                    self._moves.append(ability)
                    if cards is not None:
                        self._movers[ability.object_id] = ability.subject(cards, {})

    def selectors_for(self, ability: Ability, fragment: str) -> list[Endpoint]:
        if ability.action_id is None:
            return []
        return self._selectors.get((ability.action_id, ability.mode, fragment), [])

    def prior_target(self, listener: Ability) -> Ability | None:
        """Resolve an explicit delayed $target only within one printed selection."""
        choices = self._prior_targets.get(listener.source_id, [])
        if len(choices) != 1 or not listener.action_id:
            return None
        source = choices[0]
        if (
            source.single_target
            and source.mode == listener.mode
            and source.action_id
            and source.action_id[1] < listener.action_id[1]
            and not source.unqualified_target
            and not source.from_results
            and not source.target_player
        ):
            return source
        return None

    def relative_to_holder(self, ability: Ability, actor: str | None) -> str | None:
        """A token's own restrictions use the controller on the creation route."""
        if not ability.holder or actor is None:
            return actor
        owner = self._holders.get(ability.holder)
        if owner not in ('you', 'opponent'):
            return None
        return 'you' if owner == actor else 'opponent'

    def attachment_entry(self, ability: Ability, card: dict) -> bool:
        """An Aura entering alongside an attach result needs its own recipient evidence."""
        return ability.action_id in self._attach_actions and compile_fragment('t:aura')(card) is True

    def battlefield_recipient(self, holder: str) -> bool | None:
        """Player and graveyard selectors have separate eligibility rules."""
        clauses = self._enchant.get(holder)
        if not clauses:
            return None
        return any(
            (guard := enchant_guard(clause)) is not None and guard.requirements.get('origin') != 'graveyard'
            for clause in clauses
        )

    def native_entry(self, holder: str, port: Endpoint) -> Endpoint:
        """Keep the Aura's admitted restrictions on its own native supply."""
        if not self.battlefield_recipient(holder):
            return port
        entry = port if isinstance(port, AuraEntry) else AuraEntry.model_validate(port.model_dump())
        entry._holder = holder
        entry._rules = self
        return entry

    def entry_pair(self, entry: Observation, holder: str, *, targeted: bool) -> bool | None:
        """CR 303.4. Recheck the proposed pair at resolution. A return need not target its recipient."""
        facts = entry.facts
        entrant = _identity(facts.get('object'))
        recipient = _identity(facts.get('recipient', facts.get('attached_to')))
        if not entrant or not recipient:
            return None
        if entrant == recipient or facts.get('attached_to') not in (None, recipient):
            return False
        current = entry.resolution or {}
        aura = current.get(entrant)
        subject = current.get(recipient)
        if aura is None or subject is None:
            return None
        if subject.get('zone', 'battlefield') != 'battlefield':
            return False if subject.get('zone') else None
        controller = facts.get('actor')
        other = facts.get('recipient_controller', subject.get('controller'))
        if (
            other in ('you', 'opponent')
            and subject.get('controller') in ('you', 'opponent')
            and subject['controller'] != other
        ):
            return False
        relative = None
        if controller in ('you', 'opponent') and other in ('you', 'opponent'):
            relative = 'you' if controller == other else 'opponent'
        allowed = self.legal(holder, aura, subject, recipient_id=recipient, actor=relative, token=None)
        if not targeted:
            return allowed
        # An occurrence alias can still identify an admitted intrinsic restriction.
        if _identity(subject.get('oracle_id')) in self._printed_shroud:
            return False
        target = self.target_legal(recipient, source=aura, controller='you', object_controller=relative or 'either')
        return conjunction((allowed, target))

    def targeted_allowed(self, recipient_id: str) -> bool:
        """CR 702.18a. Shroud bars targeting but does not break an existing attachment."""
        return recipient_id not in self._shroud

    def target_legal(
        self, recipient_id: str, *, source: dict | None, controller: str, object_controller: str
    ) -> bool | None:
        """Check admitted restrictions on a target. Both controllers use the same frame.

        Use 'you' and 'opponent' for resolved controllers. An external action can
        lack source characteristics even when its controller is known.
        """
        if not recipient_id.strip():
            return None
        if not self.targeted_allowed(recipient_id):
            return False
        hexproof: bool | None = True
        if recipient_id in self._hexproof:
            # CR 702.11b-d. Qualified or contingent hexproof needs further evidence.
            hexproof = None
            if controller in ('you', 'opponent') and object_controller in ('you', 'opponent'):
                if controller == object_controller:
                    hexproof = True
                elif self._hexproof[recipient_id]:
                    return False
        # CR 702.16b. The actual targeting source supplies the relevant qualities.
        return conjunction((hexproof, self._protection_allows(recipient_id, source)))

    def _protection_allows(self, recipient_id: str, source: dict | None) -> bool | None:
        """Evaluate each cited protection quality against the relevant source."""
        restrictions = self._protection.get(recipient_id, ())
        if source is None:
            return None if restrictions else True
        checks: list[bool | None] = []
        for protection in restrictions:
            try:
                excluded = compile_fragment(property_fragment(protection))(source)
            except ValueError:
                excluded = None
            checks.append(None if excluded is None else not excluded)
        return conjunction(checks)

    def enchants(
        self,
        attachment_id: str,
        recipient: dict | None,
        *,
        origin: str,
        actor: str | None,
        token: bool | None,
    ) -> bool | None:
        """Apply every restriction to one proposed recipient in the supplied zone."""
        checks: list[bool | None] = []
        clauses = self._enchant.get(attachment_id, ())
        if not clauses or attachment_id in self._missing_enchant:
            checks.append(None)
        for clause in clauses:
            try:
                checks.append(enchant_eligible(clause, recipient, actor=actor, origin=origin, token=token))
            except (KeyError, ValueError):
                # An unsupported or missing citation cannot erase another restriction.
                checks.append(None)
        return conjunction(checks)

    def legal(
        self,
        attachment_id: str,
        attachment: dict,
        recipient: dict | None,
        *,
        recipient_id: str,
        actor: str | None,
        token: bool | None,
        printed: dict | None = None,
    ) -> bool | None:
        """Check the pair independently of the moving action. None as recipient denotes a player.

        The actor controls the recipient relative to the attaching object.
        The caller must separately check the action's target restrictions.
        """
        checks: list[bool | None] = []
        if not attachment_id.strip() or not recipient_id.strip():
            checks.append(None)
        elif attachment_id == recipient_id:
            return False
        aura = compile_fragment('t:aura')(attachment)
        equipment = compile_fragment('t:equipment')(attachment)
        if not aura and not equipment:
            # CR 701.3b. Fortification rules are outside the supported scope.
            if compile_fragment('t:fortification')(attachment) is False:
                return False
            checks.append(None)
        if aura:
            # CR 303.4d and 702.5c. Every clause constrains the same recipient.
            if compile_fragment('t:creature')(attachment):
                return False
            checks.append(self.enchants(attachment_id, recipient, origin='battlefield', actor=actor, token=token))
        if equipment:
            if compile_fragment('t:creature')(attachment):
                checks.append(_reconfigure(printed, attachment))
            checks.append(False if recipient is None else compile_fragment('t:creature')(recipient))

        # CR 702.16c-d. Protection applies even if a third party moves the attachment.
        checks.append(self._protection_allows(recipient_id, attachment))
        return conjunction(checks)

    def eligible(
        self,
        holder: Ability,
        attachment: dict,
        recipient: dict,
        *,
        recipient_id: str,
        actor: str | None,
        token: bool,
    ) -> bool | None:
        """Check whether the deck supplies a route to the required relationship."""
        return self.routes(holder, attachment, recipient, recipient_id=recipient_id, actor=actor, token=token)[0]

    def routes(
        self,
        holder: Ability,
        attachment: dict,
        recipient: dict,
        *,
        recipient_id: str,
        actor: str | None,
        token: bool,
    ) -> tuple[bool | None, tuple[Ability, ...]]:
        """Return the verdict and each independently sufficient action, including its payment identity."""
        from pipeline.transforms.strategy.targeting import selected_attachment, selected_result

        source = holder.object_id
        legal = self.legal(source, attachment, recipient, recipient_id=recipient_id, actor=actor, token=token)
        if legal is False:
            return False, ()
        own_target = self.target_legal(
            recipient_id, source=attachment, controller='you', object_controller=actor or 'either'
        )
        accepted: list[Ability] = []
        own = self._attach.get(source, ())
        equipment = compile_fragment('t:equipment')(attachment)
        if not equipment and legal is None:
            return None, ()
        # CR 303.4a. One cast uses every Enchant clause. The graph cites
        # the first clause for the entry and legal() checks them all.
        if not equipment and own_target is True:
            accepted.append(self._enchant[source][0])

        facts = {
            'object': recipient_id,
            'recipient': recipient_id,
            'recipient_controller': actor,
            'attachment': source,
            'attachment_controller': 'you',
            'actor': actor,
            'token': token,
            'origin': 'battlefield',
        }
        objects = {source: attachment, recipient_id: recipient}
        # CR 702.6c-d. Equip actions are alternatives. Other attachment
        # outputs need separate evidence of which object they move.
        unknown = bool(equipment and not own) or (not equipment and own_target is None)
        for action in (*own, *self._moves):
            port = action.output
            if not port:
                continue
            outside = action.object_id != source
            if outside:
                if holder.holder or (action.object_id == recipient_id and port.subject != 'self'):
                    continue
            elif action.keyword_rule != 'equip':
                unknown = True
                continue
            elif own_target is False:
                continue
            elif action.holder:
                # Token endpoints use the maker's frame. Here the actor is
                # already relative to the Equipment's controller.
                port = port.model_copy(update={'actor': 'you'})
            # A third party targets with its own characteristics. The attachment
            # independently has to pass the pair's protection check above.
            participants = {action.object_id: self._movers.get(action.object_id, {}), **objects} if outside else objects
            event = Observation('permanent-attached', {**facts, 'source': action.object_id}, participants)
            match = event.check(port, holder=None, producer=True)
            if outside and match is not False:
                match = conjunction(
                    (
                        match,
                        selected_result(self, action, port, event.facts, participants),
                        selected_attachment(self, action, port, event.facts, participants),
                    )
                )
            if match is False:
                continue
            # Shroud alone cannot settle a move without an explicit selector.
            uncertain_target = outside and (
                (port.subject != 'self' and not self.targeted_allowed(recipient_id))
                or not self.targeted_allowed(source)
            )
            if match is None or legal is None or uncertain_target or (not outside and own_target is None):
                unknown = True
            else:
                accepted.append(action)
        return (True, tuple(accepted)) if accepted else (None if unknown else False, ())


class AuraEntry(Endpoint):
    """A runtime native port carries the same graph rules as attachment discovery."""

    _holder: str
    _rules: AttachmentRules

    def accepts_recipient(self, entry: Observation) -> bool | None:
        facts = entry.facts
        # A discovery path can offer native entry without proposing an attachment.
        if facts.get('origin') != 'stack' and 'recipient' not in facts and 'attached_to' not in facts:
            return True
        if facts.get('object') not in (None, self._holder):
            return False
        return self._rules.entry_pair(entry, self._holder, targeted=True)
