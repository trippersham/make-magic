"""Static evidence for a possible attachment between two specific objects."""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.corpus_properties import enchant_eligible, property_fragment
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, ActionId, Observation
from pipeline.transforms.strategy.fragments import compile_fragment


class AttachmentRules:
    """Index restrictions by object, keeping each token separate from its maker."""

    def __init__(
        self,
        abilities: Iterable[Ability],
        *,
        missing_enchant: Iterable[str] = (),
        holders: Mapping[AbilityKey, str] | None = None,
    ):
        self._holders = holders or {}
        self._attach_actions: set[ActionId] = set()
        self._missing_enchant = set(missing_enchant)
        self._enchant: dict[str, list[Ability]] = defaultdict(list)
        self._attach: dict[str, list[Ability]] = defaultdict(list)
        self._protection: dict[str, list[Ability]] = defaultdict(list)
        self._shroud: set[str] = set()
        self._moves: list[Ability] = []
        for ability in abilities:
            if ability.property_name == 'shroud':
                self._shroud.add(ability.object_id)
            if ability.property_name == 'enchant':
                self._enchant[ability.object_id].append(ability)
            if ability.property_name == 'protection':
                self._protection[ability.object_id].append(ability)
            port = ability.output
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

    def targeted_allowed(self, recipient_id: str) -> bool:
        """CR 702.18a. Shroud bars targeting but does not break an existing attachment."""
        return recipient_id not in self._shroud

    def legal(
        self,
        attachment_id: str,
        attachment: dict,
        recipient: dict | None,
        *,
        recipient_id: str,
        actor: str | None,
        token: bool,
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
            clauses = self._enchant.get(attachment_id, ())
            if not clauses or attachment_id in self._missing_enchant:
                checks.append(None)
            for clause in clauses:
                try:
                    checks.append(enchant_eligible(clause, recipient, actor=actor, token=token))
                except (KeyError, ValueError):
                    # An unsupported or missing citation cannot erase another restriction.
                    checks.append(None)
        if equipment:
            # CR 301.5c. A keyword tag can flag an unsupported exception
            # (Reconfigure) but cannot establish permission to attach.
            if compile_fragment('t:creature')(attachment):
                keywords = attachment.get('keywords') or ()
                if not any(k.casefold() == 'reconfigure' for k in keywords):
                    return False
                checks.append(None)
            checks.append(False if recipient is None else compile_fragment('t:creature')(recipient))

        # CR 702.16c-d. Protection applies even if a third party moves the attachment.
        for protection in self._protection.get(recipient_id, ()):
            try:
                excluded = compile_fragment(property_fragment(protection))(attachment)
            except ValueError:
                excluded = None
            checks.append(None if excluded is None else not excluded)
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
        source = holder.object_id
        legal = self.legal(source, attachment, recipient, recipient_id=recipient_id, actor=actor, token=token)
        if legal is False:
            return False, ()
        targetable = self.targeted_allowed(recipient_id)
        accepted: list[Ability] = []
        own = self._attach.get(source, ())
        equipment = compile_fragment('t:equipment')(attachment)
        if not equipment and legal is None:
            return None, ()
        # CR 303.4a. One cast uses every Enchant clause. The graph cites
        # the first clause for the entry and legal() checks them all.
        if not equipment and targetable:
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
        unknown = bool(equipment and not own)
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
            elif not targetable:
                continue
            elif action.holder:
                # Token endpoints use the maker's frame. Here the actor is
                # already relative to the Equipment's controller.
                port = port.model_copy(update={'actor': 'you'})
            event = Observation('permanent-attached', {**facts, 'source': action.object_id}, objects)
            match = event.check(port, holder=None, producer=True)
            if match is False:
                continue
            # Outside movements lack per-role targeting evidence.
            uncertain_target = outside and (
                (port.subject != 'self' and not targetable) or not self.targeted_allowed(source)
            )
            if match is None or legal is None or uncertain_target:
                unknown = True
            else:
                accepted.append(action)
        return (True, tuple(accepted)) if accepted else (None if unknown else False, ())
