"""Express equivalent role assignments in the coordinate system of the graph.

The declaration stays on the edge. A narrower restriction must survive the
change of viewpoint or the route remains unavailable.
"""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import immediate_exile
from pipeline.transforms.strategy.ability_selection import is_targeting, single_target
from pipeline.transforms.strategy.graph_builder import CANONICAL


def _local_checks(effect: ev.Effect, targets: set[str], selections: set[str]) -> ev.Effect:
    """A check on this exact recipient qualifies this effect alone.

    Sibling effects still see the original target. A reference to a different
    role or an earlier operation must pass the ordinary dependency checks.
    """
    # A requirement on the entering card can name a non-targeting choice.
    # Keep the guard on this movement, never on a sibling sharing the choice.
    if CANONICAL and isinstance(effect, (ev.EntryResult, ev.ReturnToPlay)):
        if (
            not isinstance(effect.subject, p.Ref)
            or effect.subject.via is not None
            or effect.subject.role not in (None, 'subject')
        ):
            return effect
        targets = selections
    elif not isinstance(
        effect,
        (ev.ObjectResult, ev.StatChangeResult, ev.PlacementResult, ev.GrantResult, ev.TypeGrantResult, ev.SpellResult),
    ):
        return effect
    if not isinstance(effect.subject, p.Ref) or not effect.check:
        return effect
    recipient = effect.subject
    references = [recipient]
    if isinstance(effect, ev.SpellResult):
        # A restriction on the very card being cast belongs on that cast.
        # The named move must still be independently admitted by the route.
        if effect.event != 'spell-cast' or recipient.via or not isinstance(recipient.origin, str):
            return effect
    else:
        attached = recipient.origin == 'self' and recipient.via in ('equipped', 'enchanted')
        target = isinstance(recipient.origin, str) and recipient.origin in targets and recipient.via is None
        if not attached and not target:
            return effect
        # Both a battlefield target and self supply subject. Keep the exact
        # origin and relationship, and let normal resolution verify the supply.
        if CANONICAL and recipient.role in (None, 'subject'):
            references.append(recipient.model_copy(update={'role': 'subject' if recipient.role is None else None}))
    # A selected target cannot supply the resolving holder's counters.
    # Leave those references for the compiler to prove against self.
    local = [
        test
        for test in effect.check
        if test.participant in references and test.guard.slot == 'object' and not test.guard.reads_holder_counters
    ]
    if not local:
        return effect
    return effect.without_checks(local).model_copy(update={'guards': [*effect.guards, *(test.guard for test in local)]})


def _selected_creator(effect: ev.Effect, ability: ac.Ability, text: str) -> ev.Effect:
    """Resolve a directly selected player without inventing a permanent or its controller."""
    if not isinstance(effect, ev.TokenResult) or not isinstance(effect.subject, p.LinkedToken):
        return effect
    if not isinstance(ability, ac.Selecting) or len(ability.targets) != 1:
        return effect
    slot = ability.targets[0]
    selected = slot.eligible if isinstance(slot, p.NamedParticipant) else slot
    ref = effect.subject.controller
    if (
        not isinstance(selected, p.Player)
        or not is_targeting(slot)
        or slot.id != ref.origin
        or ref.role not in (None, 'subject')
        or ref.via
        or single_target([slot]) is not True
        or slot.distinct_from
        or selected.guards
        or slot.mode
        or effect.mode
        or effect.line not in (None, ability.line)
    ):
        return effect
    # Corroborate the actor of creation itself. A different instruction
    # targeting a player cannot assign control of a token to that player.
    noun = {'opponent': 'opponent', 'either': 'player'}.get(selected.player)
    source = (ability.source_clause or text).partition('"')[0].casefold().split()
    if not noun or source.count('target') != 1 or source.count('creates') != 1:
        return effect
    start = source.index('target')
    if source[start + 1 : start + 3] != [noun, 'creates']:
        return effect
    obj = p.Object.model_validate({**effect.subject.model_dump(), 'controller': selected.player})
    return effect.model_copy(update={'subject': obj})


def participants(ability: ac.Ability, text: str) -> ac.Ability:
    """Normalize only fully specified assignments. Retain source and result ordinals."""
    targets = (
        {
            s.id
            for s in ability.targets
            if is_targeting(s)
            and isinstance(obj := s.eligible if isinstance(s, p.NamedParticipant) else s, (p.Object, p.ObjectSelection))
            and obj.zone == 'battlefield'
        }
        if isinstance(ability, ac.Selecting)
        else set()
    )
    selections = {s.id for s in ability.targets} if isinstance(ability, ac.Selecting) else set()
    results = [_local_checks(_selected_creator(e, ability, text), targets, selections) for e in ability.effects]
    if isinstance(ability, ac.SpellAbility):
        for i, effect in enumerate(results):
            if isinstance(effect, ev.ObjectResult) and effect.event == 'card-exiled':
                results[i] = immediate_exile.require_search(ability, effect)
    updates: dict = {}
    if any(a is not b for a, b in zip(ability.effects, results, strict=True)):
        updates['effects'] = results
    return ability.model_copy(update=updates) if updates else ability
