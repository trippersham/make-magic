"""Express equivalent role assignments in the coordinate system of the graph.

The declaration stays on the edge. A narrower restriction must survive the
change of viewpoint or the route remains unavailable.
"""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p


def _local_checks(effect: ev.Effect, targets: set[str]) -> ev.Effect:
    """A check on this exact recipient qualifies this effect alone.

    Sibling effects still see the original target. A reference to a different
    role or an earlier operation must pass the ordinary dependency checks.
    """
    if not isinstance(effect, (ev.ObjectResult, ev.PlacementResult, ev.GrantResult, ev.TypeGrantResult)):
        return effect
    if not isinstance(effect.subject, p.Ref) or not effect.check:
        return effect
    recipient = effect.subject
    attached = recipient.origin == 'self' and recipient.via in ('equipped', 'enchanted')
    target = isinstance(recipient.origin, str) and recipient.origin in targets and recipient.via is None
    if not attached and not target:
        return effect
    local = [test for test in effect.check if test.participant == recipient and test.guard.slot == 'object']
    if not local:
        return effect
    return effect.model_copy(
        update={
            'check': [test for test in effect.check if test not in local],
            'guards': [*effect.guards, *(test.guard for test in local)],
        }
    )


def participants(ability: ac.Ability) -> ac.Ability:
    """Normalize only fully specified assignments. Retain source and result ordinals."""
    targets = (
        {s.id for s in ability.targets if isinstance(s, p.ObjectSelection) and s.zone == 'battlefield'}
        if isinstance(ability, ac.Selecting)
        else set()
    )
    results = [_local_checks(e, targets) for e in ability.effects]
    updates: dict = {}
    if any(a is not b for a, b in zip(ability.effects, results, strict=True)):
        updates['effects'] = results
    return ability.model_copy(update=updates) if updates else ability
