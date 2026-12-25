"""Express equivalent role assignments in the coordinate system of the graph.

The declaration stays on the edge. A narrower restriction must survive the
change of viewpoint or the route remains unavailable.
"""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p


def _attached(effect: ev.Effect) -> ev.Effect:
    """A restriction on the affected object belongs on its output, never on the dying creature."""
    if not isinstance(effect, ev.PlacementResult) or not isinstance(effect.subject, p.Ref):
        return effect
    recipient = effect.subject
    if recipient.origin != 'self' or recipient.via not in ('equipped', 'enchanted') or not effect.check:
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
    results = [_attached(e) for e in ability.effects]
    updates: dict = {}
    if any(a is not b for a, b in zip(ability.effects, results, strict=True)):
        updates['effects'] = results
    return ability.model_copy(update=updates) if updates else ability
