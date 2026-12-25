"""Express equivalent role assignments in the coordinate system of the graph.

The declaration stays on the edge. A narrower restriction must survive the
change of viewpoint or the route remains unavailable.
"""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p


def _damage(entry: ac.Trigger | ac.Step) -> ac.Trigger | ac.Step:
    """A dealer predicate can be viewed from a separately established player recipient."""
    if not isinstance(entry, ac.Trigger) or entry.role != 'source' or entry.same_as:
        return entry
    port = entry.match
    if not isinstance(port, (ev.DamageMatch, ev.FlexibleMatch)) or port.event not in (
        'combat-damage-dealt',
        'damage-dealt',
    ):
        return entry
    recipient = p.Guard(
        slot='recipient',
        snapshot='objects',
        fragment='',
        mv_above=None,
        bind=[p.Comparison(fact='kind', op='eq', value='player')],
    )
    if port.subject != 'any' or port.guards != [recipient] or port.token is not None or port.origin or port.ordinal:
        return entry
    dealer = p.Guard(
        slot='dealer',
        fragment=port.fragment,
        snapshot=port.snapshot,
        mv_above=None,
        bind=[] if port.actor == 'either' else [p.Comparison(fact='dealer_controller', op='eq', value=port.actor)],
    )
    match = port.model_copy(update={'actor': 'either', 'fragment': '', 'subject': 'player', 'guards': [dealer]})
    return entry.model_copy(update={'match': match, 'role': 'recipient'})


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


def _subject(effect: ev.Effect) -> ev.Effect:
    if isinstance(effect, ev.ObjectResult) and effect.event == 'card-manifested':
        obj = effect.subject
        # Manifest supplies the battlefield destination. It does not supply
        # the controller of an unrelated earlier object.
        if isinstance(obj, p.Object) and obj.destination == 'battlefield':
            return effect.model_copy(update={'subject': obj.model_copy(update={'destination': None})})
    return _attached(effect)


def participants(ability: ac.Ability) -> ac.Ability:
    """Normalize only fully specified assignments. Retain source and result ordinals."""
    results = [_subject(e) for e in ability.effects]
    updates: dict = {}
    if any(a is not b for a, b in zip(ability.effects, results, strict=True)):
        updates['effects'] = results
    if isinstance(ability, ac.TriggeredAbility):
        triggers = [_damage(entry) for entry in ability.triggers]
        if any(a is not b for a, b in zip(ability.triggers, triggers, strict=True)):
            updates['triggers'] = triggers
    return ability.model_copy(update=updates) if updates else ability
