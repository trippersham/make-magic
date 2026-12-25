"""Project typed target slots without lending one mode another mode's evidence."""

import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_resolution import Scope, Supply
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Branch


def selection_slots(
    slot: p.Slot, options: list[Supply], scope: Scope, line: int, gap: Callable[[int, str], None]
) -> list[Supply]:
    """Keep each alternative once. An exclusion can only cite an earlier slot on this route.

    A single-slot query cannot establish the identities assigned to other
    slots. Keep the comparison unresolved in that case, including on uses
    of the selected participant, and expose the limitation to the caller.
    """
    earlier = {}
    for name in slot.distinct_from:
        if name == 'self':
            if any(option.kind != 'object' for option in options):
                gap(line, f'Cannot apply a self exclusion to a mixed selection {slot.id}')
                return []
            continue
        previous = scope.names.get(name)
        if not previous or any(not s.selection or (s.mode and s.mode != slot.mode) for s in previous):
            gap(line, f'Unavailable earlier selection {name} for {slot.id}')
            return []
        earlier[name] = previous

    supplies = []
    for i, option in enumerate(options):
        if option in options[:i]:
            gap(line, f'Duplicate alternative on selection {slot.id}')
            continue
        if option.kind == 'player' and option.fields['guards']:
            raise ValueError('Unsupported player selection guards')
        exclusions = [
            Guard(bind={'object': {'ne': f'$selection_{name}'}})
            for name, previous in earlier.items()
            if any(s.kind == option.kind for s in previous)
        ]
        if 'self' in slot.distinct_from:
            guard = Guard(bind={'object': {'ne': '$source'}})
            fields = {**option.fields, 'guards': [*option.fields['guards'], guard]}
            option = replace(option, fields=fields)
        if exclusions:
            gap(line, f'Selection {slot.id} requires a distinct assignment to another target')
            fields = {**option.fields, 'guards': [*option.fields['guards'], *exclusions]}
            option = replace(option, fields=fields)
        supplies.append(option)
    return supplies


def single_target(slots: list[p.Slot]) -> bool | None:
    """A range alone cannot establish exactly one selected participant."""
    if not slots or any(s.minimum != s.maximum for s in slots):
        return None
    return len(slots) == 1 and slots[0].maximum == 1


def _details(ability: ac.Ability, mode: str | None) -> dict[str, Any]:
    """A mode owns its local selections and shares any selection printed on the header."""
    if not isinstance(ability, ac.Selecting) or not any(s.mode for s in ability.targets):
        return {}
    slots = [s for s in ability.targets if s.mode in (None, mode)]
    players = {
        option.player
        for slot in slots
        for option in (slot.options if isinstance(slot, p.Alternatives) else [slot])
        if isinstance(option, (p.Player, p.PlayerSelection))
    }
    return {
        'targets': bool(slots),
        'target_player': 'either' if len(players) > 1 else next(iter(players), None),
        'single_target': single_target(slots),
    }


def selection_base(ability: ac.Ability, mode: str | None, base: dict) -> dict:
    """Check each result against only the target details of its own choice."""
    return {**base, **_details(ability, mode)}


def selection_branch(ability: ac.Ability, branch: Branch) -> Branch:
    """Project the same details after the shared instruction expands the whole action."""
    details = _details(ability, branch.mode)
    return branch.model_copy(update=details) if details else branch


def independent_mode(ability: ac.Ability, lines: list[str]) -> bool:
    """Recognize an optional extension to an otherwise complete two-mode declaration.

    Both single choices remain available. This does not authorize choosing
    both, infer the condition or resolve a missing price on a different header.
    """
    if not isinstance(ability, ac.SpellAbility) or not ability.choices:
        return False
    choices = ability.choices
    return bool(
        not (ability.additional or ability.payments or ability.source_clause or choices.repeatable)
        and choices.minimum == choices.maximum == 1
        and len(choices.options) == 2
        and all(not m.cost for m in choices.options)
        and {(m.id, m.line) for m in choices.options} == {(e.mode, e.line) for e in ability.effects}
        and re.fullmatch(
            r'Choose one\. If [^.,:{}"]+, you may choose both instead\.',
            lines[ability.line - 1].rpartition(' | ')[2],
        )
    )
