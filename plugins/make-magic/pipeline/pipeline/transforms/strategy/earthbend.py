"""CR 701.66a. Expand each authored command on its original action and selected land."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint, _price_corroborated
from pipeline.transforms.strategy.corpus_actions import derive
from pipeline.transforms.strategy.corpus_rules import _printed

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Branch
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.instructions import Action, Effect
    from pipeline.transforms.strategy.token_rules import Cost


# A listener, grant, reminder or card name cannot supply the command. The number
# stays in the citation. It does not count selections or predict the value of X.
_COMMAND = re.compile(r'(?:^|[,:.] |— |• )(?:then )?(?:you )?(?:may )?earthbend (?:[0-9]+|x)(?=[,.]|$)', re.I)


def _body(text: str) -> str:
    """Keep the face-local command outside quoted abilities and reminder text."""
    return '"'.join(_printed(text).split('"')[::2])


def commands(lines: list[str]) -> set[int]:
    """Printed commands require a marker even on an ignored line."""
    return {n for n, text in enumerate(lines, 1) if 'earthbend' in text.casefold() and _COMMAND.search(_body(text))}


def check_command(
    line: int,
    effects: Sequence[Effect],
    trigger: Endpoint | None,
    lines: list[str],
    marked: dict[int, list[Endpoint | None]],
) -> set[int]:
    """Check a proposed expansion without claiming the command until admission."""
    for effect in effects:
        n = effect.line or line
        if (
            effect.output
            and 1 <= n <= len(lines)
            and 'earthbend' in lines[n - 1].casefold()
            and _COMMAND.fullmatch(_body(lines[n - 1]).removesuffix('.'))
        ):
            raise ValueError('A standalone Earthbend command supplies its own target and results')
    # Distinct triggers can share a command. Repeats on one action are
    # separate effects, checked together by validate_effects.
    claims = {e.line or line for e in effects if e.earthbend}
    if any(trigger in marked.get(n, []) for n in claims):
        raise ValueError('Duplicate Earthbend action on the same source line')
    return claims


def omissions(actions: list[tuple[int, Action]], lines: list[str], ignored: list[int]) -> set[int]:
    """Flag uncovered commands without creating a selection from the printed text."""
    required = commands(lines)
    if not required:
        return set()
    claimed = set(ignored)
    marked: dict[int, list[Endpoint | None]] = {}
    for _, ins in actions:
        claimed.add(ins.line)
        if ins.source_clause:
            continue
        claimed.update(e.line or ins.line for e in ins.effects)
        for n in check_command(ins.line, ins.effects, ins.trigger, lines, marked):
            marked.setdefault(n, []).append(ins.trigger)
    return (claimed & required) - marked.keys()


def validate(ins: Action, lines: list[str]) -> None:
    """Use the same printed evidence for an action and a direct graph result."""
    validate_effects(
        ins.line,
        ins.kind,
        ins.cost,
        ins.effects,
        lines,
        source_clause=ins.source_clause,
        trigger=ins.trigger,
        conditions=ins.conditions,
    )


def validate_effects(
    line: int,
    kind: str | None,
    cost: Cost | None,
    effects: list[Effect],
    lines: list[str],
    *,
    source_clause: str | None = None,
    trigger: Endpoint | None = None,
    conditions: Sequence[str] = (),
) -> None:
    """Corroborate the marker on its own line, including an enclosing activation price."""

    def citation(n: int) -> str:
        if not 1 <= n <= len(lines) or (source_clause and n != line):
            raise ValueError('Earthbend needs its own source line')
        return _body(source_clause or lines[n - 1])

    header = citation(line)
    price, colon, _ = header.partition(':')
    if bool(colon) != (kind == 'activated') or (colon and not _price_corroborated(price.rpartition(' — ')[2], cost)):
        raise ValueError('Earthbend requires the printed activation price')
    if header.startswith('At ') and not conditions:
        raise ValueError('Earthbend requires its printed schedule')

    # A delayed trigger can start after another sentence. A trigger following
    # the command (for example, "When you do") does not initiate Earthbend.
    needs_trigger = header.startswith(('When ', 'Whenever '))
    claims = Counter(e.line or line for e in effects if e.earthbend)
    for n, count in claims.items():
        body = citation(n)
        commands = list(_COMMAND.finditer(body))
        if len(commands) != count:
            raise ValueError('Supply one Earthbend marker for each printed command')
        if re.search(r'(?:^|[.:] |— |• )(?:When|Whenever) ', body[: commands[-1].start()]):
            needs_trigger = True
    if needs_trigger and (not trigger or kind == 'spell'):
        raise ValueError('Earthbend requires its printed trigger')

    # The keyword supplies only its own selector. Other effects still need
    # explicit targeting evidence on their own line, outside reminder text.
    for effect in effects:
        if (
            effect.output
            and effect.output.event == 'became-target'
            and not re.search(r'\btarget\b(?! of\b)', citation(effect.line or line), re.I)
        ):
            raise ValueError('A separate target needs its own printed selection')


def selector() -> Endpoint:
    """The controller of the targeted permanent is distinct from the targeting player."""
    return Endpoint(
        event='became-target',
        subject='deck',
        actor='you',
        fragment='t:land',
        origin='battlefield',
        guards=[Guard(condition='event.object_controller == "you"')],
    )


def expand[T: Branch | Ability](branch: T) -> list[T]:
    """Keep the original key for the choice. Death and exile are conditional alternatives."""
    if len(branch.conditions) >= 16:
        raise ValueError('Earthbend needs space for the delayed return condition')

    def result(event: str, origin: Literal['battlefield', 'graveyard', 'exile'], condition: str) -> T:
        # Only the selector chooses a land. Repeating its filter would ask the
        # targeting rules to choose again among identical selectors on this action.
        port = Endpoint(
            event=event,
            origin=origin,
            destination='battlefield' if origin == 'graveyard' else None,
            subject='deck',
            actor='you',
            fragment='',
        )
        return derive(
            branch,
            condition=condition,
            branch=f'{branch.branch}-earthbend-{event}',
            output=port,
            from_results=(branch.branch,),
            tapped=True if port.is_battlefield_entry else None,
        )

    return [
        branch,
        result(
            'counter-placed',
            'battlefield',
            'The selected land becomes a 0/0 land creature with haste and receives N +1/+1 counters if N is positive.',
        ),
        result(
            'recursion-from-graveyard',
            'graveyard',
            'When the selected land dies, return it tapped under your control.',
        ),
        result(
            'permanent-enters-battlefield',
            'exile',
            'When the selected land is put into exile, return it tapped under your control.',
        ),
    ]
