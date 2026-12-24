"""CR 701.66a. Expand each authored command on its original action and selected land."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Branch, Endpoint, _price_corroborated
from pipeline.transforms.strategy.corpus_rules import _printed

if TYPE_CHECKING:
    from pipeline.transforms.strategy.instructions import Instruction, Instructions


# A listener, grant, reminder or card name cannot supply the command. The number
# stays in the citation. It does not count selections or predict the value of X.
_COMMAND = re.compile(r'(?:^|[,:.] |— |• )(?:then )?(?:you )?(?:may )?earthbend (?:[0-9]+|x)(?=[,.]|$)', re.I)


def _body(text: str) -> str:
    """Keep the face-local command outside quoted abilities and reminder text."""
    return '"'.join(_printed(text).split('"')[::2])


def omissions(receipts: Instructions, lines: list[str]) -> set[int]:
    """Flag uncovered commands without creating a selection from the printed text."""
    if not any('earthbend' in line.casefold() for line in lines):
        return set()
    claimed = set(receipts.ignored)
    marked: dict[int, list[Endpoint | None]] = {}
    for ins in receipts.instructions:
        claimed.add(ins.line)
        if ins.source_clause:
            continue
        # A missing marker leaves a gap, but a handwritten output on a bare
        # command could still survive that gap as an independent result.
        for effect in ins.effects:
            n = effect.line or ins.line
            claimed.add(n)
            if effect.output and n <= len(lines) and 'earthbend' in lines[n - 1].casefold():
                body = _body(lines[n - 1]).removesuffix('.')
                if _COMMAND.fullmatch(body):
                    raise ValueError('A standalone Earthbend command supplies its own target and results')
        # Distinct triggers can share one command. Repeated commands on that
        # same action are separate effects, checked together in validate().
        for n in {e.line or ins.line for e in ins.effects if e.earthbend}:
            triggers = marked.setdefault(n, [])
            if ins.trigger in triggers:
                raise ValueError('Duplicate Earthbend action on the same source line')
            triggers.append(ins.trigger)
    return {
        n
        for n in claimed.difference(marked)
        if 1 <= n <= len(lines) and 'earthbend' in lines[n - 1].casefold() and _COMMAND.search(_body(lines[n - 1]))
    }


def validate(ins: Instruction, lines: list[str]) -> None:
    """Corroborate the marker on its own line, including an enclosing activation price."""

    def citation(n: int) -> str:
        if n > len(lines) or (ins.source_clause and n != ins.line):
            raise ValueError('Earthbend needs its own source line')
        return _body(ins.source_clause or lines[n - 1])

    header = citation(ins.line)
    price, colon, _ = header.partition(':')
    if bool(colon) != (ins.kind == 'activated') or (
        colon and not _price_corroborated(price.rpartition(' — ')[2], ins.cost)
    ):
        raise ValueError('Earthbend requires the printed activation price')
    if header.startswith('At ') and not ins.conditions:
        raise ValueError('Earthbend requires its printed schedule')

    # A delayed trigger can start after another sentence. A trigger following
    # the command (for example, "When you do") does not initiate Earthbend.
    needs_trigger = header.startswith(('When ', 'Whenever '))
    claims = Counter(e.line or ins.line for e in ins.effects if e.earthbend)
    for n, count in claims.items():
        body = citation(n)
        commands = list(_COMMAND.finditer(body))
        if len(commands) != count:
            raise ValueError('Supply one Earthbend marker for each printed command')
        if re.search(r'(?:^|[.:] |— |• )(?:When|Whenever) ', body[: commands[-1].start()]):
            needs_trigger = True
    if needs_trigger and (not ins.trigger or ins.kind == 'spell'):
        raise ValueError('Earthbend requires its printed trigger')

    # The keyword supplies only its own selector. Other effects still need
    # explicit targeting evidence on their own line, outside reminder text.
    for effect in ins.effects:
        if (
            effect.output
            and effect.output.event == 'became-target'
            and not re.search(r'\btarget\b(?! of\b)', citation(effect.line or ins.line), re.I)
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
        guards=[Guard(bind={'object_controller': 'you'})],
    )


def expand(branch: Branch) -> list[Branch]:
    """Keep the original key for the choice. Death and exile are conditional alternatives."""
    if len(branch.conditions) >= 16:
        raise ValueError('Earthbend needs space for the delayed return condition')

    def result(event: str, origin: Literal['battlefield', 'graveyard', 'exile'], condition: str) -> Branch:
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
        return branch.model_copy(
            update={
                'branch': f'{branch.branch}-earthbend-{event}',
                'output': port,
                'from_results': (branch.branch,),
                'conditions': [*branch.conditions, condition],
                'tapped': True if port.is_battlefield_entry else None,
            }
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
