"""Review explicit consequences on one Oracle line at a time before cache admission.

This is a bounded omission check. Only the author supplies branches, participants
and conditions. A missing output leaves the supported siblings usable.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import replace

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Branch, Extraction
from pipeline.transforms.strategy.compiler_diagnostics import Diagnostic
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.token_rules import Cost

# Match instructions, excluding event names in reminder text, trigger prefixes
# and conditions. In particular a draw step or a card drawn as a trigger does
# not imply a draw output. A permission to play from exile is not an exile.
_EFFECTS = {
    'scry': re.compile(r'\bscry (?:\d+|x)\b'),
    'extra-combat': re.compile(r'\b(?:additional|extra) combat phase\b'),
    'draw-a-card': re.compile(r'\bdraws? (?:an additional|that many|up to \w+|\w+) cards?\b'),
    'token-created': re.compile(r'\bcreates? [^.,:]*?\btokens?\b'),
    'counter-placed': re.compile(r'\bputs? (?:\w+|that many) (?:[\w+/\u2212-]+ )?counters? on\b'),
    'card-exiled': re.compile(r'\bexile (?:the top|target|all cards|a card|that card|it|up to \w+ target)\b'),
    'type-granted': re.compile(
        r'\b(?:are|is|becomes?) (?:every creature type|[^.,:]+ in addition to (?:their|its) other types)\b'
    ),
}


def _missing_outputs(text: str, outputs: set[str]) -> tuple[set[str], str | None]:
    """Keep the operands of an omission check available to the diagnostic report."""
    if re.search(r'\bwould\b[^.]*\binstead\b', text):
        # Replacing an event is not listening for it. A counter modifier has
        # its own representation and does not place counters independently.
        if not (re.search(r'\bcounters?\b', text) and 'counter-modified' in outputs) and not outputs.intersection(
            {'double-damage', 'triple-damage'}
        ):
            return {'replacement evidence'}, None
        text = re.sub(r'[^.]*\bwould\b[^.]*\binstead\b[^.]*\.?', '', text).strip()

    effect = re.sub(r'\b(?:when|whenever|if|at the beginning of) [^.,]*, ', '', text)
    expected = {event for event, pattern in _EFFECTS.items() if pattern.search(effect)}
    if 'food-created' in outputs and 'food token' in effect:
        expected.discard('token-created')

    # A swap must not survive as a usable path. Limit this veto to single
    # commands. Mixed instructions can legitimately emit both events.
    conflict = None
    if expected == {'token-created'} and re.fullmatch(r'create [\w /-]+ tokens?\.?', effect):
        conflict = 'counter-placed'
    elif expected == {'counter-placed'} and re.fullmatch(
        r'put [\w +/\u2212-]+ counters? on [\w \'\u2019-]+\.?', effect
    ):
        conflict = 'token-created'
    return expected - outputs, conflict


def review_outputs(text: str, outputs: set[str]) -> tuple[bool, str | None]:
    """Return a gap flag and any output contradicted by a single explicit instruction."""
    missing, conflict = _missing_outputs(text, outputs)
    return bool(missing) or conflict in outputs, conflict


def check_coverage(data: dict, result: Extraction) -> Extraction:
    """Flag missing effects without filling unclaimed lines or masking invalid claims."""
    ignored = set(result.ignored)
    unsupported = set(result.unsupported)
    if ignored.intersection(b.line for b in result.branches) or ignored.intersection(unsupported):
        return result  # Leave conflicting claims for validate_source.

    branches, gaps = _review(result.branches, data['lines'], unsupported, ignored=ignored)
    if branches is result.branches:
        return result
    return Extraction(
        headers=result.headers,
        branches=branches,
        unsupported=[*result.unsupported, *gaps],
        ignored=[n for n in result.ignored if n not in gaps],
    )


def review_edges(
    edges: list[Ability], lines: list[str], unsupported: set[int], *, diagnostics: list[Diagnostic] | None = None
) -> tuple[list[Ability], set[int]]:
    """Review the full source, including lines that produced no edge."""
    reviewed, gaps = _review(edges, lines, unsupported, diagnostics=diagnostics)
    return reviewed, unsupported.union(gaps)


def _updated[T: (Branch, Ability)](edge: T, **changes: object) -> T:
    """Preserve the original record and its source metadata while qualifying a port."""
    if isinstance(edge, Branch):
        return edge.model_copy(update=changes)
    return replace(edge, **changes)


def _review[T: (Branch, Ability)](
    edges: list[T],
    lines: list[str],
    unsupported: set[int],
    *,
    ignored: set[int] | None = None,
    diagnostics: list[Diagnostic] | None = None,
) -> tuple[list[T], list[int]]:
    """Return new gaps in line order so replay preserves the original claim order."""
    from pipeline.transforms.strategy.corpus_rules import investigate_command

    by_line: dict[int, list[T]] = defaultdict(list)
    for branch in edges:
        by_line[branch.line].append(branch)
    gaps = []
    conflicts = {}
    unbound = set()
    for number, text in enumerate(lines, 1):
        if ignored is not None and number not in by_line and number not in ignored:
            continue
        outputs = {b.output.event for b in by_line[number] if b.output}
        exits = sum(isinstance(b, Ability) and b.exile_port is not None for b in by_line[number])
        if exits:
            outputs.add('card-exiled')
        outputs.update(b.property_name for b in by_line[number] if b.property_name)
        body = re.sub(r'\([^()]*\)', '', text.lower()).strip()
        # A quoted token ability has its own coverage check. Do not demand
        # another copy of its effects on the creator's instruction.
        for branch in by_line[number]:
            if branch.token_card:
                for line in branch.token_card.lines:
                    body = body.replace(f'"{line.lower()}"', '')
        missing, conflict = _missing_outputs(body, outputs)
        if conflict in outputs:
            missing.add(f'no conflicting {conflict}')
        if exits:
            # A second view of a move is still only one printed operation.
            direct = sum(bool(b.output and b.output.event == 'card-exiled') for b in by_line[number])
            if len(re.findall(r'\bexiles? (?=\w)', body)) > direct + exits:
                missing.add('distinct evidence for each exile')
        price, colon, _ = text.rpartition(' | ')[2].partition(' (')[0].partition('"')[0].partition(':')
        if (
            colon
            and 'Discard this card' in price
            and any(
                b.kind != 'activated' or not self_discard_price(price, b.cost)
                for b in by_line[number]
                if _typed(b) and not b.source_clause and not b.trigger and b.kind != 'delayed'
            )
        ):
            missing.add('activated discard payment matching the printed price')
        # A type alone never supplies a Clue's activation. Require a receipt
        # for an Investigate command, even when there is no reminder text.
        if investigate_command(body) and not any(b.rule == 'clue' for b in by_line[number]):
            missing.add('investigate rule receipt')
        # An instruction referring to the entrant cannot untap a fresh
        # selection. Keep the input, with a gap, if the link is missing.
        command = body.partition(', ')[2].partition('.')[0].removeprefix('you may ')
        verb, _, subject = command.partition(' ')
        if subject == 'it' and verb in outputs:
            for b in by_line[number]:
                if (
                    b.trigger
                    and b.trigger.is_battlefield_entry
                    and b.output
                    and b.output.event == verb
                    and not (b.trigger.subject == b.output.subject == 'self')
                    and b.relation != 'same'
                ):
                    unbound.add((number, b.branch))
                    missing.add(f'{verb} on the same entrant')
        # CR 118.12a treats the alternative as a cost. If a sacrifice
        # is present without a payment, preserve its Event and flag the gap.
        if ' unless ' in body and 'permanent-sacrificed' in outputs and not any(b.cost for b in by_line[number]):
            missing.add('sacrifice payment for the alternative')
        if missing and number not in unsupported:
            gaps.append(number)
            if diagnostics is not None:
                diagnostics.append(
                    Diagnostic(
                        'line-coverage',
                        number,
                        '/abilities',
                        'Printed instruction lacks matching evidence',
                        ', '.join(sorted(missing)),
                        f'Admitted outputs: {sorted(outputs)}',
                    )
                )
        if conflict in outputs:
            conflicts[number] = conflict

    if not gaps and not conflicts and not unbound:
        return edges, gaps
    reviewed = [
        _updated(b, output=None, relation=None) if (b.line, b.branch) in unbound else b
        for b in edges
        if not b.output or b.output.event != conflicts.get(b.line)
    ]
    return reviewed, gaps


def _typed(edge: Branch | Ability) -> bool:
    """Only archived branches without an action can use legacy evidence."""
    return not isinstance(edge, Branch) or edge.action is not None


def counter_kind(text: str) -> str | None:
    """Only bind a printed kind if the instruction names a single kind."""
    kinds = set(re.findall(r'(?<![\w+-])(charge|eon|age|\+1/\+1|-1/-1) counters?\b', text.lower()))
    return next(iter(kinds)) if len(kinds) == 1 else None


def entry_status(text: str) -> bool | None:
    """Read only the printed status of a single placement. Never identify an action here.

    "To" and "onto" have the same suffix. Multiple instructions or competing
    destinations cannot safely supply the missing qualifier for a given object.
    """
    clause = text.lower().rpartition(' | ')[2].rstrip('.')
    if '.' in clause or clause.count('the battlefield') != 1:
        return None
    if clause.endswith('to the battlefield tapped'):
        return True
    if clause.endswith('to the battlefield untapped'):
        return False
    return None


def self_discard_price(price: str, cost: Cost | None) -> bool:
    """CR 207.2c and 701.9a. Channel is a label. The price identifies the card."""
    if not cost or cost.discard != 1 or cost != Cost(mana=cost.mana, discard=1):
        return False
    mana = f'{cost.mana}, ' if cost.mana else ''
    return price.removeprefix('Channel — ') == f'{mana}Discard this card'


def _counted_action(text: str) -> tuple[str, str]:
    """Compare an action and its entire count restriction in either order."""
    if text.startswith('for each '):
        count, _, action = text.partition(', ')
    else:
        action, _, count = text.partition(' for each ')
    return action.removeprefix('you ').removesuffix(' once'), count.removeprefix('for each ')


def conditional_investigate(branch: Branch | Ability, body: str) -> bool:
    """Check the cited timing and variable restriction without computing a quantity.

    CR 701.16a specifies a new object. A created Clue with the rule receipt
    already identifies it. Neither that receipt nor a count supplies a trigger.
    """
    if (
        branch.kind != 'triggered'
        or branch.rule != 'clue'
        or not branch.output
        or branch.output.actor != 'you'
        or branch.cost
        or branch.quantity is not None
    ):
        return False
    header, _, effects = body.casefold().partition(', ')
    citations = {c.casefold().rstrip('.') for c in branch.conditions}
    header = header.rpartition(' — ')[2]
    if trigger := branch.trigger:
        word, _, event = header.partition(' ')
        if word not in ('when', 'whenever') or (event.startswith('this ') and trigger.subject != 'self'):
            return False
        if event.endswith(' attacks') and trigger.event != 'creature-attacks':
            return False
    elif not header.startswith('at ') or header not in citations:
        return False

    # A count can precede or follow the action. Do not cross a payment,
    # intervening condition, or another ability to reach the cited command.
    before, command, after = effects.partition('investigate')
    scope = before + command + after.partition('.')[0]
    if not command or re.search(r'\b(if|unless|may|pay|when|whenever|instead)\b|[{:"]', scope):
        return False
    action, count = _counted_action(scope.rpartition('. ')[2])
    return (
        action == 'investigate'
        and bool(count)
        and any(_counted_action(c) in ((action, count), ('', count)) for c in citations)
    )


def qualify_branch[T: (Branch, Ability)](branch: T, text: str) -> T:
    """Retain explicit occurrence predicates even if an author put them only in prose."""
    output = branch.output
    if output and output.event == 'discard' and branch.kind == 'activated' and '-pay-' in branch.branch:
        price, colon, _ = (branch.source_clause or text.rpartition(' | ')[2]).partition(':')
        if colon and self_discard_price(price, branch.cost):
            branch = _updated(branch, output=output.model_copy(update={'subject': 'self'}))
    text = text.lower()
    if output and output.is_battlefield_entry and (status := entry_status(text)) is not None:
        if branch.tapped is not None and branch.tapped != status:
            raise ValueError('Entry status conflicts with the printed destination')
        branch = _updated(branch, tapped=status)
    trigger = branch.trigger
    if not trigger:
        return branch
    header, _, effects = text.partition(', ')
    if (
        trigger.subject == 'self'
        and output
        and output.event == 'permanent-sacrificed'
        and re.search(r'\bsacrifices? (?:another|(?:\w+ )?other)\b', effects)
    ):
        # Archived branches expressed the holder of a self trigger as the
        # listener. On an output that role belongs to a downstream observer.
        if not _typed(branch):
            guards = [
                g.renamed({'listener': 'source'}) if g.links('object', 'listener', different=True) else g
                for g in output.guards
            ]
            output = output.model_copy(update={'guards': guards})
            branch = _updated(branch, output=output)
        if output.subject != 'deck' or not any(g.links('object', 'source', different=True) for g in output.guards):
            raise ValueError('A sacrifice of another object must exclude the source')
    required = {}
    if trigger.event == 'draw-a-card' and re.search(
        r'\bexcept the first\b.*\beach of (?:their|your) draw steps\b', header
    ):
        required['first_in_own_draw_step'] = False
    if trigger.is_battlefield_entry and (entry := re.search(r'\benters? (un)?tapped$', header)):
        if _typed(branch) and not any('tapped' in g.requirements for g in trigger.guards):
            raise ValueError('Specify the tapped status on the entering object')
        required['tapped'] = not entry[1]
    if branch.relation == 'modify' and (kind := counter_kind(text)):
        required['counter_kind'] = kind
    if not required:
        return branch
    guard = Guard(
        condition=' && '.join(
            f'event.{k} == {json.dumps(v)}' if type(v) is not bool else ('event.' if v else '!event.') + k
            for k, v in required.items()
        )
    )
    if guard in trigger.guards:
        return branch
    trigger = type(trigger).model_validate({**trigger.model_dump(), 'guards': [*trigger.guards, guard]})
    return _updated(branch, trigger=trigger)
