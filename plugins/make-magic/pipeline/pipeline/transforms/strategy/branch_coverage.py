"""Review explicit consequences on one Oracle line at a time before cache admission.

This is a bounded omission check. Only the author supplies branches, participants
and conditions. A missing output leaves the supported siblings usable.
"""

import re
from collections import defaultdict

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Branch, Extraction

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


def _review(text: str, outputs: set[str]) -> tuple[bool, str | None]:
    """Return a gap flag and any output contradicted by a single explicit instruction."""
    if re.search(r'\bwould\b[^.]*\binstead\b', text):
        # Replacing an event is not listening for it. A counter modifier has
        # its own representation and does not place counters independently.
        if not (re.search(r'\bcounters?\b', text) and 'counter-modified' in outputs):
            return True, None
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
    return bool(expected - outputs) or conflict in outputs, conflict


def check_coverage(data: dict, result: Extraction) -> Extraction:
    """Flag missing effects without filling unclaimed lines or masking invalid claims."""
    by_line: dict[int, list[Branch]] = defaultdict(list)
    for branch in result.branches:
        by_line[branch.line].append(branch)
    ignored = set(result.ignored)
    unsupported = set(result.unsupported)
    if ignored.intersection(by_line) or ignored.intersection(unsupported):
        return result  # Leave conflicting claims for validate_source.

    gaps = []
    conflicts = {}
    for number, text in enumerate(data['lines'], 1):
        if number not in by_line and number not in ignored:
            continue
        outputs = {b.output.event for b in by_line[number] if b.output}
        body = re.sub(r'\([^()]*\)', '', text.lower()).strip()
        # A quoted token ability has its own coverage check. Do not demand
        # another copy of its effects on the creator's instruction.
        for branch in by_line[number]:
            if branch.token_card:
                for line in branch.token_card.lines:
                    body = body.replace(f'"{line.lower()}"', '')
        partial, conflict = _review(body, outputs)
        # A type alone never supplies a Clue's activation. Require a receipt
        # for an Investigate command, even when there is no reminder text.
        if re.search(r'(?:^|[,.:] |— |[|] )investigate(?:[. ]|$)', body):
            partial |= not any(b.rule == 'clue' for b in by_line[number])
        # CR 118.12a treats the alternative as a cost. If a sacrifice
        # is present without a payment, preserve its Event and flag the gap.
        if ' unless ' in body and 'permanent-sacrificed' in outputs:
            partial |= not any(b.cost for b in by_line[number])
        if partial and number not in unsupported:
            gaps.append(number)
        if conflict in outputs:
            conflicts[number] = conflict

    if not gaps and not conflicts:
        return result
    return Extraction(
        headers=result.headers,
        branches=[b for b in result.branches if not b.output or b.output.event != conflicts.get(b.line)],
        unsupported=[*result.unsupported, *gaps],
        ignored=[n for n in result.ignored if n not in gaps],
    )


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


def qualify_branch(branch: Branch, text: str) -> Branch:
    """Retain explicit occurrence predicates even if an author put them only in prose."""
    text = text.lower()
    output = branch.output
    if output and output.is_battlefield_entry and (status := entry_status(text)) is not None:
        if branch.tapped is not None and branch.tapped != status:
            raise ValueError('Entry status conflicts with the printed destination')
        branch = branch.model_copy(update={'tapped': status})
    if output and output.event == 'permanent-sacrificed' and 'sacrifices all other creatures' in text:
        # "Other" in a source instruction excludes its holder. A later
        # observer of the resulting sacrifice can itself be sacrificed.
        exclude = Guard(bind={'object': {'ne': '$source'}})
        guards = [g for g in output.guards if g.bind != {'object': {'ne': '$listener'}} or g.fragment]
        if exclude not in guards:
            guards.append(exclude)
        output = output.model_copy(update={'guards': guards})
        branch = Branch.model_validate({**branch.model_dump(), 'output': output.model_dump()})
    trigger = branch.trigger
    if not trigger:
        return branch
    required = {}
    relation = branch.relation
    if trigger.event == 'draw-a-card' and 'except the first one they draw in each of their draw steps' in text:
        required['first_in_own_draw_step'] = False
    if trigger.event == 'permanent-enters-battlefield' and 'enters tapped,' in text:
        required['tapped'] = True
        if branch.output and branch.output.event == 'untap' and 'enters tapped, untap it.' in text:
            relation = 'same'
    if relation == 'modify' and (kind := counter_kind(text)):
        required['counter_kind'] = kind
    if not required:
        return branch
    guard = Guard(bind=required)
    if guard not in trigger.guards:
        trigger = trigger.model_copy(update={'guards': [*trigger.guards, guard]})
    return Branch.model_validate({**branch.model_dump(), 'trigger': trigger.model_dump(), 'relation': relation})
