"""Source citations for the results table of a die roll (CR 706.3)."""

import re

_ROLL = re.compile(r'\brolls? (?:a|one) d([1-9][0-9]*)\b', re.IGNORECASE)
_RESULT = re.compile(r'([1-9][0-9]*)(?:[\u2013\u2014-]([1-9][0-9]*)|(\+))?')


def roll_ranges(lines: list[str], header: int) -> dict[int, tuple[int, int | None]]:
    """Map one-based row numbers to inclusive result ranges for this header.

    Support one dN with ordered, disjoint rows. Unlisted numbers are legal
    (CR 706.3a). Check printed endpoints against the natural die, but keep
    N+ open because modifiers can increase the result (CR 706.2).
    """
    if not 1 <= header <= len(lines):
        return {}
    face, _, text = lines[header - 1].rpartition(' | ')
    rolls = _ROLL.findall(text)
    if len(rolls) != 1:
        return {}

    sides = int(rolls[0])
    ranges: dict[int, tuple[int, int | None]] = {}
    previous: int | None = 0
    for number, line in enumerate(lines[header:], header + 1):
        # The optional face and the mandatory result use the same delimiter.
        prefix, separator, effect = line.rpartition(' | ')
        label, _, guard = prefix.rpartition(' | ')
        if not separator or label != face:
            break
        result = _RESULT.fullmatch(guard)
        if not result or not effect.strip():
            return {}
        first, last, plus = result.groups()
        low, high = int(first), int(last or first)
        if previous is None or not previous < low <= high <= sides:
            return {}
        previous = None if plus else high
        ranges[number] = (low, previous)
    return ranges


def mode_line(text: str) -> bool:
    """A pawprint sequence marks a mode just like a bullet (CR 107.18, 700.2i)."""
    body = text.rpartition(' | ')[2]
    return body.startswith('•') or bool(re.match(r'(?:\{P\})+ — ', body))
