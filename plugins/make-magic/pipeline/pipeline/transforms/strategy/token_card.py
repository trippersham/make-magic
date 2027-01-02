"""One static card definition can belong to many token makers (CR 111.3).

The definition has no position, controller, creation count or granted abilities.
Those depend on the maker. A copied printed object keeps its separate evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from typing import Any

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Branch, Endpoint, payment_bindings
from pipeline.transforms.strategy.cel_program import FieldRef
from pipeline.transforms.strategy.direct_tokens import DirectSpec
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.instruction_recovery import review
from pipeline.transforms.strategy.instructions import Instruction, Instructions, project
from pipeline.transforms.strategy.query import CardView, compile_query
from pipeline.transforms.strategy.token_rules import TokenSpec


def token_name(name: str | None, type_line: str) -> str:
    """CR 111.4. Use the explicit name or the subtype words followed by 'Token'."""
    subtypes = type_line.partition(' — ')[2]
    return name or (f'{subtypes} Token' if subtypes else type_line)


def compile_token(spec: TokenSpec) -> tuple[Instruction, ...]:
    """Admit only complete holder instructions, with source lines local to this token."""
    from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS

    raw = Instructions.model_validate({'instructions': spec.instructions, 'unsupported': []})
    for ins in raw.instructions:
        if ins.kind == 'spell' or (ins.cost and ins.cost.exile_self_from_hand):
            raise ValueError('A created token cannot supply a spell or pay from hand')
        # Creating a token cannot resolve an unbound command on that token.
        # Only continuous grants stand alone without a trigger or activation.
        if not (ins.kind or ins.keyword or ins.trigger) and (
            ins.cost
            or any(not e.output or e.output.event not in ('ability-granted', 'type-granted') for e in ins.effects)
        ):
            raise ValueError('Token effects require a trigger or an activation with payment')
        if any(e.rule or (e.output and e.output.event == 'token-created') for e in ins.effects):
            raise ValueError('Nested token creation is unsupported')
    result, missing = review(raw.compile(spec.lines), spec.lines, set(load_assets().events) | EXTRA_EVENTS)
    if any(b.output and b.output.subject == 'self' and b.output.origin == 'hand' for b in result.branches):
        raise ValueError('A created token cannot pay from hand')
    if missing or result.unsupported or any(branch.rule for branch in result.branches):
        raise ValueError('Incomplete or recursive token instructions')
    return tuple(raw.instructions)


def _unverified_prices(spec: TokenSpec, instructions: tuple[Instruction, ...]) -> tuple[int, ...]:
    """A holder activation must corroborate its own price, independent of its maker."""
    gaps = set()
    for ins in instructions:
        if ins.kind != 'activated':
            continue
        body = ins.activation_source(spec.lines) or spec.lines[ins.line - 1]
        price, colon, _ = body.partition('"')[0].partition(':')
        cost = ins.cost
        if cost and ins.sacrifice_token is not None:
            cost = cost.model_copy(update={'sacrifice_token': ins.sacrifice_token})
        proof = payment_bindings(
            price,
            cost,
            source_name=spec.name,
            conditions=tuple(ins.conditions),
            sacrifice_guards=tuple(ins.sacrifice_guards),
        )
        if not colon or proof is None:
            gaps.add(ins.line)
    return tuple(sorted(gaps))


def _catalog_key(value: Any) -> Any:
    """Preserve historical token identities for exact conjunctions of Event facts.

    This is the v16 hash preimage only. Never expose the legacy spelling
    to graph consumers or collapse a partially understood condition.
    """
    if isinstance(value, (list, tuple)):
        return [_catalog_key(item) for item in value]
    if isinstance(value, dict):
        if 'condition' in value and value.keys() <= Guard.model_fields.keys():
            guard = Guard.model_validate(value)
            program = guard.program
            if program and program.exact and not guard.any_of and not guard.selection:
                facts = {}
                for field, op, operand in program.mandatory:
                    if not field.startswith('event.') or op not in ('==', '!=', '<=', '>='):
                        return value
                    key = field.removeprefix('event.')
                    if key in facts or (isinstance(operand, str) and operand.startswith('$')):
                        return value
                    if isinstance(operand, FieldRef):
                        if not operand.name.startswith('event.'):
                            return value
                        operand = '$' + operand.name.removeprefix('event.')
                    if op != '==':
                        operand = {{'!=': 'ne', '<=': 'max', '>=': 'min'}[op]: operand}
                    facts[key] = operand
                return {**{k: v for k, v in value.items() if k != 'condition'}, 'bind': facts}
        return {k: _catalog_key(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class TokenCard:
    """Copiable facts and ordinary numbered instructions, independent of deck membership."""

    type_line: str
    colors: tuple[str, ...] | None
    power: int | None
    toughness: int | None
    name: str | None
    keywords: tuple[str, ...]
    lines: tuple[str, ...]
    instructions: tuple[Instruction, ...]
    rules: tuple[str, ...]
    unsupported: tuple[int, ...] = ()
    mana_value: int = 0
    # Catalog membership depends on the deck reader configuration, outside the identity hash.
    attributes: tuple[str, ...] = ()
    direct: DirectSpec | None = None
    card_id: str = field(init=False)

    @classmethod
    def from_effect(cls, out: Endpoint, spec: TokenSpec, rules: tuple[str, ...], *, partial: bool = False) -> TokenCard:
        """Color and keyword order do not distinguish two otherwise equal tokens."""
        assert out.token_type
        instructions = spec.compiled if spec.instructions else ()
        unsupported = tuple(range(1, len(spec.lines) + 1)) if partial or not spec.has_actions else ()
        if instructions and not rules and not partial:
            unsupported = _unverified_prices(spec, instructions)
        keywords = {kw.lower() for kw in spec.keywords}
        keywords.update(ins.keyword.name for ins in instructions if ins.keyword)
        return cls(
            type_line=out.token_type,
            colors=tuple(c for c in 'WUBRG' if c in out.token_colors) if out.token_colors is not None else None,
            power=out.token_power,
            toughness=out.token_toughness,
            name=spec.name,
            keywords=tuple(sorted(keywords)),
            lines=tuple(spec.lines),
            instructions=instructions,
            rules=rules,
            direct=spec if isinstance(spec, DirectSpec) and spec.has_actions else None,
            unsupported=unsupported,
        )

    def __post_init__(self) -> None:
        # Compact references must survive reordering the deck and replay in a new process.
        payload = [
            # Keep the catalog key independent of the inferred display name.
            dict(self.subject(), name=self.name or self.type_line),
            self.unsupported,
            self.direct.rows if self.direct else [ins.model_dump(exclude_defaults=True) for ins in self.instructions],
        ]
        key = json.dumps(_catalog_key(payload), sort_keys=True, separators=(',', ':')).encode()
        object.__setattr__(self, 'card_id', 'token-' + sha256(key).hexdigest())

    def subject(self) -> dict:
        """Expose the same card fields to both local evaluators."""
        return {
            'name': token_name(self.name, self.type_line),
            'type_line': self.type_line,
            'colors': list(self.colors) if self.colors is not None else None,
            'power': self.power,
            'toughness': self.toughness,
            'cmc': self.mana_value,
            'keywords': list(self.keywords),
            'oracle_text': '\n'.join(self.lines),
        }

    def matches(self, fragment: str) -> bool | None:
        return compile_fragment(fragment)(self.subject())

    def carries(self, query: str) -> bool:
        return compile_query(query)(CardView.from_card(self.subject()))

    @cached_property
    def _branches(self) -> tuple[Branch, ...]:
        raw = Instructions(instructions=list(self.instructions), unsupported=list(self.unsupported))
        branches = project(raw, list(self.lines)).branches
        if self.rules or not self.unsupported:
            return tuple(branches)
        return tuple(b for b in branches if b.kind != 'activated' or (b.ability_line or b.line) not in self.unsupported)

    def branches(self) -> tuple[Branch, ...]:
        """A payment number belongs to the instruction on one holder."""
        return self._branches
