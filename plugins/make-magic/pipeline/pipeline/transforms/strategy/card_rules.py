"""Validate one card's source-bound Event branches before admitting them to the store."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.casting_costs import CastingCost, casting_scope
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.mana_rules import ManaProduction, SourceKind
from pipeline.transforms.strategy.token_rules import Cost, Mana, RuleId, TokenSpec, definitions

TYPED_ENTRY_EVENTS = ('creature-enters-battlefield', 'artifact-enters', 'land-enters-battlefield')
BATTLEFIELD_ENTRY_EVENTS = ('permanent-enters-battlefield', *TYPED_ENTRY_EVENTS)


class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class Endpoint(_Record):
    """A query always concerns the participant. The source card owns the ability."""

    event: str = Field(min_length=1)
    subject: Literal['self', 'other', 'any', 'player', 'deck', 'created']
    fragment: str
    snapshot: Literal['objects', 'resolution'] = 'objects'
    guards: list[Guard] = Field(default_factory=list, max_length=8)
    actor: Literal['you', 'opponent', 'either']
    origin: Literal['hand', 'library', 'graveyard', 'exile', 'battlefield', 'stack'] | None = None
    destination: Literal['hand', 'battlefield', 'library', 'exile'] | None = None
    granted_keyword: RuleId | None = None
    amount: int | None = Field(default=None, gt=0)
    grant_amount: int | None = Field(default=None, ge=1)
    ordinal: int | None = Field(default=None, ge=1)
    token: bool | None = None
    granted_type: str | None = Field(default=None, pattern=r'^[A-Za-z][A-Za-z-]{0,60}$')
    token_type: str | None = Field(default=None, min_length=1)
    token_power: int | None = None
    token_toughness: int | None = None
    token_colors: list[Literal['W', 'U', 'B', 'R', 'G']] | None = None

    @property
    def is_battlefield_entry(self) -> bool:
        """Recognize an entry Event or a return to the battlefield."""
        return self.event in BATTLEFIELD_ENTRY_EVENTS or self.destination == 'battlefield'

    @field_validator('fragment')
    @classmethod
    def supported(cls, text: str) -> str:
        compile_fragment(text)
        return text

    @model_validator(mode='after')
    def check_subject(self) -> Self:
        players = {'draw-a-card', 'lifegain', 'life-loss-drain', 'proliferate', 'extra-turn', 'scry', 'extra-combat'}
        objects = {
            *BATTLEFIELD_ENTRY_EVENTS,
            'creature-attacks',
            'spell-cast',
            'spell-copied',
            'token-created',
            'became-tapped',
        }
        if (self.event in players and self.subject != 'player') or (self.event in objects and self.subject == 'player'):
            raise ValueError('Event and participant kind disagree')
        if self.subject == 'player' and (self.fragment or self.token is not None):
            raise ValueError('A player has no card characteristics')
        if (self.event == 'type-granted') != bool(self.granted_type):
            raise ValueError('Only a type grant declares an additional subtype')
        if self.granted_type and self.subject not in ('deck', 'self'):
            raise ValueError('A type grant needs a holder or eligible deck objects')
        if self.destination and (
            self.event != 'recursion-from-graveyard'
            or self.origin != 'graveyard'
            or self.subject not in ('self', 'deck')
        ):
            raise ValueError('A return destination needs a selected object from the graveyard')
        if self.amount is not None and self.event != 'damage-dealt':
            raise ValueError('Damage amount belongs to a damage Event')
        if self.granted_keyword and self.event != 'ability-granted':
            raise ValueError('A granted keyword needs an ability grant')
        if self.grant_amount is not None and not self.granted_keyword:
            raise ValueError('A printed keyword parameter requires the granted keyword')
        if self.granted_keyword == 'fabricate' and self.grant_amount is None:
            raise ValueError('A Fabricate grant needs its printed amount')
        if self.subject == 'created':
            if not self.token_type or self.token is False or '//' in self.token_type:
                raise ValueError('A created token needs its own effective type line')
        elif any(v is not None for v in (self.token_type, self.token_power, self.token_toughness, self.token_colors)):
            raise ValueError('Only a created token supplies token characteristics')
        return self


class Branch(_Record):
    """One pairing on a numbered Oracle line. Parallel branches can share that line."""

    line: int = Field(ge=1)
    payment: int | None = Field(default=None, ge=1)
    branch: str = Field(pattern=r'^[a-z][a-z0-9-]{0,79}$')
    trigger: Endpoint | None
    output: Endpoint | None
    relation: Literal['same', 'copy', 'independent', 'modify'] | None = None
    conditions: list[str] = Field(default_factory=list, max_length=16)

    rule: RuleId | None = None
    token_card: TokenSpec | None = None
    added_ability: RuleId | None = None
    quantity: int | None = Field(default=None, ge=1)
    tapped: bool | None = None
    cost: Cost | None = None
    casting: CastingCost | None = None
    mana: Mana | None = None
    production: ManaProduction | None = None
    kind: SourceKind | None = None
    is_mana_ability: bool | None = None
    keyword_rule: str | None = None
    ability_line: int | None = Field(default=None, ge=1)
    mode: RuleId | None = None

    @model_validator(mode='after')
    def check_instruction(self) -> Self:
        out = self.output
        if self.trigger and (self.trigger.destination or self.trigger.granted_keyword):
            raise ValueError('Return destinations and keyword grants describe outputs')
        if (
            out
            and out.granted_keyword == 'fabricate'
            and (
                self.trigger
                or self.cost
                or self.mana
                or out.subject != 'deck'
                or out.token is not False
                or out.actor != 'you'
                or out.origin not in (None, 'battlefield')
            )
        ):
            raise ValueError('Only continuous Fabricate grants to nontoken creatures you control are supported')
        created = out is not None and out.event == 'token-created'
        if self.token_card and (not created or self.rule or self.added_ability):
            raise ValueError('token_card requires a custom, non-copy token creation')
        definition = definitions().get(self.rule) if self.rule else None
        if self.ability_line and (self.ability_line > self.line or not (self.mode or self.casting)):
            raise ValueError('A mode must identify its common ability header')
        if self.production and (not out or out.event != 'mana-produced' or self.mana):
            raise ValueError('Production must belong to a single mana result')
        if self.mana and (
            self.cost
            or not out
            or not (
                (out.event == 'ability-granted' and out.subject == 'deck')
                or (out.event == 'mana-produced' and out.subject == 'self')
            )
        ):
            raise ValueError('A mana activation must name the holder and carry its own cost')
        if definition and definition.selection:
            if out or self.added_ability or self.quantity or self.tapped is not None:
                raise ValueError('A token selection derives the copy from its chosen participant')
            return self
        # A printed amount is evidence about this one result. Only a maker
        # uses quantity for token multiplicity. Never unroll other Events.
        amount = out and out.event in {'counter-placed', 'draw-a-card', 'lifegain', 'life-loss-drain', 'mana-produced'}
        entry = out and out.is_battlefield_entry
        if (
            (self.rule or (self.quantity and not amount) or (self.tapped is not None and not entry))
            and not created
            and not (self.rule and not definition and not out)
        ):
            raise ValueError('Token parameters require a token instruction')
        if definition:
            if not out or out.subject != 'created':
                raise ValueError('Expected a created token')
            if definition.trigger and (not self.trigger or self.trigger.event != definition.trigger):
                raise ValueError('Wrong trigger for the referenced instruction')
            if definition.type_line:
                if definition.trigger and self.trigger and self.trigger.subject != 'self':
                    raise ValueError('The intrinsic entry ability belongs to this permanent')
                if (
                    out.token_type != definition.type_line
                    or (out.token_colors is not None and set(out.token_colors) != set(definition.colors))
                    or out.token_power not in (None, definition.power)
                    or out.token_toughness not in (None, definition.toughness)
                ):
                    raise ValueError('Conflicting predefined token characteristics')
            elif not self.trigger or self.trigger.subject not in ('other', 'any', 'self'):
                raise ValueError('Object copy needs a trigger participant')
        if self.trigger and self.trigger.event == 'permanent-dies':
            for guard in self.trigger.guards:
                if guard.slot == 'dealer' and guard.bind.get('damaged') != '$object':
                    raise ValueError('Damage evidence must bind the victim of this death')
        if self.added_ability:
            if not self.rule or (definition and definition.type_line) or not out:
                raise ValueError('Only a modified copy can acquire an explicit activation')
            added = definitions().get(self.added_ability)
            if added and (not added.life or added.type_line != out.token_type):
                raise ValueError('Unsupported activation on a modified copy')
        return self

    @model_validator(mode='after')
    def check_direction(self) -> Self:
        if self.relation in ('same', 'copy', 'modify'):
            if (
                not self.trigger
                or not self.output
                or self.trigger.subject == 'player'
                or self.output.subject not in ('deck', 'self')
            ):
                raise ValueError('A dependent output needs an input object and an output object')
            if self.relation == 'copy' and (
                self.trigger.event not in ('spell-on-stack', 'spell-cast', 'spell-copied')
                or self.output.event != 'spell-copied'
                or self.output.subject != 'deck'
            ):
                raise ValueError('A spell copy must derive from a selected spell')
            if self.relation == 'modify' and (self.trigger.event, self.output.event) != (
                'counter-placed',
                'counter-modified',
            ):
                raise ValueError('A modifier only changes an existing placement')
        if self.output and self.output.event == 'counter-modified' and self.relation != 'modify':
            raise ValueError('An independent output cannot modify an existing placement')
        if not self.trigger and not self.output and not self.rule:
            raise ValueError('A branch needs an input or an output')
        if self.trigger and self.trigger.subject in ('deck', 'created'):
            raise ValueError('A trigger filters an existing participant')
        if self.output and self.output.event == 'token-created' and self.output.subject != 'created':
            raise ValueError('A new token requires its effective characteristics')
        if (
            self.output
            and self.output.subject in ('deck', 'self')
            and self.output.token
            and not (self.output.subject == 'deck' and self.output.event in ('permanent-sacrificed', 'ability-granted'))
        ):
            raise ValueError('A printed card cannot supply a token')
        if self.output and self.output.subject in ('any', 'other'):
            raise ValueError('Identify the actual output participant')
        return self


def _price_corroborated(price: str, cost: Cost | None) -> bool:
    """Veto missing activation costs on partial lines. Never derive a cost here.

    Check only the categories of the printed requirements (CR 602.1a). For
    instance a quoted exile from hand cannot cover an exile from a graveyard.
    The author still supplies object fragments, amounts and restrictions.
    """
    if not cost:
        return False
    for part in price.split(', '):
        if part == cost.mana or (part == '{T}' and cost.tap):
            continue
        if part.startswith('Sacrifice '):
            if part.startswith('Sacrifice this '):
                if cost.sacrifice_self and (' and ' not in part or cost.sacrifice is not None):
                    continue
            elif cost.sacrifice is not None:
                continue
        if part.startswith('Discard ') and cost.discard:
            continue
        if cost.life and part == f'Pay {cost.life} life':
            continue
        if part.startswith('Exile this ') and part.endswith(' from your hand') and cost.exile_self_from_hand:
            continue
        if part.startswith('Tap ') and cost.tap_permanent is not None:
            continue
        if part.startswith('Remove ') and cost.remove_counter and cost.remove_counter in part:
            continue
        return False
    return True


def _independent_result(b: Branch, source: str, modern: bool) -> bool:
    """Decide whether a branch can survive a gap on its own line."""
    if b.keyword_rule or (b.production and b.kind not in ('triggered', 'delayed', 'spell')):
        return False
    if b.mana:
        return False
    grant = b.output and b.output.granted_keyword
    if not modern:
        return not (b.rule or grant)

    body = source.rpartition(' | ')[2]
    # A quoted token ability belongs to the holder, not the creator.
    price, colon, _ = body.partition('"')[0].partition(':')
    # Mode effects inherit their already-checked header. A bullet is not
    # another activation and does not repeat the price.
    activation = not b.ability_line and (b.kind == 'activated' or (colon and price.startswith('{') and not b.trigger))
    if activation and (not colon or not _price_corroborated(price, b.cost)):
        return False
    if grant:
        return grant != 'fabricate' and not b.rule
    if not b.output or b.output.event != 'token-created' or b.trigger:
        return not b.rule
    if body.startswith(('When ', 'Whenever ')):
        return False
    if not b.rule and not body.startswith('At the beginning of '):
        return True

    # A phase cannot stand in for a listener or an intervening payment.
    # For an independent Investigate command require both the phase and the
    # entire variable restriction, not a claim about an unconditional Clue.
    header, _, rest = body.partition(', ')
    command = rest.partition('.')[0].casefold()
    if not b.rule and not command.startswith('investigate'):
        return True
    return bool(
        b.kind == 'triggered'
        and b.rule == 'clue'
        and not b.cost
        and b.relation == 'independent'
        and header.startswith('At the beginning of ')
        and header in b.conditions
        and command.startswith('investigate for each ')
        and b.quantity is None
        and any(c.casefold().rstrip('.').replace(' once for each ', ' for each ') == command for c in b.conditions)
    )


class Extraction(_Record):
    """A complete response includes explicit gaps. A failed request is never a negative cache entry."""

    branches: list[Branch] = Field(max_length=128)
    # Only the instruction itself attests to the header. A bullet referencing
    # a line cannot establish that the author read the cost on that line.
    headers: list[int] = Field(default_factory=list, max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)

    @model_validator(mode='after')
    def unique_branches(self) -> Self:
        if len({(b.line, b.branch) for b in self.branches}) != len(self.branches):
            raise ValueError('Duplicate branch on the same ability')
        return self

    def unaccounted_lines(self, lines: list[str]) -> set[int]:
        """Missing numbers are distinguishable from explicit judgments about the source."""
        covered = {*self.unsupported, *self.ignored, *(b.line for b in self.branches)}
        covered.update(self.headers)
        return set(range(1, len(lines) + 1)) - covered

    def supported_branches(self, lines: list[str], *, independent_effects: bool = False) -> list[Branch]:
        """A missing header blocks its whole list even when the author omitted the links."""
        if not self.unsupported:
            return self.branches
        gaps = set(self.unsupported)
        casts = casting_scope(lines)
        blocked_modes = set()
        missing_header = False
        for number, line in enumerate(lines, 1):
            # The face label and bullet are source delimiters. Their structure
            # can veto a branch but can never supply a cost, trigger or output.
            if line.rpartition(' | ')[2].startswith('•'):
                if missing_header:
                    blocked_modes.add(number)
            else:
                missing_header = number in gaps
        return [
            b
            for b in self.branches
            if b.ability_line not in gaps
            and not (casts.get(b.line) in gaps and not b.trigger and b.kind in (None, 'spell') and not b.keyword_rule)
            and b.line not in blocked_modes
            and (b.line not in gaps or _independent_result(b, lines[b.line - 1], independent_effects))
        ]

    def validate_source(self, lines: list[str], events: set[str]) -> None:
        claimed = {*self.headers, *self.unsupported, *(b.line for b in self.branches)}
        if claimed.intersection(self.ignored):
            raise ValueError('An ignored line cannot also be claimed')
        missing = self.unaccounted_lines(lines)
        if missing:
            raise ValueError(f'Oracle lines unaccounted for: {sorted(missing)}')
        for line in claimed.union(self.ignored):
            if not 1 <= line <= len(lines):
                raise ValueError(f'Missing source line {line}')
        modes: dict[int, Cost | None] = {}
        labels: dict[tuple[int, str | None], int] = {}
        sacrifices = {b.line for b in self.branches if b.output and b.output.event == 'permanent-sacrificed'}
        for branch in self.branches:
            if branch.token_card:
                branch.token_card.validate_source(lines[branch.line - 1], unsupported=branch.line in self.unsupported)
            row = definitions().get(branch.rule) if branch.rule else None
            if row and row.selection:
                # Inline alternatives share their line. Standalone modes must
                # identify the header carrying their common payment.
                if (
                    branch.mode
                    and not branch.ability_line
                    and not any(b.line == branch.line and b.mode and b.mode != branch.mode for b in self.branches)
                ):
                    raise ValueError('Mode missing its header')
                if branch.line in sacrifices and (
                    not branch.cost or (branch.cost.sacrifice is None and not branch.cost.sacrifice_self)
                ):
                    raise ValueError('Selection lacks an explicit link to the sacrifice')
            if branch.ability_line and not branch.casting:
                header = branch.ability_line
                if header in self.headers:
                    prefix, colon, _ = lines[header - 1].partition(':')
                    if colon and '{T}' in prefix and not (branch.cost and branch.cost.tap):
                        raise ValueError('Modal header has an unaccounted tap payment')
                if labels.setdefault((header, branch.mode), branch.line) != branch.line:
                    raise ValueError('Two different choices cannot share a mode identifier')
                if '//' in lines[header - 1 : branch.line]:
                    raise ValueError('Mode header cannot cross face boundaries')
                if header in self.ignored or any(
                    b.cost and b.cost != branch.cost for b in self.branches if b.line == header
                ):
                    raise ValueError('Missing or inconsistent modal payment')
                if modes.setdefault(header, branch.cost) != branch.cost:
                    raise ValueError('Inconsistent payment across modes')
                if lines[header - 1].partition(' | ')[0] != lines[branch.line - 1].partition(' | ')[0] and any(
                    ' | ' in lines[i - 1] for i in (header, branch.line)
                ):
                    raise ValueError('Mode header cannot belong to another face')
            for endpoint in (branch.trigger, branch.output):
                if endpoint and endpoint.event not in events:
                    raise ValueError(f'Unknown Event {endpoint.event!r}')
