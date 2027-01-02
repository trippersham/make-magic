"""Compile intrinsic Oracle instructions into the existing source-bound graph contract.

Each cost belongs to one instruction. A tap, sacrifice or payment of life can supply
an Event independently of the number of results. Expansion checks printed
citations independently of deck membership.
"""

from collections import Counter
from functools import cached_property, partial
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy import ability_contract, earthbend
from pipeline.transforms.strategy.branch_coverage import check_coverage, qualify_branch
from pipeline.transforms.strategy.card_rules import (
    Branch,
    Endpoint,
    Extraction,
    PaymentBindings,
    RedirectToSource,
    RequiredEvent,
    StackResponse,
    TargetPlayer,
    _price_corroborated,
    payment_bindings,
)
from pipeline.transforms.strategy.casting_costs import (
    CastingCost,
    CastingKind,
    ModeCost,
    additional_payment,
    casting_scope,
)
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.guard_migration import StoredGuard
from pipeline.transforms.strategy.keyword_rules import KeywordUse, cycling_receipt, missed_keyword
from pipeline.transforms.strategy.mana_rules import ManaProduction, SourceKind, Symbol, classify
from pipeline.transforms.strategy.result_references import ResultName, ResultReference, bind_result, resolve_sources
from pipeline.transforms.strategy.result_table import mode_line, roll_ranges
from pipeline.transforms.strategy.token_rules import Cost, Mana, RuleId, TokenSpec

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_compiler import ResolvedCard


class _Input(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class Effect(_Input):
    """One outcome. A bullet can cite its own line while sharing a header payment."""

    output: Endpoint | None
    response: StackResponse | None = None
    property: RuleId | None = None
    investigate: bool = False
    line: int | None = Field(default=None, ge=1)
    mode: RuleId | None = None
    mode_cost: Cost | None = None
    rule: RuleId | None = None
    token_card: TokenSpec | None = None
    quantity: int | None = Field(default=None, gt=0)
    tapped: bool | None = None
    added_ability: RuleId | None = None
    result_id: ResultName | None = None
    relation: Literal['same', 'copy', 'independent', 'modify'] | ResultReference | None = None
    earthbend: bool = False
    conditions: list[str] = Field(default_factory=list)
    requires: RequiredEvent | None = None
    sacrifice_filter: str | None = Field(default=None, min_length=1)
    mana: Mana | None = None
    granted_definition: ResultName | None = None
    symbol: Symbol | None = None
    spell_filter: str = ''

    @model_validator(mode='before')
    @classmethod
    def fixed_life_quantity(cls, value: object) -> object:
        """A printed life change describes the result. Keep damage on its own Event."""
        if (
            not isinstance(value, dict)
            or not isinstance(out := value.get('output'), dict)
            or out.get('event') not in ('lifegain', 'life-loss-drain')
            or out.get('amount') is None
        ):
            return value
        port = dict(out)
        amount = port.pop('amount')
        quantity = value.get('quantity')
        if type(amount) is not int or (quantity is not None and (type(quantity) is not int or quantity != amount)):
            raise ValueError('A life result needs a single consistent printed amount')
        return {**value, 'quantity': amount, 'output': port}

    @model_validator(mode='after')
    def check_effect(self) -> Self:
        out = self.output
        if self.earthbend:
            if (
                self.model_dump(
                    exclude={'earthbend', 'line', 'result_id', 'mode', 'mode_cost', 'conditions', 'requires', 'output'},
                    exclude_defaults=True,
                )
                or out
            ):
                raise ValueError('Earthbend supplies its own land selection and results')
        elif (self.result_id or isinstance(self.relation, ResultReference)) and (
            not out or out.subject not in ('deck', 'self')
        ):
            raise ValueError('A result reference needs a card participant')
        if out and out.event in {'investigate', 'card-cycled'}:
            raise ValueError('This Event requires a verified keyword or Clue production')
        if (
            out
            and out.event == 'ability-granted'
            and not (
                out.granted_keyword or self.mana or self.granted_definition or isinstance(self, InheritedGrantEffect)
            )
        ):
            raise ValueError('Identify the granted keyword or activation')
        if self.granted_definition and (not out or out.event != 'ability-granted' or out.granted_keyword or self.mana):
            raise ValueError('A named static grant needs its own recipient')
        if self.mana and (not out or out.event != 'ability-granted' or out.granted_keyword):
            raise ValueError('A granted mana ability belongs to a separate recipient')
        if out and out.event == 'recursion-from-graveyard' and not out.destination:
            raise ValueError('A return instruction needs a destination')
        if out and out.event == 'mana-produced' and out.subject != 'self' and (self.symbol or out.subject != 'player'):
            raise ValueError('Intrinsic mana must name the producing source')
        if out and out.event == 'mana-produced' and out.subject == 'self' and not self.symbol:
            raise ValueError('Identify the mana produced by this instruction')
        if self.symbol and (not out or out.event != 'mana-produced'):
            raise ValueError('Identify the mana-producing outcome')
        if self.spell_filter and not self.symbol:
            raise ValueError('A spending restriction needs a mana result')
        return self


class InheritedGrantEffect(Effect):
    """The direct compiler verified an external definition on the original declaration."""

    eligible_type: str
    recipient_guard: StoredGuard | None = None


class Action(_Input):
    """Rule inputs for one route through an ability. A payment is shared by its outcomes."""

    line: int = Field(ge=1)
    trigger: Endpoint | None = None
    kind: SourceKind | None = None
    targets: bool | None = None
    single_target: bool | None = None
    target_player: TargetPlayer | None = None
    moves_library: bool | None = None
    cost: Cost | None = None
    casting: CastingKind | None = None
    sacrifice_token: bool | None = None
    sacrifice_guards: list[StoredGuard] = Field(default_factory=list, max_length=8)
    conditions: list[str] = Field(default_factory=list, max_length=16)
    requires: RequiredEvent | None = None
    keyword: KeywordUse | None = None
    # Only an actual quoted ability can have its own source within this paragraph.
    source_clause: str | None = Field(default=None, min_length=1)
    missing_trigger: str | None = Field(default=None, min_length=1)
    effects: list[Effect] = Field(default_factory=list, max_length=64)

    @model_validator(mode='after')
    def check_keyword(self) -> Self:
        if self.keyword:
            if self.model_dump(exclude={'line', 'keyword'}, exclude_defaults=True):
                raise ValueError('A keyword supplies its own trigger, conditions and effects')
        elif not self.effects:
            raise ValueError('An instruction requires effects or a keyword')
        return self

    @model_validator(mode='after')
    def validate_payment(self) -> Self:
        from pipeline.transforms.strategy.ability_proof import validate_payment

        validate_payment(
            self.line,
            self.kind,
            self.cost,
            self.casting,
            self.trigger,
            self.conditions,
            self.targets,
            self.single_target,
            self.target_player,
            self.effects,
        )
        return self

    def activation_source(self, lines: list[str]) -> str | None:
        from pipeline.transforms.strategy.ability_proof import activation_source

        return activation_source(self.line, self.source_clause, self.cost, lines)

    def check_scope(self, lines: list[str], unsupported: list[int]) -> None:
        """A cited alternative may be missing while a separate trigger remains usable."""
        from pipeline.transforms.strategy.ability_proof import check_scope

        check_scope(
            self.line,
            self.kind,
            self.source_clause,
            self.missing_trigger,
            self.trigger,
            self.cost,
            self.effects,
            lines,
            unsupported,
        )

    def _check_targets(self, lines: list[str]) -> None:
        from pipeline.transforms.strategy.ability_proof import check_targets

        check_targets(self.line, self.source_clause, self.target_player, self.effects, lines)

    def _check_response(self, effect: Effect, lines: list[str]) -> None:
        from pipeline.transforms.strategy.ability_proof import check_response

        check_response(
            self.line,
            self.source_clause,
            self.kind,
            self.cost,
            self.casting,
            effect,
            lines,
            redirect_to_source=isinstance(effect.response, RedirectToSource),
            price_matches=_price_corroborated,
        )

    def _check_requirements(self, lines: list[str]) -> None:
        from pipeline.transforms.strategy.ability_proof import check_requirements

        check_requirements(
            self.line, self.source_clause, self.kind, self.trigger, self.conditions, self.requires, self.effects, lines
        )

    def payments(
        self,
        keyword_rule: str | None = None,
        *,
        bindings: PaymentBindings | None = None,
        price: ability_contract.Cost | None = None,
    ) -> list[Endpoint]:
        from pipeline.transforms.strategy.ability_proof import payment_events

        # Only the complete cast can prove a symbolic cost's link to its result.
        if self.cost and self.cost.additional and self.sacrifice_token is None and not self.sacrifice_guards:
            return [additional_payment(self)]
        return payment_events(
            self.cost,
            keyword_rule,
            bindings=bindings,
            sacrifice_token=self.sacrifice_token,
            sacrifice_guards=self.sacrifice_guards,
            order=price.payment_order() if price else None,
        )

    def _placeholders(self, lines: list[str], unsupported: list[int]) -> set[int]:
        """Only an explicitly unsupported outcome may leave a paid action without that Event."""
        skipped = set()
        if not self.cost or self.trigger:
            return skipped
        for i, effect in enumerate(self.effects, 1):
            n = effect.line
            if not n or n not in unsupported or effect.output or effect.rule or effect.response or effect.earthbend:
                continue
            if effect != Effect(line=n, mode=effect.mode, output=None, conditions=effect.conditions):
                raise ValueError('An unsupported placeholder cannot supply effect details')
            if not self.casting:
                # Even an omitted mode must belong to this list. It cannot
                # lend its name, line or price to a supported sibling.
                if self.kind != 'activated' or not self.line < n <= len(lines):
                    raise ValueError('A missing mode requires its activation header')
                face = lines[self.line - 1].rpartition(' | ')[0]
                for line in lines[self.line : n]:
                    label, _, body = line.rpartition(' | ')
                    if label != face or not mode_line(body):
                        raise ValueError('Unsupported mode must be in the same list')
                if any((e.mode == effect.mode) != (e.line == n) for e in self.effects):
                    raise ValueError('Unsupported mode conflicts with another choice')
            skipped.add(i)
        return skipped

    def expand(
        self,
        index: int,
        lines: list[str] | None = None,
        *,
        unsupported: list[int] | None = None,
        source_name: str | None = None,
        continuations: frozenset[int] = frozenset(),
        declared_price: ability_contract.Cost | None = None,
        bindings: PaymentBindings | None = None,
    ) -> list[Branch]:
        """Resolve a keyword once. Keep the cache free of independently editable derived effects."""
        if any(e.earthbend for e in self.effects):
            earthbend.validate(self, lines or [])
            if self.targets is False:
                raise ValueError('Earthbend selects a land')
            if self.targets is None:
                self = self.model_copy(update={'targets': True})
        if self.single_target is not None or self.target_player:
            self._check_targets(lines or [])
        if self.requires or any(e.requires for e in self.effects):
            self._check_requirements(lines or [])
        keyword = self.keyword or cycling_receipt(self, lines)
        if keyword:
            if keyword.clause is not None:
                if keyword.value is not None or keyword.mana is not None or keyword.land_type is not None:
                    raise ValueError('A cited clause already contains its parameters')
                if not lines or not 1 <= self.line <= len(lines):
                    raise ValueError('A keyword needs a numbered source line')
                from pipeline.transforms.strategy.corpus_rules import resolve

                actions = resolve(keyword.name, keyword.clause, self.line, lines[self.line - 1])
                branches = []
                for ordinal, (occurrence, action) in enumerate(actions):
                    resolved = Instruction.model_validate(action)
                    if resolved.keyword or resolved.line != self.line:
                        raise ValueError('Invalid rule expansion')
                    # Each additional action gets its own identity outside the 128 author positions.
                    resolved = resolved.model_copy(update={'source_clause': keyword.clause})
                    branches.extend(
                        b.model_copy(update={'occurrence': occurrence})
                        for b in resolved._branches(index + 128 * ordinal, keyword.name)
                    )
                return branches
            resolved = Instruction.model_validate(keyword.resolve(self.line, lines))
            if self.conditions:
                resolved = resolved.model_copy(update={'conditions': [*self.conditions, *resolved.conditions]})
            return resolved._branches(index, keyword.name)
        for effect in self.effects:
            if effect.response:
                self._check_response(effect, lines or [])
            if effect.property:
                from pipeline.transforms.strategy.corpus_rules import replacement

                if (
                    not lines
                    or not 1 <= self.line <= len(lines)
                    or effect.line
                    or not effect.conditions
                    or not replacement(lines[self.line - 1], effect.property)
                ):
                    raise ValueError('Only a reviewed replacement can establish a damage property')
            if effect.investigate:
                from pipeline.transforms.strategy.corpus_rules import investigate_command

                n = effect.line or self.line
                if not lines or not 1 <= n <= len(lines) or not investigate_command(lines[n - 1]):
                    raise ValueError('Missing printed Investigate command')
        skipped = self._placeholders(lines or [], unsupported) if unsupported else set()
        rows = roll_ranges(lines or [], self.line)
        from pipeline.transforms.strategy.ability_proof import validate_citations

        validate_citations(self.line, self.effects, lines or [], self.casting, rows, continuations)
        # A complete line can also omit a counter or return payment. Check the
        # cited activation, never the result text or the author's conditions.
        selected = self
        if bindings is None and lines and self.line <= len(lines) and not self.trigger:
            body = self.source_clause or lines[self.line - 1].rpartition(' | ')[2]
            price, colon, _ = body.partition('"')[0].partition(':')
            cited = any(part.startswith(('Remove ', 'Return ')) or ' and return ' in part for part in price.split(', '))
            counted = self.cost and (
                self.cost.return_permanent is not None
                or self.cost.put_counter
                or self.cost.tap_count
                or self.cost.remove_count
            )
            if (colon and (cited or ('Put ' in price and ' counter' in price))) or counted:
                bindings = payment_bindings(price, self.cost, source_name=source_name)
                if self.kind != 'activated' or not colon or bindings is None:
                    return []
            elif colon and self.sacrifice_token and self.cost and self.cost.sacrifice_count is None:
                # Earlier archive formats could name the type and token status
                # without a count. Typed admission already rejects that omission.
                from pipeline.transforms.strategy.payment_selectors import archived_token_count

                if count := archived_token_count(price):
                    candidate = self.cost.model_copy(update={'sacrifice_count': count})
                    proof = candidate.model_copy(update={'sacrifice_token': True})
                    bindings = payment_bindings(price, proof, source_name=source_name)
                    if bindings is None:
                        return []
                    selected = self.model_copy(update={'cost': candidate})
        branches = selected._branches(index, None, skipped, rows, bindings=bindings, price=declared_price)
        if not branches:
            raise ValueError('An unsupported outcome alone supplies no action')
        return branches

    def _branches(
        self,
        index: int,
        keyword_rule: str | None,
        skipped: set[int] | None = None,
        rows: dict[int, tuple[int, int | None]] | None = None,
        *,
        bindings: PaymentBindings | None = None,
        price: ability_contract.Cost | None = None,
    ) -> list[Branch]:
        """Attach the same ability and payment to every outcome, preserving alternatives."""
        from pipeline.transforms.strategy.ability_permissions import PermissionBranch, PermissionEffect
        from pipeline.transforms.strategy.ability_proof import payment_quantity

        prefix = f'instruction-{index}'
        payments = self.payments(keyword_rule, bindings=bindings, price=price)
        event = self.trigger.event if self.trigger else None
        kind = self.kind
        produces = any(e.output and e.output.event == 'mana-produced' for e in self.effects)
        if produces and event == 'spell-on-stack':
            raise ValueError('A selected spell cannot supply a mana trigger')
        if (
            produces
            and kind
            and any(e.output and e.output.event == 'mana-produced' and not e.symbol for e in self.effects)
        ):
            raise ValueError('Identify the mana produced by this instruction')
        if produces and kind is None:
            # A legacy listener identifies the source even without an explicit kind.
            if event:
                kind = 'triggered'
            elif not self.cost:
                raise ValueError('Identify the source of mana or the activation payment')
        mana_ability = classify(
            kind,
            produces=produces,
            targets=self.targets,
            moves_library=self.moves_library,
            trigger_event=event,
            from_mana_activation=bool(
                self.trigger
                and event == 'ability-activated'
                and any(g.requirements.get('mana_ability') is True for g in self.trigger.guards)
            ),
        )
        if skipped and kind == 'activated':
            mana_ability = None
        payment = self.cost
        if payment and self.sacrifice_token is not None:
            payment = payment.model_copy(update={'sacrifice_token': self.sacrifice_token})
        casting = None
        if self.casting:
            # Identical citations can support multiple results of one mode.
            prices = (
                ModeCost(mode=e.mode, line=e.line, cost=e.mode_cost)
                for e in self.effects
                if e.mode and e.line and e.mode_cost
            )
            casting = CastingCost(kind=self.casting, line=self.line, cost=payment, modes=tuple(dict.fromkeys(prices)))
        # An optional payment may be the only visible action. Keep the
        # qualifier on that payment if the author put it on a null result.
        detail = self.effects[0].conditions
        payment_only = payments and not self.trigger and self.effects == [Effect(output=None, conditions=detail)]
        payment_conditions = [*self.conditions, *detail] if payment_only else self.conditions
        if payment and payment.additional:
            payment_conditions = [*payment_conditions, payment.additional.condition]
        # A legacy targeting trigger can leave the restriction on the
        # targeting action in prose. Gate its payments as well as its results.
        unspecified = bool(
            isinstance(self, Instruction)
            and self.trigger
            and self.trigger.event == 'became-target'
            and not keyword_rule
            and not any('targeting_kind' in g.requirements for g in self.trigger.guards)
        )
        uncertain = unspecified and bool(self.conditions)
        branches = [
            Branch(
                line=self.line,
                branch=f'{prefix}-pay-{i}',
                payment_component=i,
                action=index,
                source_clause=self.source_clause,
                payment=index,
                trigger=self.trigger,
                output=port,
                quantity=payment_quantity(price, i, port, bindings, payment),
                keyword_rule=keyword_rule,
                cost=payment,
                casting=casting,
                kind=kind,
                is_mana_ability=mana_ability,
                conditions=payment_conditions,
                requires=(self.requires,) if self.requires else (),
                unqualified_target=uncertain,
            )
            for i, port in enumerate(payments, 1)
        ]
        if payment_only:
            return branches
        for i, e in enumerate(self.effects, 1):
            if skipped and i in skipped:
                continue
            cost = e.mode_cost or payment
            if e.sacrifice_filter:
                if cost is None or cost.sacrifice is None:
                    raise ValueError('A conditional result needs a sacrifice')
                # The local fragment must stand alone before grouping it with the shared selector.
                compile_fragment(e.sacrifice_filter)
                combined = f'({cost.sacrifice}) ({e.sacrifice_filter})' if cost.sacrifice else e.sacrifice_filter
                cost = Cost.model_validate({**cost.model_dump(), 'sacrifice': combined})
            if e.symbol == 'produced-type' and event != 'mana-produced':
                raise ValueError('A dependent mana type needs the original mana Event')
            # Activation is observed when the action is paid. A placeholder
            # for an unrepresented effect must never become a second outcome.
            marker = (
                e.output
                if (
                    not keyword_rule
                    and kind in ('activated', 'loyalty')
                    and e.output
                    and e.output.event == 'ability-activated'
                    and e.output.subject == 'self'
                )
                else None
            )
            output = None if marker else e.output
            if e.earthbend:
                output = earthbend.selector()
            build = partial(PermissionBranch, permission=e.permission) if isinstance(e, PermissionEffect) else Branch
            branch = build(
                line=e.line or self.line,
                ability_line=self.line if e.line and e.line != self.line and (e.mode or self.casting or rows) else None,
                branch=f'{prefix}-effect-{i}',
                action=index,
                source_clause=self.source_clause,
                incomplete_alternatives=bool(self.missing_trigger),
                roll_range=rows.get(e.line) if rows and e.line else None,
                activation=marker,
                payment=index if cost else None,
                casting=casting,
                trigger=self.trigger,
                output=output,
                targets=self.targets,
                single_target=self.single_target,
                target_player=self.target_player,
                response=e.response,
                mode=e.mode,
                relation=None if isinstance(e.relation, ResultReference) else e.relation,
                property_name=e.property,
                investigate=e.investigate,
                rule=e.rule,
                token_card=e.token_card,
                keyword_rule=keyword_rule,
                added_ability=e.added_ability,
                conditions=[*self.conditions, *e.conditions],
                requires=tuple(r for r in (self.requires, e.requires) if r),
                unqualified_target=uncertain
                or bool(unspecified and e.conditions and self.trigger and not self.trigger.guards),
                cost=cost,
                mana=e.mana,
                production=ManaProduction(symbol=e.symbol, spell_filter=e.spell_filter) if e.symbol else None,
                kind=kind,
                is_mana_ability=mana_ability,
                quantity=e.quantity,
                tapped=e.tapped,
            )
            if e.earthbend:
                branches.extend(earthbend.expand(branch))
            else:
                branches.append(branch)
        return branches


class Instruction(Action):
    """Archived wire representation, including the original local reference names."""


class RejectedGroup(_Input):
    """Cache-only evidence for the gap left by a dependent set of instructions."""

    positions: list[int] = Field(min_length=1, max_length=128)
    lines: list[int] = Field(min_length=1)
    reason: str = Field(min_length=1)


class AuthorResponse(_Input):
    """One intrinsic card response. Each numbered line is cited or accounted for."""

    instructions: list[Instruction] = Field(max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)


class Instructions(AuthorResponse):
    """The reader alone can attach diagnostics for quarantined groups."""

    rejected: list[RejectedGroup] = Field(default_factory=list, max_length=128)

    def numbered(self):
        """Keep the original branch and payment IDs even after cache replay."""
        if not self.rejected:
            return enumerate(self.instructions, 1)
        omitted = [i for group in self.rejected for i in group.positions]
        size = len(self.instructions) + len(omitted)
        positions = set(range(1, size + 1))
        if size > 128 or len(set(omitted)) != len(omitted) or not positions.issuperset(omitted):
            raise ValueError('Invalid rejected instruction positions')
        gaps = {line for group in self.rejected for line in group.lines}
        if not gaps.issubset(self.unsupported) or any(
            ins.line in gaps or any(e.line in gaps for e in ins.effects) for ins in self.instructions
        ):
            raise ValueError('Rejected instructions require distinct unsupported lines')
        return zip(sorted(positions.difference(omitted)), self.instructions, strict=True)

    def compile(
        self, lines: list[str] | None = None, *, source_name: str | None = None, require_responses: bool = True
    ) -> Extraction:
        return derive_events(
            list(self.numbered()), self.unsupported, self.ignored, lines, source_name, require_responses
        )


def derive_events(
    actions: list[tuple[int, Action]],
    unsupported: list[int],
    ignored: list[int],
    lines: list[str] | None,
    source_name: str | None,
    require_responses: bool,
    *,
    links: dict[str, tuple[str, ...]] | None = None,
    continuations: dict[int, frozenset[int]] | None = None,
    prices: dict[int, tuple[ability_contract.Cost | None, PaymentBindings | None]] | None = None,
) -> Extraction:
    """Apply the same printed rules to live routes and archived instructions.

    A typed route supplies verified object links directly. Only a replay
    needs to reconstruct dependencies from the archived output names.
    """
    # A keyword line cannot double as a handwritten effect or a mode on another header.
    keywords = {ins.line for _, ins in actions if ins.keyword or cycling_receipt(ins, lines)}
    if keywords:
        claims = Counter(ins.line for _, ins in actions)
        claims.update(e.line for _, ins in actions for e in ins.effects if e.line is not None)
        for line in keywords:
            if claims[line] == 1:
                continue
            cited = {
                ins.keyword.clause.casefold()
                for _, ins in actions
                if ins.line == line and ins.keyword and ins.keyword.clause
            }
            if len(cited) != claims[line]:
                raise ValueError('Duplicate instruction on a keyword line')
    omissions = {n for n in ignored if lines and 1 <= n <= len(lines) and missed_keyword(lines[n - 1])}
    if omissions.intersection(unsupported) or any(ins.line in omissions for _, ins in actions):
        raise ValueError('An ignored line cannot also be claimed')
    from pipeline.transforms.strategy.corpus_rules import printed_members

    if lines:
        for n in set(ignored) | keywords:
            if not 1 <= n <= len(lines):
                continue
            named = {ins.keyword.receipt for _, ins in actions if ins.line == n and ins.keyword}
            if printed_members(lines[n - 1]) - named:
                omissions.add(n)
    omissions.update(earthbend.omissions(actions, lines or [], ignored))
    scope = casting_scope(lines or [])
    # A separate trigger can survive a missing casting cost. It cannot
    # establish that the spell had no additional cost.
    omissions.update(set(scope.values()).intersection(ignored))
    casts = set()
    # Shared row references must not license an action divorced from its roll.
    row_headers = {row: h for h in range(1, len(lines or []) + 1) for row in roll_ranges(lines or [], h)}
    if links is None:
        links = resolve_sources(actions, row_headers.keys())
    activations = set()
    branches = []
    for index, ins in actions:
        ins.check_scope(lines or [], unsupported)
        if ins.line in row_headers or any(
            e.line and row_headers.get(e.line, ins.line) != ins.line for e in ins.effects
        ):
            raise ValueError('A result row must cite its roll header')
        if ins.kind in ('activated', 'loyalty') or (ins.kind is None and ins.cost and not ins.trigger):
            clause = ins.activation_source(lines or [])
            if clause != ins.source_clause:
                ins = ins.model_copy(update={'source_clause': clause})
            source = (ins.line, clause)
            if source in activations:
                raise ValueError('Keep every result of a single activation under one payment')
            activations.add(source)
        price, proof = (prices or {}).get(index, (None, None))
        expanded = ins.expand(
            index,
            lines,
            unsupported=unsupported,
            source_name=source_name,
            continuations=(continuations or {}).get(index, frozenset()),
            declared_price=price,
            bindings=proof,
        )
        refs = {ins.line, *(e.line for e in ins.effects if e.line)}
        if not expanded:
            omissions.update(refs)
            continue
        if ins.casting:
            if not lines or scope.get(ins.line) != ins.line or ins.line in casts:
                raise ValueError('Cite a single printed header for each cast')
            casts.add(ins.line)
            if any(scope.get(n) != ins.line for n in refs):
                raise ValueError('A casting cost cannot cross a face or another casting header')
            casting = expanded[0].casting
            assert casting
            casting.validate_source(lines, scope)
        elif scope:
            headers = {scope[n] for n in refs if n in scope}
            # Preserve independently authored results as evidence behind
            # an explicit gap. They cannot independently supply a payment.
            direct = not ins.trigger and ins.kind in (None, 'spell') and not ins.keyword
            if headers.intersection(refs) or (direct and headers and (ins.cost or not headers.issubset(unsupported))):
                raise ValueError('Keep the additional casting cost and spell effects in a single instruction')
        inherited: set[str] = set()
        for branch in expanded:
            if origins := links.get(branch.branch):
                # An intermediate result may itself be the trigger's object.
                same = all(origin in inherited for origin in origins)
                branch = bind_result(branch, origins, same, lines)
            if branch.relation == 'same':
                inherited.add(branch.branch)
            if require_responses and lines and branch.missing_response(lines):
                if branch.line not in unsupported:
                    raise ValueError('Keep the target restriction on the counter result')
                # Keep the partial citation and its payments for inspection.
                # The unqualified result cannot supply an unrestricted counter.
                branch = branch.model_copy(update={'unqualified_target': True})
            branches.append(branch)
    return Extraction(
        branches=branches,
        headers=[ins.line for _, ins in actions if any(e.line and e.line != ins.line for e in ins.effects)],
        unsupported=[*unsupported, *sorted(omissions.difference(unsupported))],
        ignored=[n for n in ignored if n not in omissions],
    )


def project(
    raw: Extraction | Instructions, lines: list[str], *, source_name: str | None = None, require_responses: bool = True
) -> Extraction:
    """Only expand typed source instructions. Legacy captures are already normalized."""
    if isinstance(raw, Extraction):
        return raw.with_modal_gaps(lines)
    return qualify(raw.compile(lines, source_name=source_name, require_responses=require_responses), lines)


def qualify(result: Extraction, lines: list[str]) -> Extraction:
    """Apply the same source qualifications at admission and offline replay."""
    if any(b.line > len(lines) for b in result.branches):
        raise ValueError('Instruction outside numbered source lines')
    result = check_coverage({'lines': lines}, result).with_modal_gaps(lines)
    # A missing sibling can change CR 605 eligibility in either direction.
    # Withhold the classification for the whole activation, including its costs.
    disputed = {
        b.payment
        for b in result.branches
        if b.kind == 'activated' and (b.line in result.unsupported or b.ability_line in result.unsupported)
    }
    branches = []
    for branch in result.branches:
        qualified = qualify_branch(branch, lines[branch.line - 1])
        if qualified.payment is not None and qualified.payment in disputed:
            qualified = qualified.model_copy(update={'is_mana_ability': None})
        branches.append(qualified)
    return result.model_copy(update={'branches': branches})


class CardRecord(_Input):
    """Cache the intrinsic extraction only. Each deck derives participation afresh."""

    oracle_id: str = Field(min_length=1)
    source_name: str | None = None
    source_type_line: str | None = None
    fingerprint: str
    extraction_version: int
    author_contract: str | None = None
    # A historical record cannot attest to guidance it never captured.
    author_prompt: str | None = Field(default=None, exclude_if=lambda value: value is None)
    model_id: str = Field(min_length=1)
    lines: list[str]
    packet: Instructions | Extraction | ability_contract.Extraction = Field(alias='extraction')

    @cached_property
    def raw(self) -> 'Instructions | Extraction | ResolvedCard':
        """Rebuild scoped evidence from the single source declaration on every store load."""
        if not isinstance(self.packet, ability_contract.Extraction):
            return self.packet
        from pipeline.transforms.strategy.ability_compiler import resolve_card

        if not self.source_name:
            raise ValueError('A typed ability must identify its source')
        return resolve_card(self.packet, self.lines, source_name=self.source_name)

    replayed_branches: bool = False

    @model_validator(mode='after')
    def check_keyword_provenance(self) -> Self:
        """Only compilation of the original keyword can attest to a rule-derived branch."""
        if isinstance(self.packet, Extraction) and any(
            b.keyword_rule
            or b.from_results
            or b.occurrence != 1
            or b.property_name
            or b.investigate
            or b.kind
            or b.casting
            or b.production
            or b.is_mana_ability is not None
            or b.action
            or b.source_clause
            or b.roll_range
            or b.incomplete_alternatives
            or b.activation
            or b.requires
            or b.unqualified_target
            or b.targets is not None
            or b.single_target is not None
            or b.target_player
            or b.response
            for b in self.packet.branches
        ):
            raise ValueError('Archived branches cannot supply keyword, casting, mana, prerequisite or targeting facts')
        return self

    @property
    def has_results(self) -> bool:
        from pipeline.transforms.strategy.graph_builder import direct_enabled

        if direct_enabled():
            return bool(self.direct_evidence()[0])
        return bool(self.extraction.branches)

    def direct_evidence(self, *, card: dict | None = None, position: int = 0, opposing: bool = False):
        """Build position-specific facts without caching deck context on the intrinsic record."""
        from pipeline.transforms.strategy.direct_graph import build_card

        if (
            not self.lines
            and isinstance(self.packet, Extraction)
            and not self.packet.branches
            and not self.packet.unsupported
            and not self.packet.ignored
            and not self.packet.headers
        ):
            return [], set()
        if not isinstance(self.packet, ability_contract.Extraction) or self.replayed_branches:
            raise ValueError('Direct graph construction requires a structured declaration')
        if not self.source_name:
            raise ValueError('A typed ability must identify its source')
        source = card or {
            'name': self.source_name,
            'oracle_id': self.oracle_id,
            'type_line': self.source_type_line,
        }
        return build_card(self.packet, self.lines, source, position, opposing=opposing)

    @cached_property
    def extraction(self) -> Extraction:
        """Derive the graph from one saved declaration, including on cold cache reads."""
        from pipeline.transforms.strategy.ability_compiler import ResolvedCard

        if isinstance(self.raw, ResolvedCard):
            return qualify(self.raw.compile(), self.lines)
        return project(
            self.raw, self.lines, source_name=self.source_name, require_responses=self.extraction_version >= 14
        )
