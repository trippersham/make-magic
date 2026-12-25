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
from pipeline.transforms.strategy.bindings import Guard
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
    mana_symbols,
)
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
        if out and out.event == 'ability-granted' and not (out.granted_keyword or self.mana):
            raise ValueError('Identify the granted keyword or activation')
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
    sacrifice_guards: list[Guard] = Field(default_factory=list, max_length=8)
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
        if self.kind in ('activated', 'loyalty') and (not self.cost or self.trigger):
            raise ValueError('An activation needs its payment and cannot be a trigger')
        if bool(self.cost and self.cost.loyalty is not None) != (self.kind == 'loyalty'):
            raise ValueError('A loyalty activation must identify its loyalty cost')
        if self.kind in ('triggered', 'delayed', 'upkeep-payment') and not (self.trigger or self.conditions):
            raise ValueError('Identify the trigger or its phase')
        if self.cost and self.cost.mana:
            mana_symbols(self.cost.mana)
        if self.cost and self.cost.sacrifice_token is not None:
            raise ValueError('Put sacrifice_token on the instruction, alongside cost')
        if self.casting and (self.kind != 'spell' or self.trigger):
            raise ValueError('An additional casting cost requires a spell without a trigger')
        if (self.single_target is not None or self.target_player) and (
            self.targets is not True or not self.kind or (self.kind == 'spell' and self.trigger)
        ):
            raise ValueError('Target details need a targeting spell or ability')
        for effect in self.effects:
            if (
                effect.output
                and effect.output.event == 'became-target'
                and (self.targets is False or (self.kind == 'spell' and self.trigger))
            ):
                raise ValueError('A permanent target needs a consistent targeting action')
            if self.casting:
                if (effect.line or 0) <= self.line and (effect.output or effect.rule or effect.response or effect.line):
                    raise ValueError('Cite the effect line after the casting cost')
                if bool(effect.mode) != (self.casting == 'spree'):
                    raise ValueError('Only Spree takes a mode on a priced cast')
            if bool(effect.mode_cost) != (self.casting == 'spree'):
                raise ValueError('Supply a mode cost for every Spree result and only for Spree')
        return self

    def activation_source(self, lines: list[str]) -> str | None:
        """Bind a granted activation only with evidence of its distinct printed price.

        Historical receipts can omit the quotation. Recover it only when a
        single quoted price fits and the enclosing activation cannot match.
        """
        if self.line > len(lines):
            return None
        text = lines[self.line - 1].rpartition(' | ')[2]
        outer, *parts = text.split('"')

        def priced(body: str) -> bool:
            price, colon, _ = body.partition(':')
            return bool(colon) and _price_corroborated(price, self.cost)

        candidates = [clause for clause in parts[::2] if priced(clause)]
        if self.source_clause:
            if self.source_clause not in candidates:
                raise ValueError('The quoted activation must support its own price')
            return self.source_clause
        if len(candidates) == 1 and not priced(outer):
            return candidates[0]
        return None

    def check_scope(self, lines: list[str], unsupported: list[int]) -> None:
        """A cited alternative may be missing while a separate trigger remains usable."""
        if not (self.missing_trigger or self.source_clause):
            return
        if self.line > len(lines):
            raise ValueError('Missing source for the ability')
        body = lines[self.line - 1].rpartition(' | ')[2]
        if self.source_clause and (self.kind != 'activated' or f'"{self.source_clause}"' not in body):
            raise ValueError('Cite the complete quoted ability')
        if self.missing_trigger:
            header, comma, command = body.partition(', ')
            # Only isolate an alternative in a modal trigger with no intervening
            # requirement. An unresolved payment or condition still blocks the list.
            if not (
                self.kind == 'triggered'
                and self.trigger
                and not self.cost
                and not self.source_clause
                and self.line in unsupported
                and comma
                and command.casefold().startswith('choose ')
                and header.startswith(('When ', 'Whenever '))
                and header.endswith(' or ' + self.missing_trigger)
                and all(
                    e.mode and e.line and e.line > self.line and e.line <= len(lines) and mode_line(lines[e.line - 1])
                    for e in self.effects
                )
            ):
                raise ValueError('A missing trigger must cite a separate alternative on a partial modal header')

    def _check_targets(self, lines: list[str]) -> None:
        """An affected participant or a quoted target cannot attest to the action's selection."""
        from pipeline.transforms.strategy.corpus_rules import _printed

        refs = {self.line, *(effect.line for effect in self.effects if effect.line)}
        if max(refs) > len(lines):
            raise ValueError('Target details need a numbered source')
        sources = [self.source_clause] if self.source_clause else [lines[n - 1] for n in refs]
        text = ' '.join(_printed(s).split('"')[0].casefold() for s in sources)
        if 'target' not in text and not any(e.earthbend for e in self.effects):
            raise ValueError('Target details need a printed selection')
        if self.target_player and not any(
            term in text for term in ('target player', 'any target', f'target {self.target_player}')
        ):
            raise ValueError('Cite the player target of this action')
        responds = any(e.response for e in self.effects)
        for effect in self.effects:
            if not effect.output or effect.response:
                continue
            if responds and effect.output.event == 'became-target':
                raise ValueError('The responder selects the stack object, not its target')

    def _check_response(self, effect: Effect, lines: list[str]) -> None:
        """Check the author's citation against its own command, outside reminders and grants."""
        from pipeline.transforms.strategy.corpus_rules import _printed

        response = effect.response
        assert response
        n = effect.line or self.line
        if max(n, self.line) > len(lines) or (self.source_clause and n != self.line):
            raise ValueError('A response needs its owning source line')
        header = _printed(self.source_clause or lines[self.line - 1])
        price, colon, command = header.partition(':')
        if self.kind == 'activated':
            if not colon or not _price_corroborated(price, self.cost):
                raise ValueError('Cite the full activation price of the response')
        elif colon or (self.cost and not self.casting):
            raise ValueError('A spell cannot borrow an activation or its cost')
        body = command.strip() if colon else header
        if n != self.line:
            body = _printed(lines[n - 1]).removeprefix('• ')
        if response.clause != body or '"' in body:
            raise ValueError('Cite the complete response command on its own line')

        # The citation can veto contradictory fields. Only the author supplies
        # the operation, stack kind, selection count and protected alternatives.
        selector = 'target ' + ('spell or ability' if response.kind == 'either' else response.kind)
        if response.operation == 'change':
            command = body.casefold().removeprefix('you may ').removesuffix('.')
            if response.single_only:
                selector += ' with a single target'
            if isinstance(response, RedirectToSource):
                if self.kind != 'activated' or command != f'change a target of {selector} to this creature':
                    raise ValueError('Cite the redirection and its specified replacement')
                return
            if not command.startswith(('change ', 'choose new targets ')) or not command.endswith(' ' + selector):
                raise ValueError('Cite an unrestricted choice of new legal targets')
        else:
            start, separator, protected = body.removesuffix('.').partition(' that targets ')
            if (
                not separator
                or start != f'Counter {selector}'
                or protected.startswith('only ')
                or response.protects_you != ('you' in protected.split(' or '))
                or (response.controlled is not None) != ('you control' in protected)
                or (response.controlled == '') != ('a permanent you control' in protected)
            ):
                raise ValueError('Cite the original action and its protected targets')

    def _check_requirements(self, lines: list[str]) -> None:
        """Verify literal evidence within its printed ability. Only the author selects the Event."""
        from pipeline.transforms.strategy.corpus_rules import _printed

        def body(line: int) -> str:
            if line > len(lines):
                raise ValueError('A prior Event needs a numbered source line')
            if self.source_clause:
                if line != self.line:
                    raise ValueError('A quoted requirement cannot cross lines')
                return _printed(self.source_clause).casefold()
            # An enclosing action cannot borrow a grant or its reminder text.
            return '"'.join(_printed(lines[line - 1]).split('"')[::2]).casefold()

        def cite(required: RequiredEvent, conditions: list[str], source: str) -> None:
            if required.window != 'this-turn':
                raise ValueError('Only the shared counter-use rule can supply a holder requirement')
            clause = required.clause.casefold().removesuffix('.')
            # A complete leading clause already carries the participant and filters.
            # Inside a sentence require the condition boundary to reject a clipped citation.
            before, found, after = source.partition(clause)
            if (
                not found
                or not clause.endswith(' this turn')
                or (before and 'if ' not in clause and not before.endswith('if '))
                or (after and after[0] not in ',.')
                or clause not in {c.casefold().removesuffix('.') for c in conditions}
            ):
                raise ValueError('Cite the printed prior Event condition at its own scope')

        header = body(self.line)
        schedule = header.partition(', ')[0].rpartition(' — ')[2]
        if schedule.startswith('at '):
            if self.trigger or schedule not in {c.casefold() for c in self.conditions}:
                raise ValueError('A prior Event cannot replace the printed schedule')
        elif not self.trigger and (self.kind == 'triggered' or schedule.startswith(('when ', 'whenever '))):
            raise ValueError('A prior Event cannot supply the trigger')
        if self.requires:
            cite(self.requires, self.conditions, header)
        for effect in self.effects:
            if not (self.requires or effect.requires):
                continue
            if not effect.earthbend and (not effect.output or effect.output.event == 'ability-activated'):
                raise ValueError('A prior Event must qualify an outcome')
            if effect.requires:
                cite(effect.requires, effect.conditions, body(effect.line or self.line))

    def payments(self, keyword_rule: str | None = None, *, bindings: PaymentBindings | None = None) -> list[Endpoint]:
        """CR 107.5, 118.3b, 701.9a and 701.21a. A cost can act on several objects."""
        cost = self.cost
        if (not cost or cost.sacrifice is None) and (self.sacrifice_token is not None or self.sacrifice_guards):
            raise ValueError('A payment restriction requires a selected sacrifice')
        if not cost:
            return []
        if cost.additional:
            return [additional_payment(self)]
        bindings = bindings or PaymentBindings()
        ports = []
        if cost.tap:
            ports.append(Endpoint(event='became-tapped', subject='self', actor='you', fragment=''))
        other = Guard(bind={'object': {'ne': '$source'}})
        if cost.tap_permanent is not None:
            guards = [other] if keyword_rule else []
            ports.append(
                Endpoint(event='became-tapped', subject='deck', actor='you', fragment=cost.tap_permanent, guards=guards)
            )
        if cost.exile_self_from_graveyard:
            ports.append(Endpoint(event='card-exiled', subject='self', actor='you', fragment='', origin='graveyard'))
        exiles: tuple[tuple[Literal['hand', 'graveyard'], str | None], ...] = (
            ('hand', cost.exile_from_hand),
            ('graveyard', cost.exile_from_graveyard),
        )
        for zone, fragment in exiles:
            if fragment is not None:
                ports.append(
                    Endpoint(
                        event='card-exiled', subject='deck', actor='you', fragment=fragment, origin=zone, guards=[other]
                    )
                )
        if cost.unattach is not None:
            ports.append(
                Endpoint(
                    event='equipment-unattached',
                    subject='deck',
                    actor='you',
                    fragment=cost.unattach,
                    origin='battlefield',
                )
            )
        if bindings.counter_on_self:
            ports.append(
                Endpoint(event='counter-removed', subject='self', actor='you', fragment='', origin='battlefield')
            )
        if cost.return_permanent is not None:
            ports.append(
                Endpoint(
                    event='permanent-returned',
                    subject='self' if bindings.returned == 'self' else 'deck',
                    actor='you',
                    fragment=cost.return_permanent,
                    origin='battlefield',
                    guards=[other] if keyword_rule or bindings.returned == 'other' else [],
                )
            )
        if cost.exile_self_from_hand:
            ports.append(Endpoint(event='card-exiled', subject='self', actor='you', fragment='', origin='hand'))
        if cost.discard:
            subject = 'self' if keyword_rule == 'cycling' else 'deck'
            ports.append(
                Endpoint(
                    event='discard',
                    subject=subject,
                    actor='you',
                    fragment='',
                    origin='hand',
                    guards=[other] if keyword_rule and subject == 'deck' else [],
                )
            )
        if cost.life:
            ports.append(Endpoint(event='life-loss-drain', subject='player', actor='you', fragment=''))
        if cost.sacrifice_self:
            ports.append(Endpoint(event='permanent-sacrificed', subject='self', actor='you', fragment=''))
        if cost.sacrifice is not None:
            guards = list(self.sacrifice_guards)
            if cost.sacrifice_self or keyword_rule:
                guards.append(Guard(bind={'object': {'ne': '$source'}}))
            ports.append(
                Endpoint(
                    event='permanent-sacrificed',
                    subject='deck',
                    actor='you',
                    fragment=cost.sacrifice,
                    token=self.sacrifice_token,
                    guards=guards,
                )
            )
        return ports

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
        for effect in self.effects:
            if not effect.line or effect.line == self.line:
                continue
            if effect.line in rows:
                if effect.mode or self.casting:
                    raise ValueError('A die result cannot be a mode or a separate cast')
            elif effect.mode and not self.casting and lines:
                if not self.line < effect.line <= len(lines) or any(
                    not mode_line(body) for body in lines[self.line : effect.line]
                ):
                    raise ValueError('A mode must cite a bullet belonging to this header')
            elif effect.line in continuations and not effect.mode and not self.casting:
                continue
            elif not (effect.mode or self.casting):
                raise ValueError('A separate line needs a named mode or an additional casting cost or a die result')
        # A complete line can also omit a counter or return payment. Check the
        # cited activation, never the result text or the author's conditions.
        bindings = None
        if lines and self.line <= len(lines) and not self.trigger:
            body = self.source_clause or lines[self.line - 1].rpartition(' | ')[2]
            price, colon, _ = body.partition('"')[0].partition(':')
            cited = any(part.startswith(('Remove ', 'Return ')) or ' and return ' in part for part in price.split(', '))
            if (colon and cited) or (self.cost and self.cost.return_permanent is not None):
                bindings = payment_bindings(price, self.cost, source_name=source_name)
                if self.kind != 'activated' or not colon or bindings is None:
                    return []
        branches = self._branches(index, None, skipped, rows, bindings=bindings)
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
    ) -> list[Branch]:
        """Attach the same ability and payment to every outcome, preserving alternatives."""
        from pipeline.transforms.strategy.ability_permissions import PermissionBranch, PermissionEffect

        prefix = f'instruction-{index}'
        payments = self.payments(keyword_rule, bindings=bindings)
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
                and any(g.bind.get('mana_ability') is True for g in self.trigger.guards)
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
            self.trigger
            and self.trigger.event == 'became-target'
            and not keyword_rule
            and not any('targeting_kind' in g.bind for g in self.trigger.guards)
        )
        uncertain = unspecified and bool(self.conditions)
        branches = [
            Branch(
                line=self.line,
                branch=f'{prefix}-pay-{i}',
                action=index,
                source_clause=self.source_clause,
                payment=index,
                trigger=self.trigger,
                output=port,
                quantity=bindings.return_count if bindings and port.event == 'permanent-returned' else None,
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
            named = {
                ins.keyword.clause.casefold()
                for _, ins in actions
                if ins.line == n and ins.keyword and ins.keyword.clause
            }
            if printed_members(lines[n - 1]) - named:
                omissions.add(n)
    omissions.update(earthbend.omissions(actions, lines or [], ignored))
    scope = casting_scope(lines or [])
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
        expanded = ins.expand(
            index,
            lines,
            unsupported=unsupported,
            source_name=source_name,
            continuations=(continuations or {}).get(index, frozenset()),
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
        return raw
    return qualify(raw.compile(lines, source_name=source_name, require_responses=require_responses), lines)


def qualify(result: Extraction, lines: list[str]) -> Extraction:
    """Apply the same source qualifications at admission and offline replay."""
    if any(b.line > len(lines) for b in result.branches):
        raise ValueError('Instruction outside numbered source lines')
    result = check_coverage({'lines': lines}, result)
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
    fingerprint: str
    extraction_version: int
    author_contract: str | None = None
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
        if isinstance(self.raw, Extraction) and any(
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
            for b in self.raw.branches
        ):
            raise ValueError('Archived branches cannot supply keyword, casting, mana, prerequisite or targeting facts')
        return self

    @property
    def has_results(self) -> bool:
        return bool(self.extraction.branches)

    @cached_property
    def extraction(self) -> Extraction:
        """Derive the graph from one saved declaration, including on cold cache reads."""
        from pipeline.transforms.strategy.ability_compiler import ResolvedCard

        if isinstance(self.raw, ResolvedCard):
            return qualify(self.raw.compile(), self.lines)
        return project(
            self.raw, self.lines, source_name=self.source_name, require_responses=self.extraction_version >= 14
        )
