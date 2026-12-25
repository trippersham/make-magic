"""Compile one typed card into source-checked production instructions.

The original card is the authority for roles, quantities and timing. The
projection adds only the joins that the shared reader and graph can enforce.
Keep a diagnostic for each unavailable result, even on a supported line.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_lowering import (
    DealerEndpoint,
    activation_guard,
    declined_payment,
    lower,
    requirements,
)
from pipeline.transforms.strategy.ability_resolution import (
    Scope,
    Supply,
    participant,
    qualified_trigger,
    route_scope,
    selector,
)
from pipeline.transforms.strategy.ability_selection import (
    independent_mode,
    selection_base,
    selection_branch,
    selection_slots,
    single_target,
)
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.branch_coverage import qualify_branch
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS
from pipeline.transforms.strategy.card_rules import Endpoint, Extraction, payment_bindings
from pipeline.transforms.strategy.casting_costs import CastingCost, casting_scope
from pipeline.transforms.strategy.contingent_payments import verify_link, verify_price
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.instruction_recovery import review
from pipeline.transforms.strategy.instructions import Effect, Instruction, Instructions
from pipeline.transforms.strategy.result_references import ResultReference, bind_result
from pipeline.transforms.strategy.result_table import mode_line, roll_ranges
from pipeline.transforms.strategy.token_rules import Mana, TokenSpec


class _TriggerGap(ValueError):
    """An unavailable alternative input. Shared requirements are checked separately."""


class Receipt(p.Closed):
    """Indices into the original card. A target is derived from a slot, never authored twice."""

    ability: int
    route: int
    effect: int | None = None
    slot: str | None = None
    creator: str | None = None
    on_payment: str | None = None
    trigger_checks: tuple[Guard, ...] = ()
    created_from: tuple[str, ...] = ()
    dealer_from: tuple[str, ...] = ()


class CompiledInstructions(Instructions):
    """Retain local diagnostics separately from the legacy whole-group rejection format."""

    declaration: ac.Extraction
    diagnostics: list[ac.Gap]
    partial_triggers: frozenset[int]
    evidence: dict[str, Receipt]
    source_lines: tuple[str, ...]
    source_name: str

    def cite(self, bound: Ability, action: int | None) -> Ability:
        """Recover the typed source of an admitted edge, including derived payments."""
        receipt = self.evidence.get(bound.branch)
        owner = receipt
        if owner is None and action is not None:
            owner = self.evidence.get(f'instruction-{action}-effect-1')
        if owner is None:  # Shared keyword expansion has its own rule citation.
            return bound
        return replace(
            bound,
            declaration=self.declaration.abilities[owner.ability],
            route_index=owner.route,
            result_index=receipt.effect if receipt else None,
            selection_id=receipt.slot if receipt else None,
        )

    def compile(
        self, lines: list[str] | None = None, *, source_name: str | None = None, require_responses: bool = True
    ) -> Extraction:
        if (lines is not None and tuple(lines) != self.source_lines) or source_name not in (None, self.source_name):
            raise ValueError('Recompile the typed declaration for the supplied source')
        lines = list(self.source_lines)
        raw = super().compile(lines, source_name=self.source_name, require_responses=True)
        branches = []
        # A contingent price splits the shared instructions, never the action.
        # Include the derived payment events, which have no individual receipt.
        owners = {
            index: self.evidence[f'instruction-{index}-effect-1'] for index, row in self.numbered() if not row.keyword
        }
        actions: dict[tuple[int, int], int] = {}
        for branch in raw.branches:
            receipt = self.evidence.get(branch.branch)
            if branch.action and (owner := owners.get(branch.action)):
                action = actions.setdefault((owner.ability, owner.route), branch.action)
                occurrence = self.declaration.abilities[owner.ability].occurrence
                branch = branch.model_copy(update={'action': action, 'occurrence': occurrence})
                if owner.on_payment:
                    # Only the derived payment Event occurs on acceptance.
                    if receipt:
                        branch = branch.model_copy(update={'payment': None, 'cost': None})
                    else:
                        branch = branch.model_copy(update={'conditions': [*branch.conditions, owner.on_payment]})
            if receipt:
                ability = self.declaration.abilities[receipt.ability]
                if (
                    isinstance(ability, ac.SpellAbility)
                    and ability.additional
                    and ability.additional.optional
                    and (receipt.effect is None or not ability.effects[receipt.effect].payment)
                ):
                    # The cast still has a price choice. Only the explicitly
                    # dependent result shares that payment's identity.
                    branch = branch.model_copy(update={'payment': None, 'cost': None})
                if receipt.trigger_checks:
                    if not branch.trigger:
                        raise ValueError('A local check needs the trigger participant')
                    trigger = Endpoint.model_validate(
                        {**branch.trigger.model_dump(), 'guards': [*branch.trigger.guards, *receipt.trigger_checks]}
                    )
                    branch = branch.model_copy(update={'trigger': trigger})
                if receipt.created_from:
                    branch = bind_result(branch, receipt.created_from, False, lines)
                if receipt.dealer_from and branch.output:
                    port = DealerEndpoint(**branch.output.model_dump(), dealer_from=receipt.dealer_from)
                    branch = branch.model_copy(update={'output': port})
                branch = branch.model_copy(update={'occurrence': ability.occurrence})
                branch = selection_branch(ability, branch)
                if receipt.ability in self.partial_triggers and branch.trigger:
                    branch = branch.model_copy(update={'incomplete_alternatives': True})
                if branch.mode and branch.ability_line == ability.line and independent_mode(ability, lines):
                    branch = branch.model_copy(update={'incomplete_alternatives': True})
                if isinstance(ability, ac.TriggeredAbility) and ability.source_clause:
                    # Instructions reserves source_clause for quoted activations.
                    # The independently checked schedule still owns its citation.
                    branch = branch.model_copy(update={'source_clause': ability.source_clause})
            branches.append(branch)
        return raw.model_copy(update={'branches': branches})


def _reason(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        return error.errors(include_url=False, include_input=False)[0]['msg']
    return str(error)


def _cost(row: ac.Payment | ac.ActivatedAbility) -> dict[str, Any]:
    cost = row.cost.as_cost()
    # The shared cost verifier represents one selected object with the
    # selector alone. Keep the explicit count in the typed declaration.
    if cost.sacrifice_count == 1:
        cost = cost.model_copy(update={'sacrifice_count': None})
    if cost.exile_count == 1:
        cost = cost.model_copy(update={'exile_count': None})
    guards = [g.as_guard() for g in row.sacrifice_guards]
    if cost.sacrifice_count == 2 and cost.sacrifice:
        # Both sacrifices must satisfy the selector with different objects.
        second = Guard(
            slot='second',
            fragment=cost.sacrifice,
            bind={'object': {'ne': '$second'}, 'second_controller': 'you'},
        )
        if second not in guards:
            guards.append(second)
    return {
        'cost': cost.model_copy(update={'sacrifice_token': None}),
        'sacrifice_token': cost.sacrifice_token,
        'sacrifice_guards': guards,
    }


def _custom(token: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
    if token.captures:
        raise ValueError('Token captures require an outer assignment')
    rows = []
    if token.abilities:
        child = ac.Extraction(abilities=token.abilities, keywords=[], tokens=[], unsupported=[], ignored=[])
        compiled = compile_abilities(child, token.lines, source_name=token.name or token.type_line)
        if compiled.diagnostics or any(
            r.created_from
            or r.trigger_checks
            or r.dealer_from
            or r.creator
            or r.on_payment
            or child.abilities[r.ability].occurrence != 1
            for r in compiled.evidence.values()
        ):
            raise ValueError('Incomplete or unrepresentable token action')
        rows = [row.model_dump(by_alias=True) for row in compiled.instructions]
    fields = {
        'token_type': token.type_line,
        'token_colors': token.colors,
        'token_power': token.power,
        'token_toughness': token.toughness,
    }
    return fields, TokenSpec(name=token.name, lines=token.lines, keywords=token.keywords, instructions=rows)


def _grant(row: ac.Ability, lines: list[str]) -> Mana:
    if (
        not isinstance(row, ac.ActivatedAbility)
        or row.targets
        or row.choices
        or row.payments
        or row.requires
        or row.conditions
        or row.sacrifice_guards
        or len(row.effects) != 1
    ):
        raise ValueError('Unsupported granted action')
    e = row.effects[0]
    if (
        not isinstance(e, ev.ManaResult)
        or not isinstance(e.subject, p.Ref)
        or e.subject.origin != 'self'
        or e.subject.via
        or e.subject.role
        or e.guards
        or e.after
        or e.check
        or e.conditions
        or e.requires
        or e.mode
        or e.payment
        or e.quantity not in (None, 1)
    ):
        raise ValueError('Unsupported granted result')
    activation = Instruction(
        line=row.line,
        kind='activated',
        source_clause=row.source_clause,
        effects=[
            Effect(output=Endpoint(event='mana-produced', subject='self', actor='you', fragment=''), symbol=e.symbol)
        ],
        **_cost(row),
    )
    if not activation.activation_source(lines):
        raise ValueError('Missing quoted grant price')
    return Mana.model_validate({'symbol': e.symbol, 'cost': row.cost.as_cost(), 'spell_filter': e.spell_filter or ''})


def _checks(value: ev.Outcome, ability: ac.Ability, base: dict) -> tuple[Guard, ...]:
    checks = []
    for test in value.check:
        ref = test.participant
        guard = test.guard.as_guard()
        if ref.origin == 'trigger' and not ref.via and ref.role in (None, 'subject') and guard.slot == 'object':
            checks.append(guard)
        elif (
            ref.origin == 'activation'
            and ref.role == 'sacrificed'
            and not ref.via
            and isinstance(ability, ac.ActivatedAbility)
            and guard.fragment
            and guard == Guard(fragment=guard.fragment)
            and 'sacrifice_filter' not in base
        ):
            base['sacrifice_filter'] = guard.fragment
        else:
            raise ValueError('Unsupported check on a separate participant')
    return tuple(checks)


def _modes(ability: ac.Ability, lines: list[str]) -> dict[str, ac.Mode]:
    choices = ability.choices
    if not choices:
        return {}
    modes = {m.id: m for m in choices.options}
    if (
        len(modes) != len(choices.options)
        or len({m.line for m in modes.values()}) != len(modes)
        or choices.minimum > choices.maximum
        or (not choices.repeatable and choices.maximum > len(modes))
    ):
        raise ValueError('Ambiguous mode identity or bounds')
    for m in modes.values():
        if not ability.line < m.line <= len(lines) or not (
            mode_line(lines[m.line - 1]) or lines[m.line - 1].rpartition(' | ')[2].startswith('+ ')
        ):
            raise ValueError('Unverified mode citation')
    return modes


def _schedule(a: ac.TriggeredAbility, text: str) -> str:
    """Corroborate the declared step against its own unquoted instruction."""
    printed = _printed(text).partition('"')[0].strip()
    clause = a.source_clause or printed
    if a.created_by:
        if not a.source_clause or not printed.endswith('. ' + clause):
            raise ValueError('A delayed trigger must cite the complete later instruction')
    elif clause != printed:
        raise ValueError('An embedded schedule needs its creating action')
    schedule, comma, _ = clause.partition(', ')
    schedule = schedule.rpartition(' — ')[2]
    steps = [t for t in a.triggers if isinstance(t, ac.Step)]
    if not comma or not schedule.casefold().startswith('at ') or len(steps) != len(a.triggers):
        raise ValueError('A scheduled action needs its printed schedule')
    timing = schedule.casefold()
    if 'next main phase' in timing:
        # Precombat and postcombat are alternatives for one future occurrence.
        if not a.created_by or len(steps) != 2 or {t.step for t in steps} != {'precombat-main', 'postcombat-main'}:
            raise ValueError('The next main phase needs both alternatives and a creator')
    else:
        labels = {
            'precombat-main': ('precombat main phase', 'first main phase'),
            'postcombat-main': ('postcombat main phase', 'second main phase'),
            'beginning-of-combat': ('beginning of combat',),
            'draw-step': ('draw step',),
            'end-step': ('end step',),
            'cleanup': ('cleanup step',),
        }
        if len(steps) != 1 or not any(label in timing for label in labels[steps[0].step]):
            raise ValueError('Declared step contradicts its schedule')
    players = {t.player for t in steps}
    if (
        len(players) != 1
        or ("opponent's " in timing and 'opponent' not in players)
        or ("each player's " in timing and 'either' not in players)
        or (' your ' in timing and "your opponent's " not in timing and 'you' not in players)
    ):
        raise ValueError('Inconsistent player on a scheduled action')
    return schedule


def _assignments(scope: Scope, values: list[tuple[int, ev.Effect]]) -> Iterator[tuple[int, ev.Effect, Scope]]:
    """Any target is a single slot. Its alternative roles share one action and price."""
    for i, e in values:
        if isinstance(e, ev.DamageResult) and not e.result_id and isinstance(e.recipient, p.Ref):
            key = e.recipient.origin
            if isinstance(key, str):
                options = scope.names.get(key, [])
                if len(options) > 1 and all(s.selection for s in options):
                    for choice in options:
                        yield i, e, replace(scope, names={**scope.names, key: [choice]})
                    continue
        yield i, e, scope


class _Compiler:
    """Keep provisional declarations private until their entire action passes source checks."""

    def __init__(self, doc: ac.Extraction, lines: list[str], name: str):
        self.doc = doc
        self.lines = lines
        self.name = name
        self.events = set(load_assets().events) | EXTRA_EVENTS
        self.gaps = list(doc.unsupported)
        self.partial_triggers: dict[int, set[ac.Gap]] = {}
        self.rows: list[Instruction] = []
        self.evidence: dict[str, Receipt] = {}
        self.exports: dict[str, list[Supply]] = {}
        self.custom: dict[str, tuple[dict, TokenSpec]] = {}
        self.grants: dict[str, Mana] = {}
        self.names: dict[str, str | None] = {}
        self.casts = casting_scope(lines)
        self.owners: dict[tuple[int, int], tuple[int, int]] = {}
        self.results = Counter(e.result_id for a in doc.abilities for e in a.effects if e.result_id)

    def gap(self, line: int, reason: str) -> None:
        gap = ac.Gap(line=line, reason=reason)
        if gap not in self.gaps:
            self.gaps.append(gap)

    def snapshot(self) -> CompiledInstructions:
        return CompiledInstructions(
            instructions=self.rows,
            unsupported=sorted({g.line for g in self.gaps}),
            ignored=[n for n in self.doc.ignored if not any(g.line == n for g in self.gaps)],
            diagnostics=self.gaps,
            # Only the unavailable trigger can be isolated. A second gap on
            # the same line can affect shared payments or a result.
            partial_triggers=frozenset(
                index
                for index, gaps in self.partial_triggers.items()
                if all(g in gaps for g in self.gaps if g.line == self.doc.abilities[index].line)
            ),
            declaration=self.doc,
            evidence=self.evidence,
            source_name=self.name,
            source_lines=tuple(self.lines),
        )

    def admit(self, row: Instruction, receipts: dict[str, Receipt]) -> None:
        self.rows.append(row)
        self.evidence.update(receipts)
        try:
            raw = self.snapshot()
            review(raw.compile(), self.lines, self.events)
        except ValueError:
            self.rows.pop()
            for key in receipts:
                self.evidence.pop(key)
            raise

    def creator(self, a: ac.TriggeredAbility) -> str:
        """A later step can depend on the earlier action without reusing its selected object."""
        ref = a.created_by
        if not ref or not isinstance(ref.origin, str) or ref.via or ref.role not in (None, 'action'):
            raise ValueError('Missing or ambiguous creator for a delayed trigger')
        raw, _ = review(self.snapshot().compile(), self.lines, self.events)
        keys = []
        for b in raw.supported_branches(self.lines, independent_effects=True):
            receipt = self.evidence.get(b.branch)
            if not receipt or receipt.effect is None or b.line != a.line or not b.output:
                continue
            source = self.doc.abilities[receipt.ability]
            if (
                isinstance(source, ac.SpellAbility)
                and source.id == ref.origin
                and source.line == a.line
                and not (b.cost or b.mode or b.conditions or b.requires or source.choices or source.additional)
            ):
                keys.append(b.branch)
        if len(keys) != 1:
            raise ValueError('No unique admitted spell result for this delayed trigger')
        return keys[0]

    def base(self, a: ac.Ability, entry: ac.Trigger | ac.Step | None, modes: dict[str, ac.Mode]) -> dict:
        base: dict[str, Any] = dict(
            line=a.line,
            kind=None if a.kind == 'static' else a.kind,
            moves_library=a.moves_library,
            source_clause=a.source_clause,
            **requirements(a),
        )
        try:
            base['trigger'] = qualified_trigger(entry, a)
        except ValueError as exc:
            raise _TriggerGap(_reason(exc)) from exc
        if base['trigger']:
            base['trigger'] = activation_guard(base['trigger'], base['conditions'], self.lines[a.line - 1])
        if isinstance(a, ac.ActivatedAbility):
            base.update(_cost(a))
            body = a.source_clause or self.lines[a.line - 1].rpartition(' | ')[2]
            price, colon, _ = body.partition(':')
            if a.cost.loyalty is not None:
                base['kind'] = 'loyalty'
            elif not colon or not payment_bindings(price, base['cost'], source_name=self.name):
                raise ValueError('Activation price does not match its source')
        if isinstance(a, ac.TriggeredAbility):
            if isinstance(entry, ac.Step):
                schedule = _schedule(a, self.lines[a.line - 1])
                if schedule not in base['conditions']:
                    base['conditions'].append(schedule)
                base['source_clause'] = None
                if a.created_by:
                    base['kind'] = 'delayed'
            elif a.created_by:
                raise ValueError('A reflexive trigger needs the exact creating result')
            base['missing_trigger'] = a.missing_trigger
        if isinstance(a, ac.SpellAbility):
            if a.additional:
                if self.casts.get(a.line) != a.additional.line:
                    raise ValueError('Additional payment outside this cast')
                base.update(
                    _cost(a.additional),
                    line=a.additional.line,
                    casting='optional' if a.additional.optional else 'additional',
                )
            elif a.line in self.casts:
                if self.casts[a.line] != a.line or not modes or not all(m.cost for m in modes.values()):
                    raise ValueError('Missing shared casting payment')
                base['casting'] = 'spree'
        if isinstance(a, ac.Selecting):
            base['targets'] = bool(a.targets) or any(
                isinstance(e, ev.KeywordEffect) and e.rule == 'earthbend' for e in a.effects
            )
            if a.targets:
                base['single_target'] = single_target(a.targets)
        return base

    def route(
        self,
        index: int,
        a: ac.Ability,
        route: int,
        entry: ac.Trigger | ac.Step | None,
        paid: ac.Payment | None,
        values: list[tuple[int, ev.Effect]],
    ) -> dict[str, list[Supply]]:
        modes = _modes(a, self.lines)
        base = self.base(a, entry, modes)
        creator = self.creator(a) if isinstance(a, ac.TriggeredAbility) and a.created_by else None
        if isinstance(a, ac.SpellAbility) and a.additional and a.additional.optional:
            try:
                CastingCost(kind='optional', line=a.additional.line, cost=base['cost']).validate_source(
                    self.lines, self.casts
                )
                if not any(e.payment == a.additional.id for _, e in values):
                    raise ValueError('No result cites the optional cost')
            except ValueError as error:
                self.gap(a.additional.line, _reason(error))
                # The shared verifier retains the unpriced evidence behind
                # the disputed header, withholding the disputed choice.
                values = [(i, e) for i, e in values if not e.payment]
                for key in ('cost', 'casting', 'sacrifice_token', 'sacrifice_guards'):
                    base.pop(key, None)
                base['line'] = a.line
        on_payment = declined_payment(a, self.lines[a.line - 1]) if a.payments and not paid else None
        if on_payment:
            base.update(_cost(a.payments[0]))
        elif isinstance(a, ac.TriggeredAbility) and len(a.effects) == 1:
            # A missing polarity cannot turn a conditional effect into a free one.
            printed = _printed(a.source_clause or self.lines[a.line - 1]).partition('"')[0].casefold()
            if ' unless you sacrifice ' in printed:
                raise ValueError('Unverified sacrifice alternative or decline condition')
        if paid:
            if any(c.casefold().startswith('unless you ') for _, value in values for c in value.conditions):
                raise ValueError('A declined payment cannot supply the paid outcome')
            if paid.line != a.line or base.get('cost') or base.get('casting'):
                raise ValueError('Cannot bind a second price to this action')
            base.update(_cost(paid))
            verify_price(a, paid, base['cost'], self.lines[a.line - 1], self.name)
        rolls = roll_ranges(self.lines, a.line)
        face = self.lines[a.line - 1].rpartition(' | ')[0]
        visible = {
            name: options
            for name, options in self.exports.items()
            if all(
                item.receipt
                and self.lines[self.doc.abilities[self.evidence[item.receipt].ability].line - 1].rpartition(' | ')[0]
                == face
                for item in options
            )
        }
        scope = route_scope(visible, a.kind, base['trigger'])
        if isinstance(entry, ac.Step):
            scope.put('trigger', [Supply('player', {'subject': 'player', 'actor': entry.player, 'fragment': ''})])
        receipts: dict[str, Receipt] = {}
        effects: list[Effect] = []
        exports: dict[str, list[Supply]] = {}
        number = len(self.rows) + 1

        local_names: dict[str, str | None] = {}

        def append(effect: Effect, receipt: Receipt) -> str:
            effects.append(effect)
            key = f'instruction-{number}-effect-{len(effects)}'
            receipts[key] = receipt.model_copy(update={'creator': creator, 'on_payment': on_payment})
            local_names[key] = effect.result_id
            return key

        def citation(n: int, mode: str | None) -> dict:
            if not 1 <= n <= len(self.lines):
                raise ValueError('Missing effect citation')
            option = modes.get(mode) if mode else None
            if (mode and (not option or option.line != n)) or (not mode and any(m.line == n for m in modes.values())):
                raise ValueError('Wrong mode or citation')
            if rolls and n not in rolls:
                raise ValueError('Effect outside the roll table')
            return {
                'line': n if n != base['line'] else None,
                'mode': mode,
                'mode_cost': option.cost.as_cost() if option and option.cost else None,
            }

        if isinstance(a, ac.Selecting):
            derived = [
                e.participant.origin
                for _, e in values
                if isinstance(e, ev.KeywordEffect) and e.rule == 'earthbend' and isinstance(e.participant, p.Ref)
            ]

            # The instruction spans all modes. A local target count belongs
            # only to its own effect, which may itself be unavailable.
            if a.targets and all(slot.mode for slot in a.targets):
                base['single_target'] = None
            for slot in a.targets:
                if slot.minimum > slot.maximum or (slot.mode and slot.mode not in modes):
                    raise ValueError('Invalid selection count or mode')
                options = slot.options if isinstance(slot, p.Alternatives) else [slot]
                n = modes[slot.mode].line if slot.mode else a.line
                supplies = []
                for supply in selection_slots(
                    slot, [participant(o, trigger=base['trigger']) for o in options], scope, n, self.gap
                ):
                    key = None
                    if slot.id in derived:
                        if len(options) != 1 or slot.maximum != 1 or slot.minimum != 1 or slot.mode:
                            raise ValueError('Earthbend requires one unambiguous land selection')
                    elif supply.kind == 'object' and supply.fields['origin'] in (None, 'battlefield'):
                        spec = Effect(
                            output=selector(supply), result_id=f's{number}_{len(effects)}', **citation(n, slot.mode)
                        )
                        key = append(spec, Receipt(ability=index, route=route, slot=slot.id))
                    elif supply.kind == 'player' and not slot.mode:
                        base['target_player'] = supply.fields['actor']
                    supplies.append(replace(supply, receipt=key, selection=True, mode=slot.mode))
                scope.put(slot.id, supplies)

        for ordinal, value, assignment in _assignments(scope, values):
            n = value.line or a.line
            try:
                if value.result_id and (self.results[value.result_id] > 1 or value.result_id in scope.names):
                    raise ValueError('Duplicate result name')
                assignment.mode = value.mode
                assignment.row = n if n in rolls else None
                extras = {**citation(n, value.mode), **requirements(value)}
                checks = _checks(value, a, extras)
                if checks and not base['trigger']:
                    raise ValueError('No trigger for local restriction')
                if isinstance(entry, ac.Step) and isinstance(value, ev.ManaResult) and value.symbol:
                    command = _printed(a.source_clause or self.lines[a.line - 1]).partition('"')[0].partition(', ')[2]
                    if len(value.symbol) == 1 and '{' + value.symbol + '}' not in command:
                        raise ValueError('Mana symbol absent from the scheduled command')
                if (
                    isinstance(value, ev.MissingResult)
                    and paid
                    and paid.cost.mana
                    and not paid.cost.as_cost().model_dump(exclude={'mana'}, exclude_defaults=True)
                    and base['trigger']
                    and len(values) == 1
                    and not (
                        value.mode or value.guards or value.after or value.result_id or value.check or value.requires
                    )
                ):
                    # A supported trigger and price remain observable without
                    # manufacturing any outcome for the unavailable instruction.
                    self.gap(n, value.unavailable)
                    effect, links = Effect(output=None, **extras), ()
                else:
                    effect, links = lower(
                        value, assignment, extras, self.custom, self.grants, text=self.lines[n - 1], kind=a.kind
                    )
                output = effect.output
                dealer = output.dealer_from if isinstance(output, DealerEndpoint) else ()
                updates: dict[str, Any] = {}
                if dealer and output:
                    updates['output'] = Endpoint.model_validate(output.model_dump(exclude={'dealer_from'}))
                if value.result_id and output and output.subject in ('self', 'deck'):
                    updates['result_id'] = f'r{number}_{len(effects)}'
                if links:
                    names = [local_names.get(key, self.names.get(key)) for key in links]
                    if all(names):
                        updates['relation'] = ResultReference.model_validate({'from': names})
                        links = ()
                    elif not output or output.token is not True:
                        raise ValueError('No named object receipt for the selected supplier')
                if updates:
                    effect = Effect.model_validate({**effect.model_dump(by_alias=True), **updates})
                if not effect.earthbend and not base.get('casting') and not base.get('missing_trigger'):
                    trial = Instruction(effects=[effect], **selection_base(a, value.mode, base))
                    for branch in trial.expand(number, self.lines, source_name=self.name):
                        qualify_branch(branch, self.lines[branch.line - 1])
                        if branch.missing_response(self.lines):
                            raise ValueError('Counter omits its targeting restriction')
                owner, source_ordinal = self.owners.get((index, ordinal), (index, ordinal))
                key = append(
                    effect,
                    Receipt(
                        ability=owner,
                        route=route,
                        effect=source_ordinal,
                        trigger_checks=checks,
                        created_from=links,
                        dealer_from=dealer,
                    ),
                )
                if value.result_id and output:
                    role = 'found' if isinstance(value, ev.SearchResult) and value.found else 'subject'
                    if isinstance(value, (ev.DamageResult, ev.AttachmentResult)):
                        role = 'recipient'
                    kind = 'player' if output.subject == 'player' else 'object'
                    fields = output.model_dump(include={'actor', 'subject', 'origin', 'destination'})
                    if isinstance(value, ev.SearchResult) and value.found:
                        fields['destination'] = value.found.destination
                    supply = Supply(kind, fields, role, value.mode, scope.row, key, output.event)
                    scope.put(value.result_id, [supply])
                    if not value.mode and not scope.row:
                        exports[value.result_id] = [supply]
            except ValueError as error:
                self.gap(n if n <= len(self.lines) else a.line, f'Effect {ordinal + 1}: {_reason(error)}')
        if effects:
            row = Instruction(effects=effects, **base)
            self.admit(row, receipts)
            self.names.update(local_names)
        return exports

    def _admit_spell(self, index: int, a: ac.SpellAbility, values: list[tuple[int, ev.Effect]]) -> None:
        try:
            self.exports.update(self.route(index, a, 0, None, None, values))
        except ValueError as error:
            self.gap(a.line, _reason(error))

    def _actions(self) -> Iterator[tuple[int, ac.Ability]]:
        """One printed additional cost can govern several spell paragraphs.

        Combine only compatible declarations. Preserve each effect's original
        coordinates so its evidence cannot migrate to the header paragraph.
        """
        shared: dict[int, list[tuple[int, ac.SpellAbility]]] = {}
        for i, a in enumerate(self.doc.abilities):
            if isinstance(a, ac.SpellAbility) and a.line in self.casts:
                shared.setdefault(self.casts[a.line], []).append((i, a))
        for i, a in enumerate(self.doc.abilities):
            group = shared.get(self.casts.get(a.line, 0), []) if isinstance(a, ac.SpellAbility) else []
            if len(group) < 2:
                yield i, a
                continue
            if group[0][0] != i:
                continue
            prices = [row.additional for _, row in group if row.additional]
            if (
                len(prices) != 1
                or prices[0].optional
                or any(
                    row.choices
                    or row.payments
                    or row.targets
                    or row.requires
                    or row.source_clause
                    or row.moves_library != a.moves_library
                    for _, row in group
                )
            ):
                for _, row in group:
                    self.gap(row.line, 'No unique compatible payment for the spell paragraphs')
                continue
            effects = []
            for owner, row in group:
                for j, e in enumerate(row.effects):
                    self.owners[i, len(effects)] = (owner, j)
                    effects.append(
                        e.model_copy(
                            update={'line': e.line or row.line, 'conditions': [*row.conditions, *e.conditions]}
                        )
                    )
            yield i, group[0][1].model_copy(update={'effects': effects, 'conditions': [], 'additional': prices[0]})

    def run(self) -> CompiledInstructions:
        identities = Counter((a.line, a.source_clause, a.occurrence) for a in self.doc.abilities)
        token_names = Counter(t.definition for t in self.doc.tokens)
        for t in self.doc.tokens:
            if token_names[t.definition] == 1:
                try:
                    self.custom[t.definition] = _custom(t.token)
                except ValueError:
                    # The using result will report a missing token on its maker's line.
                    continue
        granted = {
            e.granted_ability
            for a in self.doc.abilities
            for e in a.effects
            if isinstance(e, ev.GrantResult) and e.granted_ability
        }
        ids = Counter(a.id for a in self.doc.abilities if a.id)
        for a in self.doc.abilities:
            if a.id and a.id in granted and ids[a.id] == 1:
                try:
                    self.grants[a.id] = _grant(a, self.lines)
                except ValueError as error:
                    self.gap(a.line, _reason(error))
        for index, a in self._actions():
            # One action cannot span two faces, even if each paragraph
            # could otherwise be admitted independently.
            face = self.lines[a.line - 1].rpartition(' | ')[0]
            # The roll parser has already verified each row's face and range.
            # Rows use the same delimiter as face names.
            rows = roll_ranges(self.lines, a.line)
            citations = [e.line for e in a.effects if e.line and e.line not in rows]
            if any(
                n <= len(self.lines)
                and (
                    self.lines[n - 1].rpartition(' | ')[0] != face
                    or '//' in self.lines[min(a.line, n) - 1 : max(a.line, n)]
                )
                for n in citations
            ):
                self.gap(a.line, 'One ability cannot cite results on different faces')
                continue
            if a.id and ids[a.id] > 1:
                self.gap(a.line, 'Duplicate ability identifier')
                continue
            if a.id in granted:
                continue
            if identities[a.line, a.source_clause, a.occurrence] != 1:
                self.gap(a.line, 'Ambiguous ability citation')
                continue
            routes: list[ac.Trigger | ac.Step | None] = (
                list(a.triggers)
                if isinstance(a, ac.TriggeredAbility)
                else [a.modifies if isinstance(a, ac.StaticAbility) else None]
            )
            if isinstance(routes[0], ac.Step):
                # _schedule validates the full set, including either next main phase.
                routes = routes[:1]
            exported: dict[str, list[Supply]] = {}
            groups: dict[str | None, list[tuple[int, ev.Effect]]] = {}
            cast = a.additional if isinstance(a, ac.SpellAbility) else None
            used = {e.payment for e in a.effects}
            if any(payment.id not in used for payment in a.payments):
                try:
                    if not declined_payment(a, self.lines[a.line - 1]):
                        self.gap(a.line, 'Unlinked contingent payment')
                except ValueError as error:
                    self.gap(a.line, _reason(error))
                    continue
            for i, e in enumerate(a.effects):
                n = e.line or a.line
                if n <= len(self.lines):
                    try:
                        verify_link(a, i, self.lines[n - 1])
                    except ValueError as error:
                        self.gap(n, _reason(error))
                        continue
                label = e.payment
                if cast and label == cast.id:
                    if any(payment.id == label for payment in a.payments):
                        self.gap(a.line, 'Ambiguous casting payment')
                        continue
                    label = None
                groups.setdefault(label, []).append((i, e))
            # A plain multi-paragraph spell can have independent results
            # without an additional price, roll, header or selection.
            if (
                isinstance(a, ac.SpellAbility)
                and not a.additional
                and not a.targets
                and not a.choices
                and not a.payments
                and not a.requires
                and not a.source_clause
                and not roll_ranges(self.lines, a.line)
            ):
                local = []
                for i, e in groups.get(None, []):
                    n = e.line or a.line
                    if n == a.line:
                        local.append((i, e))
                        continue
                    if not a.line < n <= len(self.lines) or n in self.casts or mode_line(self.lines[n - 1]):
                        self.gap(a.line, 'Invalid continuation line')
                        continue
                    if local:
                        self._admit_spell(index, a, local)
                        local = []
                    self._admit_spell(index, a.model_copy(update={'line': n}), [(i, e)])
                if local:
                    self._admit_spell(index, a, local)
                groups.pop(None, None)
            for route, entry in enumerate(routes):
                for label, values in groups.items():
                    try:
                        options = [pmt for pmt in a.payments if pmt.id == label]
                        if label and len(options) != 1:
                            raise ValueError('Missing or ambiguous payment')
                        new = self.route(index, a, route, entry, options[0] if options else None, values)
                        for name, supplies in new.items():
                            exported.setdefault(name, []).extend(supplies)
                    except _TriggerGap as error:
                        gap = ac.Gap(line=a.line, reason=_reason(error))
                        if len(routes) > 1 and gap not in self.doc.unsupported:
                            self.partial_triggers.setdefault(index, set()).add(gap)
                        self.gap(a.line, gap.reason)
                    except ValueError as error:
                        self.gap(a.line, _reason(error))
            self.exports.update(exported)
        for keyword in self.doc.keywords:
            try:
                use = keyword.declaration()
                if use.name == 'cumulative-upkeep' and use.clause:
                    # A separately cited fee must be the entire printed price.
                    # The shared keyword rule still verifies and expands the full line.
                    printed = _printed(self.lines[keyword.line - 1])
                    if printed.partition('—')[2] == use.clause:
                        use = use.model_copy(update={'clause': printed})
                self.admit(Instruction(line=keyword.line, keyword=use), {})
            except ValueError as error:
                self.gap(keyword.line, _reason(error))
        checked, _ = review(self.snapshot().compile(), self.lines, self.events)
        # The shared search endpoint denotes a selection in the library. The
        # declared move must survive separately, on this exact found card.
        entered = {
            key for b in checked.branches if b.output and b.output.is_battlefield_entry for key in b.from_results
        }
        for branch in checked.branches:
            if not branch.output or branch.output.event != 'search-library' or branch.branch in entered:
                continue
            receipt = self.evidence.get(branch.branch)
            if receipt and receipt.effect is not None:
                search = self.doc.abilities[receipt.ability].effects[receipt.effect]
                if isinstance(search, ev.SearchResult) and search.found and search.found.destination == 'battlefield':
                    self.gap(branch.line, 'Missing battlefield entry for the found card')
        for n in checked.unsupported:
            if not any(g.line == n for g in self.gaps):
                self.gap(n, 'Uncovered or disputed source line')
        return self.snapshot()


def compile_abilities(extraction: ac.Extraction, lines: list[str], *, source_name: str) -> CompiledInstructions:
    """Compile a structurally valid response against its exact numbered face lines."""
    cited = {a.line for a in [*extraction.abilities, *extraction.keywords, *extraction.unsupported]}
    ignored = set(extraction.ignored)
    if any(n > len(lines) for n in cited | ignored) or len(ignored) != len(extraction.ignored) or cited & ignored:
        raise ValueError('Invalid or conflicting numbered source lines')
    return _Compiler(extraction, lines, source_name).run()
