"""Bind a typed declaration directly to final, position-specific graph evidence.

Participant assignments are shared with the archived projection. A route publishes
its edges together, so a missing payment cannot leave behind a free outcome.
Only intrinsic source evidence belongs in the persistent card store.
"""

from dataclasses import dataclass, replace

from pipeline.transforms.strategy import (
    ability_contract as ac,
)
from pipeline.transforms.strategy import (
    ability_events as ev,
)
from pipeline.transforms.strategy import (
    card_rules,
    corpus_rules,
    earthbend,
)
from pipeline.transforms.strategy.ability_compiler import (
    Receipt,
    Routes,
    continuation_lines,
    simple_mana,
    target_relative,
    validate_citations,
)
from pipeline.transforms.strategy.ability_lowering import _commands
from pipeline.transforms.strategy.ability_permissions import PermissionEffect
from pipeline.transforms.strategy.ability_proof import (
    check_scope,
    payment_events,
    payment_quantity,
    qualify_participants,
    selected_payment,
    validate_effects,
)
from pipeline.transforms.strategy.ability_selection import independent_mode, selection_base
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.branch_coverage import qualify_branch, review_edges
from pipeline.transforms.strategy.card_rules import Endpoint, PaymentBindings, VerifiedPrice
from pipeline.transforms.strategy.casting_costs import (
    CastingCost,
    ModeCost,
    casting_scope,
    mana_symbols,
    symbolic_payment,
)
from pipeline.transforms.strategy.compiler_diagnostics import Diagnostic, describe, unresolved_guards
from pipeline.transforms.strategy.event_evidence import Ability, ActionId, PaidCast
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.keyword_rules import KeywordUse, missed_keyword, property_regulation
from pipeline.transforms.strategy.library_evidence import qualify_library
from pipeline.transforms.strategy.mana_rules import ADDS_MANA, IDENTITY, ManaProduction, classify
from pipeline.transforms.strategy.result_references import bind_result
from pipeline.transforms.strategy.result_table import roll_ranges
from pipeline.transforms.strategy.targeting import relative
from pipeline.transforms.strategy.token_rules import Cost, Mana, TokenSpec


def _known_permanent(edge: Ability, card: dict) -> bool:
    """Only fill in the origin when this particular holder or input establishes it."""
    port = edge.trigger
    if edge.relation == 'same' and port:
        return port.tapped_for_mana or (
            edge.output is not None
            and edge.output.event == 'permanent-returned'
            and port.origin in (None, 'battlefield')
            and port.event in ('creature-becomes-blocked', 'creature-attacks', 'became-tapped', 'untap')
        )
    return bool(
        not port
        and not edge.source_clause
        and edge.output
        and edge.output.subject == 'self'
        and edge.output.event == 'permanent-returned'
        and not edge.spends_holder
        and edge.kind in ('activated', 'triggered')
        and card_rules.returns_holder(_commands(edge.evidence, edge.kind), card)
    )


def _price(
    base: dict,
    effects: list[Effect],
    lines: list[str],
    keyword: str | None,
    bindings: PaymentBindings | None,
    price: ac.Cost | None,
    declaration: ac.Ability | None,
    receipts: dict[str, Receipt] | None,
):
    """Project the verified activation or check the complete set of casting modes."""
    cost: Cost | None = base.get('cost')
    header = base['line']
    if cost and cost.mana:
        mana_symbols(cost.mana)
    if cost and cost.additional and base.get('sacrifice_token') is None and not base.get('sacrifice_guards'):
        ports = [symbolic_payment(cost, base.get('casting'), effects, base.get('targets'), declaration, receipts)]
    else:
        ports = payment_events(
            cost,
            keyword,
            bindings=bindings,
            sacrifice_token=base.get('sacrifice_token'),
            sacrifice_guards=base.get('sacrifice_guards', ()),
            order=price.payment_order() if price else None,
        )
    if cost and base.get('sacrifice_token') is not None:
        cost = cost.model_copy(update={'sacrifice_token': base['sacrifice_token']})
    casting = None
    if kind := base.get('casting'):
        scope = casting_scope(lines)
        if any(not e.line or e.line <= header or scope.get(e.line) != header for e in effects):
            raise ValueError('Result outside this casting payment')
        modes = tuple(
            dict.fromkeys(
                ModeCost(mode=e.mode, line=e.line, cost=e.mode_cost)
                for e in effects
                if e.mode and e.line and e.mode_cost
            )
        )
        casting = CastingCost(kind=kind, line=header, cost=cost, modes=modes)
        guards = tuple(base.get('sacrifice_guards', ()))
        conditions = tuple(base.get('conditions', ()))
        if base.get('_verified_cast') != (casting, lines[header - 1], guards, conditions):
            casting.validate_source(lines, scope, sacrifice_guards=guards, conditions=conditions)
    return cost, casting, ports


def _mana(base: dict, effects: list[Effect]) -> bool | None:
    trigger = base.get('trigger')
    event = trigger.event if trigger else None
    produces = any(e.output and e.output.event in ADDS_MANA for e in effects)
    if produces and event == 'spell-on-stack':
        raise ValueError('A selected spell cannot supply a mana trigger')
    return classify(
        base.get('kind'),
        produces=produces,
        targets=base.get('targets'),
        moves_library=base.get('moves_library'),
        trigger_event=event,
        from_mana_activation=bool(
            trigger
            and event == 'ability-activated'
            and any(g.requirements.get('mana_ability') is True for g in trigger.guards)
        ),
    )


def _emit(
    base: dict,
    effects: list[Effect],
    lines: list[str],
    card: dict,
    position: int,
    number: int,
    *,
    keyword: str | None = None,
    occurrence: int = 1,
    declaration: ac.Ability | None = None,
    receipts: dict[str, Receipt] | None = None,
    price: ac.Cost | None = None,
    bindings: PaymentBindings | None = None,
) -> list[Ability]:
    """Materialize payment and result Events on the same holder and source identity."""
    if not effects:
        raise ValueError('No verified result')
    line = base['line']
    kind = base.get('kind')
    trigger = base.get('trigger')
    cost, casting, ports = _price(base, effects, lines, keyword, bindings, price, declaration, receipts)
    prefix = f'instruction-{number}'
    rows = roll_ranges(lines, line)
    conditions = tuple(base.get('conditions', ()))
    required = (base['requires'],) if base.get('requires') else ()
    # Typed triggers put restrictions on the Event. A citation cannot narrow its action kind.
    unspecified = bool(
        declaration is None
        and trigger
        and trigger.event == 'became-target'
        and not keyword
        and not any('targeting_kind' in g.requirements for g in trigger.guards)
    )
    shared = Ability(
        card['name'],
        position,
        line,
        prefix,
        lines[line - 1],
        card.get('oracle_id'),
        trigger=trigger,
        conditions=conditions,
        cost=cost,
        payment_id=(position, number) if cost else None,
        action_id=(position, number),
        keyword_rule=keyword,
        kind=kind,
        occurrence=occurrence,
        is_mana_ability=_mana(base, effects),
        source_clause=base.get('source_clause'),
        casting=casting,
        base_mana=card.get('mana_cost') if casting else None,
        requires=required,
        unqualified_target=unspecified and bool(conditions),
    )
    only_payment = ports and not trigger and effects == [Effect(output=None, conditions=effects[0].conditions)]
    pay_conditions = conditions + (tuple(effects[0].conditions) if only_payment else ())
    if cost and cost.additional:
        pay_conditions += (cost.additional.condition,)
    edges = [
        replace(
            shared,
            branch=f'{prefix}-pay-{i}',
            output=selected_payment(port, bindings),
            payment_evidence=bindings,
            payment_component=i,
            conditions=pay_conditions,
            quantity=payment_quantity(price, i, port, bindings, cost),
        )
        for i, port in enumerate(ports, 1)
    ]
    if only_payment:
        return edges
    for i, e in enumerate(effects, 1):
        local = selection_base(declaration, e.mode, base) if declaration else base
        n = e.line or line
        payment = e.mode_cost or cost
        if e.sacrifice_filter:
            if not payment or payment.sacrifice is None:
                raise ValueError('A conditional result needs a sacrifice')
            fragment = f'({payment.sacrifice}) ({e.sacrifice_filter})' if payment.sacrifice else e.sacrifice_filter
            payment = Cost.model_validate({**payment.model_dump(), 'sacrifice': fragment})
        if e.symbol == 'produced-type' and (not trigger or trigger.event != 'mana-produced'):
            raise ValueError('A dependent mana type needs the original mana Event')
        marker = (
            e.output
            if (
                not keyword
                and kind in ('activated', 'loyalty')
                and e.output
                and e.output.event == 'ability-activated'
                and e.output.subject == 'self'
            )
            else None
        )
        edge = replace(
            shared,
            line=n,
            evidence=lines[n - 1],
            branch=f'{prefix}-effect-{i}',
            ability_line=line if n != line and (e.mode or casting or rows) else None,
            roll_range=rows.get(n),
            activation=marker,
            output=earthbend.selector() if e.earthbend else None if marker else e.output,
            payment_id=(position, number) if payment else None,
            cost=payment,
            conditions=(*conditions, *e.conditions),
            # CR 115.1b. All enchant clauses constrain one Aura spell target.
            # Static selections do not themselves target.
            targets=True
            if e.property == 'enchant'
            else False
            if isinstance(declaration, ac.StaticAbility)
            else local.get('targets'),
            single_target=True if e.property == 'enchant' else local.get('single_target'),
            target_player=local.get('target_player'),
            response=e.response,
            mode=e.mode,
            relation=e.relation if isinstance(e.relation, str) else None,
            property_name=e.property,
            investigate=e.investigate,
            rule=e.rule,
            token_card=e.token_card,
            permission=e.permission if isinstance(e, PermissionEffect) else None,
            added_ability=e.added_ability,
            requires=(*required, e.requires) if e.requires else required,
            unqualified_target=shared.unqualified_target
            or bool(unspecified and e.conditions and trigger and not trigger.guards),
            mana=e.mana,
            production=ManaProduction(symbol=e.symbol, spell_filter=e.spell_filter) if e.symbol else None,
            quantity=e.quantity,
            tapped=e.tapped,
        )
        edges.extend(earthbend.expand(edge) if e.earthbend else [edge])
    return edges


def _delayed_result(edge: Ability, creator: Ability) -> Ability:
    """Keep the originating price and citation while separating the later stack action."""
    return replace(
        edge,
        kind='delayed',
        action_id=(edge.key, 1),
        is_mana_ability=False,
        created_by=creator.key,
        after=(creator.branch,),
    )


def rule_edges(
    row: dict,
    lines: list[str],
    card: dict,
    position: int,
    number: int,
    *,
    keyword: str | None = None,
    occurrence: int = 1,
) -> list[Ability]:
    """Shared, source-verified rule templates provide literal ports and prices."""
    base = dict(row)
    base.pop('_verified_cast', None)
    effects = [Effect.model_validate(e) for e in base.pop('effects')]
    if base.get('cost'):
        base['cost'] = Cost.model_validate(base['cost'])
    if base.get('trigger'):
        base['trigger'] = Endpoint.model_validate(base['trigger'])
    # Carry the same participant evidence as an authored price. Only the
    # keyword definition supplies restrictions specific to that mechanic.
    bindings = None
    cost = base.get('cost')
    if CANONICAL and keyword and cost:
        if keyword in ('crew', 'station'):
            bindings = PaymentBindings(tap_count='any' if keyword == 'crew' else cost.tap_count)
        elif cost.exile_count:
            bindings = PaymentBindings()
        elif cost.return_count and keyword == 'web-slinging':
            bindings = PaymentBindings(returned='other', return_count=cost.return_count)
    edges = _emit(
        base, effects, lines, card, position, number, keyword=keyword, occurrence=occurrence, bindings=bindings
    )
    if keyword == 'bargain':
        from pipeline.transforms.strategy import bargain_rules

        edges = bargain_rules.qualify(edges, card.get('mana_cost'))
    elif keyword == 'prowess':
        edges = [
            replace(edge, restrictions=result.restrictions) if (result := edge.printed_result) else edge
            for edge in edges
        ]
    elif keyword in ('ninjutsu', 'commander-ninjutsu'):
        from pipeline.transforms.strategy import ninjutsu

        edges = ninjutsu.qualify(edges)
    for edge in edges:
        card_rules.validate_edge(edge, lines)
    from pipeline.transforms.strategy.casting_payments import CONTRIBUTIONS

    if CANONICAL and keyword == 'unearth':
        # CR 702.84a. Only the return creates the delayed exile. The
        # activation and immediate haste still belong to the original action.
        entries = [edge for edge in edges if edge.output and edge.output.is_battlefield_entry]
        if len(entries) == 1:
            return [
                _delayed_result(edge, entries[0])
                if edge.output and edge.output.event == 'card-exiled' and edge.output.origin == 'battlefield'
                else edge
                for edge in edges
            ]
    if keyword in CONTRIBUTIONS:
        # CR 702.51b, 702.66b. Each contributes to the existing spell's
        # locked price. Neither method supplies a separate cast.
        return [edge for edge in edges if edge.payment_component is not None]
    return edges


class _Graph(Routes):
    """Resolve references against admitted graph edges, scoped to one printed card."""

    independent_prerequisites = True

    def __init__(
        self, doc: ac.Extraction, lines: list[str], card: dict, position: int, token_definition: bool, opposing: bool
    ):
        if CANONICAL:
            from pipeline.transforms.strategy.provision_values import project_values

            doc = doc.model_copy(update={'abilities': [project_values(a) for a in doc.abilities]})
        super().__init__(doc, lines, card['name'], token_definition=token_definition)
        self.card = card
        self.position = position
        self.opposing = opposing
        self.edges: list[Ability] = []
        self.actions: dict[tuple[int, int], int] = {}
        self.mana_checks: dict[ActionId, tuple[dict, list[Effect]]] = {}
        self.verified_offer: ac.StaticAbility | None = None
        self.headers: set[int] = set()
        self.commands: dict[int, list[Endpoint | None]] = {}
        self.keywords: dict[int, set[str]] = {}
        self.rolls = {row: header for header in range(1, len(lines) + 1) for row in roll_ranges(lines, header)}

    def route(self, index, a, route, entry, paid, values):
        """Bind each replacement component while retaining independent sibling results."""
        from pipeline.transforms.strategy.ability_events import LocalReplacement, ReplacementResult
        from pipeline.transforms.strategy.replacement_rules import (
            copied_event,
            copy_receipts,
            displaces_result,
            independent_siblings,
            modifier_edge,
            qualify_local,
            self_copy,
        )

        if isinstance(a, ac.TriggeredAbility) and any(isinstance(e, ev.TokenResult) for _, e in values):
            from pipeline.transforms.strategy.death_copy import bind_copy, verify_copy

            if rule := verify_copy(a, self.lines[a.line - 1], self.tokens):
                if values != list(enumerate(a.effects)):
                    raise ValueError('A death copy must keep both results on the same route')
                start = len(self.edges)
                exports = super().route(index, a, route, entry, paid, values[:1])
                if len(self.edges) > start:
                    self.edges[start] = bind_copy(self.edges[start], rule)
                return exports

        replacements = [(i, e) for i, e in values if isinstance(e, ReplacementResult)]
        if not replacements:
            return super().route(index, a, route, entry, paid, values)
        copies = [(i, e) for i, e in values if isinstance(e, ev.TokenResult) and e.rule == 'copy']
        receipts = copy_receipts(values, copies, self.lines[a.line - 1]) if copies else {}
        ordinary: list[tuple[int, ev.Effect]] = [
            (i, e)
            for i, e in values
            if not isinstance(e, ReplacementResult) and (i, e) not in copies and i not in receipts.values()
        ]
        start = len(self.edges)
        exported = None
        try:
            if ordinary:
                exported = super().route(index, a, route, entry, paid, ordinary)
                pending = self.edges[start:]
                for ordinal, value in copies:
                    claims = [
                        r.replace
                        for _, r in replacements
                        if isinstance(r.replace, LocalReplacement) and r.replace.outcome == value.result_id
                    ]
                    if len(claims) != 1 or not displaces_result(claims[0]):
                        raise ValueError('A self-copy needs one local replacement relationship')
                    candidates = [
                        e
                        for e in pending
                        if e.printed_result and e.printed_result.result_id == claims[0].pending.origin
                    ]
                    if len(candidates) != 1:
                        raise ValueError('A self-copy needs its unique pending token result')
                    pending.append(
                        self_copy(
                            candidates[0], value, ordinal, self.card, self.lines[a.line - 1], linked=ordinal in receipts
                        )
                    )
                for ordinal, value in replacements:
                    if not isinstance(value.replace, LocalReplacement):
                        raise ValueError('A modifier cannot share ordinary production')
                    line = value.line or a.line
                    if line != a.line and line not in continuation_lines(
                        a.line, a.kind, bool(paid or a.source_clause), {line}, self.lines
                    ):
                        raise ValueError('Replacement cannot cross an independent ability')
                    pending = qualify_local(pending, value, ordinal, self.lines[line - 1])
                for creation in tuple(pending):
                    if creation.result_index in receipts:
                        pending.append(copied_event(creation, receipts[creation.result_index]))
                self.edges[start:] = pending
                return exported
            if paid or len(replacements) != 1:
                raise ValueError('An external modifier needs one independent declaration')
            ordinal, value = replacements[0]
            trigger = None
            if not isinstance(a, ac.StaticAbility):
                if a != self.doc.abilities[index] or len(a.effects) != 1:
                    raise ValueError('A temporary modifier needs its own action')
                base, _ = self.base(a, entry, {})
                trigger = base['trigger']
            self.edges.append(
                modifier_edge(
                    a, value, ordinal, self.card, self.position, self.number + 1, self.lines[a.line - 1], trigger
                )
            )
            self.number += 1
            return {}
        except ValueError as error:
            if exported is not None:
                original = self.edges[start:]
                kept = independent_siblings(original, [value for _, value in replacements])
                self.edges[start:] = kept
                retained = {edge.branch for edge in kept}
                for edge in original:
                    if edge.branch not in retained:
                        self.evidence.pop(edge.branch, None)
                self.gap(a.line, str(error), pointer=f'/abilities/{index}/effects', error=error, code='replacement')
                return {
                    name: supplies
                    for name, options in exported.items()
                    if (supplies := [s for s in options if s.receipt in retained])
                }
            del self.edges[start:]
            raise

    def independent_price(self, action: ac.Ability) -> bool:
        """Retain a standalone tap or self-sacrifice even if its outcomes are unavailable.

        A printed activation with a shared condition, choice, target or second
        payment needs a complete route. Unavailable die rows cannot change
        the price on their header, but the activation remains incomplete.
        """
        if not isinstance(action, ac.ActivatedAbility) or (
            action.source_clause
            or action.choices
            or action.targets
            or action.conditions
            or action.requires
            or action.payments
            or action.sacrifice_guards
        ):
            return False
        cost = action.cost.as_cost()
        if not (cost.tap or cost.sacrifice_self) or cost != Cost(
            mana=cost.mana, tap=cost.tap, sacrifice_self=cost.sacrifice_self
        ):
            return False
        rows = roll_ranges(self.lines, action.line)
        # Missing result evidence can also hide a prerequisite to activation.
        # Veto these headers even when the declaration omitted the restriction.
        source = ' '.join(self.lines[i - 1].casefold() for i in (action.line, *rows))
        if any(
            word in source for word in ('target', 'activate only', 'activate this ability only', 'activate it only')
        ):
            return False
        return bool(action.effects) and all(
            not (e.after or e.requires or e.mode or e.payment or e.check)
            and (e.line or action.line) in {action.line, *rows}
            and (isinstance(e, ev.MissingResult) or bool(rows))
            for e in action.effects
        )

    def base(self, a, entry, modes):
        from pipeline.transforms.strategy.provision_exile import holder_trigger
        from pipeline.transforms.strategy.trigger_links import activation_continuation

        clause = None
        if isinstance(a, ac.TriggeredAbility) and isinstance(entry, ac.Trigger):
            clause = activation_continuation(a, entry, self.lines[a.line - 1])
            if clause and not a.source_clause:
                a = a.model_copy(update={'source_clause': clause})
        base, bindings = super().base(a, entry, modes)
        if clause:
            # The shared verifier reserves source_clause for quoted abilities.
            # Keep the reflexive span for participant checks on the emitted edge.
            base['_reflexive_clause'] = clause
        if (
            CANONICAL
            and isinstance(a, ac.TriggeredAbility)
            and isinstance(entry, ac.Trigger)
            and (unit := self._mana_creator(a, entry, base['trigger']))
        ):
            base.update(_mana_creator=unit.branch, kind='delayed', source_clause=None)
        if holder := holder_trigger(a, self.edges, self.lines):
            base['_command_holder'] = holder
        return base, bindings

    def _actions(self):
        from pipeline.transforms.strategy.chapter_grants import chapter_order
        from pipeline.transforms.strategy.mana_rules import land_symbols

        symbols = land_symbols(self.card) if CANONICAL else ()
        for index, action in chapter_order(super()._actions(), self.grants):
            if symbols and self._mana_reminder(action, symbols):
                # The type line supplies these activations once, after face selection.
                self.empty_lines.add(action.line)
                continue
            yield index, action

    def _mana_reminder(self, action: ac.Ability, symbols: tuple[str, ...]) -> bool:
        """Accept a redundant citation only when the entire declaration is intrinsic."""
        if (
            not isinstance(action, ac.ActivatedAbility)
            or action.id
            or action.source_clause
            or action.occurrence != 1
            or action.cost.as_cost() != Cost(tap=True)
            or sum(a.line == action.line for a in self.declarations.values()) != 1
            or len(action.effects) != len(symbols)
        ):
            return False
        body = self.lines[action.line - 1].rpartition(' | ')[2]
        if not (body.startswith('({T}: Add ') and body.endswith('.)') and not corpus_rules._printed(body)):
            return False
        declared = []
        for result in action.effects:
            mana = simple_mana(action, result)
            if (
                not mana
                or mana.line not in (None, action.line)
                or mana.conditions
                or mana.optional
                or mana.result_id
                or mana.spell_filter
                or mana.quantity != 1
            ):
                return False
            declared.append(mana.symbol)
        return sorted(declared) == sorted(symbols)

    def grant_definition(self, a: ac.Ability) -> Mana | ac.StaticAbility | ac.ActivatedAbility:
        from pipeline.transforms.strategy.chapter_grants import chapter_line, validate

        if isinstance(a, ac.ActivatedAbility) and chapter_line(self.lines[a.line - 1]):
            validate(a, self.doc, self.lines, self.card)
            return a
        return super().grant_definition(a)

    def prepare(self, a: ac.Ability) -> ac.Ability:
        from pipeline.transforms.strategy import direct_cost
        from pipeline.transforms.strategy.chapter_grants import chapter_line
        from pipeline.transforms.strategy.direct_participants import participants

        if (
            isinstance(a, ac.ActivatedAbility)
            and chapter_line(self.lines[a.line - 1])
            and (not a.id or self.grants.get(a.id) is not a)
        ):
            raise ValueError('A chapter activation requires its grant')
        self.verified_offer = direct_cost.validate(a, self.lines[a.line - 1])
        return self.verified_offer or participants(a, self.lines[a.line - 1])

    def check_price(
        self, a: ac.Ability, paid: ac.Payment, cost: Cost, guards: tuple[Guard, ...]
    ) -> VerifiedPrice | None:
        # Only the exact offer that supplied this selector owns its verified price.
        if a is not self.verified_offer:
            return super().check_price(a, paid, cost, guards)

    def custom(self, token: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
        from pipeline.transforms.strategy.direct_tokens import custom

        return custom(token)

    def creator(self, a: ac.TriggeredAbility, line: int) -> str:
        ref = a.created_by
        if not ref or not isinstance(ref.origin, str) or ref.via or ref.role not in (None, 'action'):
            raise ValueError('Missing creator for a delayed trigger')
        if (
            len(a.triggers) == 1
            and isinstance(entry := a.triggers[0], ac.Trigger)
            and entry.match.event == 'damage-prevented'
        ):
            from pipeline.transforms.strategy.damage_rules import prevention_creator

            return prevention_creator(self.edges, line, ref.origin, entry)
        from pipeline.transforms.strategy.entrant_copy import departure_creator

        if creator := departure_creator(a, self.edges, self.lines[a.line - 1]):
            return creator
        candidates = [
            b.branch
            for b in self.edges
            if b.line == line
            and b.output
            and b.result_index is not None
            and isinstance(b.declaration, ac.SpellAbility)
            and b.declaration.id == ref.origin
            and b.declaration.line == line
            and not (
                b.cost or b.mode or b.conditions or b.requires or b.declaration.choices or b.declaration.additional
            )
        ]
        if len(candidates) != 1:
            raise ValueError('No unique admitted spell result for this delayed trigger')
        return candidates[0]

    def keyword_use(self, citation: ac.Keyword) -> KeywordUse:
        from pipeline.transforms.strategy.ability_restrictions import station_band
        from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS

        if (
            CANONICAL
            and citation.keyword.name == 'crew'
            and not citation.conditions
            and len(citation.requires) == 1
            and isinstance(citation.requires[0], ev.ActivationLimit)
        ):
            return citation.printed_use()
        if (
            isinstance(citation.keyword, ac.PrintedKeyword)
            and citation.keyword.clause.casefold() in _NEIGHBORS
            and station_band(self.lines, citation.line)
        ):
            return citation.printed_use()

        # A flat record can retain the face divider even when the card view
        # contains just one type line. Never promote a conditional property
        # to an unconditional characteristic of the printed source.
        if (
            not isinstance(citation.keyword, ac.PrintedKeyword)
            or citation.keyword.clause.casefold() not in _NEIGHBORS
            or self.lines.count('//') != 1
            or not 0 < self.lines.index('//') < citation.line - 1
            or (not citation.conditions and '//' not in self.name)
        ):
            return super().keyword_use(citation)
        if citation.requires or citation.conditions != ['Back face up']:
            raise ValueError('Unverified face restriction on a keyword')
        return citation.printed_use()

    def keyword(self, citation: ac.Keyword, use: KeywordUse) -> None:
        line = citation.line
        cited = self.keywords.setdefault(line, set())
        clause = use.receipt
        if clause in cited or any(e.line == line and not e.keyword_rule for e in self.edges):
            raise ValueError('Duplicate or conflicting keyword citation')
        if use.name == 'companion':
            from pipeline.transforms.strategy.companion_rules import property_edge

            edge = property_edge(citation, self.lines, self.card, self.position, self.number + 1)
            self.edges.append(edge)
            cited.add(clause)
            if edge.starting_deck is None:
                self.gap(line, 'Companion needs a starting-deck condition', code='keyword')
            return
        if use.clause:
            rows = corpus_rules.resolve(use.name, use.clause, line, self.lines[line - 1])
        else:
            limit = next((r for r in citation.requires if isinstance(r, ev.ActivationLimit)), None)
            rows = [(1, use.resolve(line, self.lines, limit=limit))]
        edges = []
        for ordinal, (occurrence, row) in enumerate(rows):
            if row['line'] != line or row.get('keyword'):
                raise ValueError('Invalid keyword expansion')
            edges.extend(
                rule_edges(
                    {**row, 'source_clause': use.clause},
                    self.lines,
                    self.card,
                    self.position,
                    self.number + 1 + 128 * ordinal,
                    keyword=use.name,
                    occurrence=occurrence,
                )
            )
        from pipeline.transforms.strategy.ability_restrictions import station_property

        if CANONICAL and isinstance(citation.keyword, ac.NumberedKeyword) and use.name == 'crew':
            edges = [
                replace(
                    edge,
                    printed_number=citation.keyword,
                    restrictions=citation.restrictions,
                    occurrence=citation.occurrence,
                )
                for edge in edges
            ]
        if band := station_property(citation, self.lines):
            if len(edges) != 1 or edges[0].property_name != use.name:
                raise ValueError('A banded keyword needs a standalone property')
            # A conditional ability is a grant on this holder. Never publish
            # unconditional properties such as hexproof to other consumers.
            grant = Endpoint(
                event='ability-granted', subject='self', actor='you', fragment='', granted_keyword=use.name
            )
            edge = replace(
                edges[0],
                property_name=None,
                output=grant,
                restrictions=(band,),
                conditions=tuple(citation.conditions),
                occurrence=citation.occurrence,
            )
            card_rules.validate_edge(edge, self.lines)
            self.edges.append(edge)
            cited.add(clause)
            return
        # Only an admitted standalone property can supply rules for this occurrence.
        from pipeline.transforms.strategy.ability_provisions import admit

        for edge in tuple(edges):
            if not edge.property_name or not (
                ability := property_regulation(citation, edge.property_name, edge.occurrence)
            ):
                continue
            for index in range(len(ability.effects)):
                admit(ability, index, self.lines, {})
                edges.append(
                    replace(
                        edge,
                        branch=f'{edge.branch}-regulate-{index + 1}',
                        property_name=None,
                        declaration=ability,
                        result_index=index,
                    )
                )
        if use.name == 'cleave':
            from pipeline.transforms.strategy import cleave_rules

            bracketed = cleave_rules.qualify(edges[0], self.edges, self.lines) if len(edges) == 1 else ()
            if bracketed:
                edges = [replace(edges[0], bracketed=bracketed)]
                self.edges = cleave_rules.bind_success(edges[0], self.edges)
            else:
                edges = [replace(edges[0], cost=None, payment_id=None)]
                self.gap(line, 'Cleave needs every bracket linked to its result', code='keyword')
        if citation.conditions:
            if len(edges) != 1 or edges[0].property_name != use.name:
                raise ValueError('A face property needs one standalone keyword')
            edges[0] = replace(edges[0], conditions=tuple(citation.conditions), occurrence=citation.occurrence)
        self.edges.extend(edges)
        cited.add(clause)

    def check(self, base: dict, effect: Effect, number: int) -> None:
        n = effect.line or base['line']
        if base['line'] in self.rolls or self.rolls.get(n, base['line']) != base['line']:
            raise ValueError('A roll outcome needs its own header')
        if (
            n != base['line']
            and not (effect.mode or base.get('casting') or n in self.rolls)
            and n not in continuation_lines(base['line'], base.get('kind'), bool(base.get('cost')), {n}, self.lines)
        ):
            raise ValueError('Separate ability cannot supply this effect')
        if effect.property and not (effect.conditions and corpus_rules.replacement(self.lines[n - 1], effect.property)):
            raise ValueError('Unverified damage replacement')
        if effect.investigate and not corpus_rules.investigate_command(self.lines[n - 1]):
            raise ValueError('Missing printed Investigate command')
        if effect.token_card:
            effect.token_card.validate_source(self.lines[n - 1], unsupported=False)
        validate_effects(base, [effect], self.lines, source_card=self.card)

    def commit(
        self, base: dict, effects: list[Effect], receipts: dict[str, Receipt], bindings: PaymentBindings | None
    ) -> None:
        from pipeline.transforms.strategy import ability_proof

        line = base['line']
        kind = base.get('kind')
        cost = base.get('cost')
        refs = {e.line for e in effects if e.line}
        ability_proof.validate_payment(
            line,
            kind,
            cost,
            base.get('casting'),
            base.get('trigger'),
            base.get('conditions', ()),
            base.get('targets'),
            base.get('single_target'),
            base.get('target_player'),
            effects,
        )
        ability_proof.validate_citations(
            line,
            effects,
            self.lines,
            base.get('casting'),
            roll_ranges(self.lines, line),
            continuation_lines(line, kind, bool(cost or base.get('casting')), refs, self.lines),
        )
        if (
            not base.get('casting')
            and not base.get('trigger')
            and kind in (None, 'spell')
            and self.casts.keys() & {line, *refs}
        ):
            raise ValueError('Missing casting payment')
        owner = next(iter(receipts.values()))
        source = self.doc.abilities[owner.ability]
        if base.get('_reflexive_clause'):
            # Check the branches returned by resolve_trigger, including the
            # price on each result. An unrelated paid action cannot substitute.
            paid = {
                edge.branch
                for edge in self.edges
                if edge.line == line
                and isinstance(edge.declaration, ac.ActivatedAbility)
                and edge.declaration.line == line
                and not edge.declaration.source_clause
                and edge.cost
                and edge.payment_id
            }
            if not owner.trigger_from or not paid.issuperset(owner.trigger_from):
                raise ValueError('The linked result must belong to a paid activation on this line')
        number = self.number + 1
        key = (owner.ability, owner.route)
        action = self.actions.get(key, number)
        check_scope(
            base['line'],
            'static' if source.id and isinstance(self.grants.get(source.id), ac.StaticAbility) else base.get('kind'),
            base.get('source_clause'),
            base.get('missing_trigger'),
            base.get('trigger'),
            base.get('cost'),
            effects,
            self.lines,
            [g.line for g in self.gaps],
        )
        validate_effects(base, effects, self.lines, source_card=self.card)
        commands = (
            set()
            if base.get('source_clause')
            else earthbend.check_command(line, effects, base.get('trigger'), self.lines, self.commands)
        )
        if any(e.earthbend for e in effects):
            earthbend.validate_effects(
                base['line'],
                base.get('kind'),
                base.get('cost'),
                effects,
                self.lines,
                source_clause=base.get('source_clause'),
                trigger=base.get('trigger'),
                conditions=base.get('conditions', ()),
            )
        if base.get('kind') in ('activated', 'loyalty') and any(
            b.line == base['line']
            and b.source_clause == base.get('source_clause')
            and b.kind in ('activated', 'loyalty')
            for b in self.edges
        ):
            raise ValueError('An activation must share its payment')
        edges = _emit(
            base,
            effects,
            self.lines,
            self.card,
            self.position,
            number,
            declaration=source,
            receipts=receipts,
            bindings=bindings,
            price=owner.price,
        )
        pending = []
        inherited = set()
        for edge in edges:
            receipt = receipts.get(edge.branch)
            origin = receipt or owner
            ability = self.doc.abilities[origin.ability]
            edge = replace(
                edge,
                declaration=ability,
                route_index=origin.route,
                trigger_from=origin.trigger_from,
                occurrence=ability.occurrence,
                action_id=(self.position, action),
                source_clause=ability.source_clause or base.get('_reflexive_clause') or edge.source_clause,
            )
            if owner.on_payment:
                if receipt:
                    edge = replace(edge, cost=None, payment_id=None)
                else:
                    edge = replace(edge, conditions=(*edge.conditions, owner.on_payment))
            if receipt:
                if (
                    isinstance(ability, ac.SpellAbility)
                    and ability.additional
                    and ability.additional.optional
                    and (receipt.effect is None or not ability.effects[receipt.effect].payment)
                ):
                    edge = replace(edge, cost=None, payment_id=None)
                if receipt.trigger_checks:
                    assert edge.trigger
                    trigger = Endpoint.model_validate(
                        {**edge.trigger.model_dump(), 'guards': [*edge.trigger.guards, *receipt.trigger_checks]}
                    )
                    edge = replace(edge, trigger=trigger)
                if (
                    edge.output
                    and edge.output.event in ('permanent-returned', 'permanent-destroyed')
                    and not edge.output.origin
                    and _known_permanent(edge, self.card)
                ):
                    destination = 'hand' if edge.output.event == 'permanent-returned' else edge.output.destination
                    edge = replace(
                        edge,
                        output=edge.output.model_copy(update={'origin': 'battlefield', 'destination': destination}),
                    )
                if links := receipt.created_from:
                    edge = bind_result(edge, links, all(k in inherited for k in links), self.lines)
                if edge.relation == 'same':
                    inherited.add(edge.branch)
                edge = replace(
                    edge,
                    result_index=receipt.effect,
                    unresolved_actor=receipt.needs_player_assignment(ability),
                    after=(*receipt.after, receipt.creator)
                    if base.get('_aura_departure') and receipt.creator
                    else receipt.after,
                    after_filters=receipt.after_filters,
                    choice_from=receipt.choice_from,
                    selection_id=receipt.slot,
                    player_link=receipt.player_link,
                    from_results=receipt.player_link.selectors if receipt.player_link else edge.from_results,
                )
            if edge.optional and edge.printed_result and edge.kind != 'delayed':
                from pipeline.transforms.strategy.contingent_payments import offer_conditions

                edge = replace(edge, conditions=offer_conditions(edge.printed_result, edge.evidence, edge.conditions))
            if ability.id and isinstance(self.grants.get(ability.id), ac.StaticAbility):
                from pipeline.transforms.strategy.provision_copies import grant_origin

                grant = grant_origin(ability, self.edges)
                edge = replace(edge, granted_by=grant.key, after=(*edge.after, grant.branch))
            if isinstance(ability, ac.ActivatedAbility) and ability.id and self.grants.get(ability.id) is ability:
                from pipeline.transforms.strategy.chapter_grants import chapter_origin

                grant = chapter_origin(ability, self.edges)
                edge = replace(edge, granted_by=grant.key, after=(*edge.after, grant.branch))
            if origin.creator:
                grant = next((e for e in self.edges if e.branch == origin.creator), None)
                if (
                    grant
                    and edge.kind == 'delayed'
                    and edge.output
                    and edge.output.event in ('card-exiled', 'permanent-sacrificed')
                ):
                    from pipeline.transforms.strategy.entrant_copy import bind_departure

                    edge = bind_departure(edge, grant)
                if grant and grant.production and edge.trigger and base.get('_mana_creator'):
                    # A copy-target choice already depends on the successful copy.
                    edge = replace(
                        edge,
                        trigger=PaidCast.model_validate(edge.trigger.model_dump()),
                        created_by=grant.key if edge.output else None,
                    )
                if grant and edge.trigger and edge.trigger.event == 'damage-prevented':
                    edge = replace(edge, prevention_from=grant.occurrence)
                if grant and edge.kind == 'delayed' and edge.trigger and edge.trigger.event == 'upkeep-begins':
                    from pipeline.transforms.strategy.delayed_draws import bind_upkeep

                    edge = bind_upkeep(edge, grant)
                if grant and isinstance(grant.printed_result, ev.RuleResult):
                    from pipeline.transforms.strategy.provision_exile import Emblem

                    if isinstance(grant.printed_result.rule, Emblem):
                        edge = replace(edge, command_source=grant.key, after=(*edge.after, grant.branch))
            card_rules.validate_edge(edge, self.lines)
            pending.append(qualify_branch(edge, edge.evidence))
        card_rules.validate_sources(
            pending, self.lines, self.events, {line}, set(self.doc.ignored), {g.line for g in self.gaps}
        )
        if any(e.line != base['line'] for e in pending):
            self.headers.add(base['line'])
        for n in commands:
            self.commands.setdefault(n, []).append(base.get('trigger'))
        if (
            CANONICAL
            and kind == 'activated'
            and any(e.output and e.output.event in ADDS_MANA and e.is_mana_ability is not False for e in pending)
        ):
            # Keep the whole instruction's targeting and production facts, including other modes.
            self.mana_checks[self.position, action] = base, effects
        self.actions[key] = action
        self.edges.extend(pending)

    def _mana_creator(self, action: ac.TriggeredAbility, entry: ac.Trigger, port: Endpoint) -> Ability | None:
        """Bind the activation to the unit whose use the cast must prove.

        Allocation of that exact unit entails a positive payment. A guard
        on the total mana spent is neither required nor sufficient.
        """
        creator = action.created_by
        if (
            not creator
            or creator.role not in (None, 'action')
            or creator.via
            or len(action.triggers) != 1
            or entry.same_as
            or port.event != 'spell-cast'
            or port.subject != 'any'
            or not action.source_clause
        ):
            return None
        units = [
            e
            for e in self.edges
            if e.line == action.line
            and e.production
            and e.declaration
            and e.declaration.id == creator.origin
            and self._independent_mana(e, action)
        ]
        return units[0] if len(units) == 1 else None

    def _independent_mana(self, edge: Ability, listener: ac.TriggeredAbility | None = None) -> bool:
        """Match one proven production and its citations. Never interpret the gap reason."""
        from pipeline.transforms.strategy.branch_coverage import _EFFECTS
        from pipeline.transforms.strategy.payment_selectors import _quantity, _types
        from pipeline.transforms.strategy.result_table import _ROLL

        a = edge.declaration
        if not a or a.source_clause or a.line != edge.line or not (e := simple_mana(a, edge.printed_result)):
            return False
        if e.quantity != 1 or sum(isinstance(r, ev.ManaResult) for r in a.effects) != 1:
            return False
        command = corpus_rules._printed(edge.evidence).partition(': ')[2]
        add = 'Add one mana of any color' if e.symbol in ('any-color', 'commander-color') else f'Add {{{e.symbol}}}'
        if e.symbol == 'commander-color' and IDENTITY not in e.conditions:
            add += ' ' + IDENTITY
        first, _, rest = command.partition('. ')
        if not rest or '.' in rest.removesuffix('.'):
            return False
        if listener and (listener.source_clause != rest or not rest.startswith('When ')):
            return False
        if e.spell_filter:
            # A printed filter must account for every type in the cited restriction.
            prefix = 'Spend this mana only to cast '
            if first != add or e.conditions != [rest] or not rest.startswith(prefix):
                return False
            scope = rest.removeprefix(prefix).removesuffix('.').partition(', and that spell ')[0]
            noun = _quantity(scope, 1)
            return bool(noun and noun.endswith(' spell') and _types(noun.split()[:-1], e.spell_filter))
        # Quoting a scaling or replacement clause cannot establish that
        # exactly one mana of the declared kind is available.
        if e.conditions and not (e.symbol in ('any-color', 'commander-color') and e.conditions == [IDENTITY]):
            return False
        if first != ' '.join([add, *e.conditions]):
            return False
        # Require a whole separate command or the exact citation of a dependent trigger.
        if any(p.fullmatch(rest.removesuffix('.').casefold()) for p in (_ROLL, *_EFFECTS.values())):
            return any(isinstance(r, ev.MissingResult) for r in a.effects)
        return rest.startswith('When ') and any(
            isinstance(other, ac.TriggeredAbility)
            and other.line == a.line
            and other.source_clause == rest
            and other.created_by
            and other.created_by.origin == a.id
            for other in self.doc.abilities
        )

    def _reject(
        self,
        gaps: set[int],
        edge: Ability,
        code: str,
        reason: str,
        *,
        expected: str = '',
        observed: str = '',
        error: ValueError | None = None,
    ) -> None:
        """Keep final qualification separate from the earlier partial-acceptance checks."""
        gaps.add(edge.line)
        self.failed_effects.setdefault(edge.line, []).append(None)
        receipt = self.evidence.get(edge.branch)
        pointer = None
        if receipt:
            pointer = f'/abilities/{receipt.ability}'
            if receipt.effect is not None:
                pointer += f'/effects/{receipt.effect}'
        issue = describe(edge.line, pointer, reason, error=error, code=code, expected=expected, observed=observed)
        if issue not in self.diagnostics:
            self.diagnostics.append(issue)

    def finish(self) -> tuple[list[Ability], set[int]]:
        """A surviving result can only refer to other surviving results, in source order."""
        from pipeline.transforms.strategy import ability_provisions, provision_auras, provision_copies, provision_meld

        gaps = {g.line for g in self.gaps}
        ignored = set(self.doc.ignored)
        for line in sorted(earthbend.commands(self.lines) - self.commands.keys() - gaps):
            gaps.add(line)
            self.diagnostics.append(
                Diagnostic(
                    'missing-command',
                    line,
                    '/abilities',
                    'Unaccounted Earthbend command',
                    'A matching Earthbend rule receipt',
                    'No admitted command',
                )
            )
        for n in sorted(ignored | self.keywords.keys()):
            if (n in ignored and missed_keyword(self.lines[n - 1])) or corpus_rules.printed_members(
                self.lines[n - 1]
            ) - self.keywords.get(n, set()):
                if n not in gaps:
                    self.diagnostics.append(
                        Diagnostic(
                            'missing-keyword',
                            n,
                            '/keywords',
                            'Missing standalone keyword evidence',
                            f'Printed keywords: {sorted(corpus_rules.printed_members(self.lines[n - 1]))}',
                            f'Ignored: {n in ignored}, admitted: {sorted(self.keywords.get(n, set()))}',
                        )
                    )
                gaps.add(n)
        covered = ignored | self.empty_lines | self.headers | {b.line for b in self.edges}
        for n in sorted(set(range(1, len(self.lines) + 1)) - covered - gaps):
            gaps.add(n)
            self.diagnostics.append(
                Diagnostic(
                    'uncovered-line',
                    n,
                    None,
                    'No declaration accounts for this source line',
                    'Cite the line or declare it unsupported if it cannot be represented.',
                    'No admitted evidence',
                )
            )
        if ignored.intersection(b.line for b in self.edges):
            raise ValueError('An ignored line cannot supply an Event')
        from pipeline.transforms.strategy.death_copy import cover_activations
        from pipeline.transforms.strategy.replacement_rules import coverage_lines

        reviewed = coverage_lines(self.edges, self.lines)
        cover_activations(self.edges, reviewed)
        edges, gaps = review_edges(self.edges, reviewed, gaps, diagnostics=self.diagnostics)
        entries = {key for e in edges if e.output and e.output.is_battlefield_entry for key in e.from_results}
        partial = set()
        for e in edges:
            if (
                isinstance(search := e.printed_result, ev.SearchResult)
                and search.found
                and search.found.destination == 'battlefield'
                and e.branch not in entries
            ):
                self._reject(
                    gaps,
                    e,
                    'missing-entry',
                    'Missing battlefield entry for the found card',
                    expected='An entry linked to this search result.',
                    observed=f'Search {search.result_id!r} has destination battlefield without a linked entry.',
                )
            receipt = self.evidence.get(e.branch)
            if receipt and e.declaration:
                if e.line in gaps and e.production and self._independent_mana(e):
                    partial.add(e.branch)
                triggers = self.partial_triggers.get(receipt.ability)
                if (triggers and all(g in triggers for g in self.gaps if g.line == e.declaration.line)) or (
                    e.mode and e.ability_line == e.declaration.line and independent_mode(e.declaration, self.lines)
                ):
                    partial.add(e.branch)
        disputed = {e.payment_id for e in edges if e.kind == 'activated' and (e.line in gaps or e.ability_line in gaps)}
        from pipeline.transforms.strategy.schedule_siblings import schedule_suppliers

        suppliers = schedule_suppliers(edges, gaps, self.doc, self.failed_effects, self.evidence)
        kept = card_rules.supported_edges(edges, self.lines, gaps, partial=partial, producers=suppliers.keys())
        from pipeline.transforms.strategy.ability_restrictions import bind_restrictions
        from pipeline.transforms.strategy.chapter_grants import bind_chapter
        from pipeline.transforms.strategy.provision_foundry import LinkedPaidExileOffer, has_producer

        valid = set()
        result = []
        exhaust: set[ActionId] = set()
        for edge in kept:
            if edge.output and edge.output.event == 'exhaust-activated':
                payment = exhaust_payment(edge)
                if not payment or edge.output.subject != 'self' or edge.line in gaps:
                    self._reject(
                        gaps,
                        edge,
                        'exhaust-payment',
                        'Unverified exhaust activation',
                        expected='A self activation with a verified Exhaust heading and price on a supported line.',
                        observed=f'subject={edge.output.subject}, paid={bool(payment)}, gap={edge.line in gaps}',
                    )
                    continue
                if payment in exhaust:
                    continue
                exhaust.add(payment)
            try:
                if edge.declaration:
                    edge = bind_restrictions(edge, self.lines)
                    edge = bind_chapter(edge, self.lines, self.card)
                    edge = qualify_participants(edge, result)
                    if CANONICAL:
                        provision_copies.qualify_links(edge, result, kept)
                    if edge.counted_exile and not edge.after:
                        self._reject(
                            gaps,
                            edge,
                            'exile-dependency',
                            'Counted exile has no ordered prerequisite',
                            expected='A qualified after dependency.',
                            observed='No surviving after reference.',
                        )
                edge = qualify_library(edge, result)
            except ValueError as error:
                self._reject(gaps, edge, 'qualification', str(error), error=error)
                continue
            if edge.payment_id and edge.payment_id in disputed:
                edge = replace(edge, is_mana_ability=None)
            if (
                isinstance(effect := edge.printed_result, ev.RuleResult)
                and isinstance(effect.rule, LinkedPaidExileOffer)
                and not has_producer(effect.rule, result)
            ):
                self._reject(
                    gaps,
                    edge,
                    'exile-producer',
                    'Linked exile offer has no admitted producer',
                    expected='An earlier qualifying paid exile on the same source.',
                    observed='No qualified producer.',
                )
                continue
            if CANONICAL and (supplier := provision_auras.missing_supplier(edge, result)):
                self._reject(gaps, edge, 'aura-supplier', f'Missing admitted Aura result {supplier!r} on this route')
                continue
            dependency = ability_provisions.local_dependency(edge, result)
            if dependency == ('quantity', None):
                self._reject(gaps, edge, 'quantity-supplier', 'A result amount needs its admitted Event on this route')
                continue
            if dependency == ('grant', None):
                self._reject(
                    gaps,
                    edge,
                    'granted-price-supplier',
                    'The starting price has no unique admitted keyword grant on this route',
                    expected='regulate.disposition.grant.from must identify an earlier admitted grant on this route.',
                    observed='No unique surviving grant.',
                )
                continue
            if roles := provision_meld.suppliers(edge, result):
                source = roles['source-exile'][0]
                if source is None or source.output is None or roles['partner-exile'][0] is None:
                    self._reject(gaps, edge, 'meld-exiles', 'Both prior exiles must survive on the same route')
                    continue
                # The instruction requires control of the source permanent before exile.
                result[result.index(source)] = replace(
                    source, output=source.output.model_copy(update={'origin': 'battlefield'})
                )
            dependencies = {
                'mana producer': (edge.created_by[2],) if edge.created_by and edge.requires_spent_mana else (),
                'next upkeep': (edge.next_upkeep_from,) if edge.next_upkeep_from else (),
                'shared choice': (edge.choice_from,) if edge.choice_from else (),
                'participant': edge.from_results,
                'trigger': edge.trigger_from,
                'damage source': edge.dealer_from,
                'after': edge.after,
                'schedule producer': suppliers.get(edge.branch, ()),
            }
            missing = [kind for kind, refs in dependencies.items() if any(ref not in valid for ref in refs)]
            if missing:
                self._reject(
                    gaps,
                    edge,
                    'unavailable-dependency',
                    'Required evidence did not survive qualification',
                    expected='Each dependency must resolve to an earlier admitted result.',
                    observed=f'Unresolved: {", ".join(missing)}',
                )
                continue
            if (
                self.opposing
                and edge.output
                and edge.output.actor != 'either'
                and target_relative(self.evidence, edge.branch, edge.from_results)
            ):
                edge = replace(edge, output=edge.output.model_copy(update={'actor': relative(edge.output.actor, True)}))
            if (
                edge.targets
                and edge.output
                and edge.output.origin == 'library'
                and edge.output.event == 'card-manifested'
                and not edge.selection_id
                and not edge.player_link
            ):
                # A controller label cannot prove a dependency on the
                # selected target or identify its controller. Keep the Event.
                edge = replace(edge, unresolved_actor=True)
                self._reject(
                    gaps,
                    edge,
                    'manifest-controller',
                    'Unbound library controller',
                    expected='Identify the selection or link the player to the selected target.',
                    observed='Neither selection nor player link was established.',
                )
            else:
                valid.add(edge.branch)
            result.append(edge)
        from pipeline.transforms.strategy import ninjutsu
        from pipeline.transforms.strategy.ability_inheritance import resolve_grants

        resolved = resolve_grants(result, gaps)
        for edge in resolved:
            if ninjutsu.unsupported_grant(edge):
                self._reject(
                    gaps,
                    edge,
                    'unsupported-keyword-grant',
                    'The declared ninjutsu grant has no supported activation',
                    expected='A continuous hand grant with a verified mana price.',
                    observed=edge.evidence,
                )
        if len(result) != len(resolved):
            retained = {id(edge) for edge in resolved}
            for edge in result:
                if id(edge) not in retained:
                    self._reject(
                        gaps,
                        edge,
                        'inherited-grant',
                        'Missing source of the inherited abilities',
                        expected='A surviving exile activation for this grant.',
                        observed='No qualifying activation.',
                    )
        if self.mana_checks:
            resolved = self._classify_activations(resolved, gaps)
        # Classify the complete activation first. A payment-bound replacement
        # then refers to a separate stack action, conditional on the mana use
        # established by payment_resolution.
        for index, edge in enumerate(resolved):
            if CANONICAL and isinstance(edge.printed_result, ev.PaymentReplacementResult):
                creators = [
                    prior for prior in resolved if prior.action_id == edge.action_id and prior.branch in edge.after
                ]
                if len(creators) == 1:
                    resolved[index] = _delayed_result(edge, creators[0])
        if CANONICAL:
            # A bound guard already limits precisely the affected path. Report
            # it after qualification so it cannot suppress a same-line sibling.
            for index, action in enumerate(self.doc.abilities):
                for issue in unresolved_guards(action, action.line, f'/abilities/{index}'):
                    gaps.add(issue.line)
                    self.diagnostics.append(issue)
        return resolved, gaps

    def _classify_activations(self, edges: list[Ability], gaps: set[int]) -> list[Ability]:
        """Wait for final qualification before using absence of movement on every port."""
        from pipeline.transforms.strategy.movement_evidence import activation_movement

        decisions: dict[ActionId, bool | None] = {}
        disputed = gaps | {issue.line for issue in self.diagnostics}
        for action, (base, effects) in self.mana_checks.items():
            admitted = [e for e in edges if e.action_id == action]
            if not admitted or not isinstance(owner := admitted[0].declaration, ac.ActivatedAbility):
                continue
            branches = {e.branch for e in admitted}
            if any(e.action_id == action and e.branch not in branches for e in self.edges):
                decisions[action] = None
                continue
            moves = activation_movement(owner, admitted, self.lines, disputed)
            decisions[action] = _mana(dict(base, moves_library=moves), effects)
        return [replace(e, is_mana_ability=decisions[e.action_id]) if e.action_id in decisions else e for e in edges]


def exhaust_payment(edge: Ability) -> ActionId | None:
    """CR 702.177a. Only the heading on this verified activation can qualify its payment."""
    if (
        edge.kind == 'activated'
        and edge.cost
        and isinstance(edge.declaration, ac.ActivatedAbility)
        and edge.line == edge.declaration.line
        and not edge.source_clause
        and edge.evidence.rpartition(' | ')[2].startswith('Exhaust — ')
    ):
        # Equal markers repeat a single activation. Different guards cannot be settled by result order.
        claims = [
            e for e in edge.declaration.effects if isinstance(e, ev.ActivationResult) and e.event == 'exhaust-activated'
        ]
        if all(e == claims[0] for e in claims[1:]):
            return edge.payment_id
    return None


@dataclass(frozen=True, slots=True)
class CardCompilation:
    """Final graph evidence and its diagnostics from a single compilation."""

    abilities: list[Ability]
    gaps: set[int]
    diagnostics: tuple[Diagnostic, ...]


def compile_card(
    packet: ac.Extraction,
    lines: list[str],
    card: dict,
    position: int,
    *,
    token_definition: bool = False,
    opposing: bool = False,
) -> CardCompilation:
    """The only input carrying mechanical claims is the provider's typed declaration."""
    validate_citations(packet, lines)
    builder = _Graph(packet, lines, card, position, token_definition, opposing)
    builder.visit()
    abilities, gaps = builder.finish()
    return CardCompilation(abilities, gaps, tuple(builder.diagnostics))


def build_card(
    packet: ac.Extraction,
    lines: list[str],
    card: dict,
    position: int,
    *,
    token_definition: bool = False,
    opposing: bool = False,
) -> tuple[list[Ability], set[int]]:
    """Preserve the ordinary graph interface without a second compiler pass."""
    report = compile_card(packet, lines, card, position, token_definition=token_definition, opposing=opposing)
    return report.abilities, report.gaps
