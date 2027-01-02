"""Resolve typed card evidence into executable Event edges.

The original card is the authority for roles, quantities and timing. The
projection adds only the joins that the shared reader and graph can enforce.
Keep a diagnostic for each unavailable result, even on a supported line.
"""

import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, PrivateAttr, ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import keyword_rules, linked_exile
from pipeline.transforms.strategy.ability_lowering import (
    DealerEndpoint,
    _commands,
    activation_guard,
    damage_assignments,
    declined_payment,
    explicit_selection_copy,
    lower,
    prerequisite,
    requirements,
    target_alternatives,
)
from pipeline.transforms.strategy.ability_proof import selected_payment
from pipeline.transforms.strategy.ability_resolution import (
    PlayerLink,
    Scope,
    Supply,
    participant,
    player_group,
    qualified_trigger,
    route_scope,
    selector,
)
from pipeline.transforms.strategy.ability_selection import (
    attached_population,
    collection,
    count_references,
    independent_mode,
    is_targeting,
    population_source,
    population_test,
    selection_base,
    selection_branch,
    selection_slots,
    single_target,
    slot_bounds,
    slot_options,
    target_needs_resolved_x,
)
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.bindings import HOLDER_STATE, Guard, HolderGuard
from pipeline.transforms.strategy.branch_coverage import qualify_branch
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS
from pipeline.transforms.strategy.card_rules import (
    BATTLEFIELD_ENTRY_EVENTS,
    Endpoint,
    Extraction,
    PaymentBindings,
    VerifiedPrice,
    graveyard_exile,
    verify_payment,
)
from pipeline.transforms.strategy.casting_costs import CastingCost, casting_scope
from pipeline.transforms.strategy.compiler_diagnostics import Diagnostic, IncompleteToken, RuleViolation, describe
from pipeline.transforms.strategy.contingent_payments import choice_source, verify_link, verify_price
from pipeline.transforms.strategy.corpus_rules import _printed, check_trigger_action, printed_keyword_items
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.instruction_recovery import review
from pipeline.transforms.strategy.instructions import Action, Effect, derive_events
from pipeline.transforms.strategy.provision_regulation import BINDING_POINTER
from pipeline.transforms.strategy.result_table import mode_line, roll_ranges
from pipeline.transforms.strategy.source_citations import cites_only
from pipeline.transforms.strategy.token_rules import Cost, Mana, TokenSpec
from pipeline.transforms.strategy.trigger_links import (
    resolve_trigger,
    return_schedule,
    scheduled_transfer,
    upkeep_continuation,
)


class _CrossScope(RuleViolation):
    """A verified route used a result outside the local success scope."""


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
    choice_from: str | None = None
    bindings: PaymentBindings | None = None
    price: ac.Cost | None = None
    trigger_checks: tuple[Guard, ...] = ()
    created_from: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    after_filters: tuple[Guard, ...] = ()
    trigger_from: tuple[str, ...] = ()
    player_link: PlayerLink | None = None
    dealer_from: tuple[str, ...] = ()

    def needs_player_assignment(self, ability: ac.Ability) -> bool:
        """Traversal has no proposed group. Only participants() can prove guarded membership."""
        if self.effect is None:
            return False
        group = player_group(ability, ability.effects[self.effect])
        return bool(group and group.guards)


def _moves_selection(output: Endpoint) -> bool:
    """A controller reference must distinguish the selection before and after a move."""
    return output.event in (
        'card-exiled',
        'permanent-destroyed',
        'permanent-returned',
        'permanent-sacrificed',
        'permanent-dies',
        'permanent-leaves-battlefield',
    ) or (CANONICAL and graveyard_exile(output.event, output.origin, output.destination))


def target_relative(evidence: dict[str, Receipt], branch: str, references: tuple[str, ...]) -> bool:
    """A side derived from a target is relative to the caster.

    A search selects a second object. The found card still enters for
    the searching player. Its own eligibility never comes from the target.
    """
    origin = evidence.get(branch)
    if origin and origin.player_link:
        return True
    return any((prior := evidence.get(ref)) and (prior.slot or prior.player_link) for ref in references)


class ResolvedCard(p.Closed):
    """A declaration with qualified routes and verified local participant assignments."""

    instructions: list[Action]
    unsupported: list[int]
    ignored: list[int]

    declaration: ac.Extraction
    diagnostics: list[ac.Gap]
    partial_triggers: frozenset[int]
    evidence: dict[str, Receipt]
    source_lines: tuple[str, ...]
    source_name: str

    def numbered(self):
        return enumerate(self.instructions, 1)

    def prices(self) -> frozenset[int]:
        """Payment IDs are local to this compilation, including split actions."""
        return frozenset(
            n
            for n, row in self.numbered()
            if not row.keyword and self.evidence[f'instruction-{n}-effect-1'].bindings is not None
        )

    def cite(self, bound: Ability, action: int | None) -> Ability:
        """Recover the typed source of an admitted edge, including derived payments."""
        receipt = self.evidence.get(bound.branch)
        owner = receipt
        if owner is None and action is not None:
            owner = self.evidence.get(f'instruction-{action}-effect-1')
        if owner is None:  # Shared keyword expansion has its own rule citation.
            return bound
        ability = self.declaration.abilities[owner.ability]
        return replace(
            bound,
            declaration=ability,
            unresolved_actor=bound.unresolved_actor or bool(receipt and receipt.needs_player_assignment(ability)),
            payment_evidence=owner.bindings if not receipt else None,
            route_index=owner.route,
            result_index=receipt.effect if receipt else None,
            choice_from=receipt.choice_from if receipt else None,
            selection_id=receipt.slot if receipt else None,
            trigger_from=owner.trigger_from,
            player_link=receipt.player_link if receipt else None,
            from_results=receipt.player_link.selectors if receipt and receipt.player_link else bound.from_results,
        )

    def compile(
        self, lines: list[str] | None = None, *, source_name: str | None = None, require_responses: bool = True
    ) -> Extraction:
        if (lines is not None and tuple(lines) != self.source_lines) or source_name not in (None, self.source_name):
            raise ValueError('Recompile the typed declaration for the supplied source')
        lines = list(self.source_lines)
        links = {key: r.created_from for key, r in self.evidence.items() if r.created_from}
        continuations = {i: _continuations(action, lines) for i, action in self.numbered()}
        owners = {
            index: self.evidence[f'instruction-{index}-effect-1'] for index, row in self.numbered() if not row.keyword
        }
        raw = derive_events(
            list(self.numbered()),
            self.unsupported,
            self.ignored,
            lines,
            self.source_name,
            True,
            links=links,
            continuations=continuations,
            prices={index: (owner.price, owner.bindings) for index, owner in owners.items()},
        )
        branches = []
        # A contingent price splits the shared instructions, never the action.
        # Include the derived payment events, which have no individual receipt.
        actions: dict[tuple[int, int], int] = {}
        for branch in raw.branches:
            receipt = self.evidence.get(branch.branch)
            if branch.action and (owner := owners.get(branch.action)):
                action = actions.setdefault((owner.ability, owner.route), branch.action)
                occurrence = self.declaration.abilities[owner.ability].occurrence
                branch = branch.model_copy(update={'action': action, 'occurrence': occurrence})
                if not receipt and branch.output and owner.bindings:
                    port = selected_payment(branch.output, owner.bindings)
                    branch = branch.model_copy(update={'output': port})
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


def _continuations(action: Action, lines: list[str]) -> frozenset[int]:
    """Only typed effects can cite a later paragraph of this same action."""
    cited = {e.line for e in action.effects if e.line and e.line > action.line and not e.mode}
    return continuation_lines(action.line, action.kind, bool(action.cost or action.casting), cited, lines)


def continuation_lines(line: int, kind: str | None, priced: bool, cited: set[int], lines: list[str]) -> frozenset[int]:
    """Stop at an independent printed ability, selection, or payment."""
    if not cited or kind != 'spell' or priced or roll_ranges(lines, line):
        return frozenset()
    # Stop at the first independent action. A later paragraph cannot
    # cross a new trigger or borrow an activation without its payment.
    casts = casting_scope(lines)
    allowed = set()
    for n in range(line + 1, min(max(cited), len(lines)) + 1):
        text = _printed(lines[n - 1]).partition('"')[0]
        if n in casts or mode_line(text) or ':' in text or text.startswith(('When ', 'Whenever ', 'At ')):
            break
        if n in cited:
            allowed.add(n)
    return frozenset(allowed)


def _reason(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        return error.errors(include_url=False, include_input=False)[0]['msg']
    return str(error)


def _project_price(cost: Cost) -> Cost:
    # The shared cost verifier represents one selected object with the
    # selector alone. Keep the explicit count in the typed declaration.
    if cost.sacrifice_count == 1:
        cost = cost.model_copy(update={'sacrifice_count': None})
    if cost.exile_count == 1:
        cost = cost.model_copy(update={'exile_count': None})
    return cost


def _cost(row: ac.Payment | ac.ActivatedAbility) -> dict[str, Any]:
    cost = _project_price(row.cost.as_cost())
    guards = []
    for raw in row.sacrifice_guards:
        guard = raw.as_guard()
        # One fact must have the same spelling during price corroboration
        # and traversal. Never collapse conflicting declarations.
        aliases = {'of_chosen_type', 'has_chosen_type', 'chosen_type'}.intersection(guard.requirements)
        if aliases and guard.slot == 'object':
            if len(aliases) != 1 or any(guard.requirements[k] is not True for k in aliases):
                raise ValueError('Conflicting chosen type on the sacrificed permanent')
            guard = guard.renamed({aliases.pop(): 'chosen_type'})
        guards.append(guard)
    if cost.sacrifice_count == 2 and cost.sacrifice:
        # Both sacrifices must satisfy the selector with different objects.
        second = Guard(
            slot='second',
            fragment=cost.sacrifice,
            condition='event.object != event.second && event.second_controller == "you"',
        )
        if second not in guards:
            guards.append(second)
    return {'cost': cost, 'sacrifice_guards': guards, 'declared_price': row.cost}


def _outside_battlefield(body: str, conditions: list[str]) -> bool:
    """An activated sacrifice must retain the source's own zone restriction."""
    prefix = 'activate only if '
    restriction = body.partition('"')[0].casefold().partition(prefix)[2].partition('.')[0]
    if not restriction or ' or ' in restriction:
        return False
    locations = {
        'this card is suspended',
        'this card is in exile',
        'this card is in your graveyard',
        'this card is in your hand',
    }
    if locations.isdisjoint(restriction.split(' and ')):
        return False
    if not any(c.casefold().removesuffix('.') in (restriction, prefix + restriction) for c in conditions):
        raise ValueError('Missing activation zone restriction')
    return True


def _instruction_cost(fields: dict[str, Any], bindings: PaymentBindings | None = None) -> dict[str, Any]:
    """Both projections carry token status and guard predicates beside the price."""
    cost: Cost = fields['cost']
    guards = fields['sacrifice_guards']
    price: ac.Cost = fields['declared_price']
    if (
        CANONICAL
        and bindings
        and not bindings.variable_sacrifice
        and cost.sacrifice is not None
        and cost.sacrifice_count is None
    ):
        # The existing price proof admitted a singular selector. A missing
        # wire count alone cannot supply a quantity, particularly for X.
        price = price.bind_single_sacrifice()
    if bindings and bindings.discard_fragment:
        # The printed singular and the matching declaration establish one,
        # even when the author supplied only the boolean component flag.
        cost = cost.model_copy(update={'discard': 1})
    if bindings and bindings.sacrifice_other:
        # A wire self flag is relative to the producer. Use the executable
        # object comparison, keeping every unrelated guard and selector.
        normalized = []
        for guard in guards:
            if guard.slot == 'object':
                for name in ('self', 'is_self'):
                    if 'event.' + name not in guard.names:
                        continue
                    if guard.requirements.get(name) is not False:
                        raise ValueError('Conflicting sacrifice of another permanent')
                    guard = guard.renamed({name: 'self'}, replacement='(event.object == event.source)')
            if guard.condition or guard.fragment or guard.any_of or guard.unavailable:
                normalized.append(guard)
        other = Guard(condition='event.object != event.source')
        if CANONICAL:
            # The selector already constrains both members. Keep one copy
            # of each proven exclusion, regardless of its author spelling.
            exclusions = [other]
            if cost.sacrifice_count == 2:
                exclusions.append(Guard(slot='second', condition='event.second != event.source'))
            guards = []
            for guard in normalized:
                candidate = guard.model_copy(update={'fragment': ''}) if guard.fragment == cost.sacrifice else guard
                if not any(candidate.same_constraints(required) for required in exclusions):
                    guards.append(guard)
            guards.extend(exclusions)
        else:
            guards = normalized
            if other not in guards:
                guards.append(other)
            if cost.sacrifice_count == 2:
                guards.append(Guard(slot='second', condition='event.second != event.source'))
    return {
        'declared_price': price,
        'cost': cost.model_copy(update={'sacrifice_token': None}),
        'sacrifice_token': cost.sacrifice_token,
        'sacrifice_guards': guards,
    }


def _token_rows(card: ResolvedCard) -> list[dict]:
    """Freeze local object links alongside the holder's actions in the token catalog."""
    rows = [row.model_dump(by_alias=True) for row in card.instructions]
    # Local ids are part of the persisted token identity. The catalog
    # numbers actions from one and results within an action from zero.
    names: dict[str, str] = {}
    for i, row in enumerate(rows, 1):
        for j, effect in enumerate(row['effects']):
            key = f'instruction-{i}-effect-{j + 1}'
            receipt = card.evidence.get(key)
            if not receipt:
                continue
            if receipt.slot:
                names[key] = f's{i}_{j}'
            elif receipt.effect is not None and effect['output']:
                value = card.declaration.abilities[receipt.ability].effects[receipt.effect]
                if value.result_id and effect['output']['subject'] in ('self', 'deck'):
                    names[key] = f'r{i}_{j}'
            if key in names:
                effect['result_id'] = names[key]
            if receipt.created_from:
                if not all(ref in names for ref in receipt.created_from):
                    raise ValueError('Missing result on this token holder')
                effect['relation'] = {'from': [names[ref] for ref in receipt.created_from]}
    return rows


class ReaderToken(TokenSpec):
    """Keep the maker's local receipts out of serialized instructions and the shared catalog key."""

    _source: ResolvedCard = PrivateAttr()

    @classmethod
    def bind(cls, token: ac.TokenDefinition, source: ResolvedCard) -> 'ReaderToken':
        spec = cls(name=token.name, lines=token.lines, keywords=token.keywords, instructions=_token_rows(source))
        spec._source = source
        return spec

    def cite(self, edge: Ability, action: int | None) -> Ability:
        return self._source.cite(edge, action)


def _custom(token: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
    if token.captures:
        raise ValueError('Token captures require an outer assignment')
    if token.abilities:
        child = ac.Extraction(abilities=token.abilities, keywords=[], tokens=[], unsupported=[], ignored=[])
        compiled = resolve_card(child, token.lines, source_name=token.name or token.type_line, token_definition=True)
        if compiled.diagnostics or any(
            (r.bindings and r.bindings.needs_port_filter)
            or r.trigger_from
            or r.player_link
            or r.trigger_checks
            or r.dealer_from
            or r.creator
            or r.on_payment
            or child.abilities[r.ability].occurrence != 1
            for r in compiled.evidence.values()
        ):
            raise ValueError('Incomplete or unrepresentable token action')
        spec = ReaderToken.bind(token, compiled)
    else:
        spec = TokenSpec(name=token.name, lines=token.lines, keywords=token.keywords)
    fields = {
        'token_type': token.type_line,
        'token_colors': token.colors,
        'token_power': token.power,
        'token_toughness': token.toughness,
    }
    return fields, spec


def simple_mana(row: ac.Ability, e: ev.Effect | None) -> ev.ManaResult | None:
    """Identify a self-contained mana result. The caller must verify its price and conditions."""
    if (
        not isinstance(row, ac.ActivatedAbility)
        or row.targets
        or row.choices
        or row.payments
        or row.requires
        or row.conditions
        or row.sacrifice_guards
        or not isinstance(e, ev.ManaResult)
        or not isinstance(e.subject, p.Ref)
        or e.subject.origin != 'self'
        or e.subject.via
        or e.subject.role
        or e.guards
        or e.after
        or e.check
        or e.requires
        or e.mode
        or e.payment
        or e.quantity not in (None, 1)
    ):
        return None
    return e


def _grant(row: ac.Ability, lines: list[str]) -> Mana | ac.StaticAbility:
    from pipeline.transforms.strategy.provision_copies import static_definition

    if isinstance(row, ac.StaticAbility) and static_definition(row, lines):
        return row
    if not isinstance(row, ac.ActivatedAbility) or len(row.effects) != 1:
        raise RuleViolation(
            'Unsupported granted action',
            code='granted-action',
            expected=(
                'A granted mana ability needs kind=activated with one mana-produced effect. '
                'A static definition needs a verified quoted shared-name provision.'
            ),
            observed=f'id={row.id!r}, kind={row.kind}, effects={len(row.effects)}, source_clause={row.source_clause!r}',
        )
    e = simple_mana(row, row.effects[0])
    if not e or e.conditions:
        raise RuleViolation(
            'Unsupported granted result',
            code='granted-result-unsupported',
            expected=(
                'This grant path supports only a self-contained single mana result on self. '
                'Preserve other mechanics as gaps.'
            ),
            observed=f'id={row.id!r}, result={type(row.effects[0]).__name__}, conditions={row.conditions!r}',
        )
    from pipeline.transforms.strategy.ability_proof import activation_source

    if not activation_source(row.line, row.source_clause, row.cost.as_cost(), lines):
        raise ValueError('Missing quoted grant price')
    return Mana.model_validate({'symbol': e.symbol, 'cost': row.cost.as_cost(), 'spell_filter': e.spell_filter or ''})


def _movement_conditions(value: ev.Effect, source: str) -> list[str]:
    """Only corroborate a local restriction. Never generate a movement or filter from text."""
    if value.conditions:
        return value.conditions
    if not value.after:
        return []
    # A typed check and an unambiguous printed condition can stand on
    # their own. A bare "after" cannot replace that check.
    sentences = _printed(source).partition('"')[0].split('. ')
    return [s.partition(',')[0] for s in sentences if s.startswith('If ')]


def _movement_guard(clause: str, guard: Guard, source: str, *, enters: bool) -> Guard:
    """Corroborate the declared type and distinctness on this return alone."""
    if not guard.fragment.startswith('t:') or not guard.fragment[2:].isalpha():
        raise ValueError('A filtered return requires a single declared type')
    noun = guard.fragment[2:].casefold()
    if clause + ',' not in _printed(source).partition('"')[0]:
        raise ValueError('Missing movement condition in source')
    for article in ('a', 'an', 'another'):
        subject = f'{article} {noun}'
        forms = (
            (f'if {subject} enters this way',)
            if enters
            else (f'if {subject} was returned this way', f'if you returned {subject} this way')
        )
        if clause.casefold() in forms:
            verified = Guard(
                fragment=guard.fragment,
                condition='event.object != event.source' if article == 'another' else None,
                snapshot=guard.snapshot,
            )
            if guard.same_constraints(verified):
                return guard
            if guard == Guard(fragment=guard.fragment, snapshot=guard.snapshot):
                return verified
    raise ValueError('Unverified type or identity on the returned object')


def _checks(
    value: ev.Effect,
    ability: ac.Ability,
    base: dict,
    scope: Scope,
    after: tuple[str, ...],
    text: str,
    shared: list[HolderGuard] | None = None,
) -> tuple[tuple[Guard, ...], tuple[Guard, ...]]:
    """Keep restrictions on a prior result local to the dependent edge.

    An earlier movement may supply this result's object or only permit
    the result. Apply identity restrictions to the moving object in either case.
    """
    checks = []
    filters = []
    # A price or a success dependency does not share the supplier's election.
    if shared and isinstance(value.optional, p.Operation):
        base['_holder_guards'] = shared.copy()
    source = ability.source_clause or text
    clauses = [
        c
        for c in _movement_conditions(value, source)
        if c.casefold().startswith('if ')
        and c.casefold().endswith(' this way')
        and {'returned', 'enters'}.intersection(c.casefold().split())
    ]
    for test in value.check:
        if test is population_test(value):
            # The collection is checked on the result, never on the triggering object.
            continue
        if isinstance(value, ev.RuleResult):
            from pipeline.transforms.strategy.provision_permissions import BlockingProhibition

            if (
                isinstance(value.rule, BlockingProhibition)
                and test.participant == value.rule.subject
                and test.guard.snapshot == 'resolution'
                and test.guard.slot == 'object'
            ):
                scope.single(test.participant, {'object'})
                continue
            raise ValueError('A rule requires an executable participant check')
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
        elif (
            CANONICAL
            and isinstance(value, ev.Outcome)
            and not ref.via
            and ref.role in (None, 'subject')
            and guard.slot == 'object'
            and guard.snapshot == 'resolution'
            and guard.names
            and guard.names <= HOLDER_STATE
        ):
            holder = scope.single(ref, {'object'})
            if holder.fields.get('subject') != 'self' or (
                ref.origin != 'self' and (not after or holder.receipt != after[0])
            ):
                raise ValueError('Expected the holder or the same successful result on it')
            qualified = HolderGuard.model_validate({**guard.model_dump(), 'slot': 'source'})
            base.setdefault('_holder_guards', []).append(qualified)
        elif after and ref.origin == value.after[0].origin and not ref.via and guard.fragment:
            prior = scope.single(ref, {'object'})
            entry = prior.event in BATTLEFIELD_ENTRY_EVENTS or (
                prior.event == 'recursion-from-graveyard' and prior.fields.get('destination') == 'battlefield'
            )
            returned = prior.event == 'permanent-returned' and prior.fields.get('destination') == 'hand'
            if prior.receipt != after[0] or not (entry or returned):
                raise ValueError('Filter must apply to the previously admitted movement')
            if prior.event == 'recursion-from-graveyard':
                subject = getattr(value, 'subject', None)
                if not isinstance(subject, p.Ref) or subject.origin != ref.origin or subject.via:
                    raise ValueError('The entry bonus must refer to the same returned permanent')
            if returned or prior.event == 'recursion-from-graveyard':
                if len(clauses) != 1:
                    raise ValueError('A filtered movement needs one local condition')
                guard = _movement_guard(clauses[0], guard, source, enters=entry)
            elif guard != Guard(fragment=guard.fragment, snapshot=guard.snapshot):
                raise ValueError('Unsupported check on entry')
            filters.append(guard)
        elif (
            isinstance(value, ev.SpellCopy)
            and ref.origin == 'self'
            and ref.role in (None, 'subject')
            and not ref.via
            and not guard.fragment
            and guard.slot == 'object'
            and guard.only_facts
            and set(guard.requirements) <= {'cast', 'cast_origin'}
        ):
            source_guard = guard.renamed({fact: 'source_' + fact for fact in ('cast', 'cast_origin')}).model_copy(
                update={'slot': 'source'}
            )
            base.setdefault('_copy_source_guards', []).append(source_guard)
        else:
            raise ValueError('Unsupported check on a separate participant')
    if clauses and not filters:
        raise ValueError('A conditional return needs an executable check')
    return tuple(checks), tuple(filters)


def _inline_alternatives(ability: ac.Ability, modes: dict[str, ac.Mode], text: str) -> bool:
    """Verify both sides of a single printed choice without inferring modes from prose.

    Inline alternatives share their citation. A distinct option must account for
    each result. Keep paid modes on their individually cited lines.
    """
    choice = ability.choices
    if (
        not choice
        or len(modes) != len(choice.options)
        or len(modes) != 2
        or choice.repeatable
        or choice.minimum != 1
        or choice.maximum != 1
        or ability.source_clause
        or ability.payments
        or any(m.line != ability.line or m.cost for m in modes.values())
        or len(ability.effects) != 2
        or {e.mode for e in ability.effects} != modes.keys()
    ):
        return False
    if isinstance(ability, ac.TriggeredAbility):
        if len(ability.triggers) != 1 or not isinstance(ability.triggers[0], ac.Trigger):
            return False
        match = ability.triggers[0].match
        header = _printed(text).partition(', ')[0].rpartition(' — ')[2].casefold()
        noun = match.event.partition('-')[0]
        if (
            match.event not in BATTLEFIELD_ENTRY_EVENTS
            or match.actor != 'you'
            or match.subject != 'any'
            or match.fragment != f't:{noun}'
            or header not in {f'whenever {article} {noun} you control enters' for article in ('a', 'an')}
        ):
            return False
    declarations = []
    for effect in ability.effects:
        if (
            not isinstance(effect, ev.TokenResult)
            or not effect.rule
            or effect.definition
            or effect.quantity != 1
            or effect.tapped
            or effect.line not in (None, ability.line)
            or not isinstance(effect.subject, p.Object)
            or effect.subject.controller not in (None, 'you')
        ):
            return False
        declarations.append(f'a {effect.rule} token')
    return _commands(text, ability.kind) == 'create ' + ' or '.join(declarations)


def _modes(ability: ac.Ability, lines: list[str]) -> dict[str, ac.Mode]:
    choices = ability.choices
    if not choices:
        return {}
    modes = {m.id: m for m in choices.options}
    if isinstance(choices, ac.ConditionalChoices) and (
        choices.repeatable or choices.change.count.maximum > len(modes) or any(m.cost for m in modes.values())
    ):
        raise ValueError('Conditional bounds require distinct unpriced modes within the available choices')
    if ability.line <= len(lines) and _inline_alternatives(ability, modes, lines[ability.line - 1]):
        return modes
    if (
        len(modes) != len(choices.options)
        or len({m.line for m in modes.values()}) != len(modes)
        or choices.minimum > choices.maximum
        or (not choices.repeatable and choices.maximum > len(modes))
    ):
        raise RuleViolation(
            'Ambiguous mode identity or bounds',
            code='mode-options',
            expected=(
                'Use distinct choices.options ids and lines outside a verified inline choice. '
                'Minimum cannot exceed maximum. Without repetition, maximum cannot exceed the number of modes.'
            ),
            observed=(
                f'options (id, line)={[(m.id, m.line) for m in choices.options]!r}, '
                f'minimum={choices.minimum}, maximum={choices.maximum}, repeatable={choices.repeatable}'
            ),
        )
    for m in modes.values():
        if not ability.line < m.line <= len(lines) or not (
            mode_line(lines[m.line - 1]) or lines[m.line - 1].rpartition(' | ')[2].startswith('+ ')
        ):
            raise ValueError('Unverified mode citation')
    return modes


def _schedule(a: ac.TriggeredAbility, text: str) -> str:
    """Corroborate the declared step against its own unquoted instruction."""
    from pipeline.transforms.strategy.provision_auras import cleanup_clause

    if clause := cleanup_clause(a, text):
        return clause
    printed = _printed(text).partition('"')[0].strip()
    clause = a.source_clause or printed
    if a.created_by:
        if not a.source_clause or not printed.endswith('. ' + clause):
            raise ValueError('A delayed trigger must cite the complete later instruction')
    elif clause != printed:
        raise ValueError('An embedded schedule needs its creating action')
    schedule, comma, _ = clause.partition(', ')
    if not comma and a.created_by:
        from pipeline.transforms.strategy.entrant_copy import departure_schedule

        if timing := return_schedule(a) or departure_schedule(a, printed):
            return timing
    schedule = schedule.rpartition(' — ')[2]
    steps = [t for t in a.triggers if isinstance(t, ac.Step)]
    if not comma or not schedule.casefold().startswith('at ') or len(steps) != len(a.triggers):
        raise RuleViolation(
            'A scheduled action needs its printed schedule',
            code='schedule',
            expected=(
                'Cite the full scheduled instruction and bind its printed step. For a linked '
                'return or exile, check the creating result and participant.'
            ),
            observed=f'clause={clause!r}, step triggers={len(steps)}/{len(a.triggers)}, created_by={a.created_by!r}',
        )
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


def _graveyard_owner(
    port: Endpoint, values: list[tuple[int, ev.Effect]]
) -> tuple[Endpoint, list[tuple[int, ev.Effect]]]:
    """Bind a shuffle to the owner of the source arriving from anywhere.

    The card is already in its owner's graveyard when its own ability
    triggers (CR 400.3, 603.3a, 603.6c). Its former controller and the
    success of a subsequent return cannot supply this player.
    """
    if (
        port.event != 'card-enters-graveyard'
        or port.subject != 'self'
        or port.origin is not None
        or port.actor == 'opponent'
        or port.token
    ):
        return port, values
    projected = []
    for ordinal, effect in values:
        if (
            isinstance(effect, ev.PlayerResult)
            and effect.event == 'library-shuffled'
            and isinstance(effect.subject, p.Ref)
            and effect.subject.origin in ('self', 'trigger')
            and effect.subject.role in (None, 'subject')
            and effect.subject.via == 'owner'
        ):
            port = port.model_copy(update={'actor': 'you'})
            owner = p.Player(kind='player', player='you', guards=[])
            effect = effect.model_copy(update={'subject': owner})
        projected.append((ordinal, effect))
    return port, projected


def _entry_choices(options: list[Supply]) -> list[Supply]:
    """Partition a shared selection by evidenced origin without partitioning its allowance."""
    by_zone: dict[str, Supply] = {}
    for item in options:
        fields = item.fields
        if not item.selection or item.kind != 'object' or fields.get('destination') != 'battlefield':
            return []
        origins = {fields.get('origin'), *(g.requirements.get('origin') for g in fields.get('guards', []))}
        origins.discard(None)
        if len(origins) != 1:
            return []
        zone = origins.pop()
        if zone in by_zone:
            return []
        by_zone[zone] = replace(item, fields={**fields, 'origin': zone})
    return [by_zone['hand'], by_zone['graveyard']] if by_zone.keys() == {'hand', 'graveyard'} else []


def _assignments(scope: Scope, values: list[tuple[int, ev.Effect]]) -> Iterator[tuple[int, ev.Effect, Scope]]:
    """Alternative roles and movement routes share one participant, action and price."""
    for i, e in values:
        if (
            CANONICAL
            and type(e) is ev.EntryResult
            and not e.result_id
            and not e.guards
            and isinstance(e.subject, p.Ref)
            and isinstance(e.subject.origin, str)
            and not e.subject.via
            and not any(isinstance(other, ev.ReturnToPlay) and other.subject == e.subject for _, other in values)
        ):
            key = e.subject.origin
            if routes := _entry_choices(scope.names.get(key, [])):
                for route in routes:
                    yield i, e, replace(scope, names={**scope.names, key: [route]})
                continue
        if arms := damage_assignments(scope, e):
            for arm in arms:
                yield i, e, arm
            continue
        if isinstance(e, ev.DamageResult) and not e.result_id and isinstance(e.recipient, p.Ref):
            key = e.recipient.origin
            if isinstance(key, str):
                options = scope.names.get(key, [])
                if len(options) > 1 and all(s.selection for s in options):
                    for choice in options:
                        yield i, e, replace(scope, names={**scope.names, key: [choice]})
                    continue
        yield i, e, scope


def _uses_empty(value: object, names: set[str]) -> bool:
    """A proven empty binding supplies no participant or successful later operation."""
    if isinstance(value, p.Ref):
        origins = [value.origin] if isinstance(value.origin, str) else value.origin
        return all(name in names for name in origins)
    if isinstance(value, p.Operation):
        return value.origin in names
    if isinstance(value, BaseModel):
        return any(_uses_empty(getattr(value, key), names) for key in type(value).model_fields)
    if isinstance(value, list):
        return any(_uses_empty(item, names) for item in value)
    return False


def _template(
    a: ac.Ability,
    value: ev.TokenResult,
    assignment: Scope,
    ordinal: int,
    card: dict,
    source: str,
    extras: dict,
    copy_links: dict[int, Endpoint],
) -> tuple[Effect, tuple[str, ...]]:
    """Resolve a copy on its declared source and retain only a corroborated local link."""
    from pipeline.transforms.strategy.entrant_copy import lower_entrant

    # Resolve first so broken references still reach repair. A payment
    # alone says nothing about which event supplied the template.
    assert isinstance(value.subject, p.Ref)
    templates = assignment.resolve(value.subject, {'object'})
    if (
        CANONICAL
        and value.subject.origin == 'self'
        and isinstance(a, ac.TriggeredAbility)
        and isinstance(value.quantity, int)
    ):
        from pipeline.transforms.strategy.replacement_rules import ordinary_self_copy

        port, receipt = ordinary_self_copy(a, value, ordinal, card, source)
        copy_links[receipt] = Endpoint(event='creature-copied', subject='self', actor='you', fragment='')
        return Effect(output=port, quantity=value.quantity, tapped=value.tapped, **extras), ()
    if CANONICAL and len(templates) == 1 and templates[0].single_target:
        from pipeline.transforms.strategy.target_copy import lower_target

        return lower_target(a, value, ordinal, templates[0], source, extras, copy_links)
    if (
        value.subject.origin != 'trigger'
        or not isinstance(a, ac.TriggeredAbility)
        or not a.payments
        or len(templates) != 1
        or templates[0].event not in BATTLEFIELD_ENTRY_EVENTS
    ):
        raise RuleViolation(
            'The graph cannot bind this token copy template on this action',
            code='copy-template-unsupported',
            expected='Keep the template reference. Do not substitute a fixed token definition.',
            observed=f'action={a.kind}, subject={value.subject.model_dump(by_alias=True)}',
        )
    return lower_entrant(a, value, extras, source), ()


class Routes(ABC):
    """Keep provisional declarations private until their entire action passes source checks."""

    independent_prerequisites = False

    def __init__(self, doc: ac.Extraction, lines: list[str], name: str, *, token_definition: bool):
        self.card: dict = {}
        self.token_definition = token_definition
        self.doc = doc
        self.lines = lines
        self.name = name
        self.events = set(load_assets().events) | EXTRA_EVENTS
        self.gaps = list(doc.unsupported)
        # An unsupported claim is a statement by the author. It is never an
        # independent restriction established by the compiler.
        self.diagnostics = [
            Diagnostic('declared-unsupported', g.line, f'/unsupported/{i}', g.reason, '', '', 'author')
            for i, g in enumerate(doc.unsupported)
        ]
        # Only a localized failure can leave an independent producer on the
        # same line. Never derive this scope from a human-facing diagnostic.
        self.failed_effects: dict[int, list[tuple[int, int] | None]] = {}
        for g in doc.unsupported:
            self.failed_effects.setdefault(g.line, []).append(None)
        self.partial_triggers: dict[int, set[ac.Gap]] = {}
        self.number = 0
        self.evidence: dict[str, Receipt] = {}
        self.empty_lines: set[int] = set()
        self.exports: dict[str, list[Supply]] = {}
        self.tokens: dict[str, tuple[dict, TokenSpec]] = {}
        self.grants: dict[str, Mana | ac.StaticAbility | ac.ActivatedAbility] = {}
        self.casts = casting_scope(lines)
        self.owners: dict[tuple[int, int], tuple[int, int]] = {}
        self.price_owners: dict[int, int] = {}
        self.movements: dict[tuple[int, int], ValueError | None] = {}
        # Keep submitted indices for receipts even if a holder must exclude
        # a declaration before resolving grants and visiting its actions.
        self.declarations = dict(enumerate(doc.abilities))

    def independent_price(self, action: ac.Ability) -> bool:
        """Only a graph with independent payment ports can retain a resultless activation."""
        return False

    def effect_pointer(self, index: int, ordinal: int) -> str:
        """A cost shared across paragraphs can temporarily concatenate effects."""
        owner, local = self.owners.get((index, ordinal), (index, ordinal))
        return f'/abilities/{owner}/effects/{local}'

    def _success_path(self, index: int, ordinal: int) -> str:
        # Normalization may fold an earlier participant test into a guard.
        # Always locate the success test in the original submission.
        owner, local = self.owners.get((index, ordinal), (index, ordinal))
        effect = self.declarations[owner].effects[local]
        return effect.requirement_path('after') if CANONICAL else '/after/0/from'

    def _route_pointer(self, index: int, a: ac.Ability, error: ValueError) -> str:
        """Attribute a failed shared price without moving an unrelated route failure."""
        owner = self.price_owners.get(index)
        if owner is not None and isinstance(a, ac.SpellAbility) and a.additional:
            # The graph checks the price at commit, after effect and citation checks.
            # Isolate that check only on failure to preserve rejection order.
            try:
                fields = self._additional(a.line, a.additional)
                CastingCost(kind='additional', line=a.additional.line, cost=fields['cost']).validate_source(
                    self.lines,
                    self.casts,
                    sacrifice_guards=tuple(fields['sacrifice_guards']),
                    conditions=tuple(a.conditions),
                )
            except ValueError as price_error:
                if _reason(price_error) == _reason(error):
                    return f'/abilities/{owner}/additional'
        return f'/abilities/{index}'

    def _record_gap(self, line: int, reason: str, scoped_effect: tuple[int, int] | None = None) -> None:
        self.failed_effects.setdefault(line, []).append(scoped_effect)
        # Gap equality controls partial admission. A diagnostic must never
        # change that equality or lose two failures on the same printed line.
        gap = ac.Gap(line=line, reason=reason)
        if gap not in self.gaps:
            self.gaps.append(gap)

    def gap(
        self,
        line: int,
        reason: str,
        *,
        pointer: str | None = None,
        error: ValueError | None = None,
        code: str = 'invalid-declaration',
        expected: str = '',
        observed: str = '',
        author: bool = False,
        scoped_effect: tuple[int, int] | None = None,
    ) -> None:
        self._record_gap(line, reason, scoped_effect)
        diagnostic = (
            Diagnostic(code, line, pointer, reason, '', '', 'author')
            if author
            else describe(line, pointer, reason, error=error, code=code, expected=expected, observed=observed)
        )
        if diagnostic not in self.diagnostics:
            self.diagnostics.append(diagnostic)

    @abstractmethod
    def creator(self, a: ac.TriggeredAbility, line: int) -> str:
        """Resolve the unique earlier action that establishes a delayed result."""

    @abstractmethod
    def custom(self, token: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
        """Resolve a token definition independently of its maker."""

    @abstractmethod
    def check(self, base: dict, effect: Effect, number: int) -> None:
        """Reject an unrepresentable effect before it can supply another participant."""

    @abstractmethod
    def commit(
        self, base: dict, effects: list[Effect], receipts: dict[str, Receipt], bindings: PaymentBindings | None
    ) -> None:
        """Publish the entire route only after shared prerequisites have passed."""

    def keyword_use(self, citation: ac.Keyword) -> keyword_rules.KeywordUse:
        return citation.declaration()

    @abstractmethod
    def keyword(self, citation: ac.Keyword, use: keyword_rules.KeywordUse) -> None:
        """Expand a verified keyword in the same numbering scope as the other routes."""

    def grant_definition(self, a: ac.Ability) -> Mana | ac.StaticAbility | ac.ActivatedAbility:
        return _grant(a, self.lines)

    def prepare(self, a: ac.Ability) -> ac.Ability:
        """Retain the declaration as evidence even when binding an equivalent participant spelling."""
        return a

    def check_price(
        self, a: ac.Ability, paid: ac.Payment, cost: Cost, guards: tuple[Guard, ...]
    ) -> VerifiedPrice | None:
        from pipeline.transforms.strategy.provision_prices import owns_alternative_payment

        if owns_alternative_payment(a, paid):
            return
        return verify_price(a, paid, cost, self.lines[a.line - 1], self.name, guards)

    def _additional(self, line: int, payment: ac.Payment) -> dict[str, Any]:
        if self.casts.get(line) != payment.line:
            raise ValueError('Additional payment outside this cast')
        fields = _cost(payment)
        # Keep token status beside the full cost until the selected sacrifice is corroborated.
        if CANONICAL and fields['cost'].sacrifice is not None:
            return fields
        return _instruction_cost(fields)

    def base(
        self, a: ac.Ability, entry: ac.Trigger | ac.Step | None, modes: dict[str, ac.Mode]
    ) -> tuple[dict, PaymentBindings | None]:
        base: dict[str, Any] = dict(
            line=a.line,
            kind=None if a.kind == 'static' else a.kind,
            moves_library=a.moves_library,
            source_clause=a.source_clause,
            **requirements(a),
        )
        try:
            if isinstance(entry, ac.Trigger):
                check_trigger_action(entry.match.event, a.source_clause or self.lines[a.line - 1])
            base['trigger'] = qualified_trigger(entry, a, token_definition=self.token_definition)
        except ValueError as exc:
            raise _TriggerGap(_reason(exc)) from exc
        if base['trigger']:
            base['trigger'] = activation_guard(base['trigger'], base['conditions'], self.lines[a.line - 1])
        # A provider can misclassify an activation as a free spell. Check
        # the printed header independently of that classification. Quoted
        # grants and reminder text do not price the enclosing action.
        header = a.source_clause or self.lines[a.line - 1]
        if not isinstance(a, ac.ActivatedAbility) and ':' in header and ':' in _printed(header).partition('"')[0]:
            raise RuleViolation(
                'A printed activation needs its own price',
                code='activation-header',
                expected=(
                    'An activation owns its cost. For a linked trigger embedded on the same line, '
                    'cite its own sentence in source_clause and keep the price on the activation.'
                ),
                observed=f'kind={a.kind!r}, source_clause={a.source_clause!r}, header={header.partition(":")[0]!r}',
            )
        bindings = None
        if isinstance(a, ac.ActivatedAbility):
            fields = _cost(a)
            cost = fields['cost']
            body = a.source_clause or self.lines[a.line - 1].rpartition(' | ')[2]
            price, colon, _ = body.partition(':')
            if a.cost.loyalty is not None:
                value = a.cost.loyalty
                expected = f'{value:+d}' if value else '0'
                if (
                    not colon
                    or price.replace('\u2212', '-') != expected
                    or cost.model_dump(exclude_defaults=True) != {'loyalty': value}
                ):
                    raise ValueError('Loyalty price does not match its source')
                base['kind'] = 'loyalty'
            else:
                if colon:
                    from pipeline.transforms.strategy.provision_values import price_citations

                    proof = verify_payment(
                        price,
                        # Verify the declared count before projection folds
                        # a singleton into the implicit one-object port.
                        a.cost.as_cost(),
                        source_name=self.name,
                        conditions=price_citations(a, price),
                        sacrifice_guards=tuple(fields['sacrifice_guards']),
                    )
                    if proof:
                        bindings = proof.bindings
                        fields['cost'] = _project_price(proof.cost)
                if bindings is None:
                    raise RuleViolation(
                        'Activation price does not match its source',
                        code='activation-price',
                        suffix='/cost' if CANONICAL else '',
                        expected=(
                            'Match the complete cost, including events and any subject.guards, to the price '
                            'before the colon in source_clause or the cited activation line.'
                            if CANONICAL
                            else 'Match cost and sacrifice_guards to every payment before the colon '
                            'in source_clause or the cited activation line.'
                        ),
                        observed=(
                            f'printed price={price if colon else None!r}, '
                            f'cost={a.cost.model_dump(mode="json", by_alias=True)!r}, conditions={a.conditions!r}'
                            if CANONICAL
                            else f'printed price={price if colon else None!r}, '
                            f'cost={a.cost.as_cost().model_dump(exclude_defaults=True)!r}, '
                            f'sacrifice_guards={[g.model_dump(by_alias=True) for g in a.sacrifice_guards]!r}, '
                            f'conditions={a.conditions!r}'
                        ),
                    )
            if cost.put_counter and _outside_battlefield(body, a.conditions):
                raise ValueError('A placement on this permanent requires a battlefield activation')
            if bindings and cost.sacrifice and _outside_battlefield(body, a.conditions):
                # An ability used from another zone cannot sacrifice its
                # own source. Use the ordinary non-self assignment check.
                bindings = bindings._replace(sacrifice_other=True)
            base.update(_instruction_cost(fields, bindings))
        if isinstance(a, ac.TriggeredAbility):
            if isinstance(entry, ac.Step):
                schedule = _schedule(a, self.lines[a.line - 1])
                # Keep the original quote on the declaration. A printed stop
                # on the same verified timing must not add a second condition.
                if a.created_by and a.source_clause and cites_only(base['conditions'], a.source_clause, schedule):
                    base['conditions'] = [schedule]
                elif schedule not in base['conditions']:
                    base['conditions'].append(schedule)
                base['source_clause'] = None
                if a.created_by:
                    base['kind'] = 'delayed'
            elif isinstance(entry, ac.Trigger) and entry.same_as and a.source_clause:
                if a.source_clause not in _printed(self.lines[a.line - 1]):
                    raise _TriggerGap('Missing source for linked trigger')
                base['source_clause'] = None
            base['missing_trigger'] = a.missing_trigger
        if isinstance(a, ac.SpellAbility):
            if a.additional:
                base.update(
                    self._additional(a.line, a.additional),
                    line=a.additional.line,
                    casting='optional' if a.additional.optional else 'additional',
                )
            elif a.line in self.casts:
                if self.casts[a.line] != a.line or not modes or not all(m.cost for m in modes.values()):
                    raise ValueError('Missing shared casting payment')
                base['casting'] = 'spree'
            elif any(e.line in self.casts for e in a.effects if e.line):
                raise ValueError('Spell result crosses a shared casting payment')
        if isinstance(a, ac.Selecting):
            base['targets'] = any(is_targeting(s) and slot_bounds(s)[1] != 0 for s in a.targets) or any(
                isinstance(e, ev.KeywordEffect) and e.rule == 'earthbend' for e in a.effects
            )
            if a.targets:
                base['single_target'] = single_target(a.targets)
        from pipeline.transforms.strategy.provision_auras import entry_link

        if entry_link(a, tuple(self.lines)) is not None:
            base['_aura_outer_targets'] = True
        return base, bindings

    def _same_payment(self, prior: Receipt, value: ev.Effect) -> bool:
        if prior.effect is None:
            return False
        supplier = self.doc.abilities[prior.ability].effects[prior.effect]
        return not supplier.payment or supplier.payment == value.payment

    def _required_results(
        self, value: ev.Effect, after: tuple[str, ...], links: tuple[str, ...], receipts: dict[str, Receipt]
    ) -> tuple[str, ...]:
        """A found card or newly created token requires its own supplier to have succeeded."""
        if not CANONICAL:
            return after
        if isinstance(value, ev.EntryResult) and isinstance(value.subject, p.Ref) and value.subject.role == 'found':
            return tuple(dict.fromkeys((*after, *links)))
        # Multiple possible suppliers are alternatives. Never require all of them.
        prior = receipts.get(links[0]) if len(links) == 1 else None
        if prior and prior.effect is not None:
            supplier = self.doc.abilities[prior.ability].effects[prior.effect]
            if isinstance(supplier, ev.TokenResult) and self._same_payment(prior, value):
                return tuple(dict.fromkeys((*after, *links)))
        return after

    def _delayed_creator(
        self,
        index: int,
        a: ac.TriggeredAbility,
        entry: ac.Trigger | ac.Step | None,
        visible: dict[str, list[Supply]],
        face: str,
        base: dict[str, Any],
    ) -> tuple[str | None, bool]:
        """Resolve the earlier action before binding the delayed trigger's results."""
        assert a.created_by
        creator, linked_upkeep = None, False
        if base.get('_mana_creator'):
            creator = base['_mana_creator']
        elif (
            isinstance(entry, ac.Trigger) and entry.match.event == 'damage-prevented' and self.independent_prerequisites
        ):
            creator = self.creator(a, a.line)
        elif isinstance(entry, ac.Step):
            creator = scheduled_transfer(index, self.doc, visible, self.evidence) or self.creator(a, a.line)
        elif isinstance(entry, ac.Trigger) and upkeep_continuation(a, entry, _printed(self.lines[a.line - 1])):
            # A continuation is a separate delayed action. Its creator
            # must already have a verified result on this same face.
            linked_upkeep = a.source_clause != _printed(self.lines[a.line - 1])
            previous = a.line if linked_upkeep else a.line - 1
            if linked_upkeep and not self.independent_prerequisites:
                raise ValueError('A delayed player assignment requires the direct graph')
            if not linked_upkeep and (
                not previous
                or self.lines[previous - 1].rpartition(' | ')[0] != face
                or a.line not in continuation_lines(previous, 'spell', False, {a.line}, self.lines)
            ):
                raise ValueError('The schedule must continue the creating spell')
            try:
                creator = self.creator(a, previous)
            except RuleViolation:
                raise
            except ValueError as error:
                raise RuleViolation(
                    _reason(error),
                    code='delayed-creator',
                    suffix='/created_by/from',
                    expected=f'Name the earlier spell with one admitted result on line {previous}.',
                    observed=f'created_by.from={a.created_by.origin!r}, delayed draw line={a.line}',
                ) from error
            base.update(kind='delayed', source_clause=None)
        return creator, linked_upkeep

    def _cast_bounds(self, action: ac.SpellAbility, modes: dict[str, ac.Mode]) -> None:
        """A count cannot borrow a price from another face or a condition from a sibling."""
        from pipeline.transforms.strategy.cel_program import compile_scoped

        reads_cost = any(
            bound.origin == 'payment' and bound.property == 'action'
            for slot in action.targets
            for bound in count_references(slot)
        )
        for item in (action.choices, *action.targets):
            if not isinstance(item, (ac.ConditionalChoices, p.ConditionalTarget)):
                continue
            line = (
                modes[item.mode].line if isinstance(item, p.ConditionalTarget) and item.mode in modes else action.line
            )
            if not item.change.clause.strip() or item.change.clause not in _printed(self.lines[line - 1]):
                raise ValueError('Cite the change of bounds on the owning spell or mode')
            reads_cost |= 'kicker_count' in compile_scoped(item.change.condition, p.CastOperands).names
        if reads_cost:
            face = self.lines[action.line - 1].rpartition(' | ')[0]
            costs = [
                k
                for k in self.doc.keywords
                if k.keyword.name in ('kicker', 'multikicker')
                and k.line <= len(self.lines)
                and self.lines[k.line - 1].rpartition(' | ')[0] == face
            ]
            if (
                len(costs) != 1
                or any(paid.id == 'action' for paid in action.payments)
                or (action.additional and action.additional.id == 'action')
            ):
                raise ValueError('Use one kicker keyword on this face as the action election supplier')

    def _selection_bounds(
        self,
        slot: p.Declaration,
        a: ac.Ability,
        scope: Scope,
        modes: dict[str, ac.Mode],
        entry_targets: frozenset[str],
        index: int,
        target_index: int,
    ) -> tuple[int | None, int | None]:
        """Check a participant's count suppliers before publishing the selection."""
        minimum, maximum = slot_bounds(slot)
        if (minimum is not None and maximum is not None and minimum > maximum) or (
            slot.mode and slot.mode not in modes
        ):
            raise ValueError('Invalid selection count or mode')
        if (
            CANONICAL
            and slot.id not in entry_targets
            and target_needs_resolved_x(slot, triggered=isinstance(a, ac.TriggeredAbility))
        ):
            if not isinstance(a, ac.TriggeredAbility):
                raise ValueError('A target count locks chosen_x before resolution')
            field = (
                'maximum' if isinstance(slot, p.NamedSlot) and isinstance(slot.count, p.ManaValueBudget) else 'amount'
            )
            self.gap(
                modes[slot.mode].line if slot.mode else a.line,
                'The trigger has no bound X for its target group',
                pointer=f'/abilities/{index}/participants/{target_index}/count/{field}',
                code='trigger-target-x-unsupported',
            )
        for bound in count_references(slot):
            if bound.origin == 'result':
                prior = scope.names.get(bound.property)
                if not prior or any(s.selection or not s.event or (s.mode and s.mode != slot.mode) for s in prior):
                    raise ValueError('Unavailable participant count supplier')
            if bound.origin == 'payment':
                payments = {payment.id for payment in a.payments}
                if isinstance(a, ac.SpellAbility) and a.additional:
                    payments.add(a.additional.id)
                if bound.property not in payments and not (bound.property == 'action' and a.kind == 'spell'):
                    raise ValueError('Unavailable participant payment count supplier')
        return minimum, maximum

    def _additional_price(
        self,
        index: int,
        a: ac.Ability,
        base: dict,
        bindings: PaymentBindings | None,
        values: list[tuple[int, ev.Effect]],
    ) -> tuple[list[tuple[int, ev.Effect]], PaymentBindings | None]:
        """Verify a shared price before admitting its results. A bad optional price leaves unrelated results intact."""
        if isinstance(a, ac.SpellAbility) and a.additional and (CANONICAL or a.additional.optional):
            try:
                cast = CastingCost(kind=base['casting'], line=a.additional.line, cost=base['cost'])
                guards = tuple(base['sacrifice_guards'])
                conditions = tuple(a.conditions)
                proof = cast.validate_source(self.lines, self.casts, sacrifice_guards=guards, conditions=conditions)
                if proof is not None:
                    # Only this route can reuse the fixed price, and only if projection
                    # preserves every input to the source check.
                    base['_verified_cast'] = (cast, self.lines[cast.line - 1], guards, conditions)
                    base['cost'] = proof.cost
                    base.update(_instruction_cost(base, proof.bindings))
                    bindings = proof.restrictions
                if a.additional.optional and not any(e.payment == a.additional.id for _, e in values):
                    raise ValueError('No result cites the optional cost')
            except ValueError as error:
                if not a.additional.optional:
                    raise
                self.gap(
                    a.additional.line,
                    _reason(error),
                    pointer=f'/abilities/{index}/additional',
                    error=error,
                    code='additional-cost',
                )
                # The shared verifier retains the unpriced evidence behind
                # the disputed header, withholding the disputed choice.
                bindings = None
                values = [(i, e) for i, e in values if not e.payment]
                for key in ('cost', 'casting', 'sacrifice_token', 'sacrifice_guards', 'declared_price'):
                    base.pop(key, None)
                base['line'] = a.line
        return values, bindings

    def route(
        self,
        index: int,
        a: ac.Ability,
        route: int,
        entry: ac.Trigger | ac.Step | None,
        paid: dict[str, Any] | None,
        values: list[tuple[int, ev.Effect]],
    ) -> dict[str, list[Supply]]:
        modes = _modes(a, self.lines)
        if CANONICAL and isinstance(a, ac.SpellAbility):
            self._cast_bounds(a, modes)
        base, bindings = self.base(a, entry, modes)
        values, bindings = self._additional_price(index, a, base, bindings, values)
        on_payment = declined_payment(a, self.lines[a.line - 1]) if a.payments and not paid else None
        if on_payment:
            base.update(_instruction_cost(_cost(a.payments[0])))
        elif isinstance(a, ac.TriggeredAbility) and len(a.effects) == 1:
            # A missing polarity cannot turn a conditional effect into a free one.
            printed = _printed(a.source_clause or self.lines[a.line - 1]).partition('"')[0].casefold()
            if ' unless you sacrifice ' in printed:
                raise ValueError('Unverified sacrifice alternative or decline condition')
        if paid:
            if any(c.casefold().startswith('unless you ') for _, value in values for c in value.conditions):
                raise ValueError('A declined payment cannot supply the paid outcome')
            if base.get('cost') or base.get('casting'):
                raise ValueError('Cannot bind a second price to this action')
            base.update(paid)
            bindings = base.pop('price_bindings', None)
        price = base.pop('declared_price', None)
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
        from pipeline.transforms.strategy.provision_auras import (
            departure_creator,
            initial_enchant,
            sacrifice_control,
        )

        linked_upkeep = False
        holder = base.pop('_command_holder', None)
        creator = (
            holder[0] if holder else departure_creator(a, index, self.doc, visible, self.evidence, tuple(self.lines))
        )
        if creator:
            if not holder:
                base['_aura_departure'] = True
                base['source_clause'] = None
        elif isinstance(a, ac.TriggeredAbility) and a.created_by:
            creator, linked_upkeep = self._delayed_creator(index, a, entry, visible, face, base)
        try:
            trigger_from = (
                () if creator else resolve_trigger(entry, index, self.doc, visible, self.evidence, port=base['trigger'])
            )
        except ValueError as error:
            raise _TriggerGap(_reason(error)) from error
        # Neither a collection nor a cast/copy predicate supplies a single
        # object to a dependent result. Independent results remain available.
        predicate_only = isinstance(entry, ac.Trigger) and entry.role in ('copy', 'original', 'collection')
        scope = route_scope(visible, a.kind, None if predicate_only else base['trigger'])
        entry_targets: frozenset[str] = frozenset()
        # Project the owner only for the shuffle. Keep the original scope
        # so this result cannot authorize an unrelated player reference.
        if (
            isinstance(a, ac.TriggeredAbility)
            and isinstance(entry, ac.Trigger)
            and entry.role in (None, 'subject')
            and not (self.token_definition or creator or a.created_by or entry.same_as)
        ):
            from pipeline.transforms.strategy.action_values import cast_entry

            base['trigger'], values = _graveyard_owner(base['trigger'], values)
            if CANONICAL and not holder and cast_entry(base['trigger'], self.card):
                entry_targets = frozenset(s.id for s in a.targets if is_targeting(s))
        if holder:
            scope.put(holder[1], scope.names['self'])
        scope.initial_enchant = initial_enchant(a, tuple(self.lines))
        if isinstance(entry, ac.Step):
            scope.put('trigger', [Supply('player', {'subject': 'player', 'actor': entry.player, 'fragment': ''})])
        receipts: dict[str, Receipt] = {}
        effects: list[Effect] = []
        exports: dict[str, list[Supply]] = {}
        number = self.number + 1

        moved: set[str] = set()
        roots: dict[str, tuple[str, ...]] = {}

        def append(effect: Effect, receipt: Receipt) -> str:
            effects.append(effect)
            key = f'instruction-{number}-effect-{len(effects)}'
            receipts[key] = receipt.model_copy(
                update={'creator': creator, 'on_payment': on_payment, 'trigger_from': trigger_from}
            )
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

        empty_names: set[str] = set()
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
            for target_index, slot in enumerate(a.targets):
                minimum, maximum = self._selection_bounds(slot, a, scope, modes, entry_targets, index, target_index)
                if maximum == 0:
                    scope.put(slot.id, [])
                    empty_names.add(slot.id)
                    continue
                options = slot_options(slot)
                n = modes[slot.mode].line if slot.mode else a.line
                supplies = []
                selected = selection_slots(
                    slot,
                    [participant(o, trigger=base['trigger'], declaration=slot, scope=scope) for o in options],
                    scope,
                    n,
                    lambda line, error, target=target_index: self.gap(
                        line, str(error), pointer=f'/abilities/{index}/{ac.participant_key()}/{target}', error=error
                    ),
                )
                for supply in target_alternatives(slot, selected):
                    key = None
                    if slot.id in derived:
                        if len(options) != 1 or single_target([slot]) is not True or slot.mode:
                            raise ValueError('Earthbend requires one unambiguous land selection')
                    elif (
                        is_targeting(slot)
                        and supply.kind == 'object'
                        and (
                            supply.fields['origin'] in (None, 'battlefield')
                            or (
                                supply.fields['origin'] == 'graveyard'
                                and isinstance(a, ac.SpellAbility)
                                and self.card.get('split_costs')
                            )
                        )
                    ):
                        spec = Effect(output=selector(supply), **citation(n, slot.mode))
                        key = append(spec, Receipt(ability=index, route=route, slot=slot.id))
                        roots[key] = (key,)
                    elif is_targeting(slot) and supply.kind == 'player' and not slot.mode:
                        base['target_player'] = supply.fields['actor']
                    supplies.append(
                        replace(
                            supply,
                            receipt=key,
                            selection=True,
                            mode=slot.mode,
                            selected_by=(key,) if key else (),
                            single_target=single_target([slot]) is True,
                            ordered_library=isinstance(slot, p.LibraryParticipant),
                            at_most_one=maximum == 1 and not (isinstance(slot, p.NamedParticipant) and slot.group_by),
                            single_selection=minimum == maximum == 1
                            and not (isinstance(slot, p.NamedParticipant) and slot.group_by),
                        )
                    )
                scope.put(slot.id, supplies)

        from pipeline.transforms.strategy import immediate_exile

        offers: dict[str, tuple[ev.Effect, str]] = {}
        offer_guards: dict[str, list[HolderGuard]] = {}
        folded: int | None = None
        copy_links: dict[int, Endpoint] = {}
        has_operations = CANONICAL and any(isinstance(e, ev.OperationResult) for e in a.effects)
        for ordinal, value, assignment in _assignments(scope, values):
            if ordinal == folded:
                continue
            if _uses_empty(value, empty_names):
                if value.result_id:
                    empty_names.add(value.result_id)
                continue
            n = value.line or a.line
            try:
                if value.result_id and (self.results[value.result_id] > 1 or value.result_id in assignment.names):
                    # A later reference would be ambiguous. It must not fall
                    # back to a built-in participant or a previous result.
                    was_visible = value.result_id in scope.names
                    scope.names.pop(value.result_id, None)
                    raise RuleViolation(
                        'Duplicate result name',
                        code='duplicate-result',
                        expected='Use a unique result_id distinct from visible participant names.',
                        observed=f'{value.result_id!r}: count={self.results[value.result_id]}, visible={was_visible}',
                    )
                # Only fold a corroborating selection after the named result
                # passes uniqueness checks. It creates no second participant.
                if (
                    value.result_id
                    and ordinal + 1 < len(a.effects)
                    and explicit_selection_copy(value, a.effects[ordinal + 1])
                ):
                    folded = ordinal + 1
                    value = value.model_copy(update={'result_id': None})
                assignment.mode = value.mode
                assignment.row = n if n in rolls else None
                if isinstance(value, ev.ShuffleInto):
                    from pipeline.transforms.strategy.ability_selection import shuffle_groups

                    shuffle_groups(a, value)
                if population := collection(value):
                    slot = population_source(a, value, population, assignment)
                    if (isinstance(slot.eligible, p.Object) and slot.eligible.snapshot == 'objects') or (
                        self.token_definition and isinstance(a, ac.StaticSelection)
                    ):
                        if not self.card:
                            raise ValueError('Printed population requires direct card evidence')
                        attached_population(
                            a, value, slot, self.card, self.lines[a.line - 1], token=self.token_definition
                        )
                extras = {**citation(n, value.mode), **requirements(value)}
                source = a.source_clause if n == a.line and a.source_clause else self.lines[n - 1]
                if has_operations:
                    from pipeline.transforms.strategy.provision_exchange import validate_joint_result

                    validate_joint_result(a, ordinal, source)
                choice = choice_source(a, value, source, offers)
                if link := linked_exile.binding_of(value):
                    # Starting this mandatory price suffices even when its Event changes.
                    suppliers = assignment.names.get(link.payment, ())
                    if len(suppliers) != 1 or not suppliers[0].receipt:
                        raise ValueError('Missing local exile price')
                    choice = suppliers[0].receipt
                lookup = assignment
                if value.after and not assignment.names.get(value.after[0].origin):
                    eligible = frozenset(key for key, r in receipts.items() if self._same_payment(r, value))
                    lookup = replace(assignment, after_receipts=eligible)
                after = prerequisite(value, lookup, independent=self.independent_prerequisites)
                # Exported results belong to another action or payment group.
                # Only the local route owns the ordered effects of this action.
                for key in after:
                    prior = receipts.get(key)
                    if not prior or prior.effect is None:
                        raise _CrossScope(
                            'Ordered prerequisite crosses action or payment scopes',
                            code='after-scope',
                            suffix=self._success_path(index, ordinal),
                            expected='Require the success of an earlier result in this action and payment scope.',
                            observed=f'result={value.after[0].origin!r}, payment={value.payment!r}',
                        )
                    if not self._same_payment(prior, value):
                        raise ValueError('Ordered prerequisite needs its original payment')
                if linked_upkeep and isinstance(value, ev.CountedResult):
                    # The original Ref stays on the delayed declaration. Its stack
                    # controller requires the creator's assignment at resolution.
                    value = value.model_copy(update={'subject': p.Player(kind='player', player='either', guards=[])})
                player_link = assignment.player_link(value, moved)
                checks, after_filters = _checks(
                    value, a, extras, assignment, after, self.lines[n - 1], offer_guards.get(choice or '')
                )
                holder_guards = extras.get('_holder_guards', [])
                if isinstance(entry, ac.InterveningStep):
                    if not isinstance(value, ev.Outcome) or not hasattr(value, 'event'):
                        raise ValueError('A scheduled holder condition needs an executable Event result')
                    checks_at_both_windows = [
                        HolderGuard(slot='source', snapshot=window, condition=entry.intervening_if)
                        for window in ('objects', 'resolution')
                    ]
                    extras['_holder_guards'] = [*holder_guards, *checks_at_both_windows]
                if checks and not base['trigger']:
                    raise ValueError('No trigger for local restriction')
                if isinstance(entry, ac.Step) and isinstance(value, ev.ManaResult) and value.symbol:
                    command = _printed(a.source_clause or self.lines[a.line - 1]).partition('"')[0].partition(', ')[2]
                    if len(value.symbol) == 1 and '{' + value.symbol + '}' not in command:
                        raise ValueError('Mana symbol absent from the scheduled command')
                if isinstance(value, ev.RuleResult):
                    from pipeline.transforms.strategy.ability_provisions import admit

                    effect, links = admit(a, ordinal, self.lines, extras), ()
                elif (
                    self.independent_prerequisites
                    and isinstance(value, ev.TokenResult)
                    and value.rule == 'copy'
                    and not value.definition
                    and isinstance(value.subject, p.Ref)
                ):
                    effect, links = _template(a, value, assignment, ordinal, self.card, source, extras, copy_links)
                elif ordinal in copy_links and isinstance(value, ev.CreatureCopy):
                    port = copy_links[ordinal]
                    links = ()
                    if port.subject == 'created':
                        # The named child already requires its creator's success.
                        child = assignment.single(value.copy_result, {'object'})
                        if child.event != 'token-created' or not child.receipt:
                            raise ValueError('A copy needs its admitted token creation')
                        links = (child.receipt,)
                    effect = Effect(output=port, **extras)
                elif self.independent_prerequisites and isinstance(value, ev.GrantResult) and value.inherit:
                    from pipeline.transforms.strategy.ability_inheritance import admit_grant

                    effect, links = admit_grant(a, value, extras), ()
                elif (
                    isinstance(value, ev.MissingResult)
                    and paid
                    and paid['cost'].mana
                    and not paid['cost'].model_dump(exclude={'mana'}, exclude_defaults=True)
                    and base['trigger']
                    and len(values) == 1
                    and not (
                        value.mode or value.guards or value.after or value.result_id or value.check or value.requires
                    )
                ):
                    # A supported trigger and price remain observable without
                    # manufacturing any outcome for the unavailable instruction.
                    self.gap(
                        n,
                        value.unavailable,
                        pointer=self.effect_pointer(index, ordinal),
                        code='declared-unavailable',
                        author=True,
                    )
                    effect, links = Effect(output=None, **extras), ()
                else:
                    projected = assignment.project_group(a, value)
                    if isinstance(projected, ev.CreatureCopy) and isinstance(projected.original, p.Ref):
                        from pipeline.transforms.strategy.provision_copies import entry_original

                        # Only the projection uses the selector. Keep the named binding on both copy ports.
                        selector_object = entry_original(a, projected.original)
                        assignment.single(projected.original, {'object'})
                        projected = projected.model_copy(update={'original': selector_object})
                    if base.get('_mana_creator') and isinstance(projected, ev.SpellCopy):
                        extras['_paid_cast'] = base['trigger']
                    exile_route = (index, ordinal) in self.movements
                    if failure := self.movements.get((index, ordinal)):
                        raise failure
                    if exile_route:
                        projected, extras = immediate_exile.project_movement(projected, extras)
                    effect, links = lower(
                        projected,
                        assignment,
                        extras,
                        self.tokens,
                        self.grants,
                        text=self.lines[n - 1],
                        kind=a.kind,
                        player_link=player_link,
                        exile_route=exile_route,
                        entry_targets=entry_targets,
                        declined=CANONICAL and bool(on_payment),
                    )
                    effect = sacrifice_control(a, effect, value.result_id, departure=bool(base.get('_aura_departure')))
                output = effect.output
                if after and not output and not isinstance(value, ev.RuleResult):
                    raise ValueError('An ordered prerequisite requires an executable output')
                dealer = output.dealer_from if isinstance(output, DealerEndpoint) else ()
                self.check(selection_base(a, value.mode, base), effect, number)
                owner, source_ordinal = self.owners.get((index, ordinal), (index, ordinal))
                key = append(
                    effect,
                    Receipt(
                        ability=owner,
                        route=route,
                        effect=source_ordinal,
                        choice_from=choice,
                        trigger_checks=checks,
                        created_from=links,
                        after=self._required_results(value, after, links, receipts),
                        after_filters=after_filters,
                        player_link=player_link,
                        dealer_from=dealer,
                    ),
                )
                # Propagate an alias to its original selected participant, independent
                # of later zone transitions and of the result's local spelling.
                selectors = tuple(dict.fromkeys(root for link in links for root in roots.get(link, ())))
                if output and _moves_selection(output):
                    moved.update(selectors)
                roots[key] = selectors
                if value.optional is True and value.result_id:
                    offers[value.result_id] = value, key
                    offer_guards[key] = holder_guards
                if value.result_id and output and isinstance(value, (ev.CreatureCopy, ev.SpellCopy)):
                    from pipeline.transforms.strategy.provision_copies import copy_supplies

                    supplies = copy_supplies(value, assignment, key)
                    scope.put(value.result_id, supplies)
                    if not value.mode and not scope.row:
                        exports[value.result_id] = supplies
                elif value.result_id and output:
                    role = 'found' if isinstance(value, ev.SearchResult) and value.found else 'subject'
                    if isinstance(value, (ev.DamageResult, ev.AttachmentResult)):
                        role = 'recipient'
                    kind = 'player' if output.subject == 'player' else 'object'
                    fields = output.model_dump(include={'actor', 'subject', 'origin', 'destination'})
                    if isinstance(value, ev.SearchResult) and value.found:
                        fields['destination'] = value.found.destination
                    supply = Supply(
                        kind, fields, role, value.mode, assignment.row, key, output.event, selected_by=selectors
                    )
                    scope.publish_result(value.result_id, supply, exports)
            except immediate_exile.MovementViolations as error:
                # The independent operand diagnostics already exist. Preserve
                # the original gap and reference blocking at the failed port.
                self._record_gap(n, f'Effect {ordinal + 1}: {error}')
            except ValueError as error:
                self.gap(
                    n if n <= len(self.lines) else a.line,
                    f'Effect {ordinal + 1}: {_reason(error)}',
                    pointer=self.effect_pointer(index, ordinal),
                    error=error,
                    code='invalid-effect',
                    scoped_effect=(
                        self.owners.get((index, ordinal), (index, ordinal)) if isinstance(error, _CrossScope) else None
                    ),
                )
        if empty_names and not effects and values and all(_uses_empty(value, empty_names) for _, value in values):
            lines = {a.line, *(value.line or a.line for _, value in values)}
            # A no-op still needs printed evidence and cannot account for an
            # unrepresented payment. Preserve every original source and declaration.
            if not (base.get('cost') or base.get('casting') or paid) and all(
                re.search(r'\b(?:0|zero)\b', _printed(self.lines[n - 1]).casefold()) for n in lines
            ):
                self.empty_lines.update(lines)
        if not effects and bindings is not None and self.independent_price(a):
            # Route the verified header through normal payment checks. No
            # result name, selection or derived outcome may escape this route.
            append(Effect(output=None), Receipt(ability=index, route=route))
        if effects:
            if price:
                # Keep the original declaration on the owning receipt even when
                # the first surviving result belongs to another paragraph.
                key = next(iter(receipts))
                receipts[key] = receipts[key].model_copy(update={'price': price})
            if CANONICAL and base['moves_library'] is None:
                from pipeline.transforms.strategy.movement_evidence import bound_library_move

                if any(e.output and bound_library_move(e.output) for e in effects):
                    base['moves_library'] = True
            self.commit(base, effects, receipts, bindings)
            self.evidence.update(receipts)
            self.number += 1
        return exports

    def _admit_spell(self, index: int, a: ac.SpellAbility, values: list[tuple[int, ev.Effect]]) -> None:
        try:
            self.exports.update(self.route(index, a, 0, None, None, values))
        except ValueError as error:
            self.gap(a.line, _reason(error), pointer=f'/abilities/{index}', error=error)

    def _actions(self) -> Iterator[tuple[int, ac.Ability]]:
        """One printed additional cost can govern several spell paragraphs.

        Combine only compatible declarations. Preserve each effect's original
        coordinates so its evidence cannot migrate to the header paragraph.
        """
        shared: dict[int, list[tuple[int, ac.SpellAbility]]] = {}
        for i, a in self.declarations.items():
            if isinstance(a, ac.SpellAbility) and a.line in self.casts:
                shared.setdefault(self.casts[a.line], []).append((i, a))
        for i, a in self.declarations.items():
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
                    or (not CANONICAL and row.moves_library != a.moves_library)
                    for _, row in group
                )
            ):
                for owner, row in group:
                    self.gap(
                        row.line,
                        'No unique compatible payment for the spell paragraphs',
                        pointer=f'/abilities/{owner}',
                        code='shared-price',
                        expected=(
                            'One shared mandatory cost. Paragraphs must have no independent choices, payments, '
                            'participants, requires or source_clause.'
                            if CANONICAL
                            else 'One shared mandatory cost. Paragraphs must agree on moves_library and have no '
                            'independent choices, payments, targets, requires or source_clause.'
                        ),
                        observed=f'Lines {[r.line for _, r in group]}, prices {[(p.id, p.optional) for p in prices]}',
                    )
                continue
            effects = []
            for owner, row in group:
                if row.additional:
                    self.price_owners[i] = owner
                for j, e in enumerate(row.effects):
                    self.owners[i, len(effects)] = (owner, j)
                    effects.append(
                        e.model_copy(
                            update={'line': e.line or row.line, 'conditions': [*row.conditions, *e.conditions]}
                        )
                    )
            yield i, group[0][1].model_copy(update={'effects': effects, 'conditions': [], 'additional': prices[0]})

    def _custom_token(self, index: int, creation: ac.TokenCreation) -> tuple[dict, TokenSpec]:
        """Check each maker citation before sharing a normalized definition."""
        from pipeline.transforms.strategy.token_evidence import quoted, repeated_keyword, verify_identity

        token = creation.token
        uses = {
            e.line or a.line
            for a in self.doc.abilities
            for e in a.effects
            if isinstance(e, ev.TokenResult) and e.definition == creation.definition
        }
        prefix = f'/tokens/{index}/token'

        def compile_holder(holder: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
            try:
                return self.custom(holder)
            except IncompleteToken as error:
                # A complete quotation can preserve the maker. Keep the local
                # causes in either case, without turning them into card gaps.
                if uses:
                    self.diagnostics.extend(issue.nested(prefix) for issue in error.diagnostics)
                    # A capture refers to an outer assignment, so its evidence
                    # belongs to each maker rather than to any local token line.
                    self.diagnostics.extend(
                        Diagnostic(
                            'token-capture',
                            line,
                            f'{prefix}/captures/{i}',
                            'Token capture has no outer assignment',
                            'Bind this role at the creation site or report the unavailable relationship.',
                            capture.id,
                        )
                        for i, capture in enumerate(token.captures)
                        for line in sorted(uses)
                    )
                raise

        if not token.lines or any(n > len(self.lines) for n in uses):
            return compile_holder(token)
        citations = {self.lines[n - 1] for n in uses}
        owners = [a for a in self.doc.abilities if a.line in uses]
        owner = owners[0] if len(uses) == len(owners) == 1 and self.independent_prerequisites else None
        if repeated_keyword(creation, citations, owner):
            return compile_holder(token.model_copy(update={'lines': []}))
        try:
            fields, spec = compile_holder(token)
        except ValueError:
            # Keep the source declaration intact. A failed holder contributes
            # no local edges, even if one payment or result compiled alone.
            spec = quoted(token, citations)
            fields, _ = self.custom(token.model_copy(update={'abilities': []}))
        else:
            if spec.has_actions:
                return fields, spec
            try:
                spec = quoted(token, citations)
            except ValueError:
                return fields, spec
        verify_identity(token, citations)
        for n in sorted(uses):
            self.gap(
                n,
                'Unsupported action on the created token',
                pointer=f'{prefix}/abilities',
                code='token-ability',
                expected='The quoted actions must compile on the token holder.',
                observed=creation.definition,
            )
        return fields, spec

    def _movement_diagnostic(self, index: int, position: int, failure: RuleViolation) -> Diagnostic:
        """Undo the paragraph and citation concatenations in _actions by position.

        A shared citation can fail on several operations. Attribute it once to
        the submitted paragraph, even when a local citation has the same text.
        """
        owner, local = self.owners.get((index, position), (index, position))
        row = self.declarations[owner]
        effect = row.effects[local]
        line = effect.line or row.line
        pointer = self.effect_pointer(index, position)
        issue = describe(line, pointer, str(failure), error=failure)
        if (index, position) not in self.owners or not failure.suffix.startswith('/conditions/'):
            return issue

        offset = int(failure.suffix.removeprefix('/conditions/'))
        if offset < len(row.conditions):
            line = row.line
            pointer = f'/abilities/{owner}'
            value = row.conditions[offset]
        else:
            offset -= len(row.conditions)
            value = effect.conditions[offset]
        suffix = f'/conditions/{offset}'
        return replace(issue, line=line, pointer=pointer + suffix, observed=f'{suffix}={value!r}')

    def _inspect_movements(self, index: int, ability: ac.Ability) -> None:
        """Attribute independently knowable faults even when binding later fails."""
        from pipeline.transforms.strategy import immediate_exile

        for positions, error in immediate_exile.inspect_movements(ability, self.lines):
            for position in positions:
                self.movements.setdefault((index, position), error)
            if isinstance(error, immediate_exile.MovementViolations):
                for position, cause in error.failures:
                    issue = self._movement_diagnostic(index, position, cause)
                    if issue not in self.diagnostics:
                        self.diagnostics.append(issue)

    def visit(self) -> None:
        """Resolve source identity and participant scope once, in declaration order."""
        actions = self.declarations.values()
        grant_refs = {
            (e.granted_ability, e.line or a.line)
            for a in actions
            for e in a.effects
            if isinstance(e, ev.GrantResult) and e.granted_ability
        }
        # Exclude an invented source before it can duplicate names or join a
        # shared cast. Embedded clauses, linked triggers and quoted grants
        # have separate source checks. Static rules can have distinct scopes
        # on one line, such as grants in different zones.
        for index, a in list(self.declarations.items()):
            if a.occurrence == 1 or a.source_clause or (a.id, a.line) in grant_refs:
                continue
            if isinstance(a, ac.TriggeredAbility) and a.created_by:
                continue
            if isinstance(a, ac.StaticAbility) and any(
                isinstance(other, ac.StaticAbility)
                and other.line == a.line
                and other.occurrence == a.occurrence - 1
                and other.effects != a.effects
                for other in actions
            ):
                continue
            self.gap(
                a.line,
                'No separate source for this ability occurrence',
                pointer=f'/abilities/{index}/occurrence',
                code='ability-occurrence',
                expected='Use occurrence 1 for the line itself. Cite a distinct embedded ability separately.',
                observed=str(a.occurrence),
            )
            del self.declarations[index]
        self.results = Counter(e.result_id for a in actions for e in a.effects if e.result_id)
        identities = Counter((a.line, a.source_clause, a.occurrence) for a in actions)
        token_names = Counter(t.definition for t in self.doc.tokens)
        for index, t in enumerate(self.doc.tokens):
            if token_names[t.definition] == 1:
                try:
                    self.tokens[t.definition] = self._custom_token(index, t)
                except ValueError:
                    # The using result will report a missing token on its maker's line.
                    continue
        granted = {name for name, _ in grant_refs}
        ids = Counter(a.id for a in actions if a.id)
        for index, a in self.declarations.items():
            if a.id and a.id in granted and ids[a.id] == 1:
                try:
                    self.grants[a.id] = self.grant_definition(a)
                except ValueError as error:
                    # An invalid reference on another line cannot claim an
                    # independent action. Never release a rejected quotation.
                    if not a.source_clause and (a.id, a.line) not in grant_refs:
                        granted.remove(a.id)
                        continue
                    self.gap(a.line, _reason(error), pointer=f'/abilities/{index}', error=error)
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
                self.gap(
                    a.line,
                    'One ability cannot cite results on different faces',
                    pointer=f'/abilities/{index}/effects',
                    code='face-scope',
                )
                continue
            if a.id and ids[a.id] > 1:
                self.gap(
                    a.line,
                    'Duplicate ability identifier',
                    pointer=f'/abilities/{index}/id',
                    code='duplicate-ability',
                    expected='One declaration per ability id.',
                    observed=f'{a.id!r} names {ids[a.id]} abilities.',
                )
                continue
            if a.id in granted and not isinstance(self.grants.get(a.id), (ac.StaticAbility, ac.ActivatedAbility)):
                continue
            if identities[a.line, a.source_clause, a.occurrence] != 1:
                self.gap(
                    a.line,
                    'Ambiguous ability citation',
                    pointer=f'/abilities/{index}/occurrence',
                    code='ambiguous-ability',
                    expected='A unique combination of line, source_clause and occurrence.',
                    observed=f'line={a.line}, occurrence={a.occurrence}',
                )
                continue
            try:
                a = self.prepare(a)
            except ValueError as error:
                self.gap(a.line, _reason(error), pointer=f'/abilities/{index}', error=error)
                continue
            self._inspect_movements(index, a)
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
            used.update(e.unless_controller_pays for e in a.effects if isinstance(e, ev.CounterUnlessPaid))
            # A result can itself be the offered price (CR 118.12). Keep
            # both commands on the same route and verify the reference there.
            offers = {e.result_id for e in a.effects if e.optional is True and e.result_id}
            unused = [payment.id for payment in a.payments if payment.id not in used]
            if unused:
                try:
                    if declined_payment(a, self.lines[a.line - 1]):
                        unused = []
                    else:
                        self.gap(
                            a.line,
                            'Unlinked contingent payment',
                            pointer=f'/abilities/{index}/payments',
                            code='unlinked-payment',
                            expected='Link each payment id to its dependent effects.',
                            observed=f'Unused: {unused!r}',
                        )
                except ValueError as error:
                    self.gap(a.line, _reason(error), pointer=f'/abilities/{index}', error=error)
                    continue
            for i, e in enumerate(a.effects):
                n = e.line or a.line
                if n <= len(self.lines):
                    try:
                        _, local = self.owners.get((index, i), (index, i))
                        verify_link(a, i, self.lines[n - 1], local_index=local, source_card=self.card)
                    except ValueError as error:
                        self.gap(
                            n, _reason(error), pointer=self.effect_pointer(index, i), error=error, code='payment-link'
                        )
                        continue
                # An unrestricted target says nothing about a payer's decision.
                # Withhold the counter before it can supply derived events.
                # A separate casting-price line cannot make a counter contingent.
                # Archived contracts keep their historical partial recovery.
                if (
                    CANONICAL
                    and isinstance(e, ev.CounterResult)
                    and e.payment is None
                    and any(price.id in unused and price.optional and price.line == n for price in a.payments)
                ):
                    continue
                label = e.payment
                linkage = linked_exile.binding_of(e)
                if linkage:
                    ref = linkage.library
                    named = [item for item in actions if item.id == ref.ability]
                    if (
                        len(named) != 1
                        or sum(
                            isinstance(out, ev.ObjectResult)
                            and out.event == 'card-exiled'
                            and out.result_id == ref.result
                            for out in named[0].effects
                        )
                        != 1
                    ):
                        # Only the library route needs this supplier. A previous
                        # payment on this holder remains an independent deposit.
                        self.gap(
                            n,
                            'Missing or ambiguous linked exile supplier',
                            pointer=self.effect_pointer(index, i) + BINDING_POINTER + '/library',
                            code='linked-exile-source',
                            expected='Name one library exile on a different ability of this source.',
                            observed=f'{ref.ability}.{ref.result}',
                        )
                if label in offers or linkage is not None:
                    if (cast and label == cast.id) or any(pmt.id == label for pmt in a.payments):
                        self.gap(
                            n,
                            'Ambiguous result and payment name',
                            pointer=self.effect_pointer(index, i) + '/payment',
                            code='payment-collision',
                            observed=f'payment={label!r}',
                        )
                        continue
                    label = None
                elif cast and label == cast.id:
                    if any(payment.id == label for payment in a.payments):
                        self.gap(
                            a.line,
                            'Ambiguous casting payment',
                            pointer=self.effect_pointer(index, i) + '/payment',
                            code='casting-payment',
                            observed=f'payment={label!r}',
                        )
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
                        self.gap(
                            a.line,
                            'Invalid continuation line',
                            pointer=self.effect_pointer(index, i) + '/line',
                            code='invalid-continuation',
                            observed=str(n),
                        )
                        continue
                    if local:
                        self._admit_spell(index, a, local)
                        local = []
                    self._admit_spell(index, a.model_copy(update={'line': n}), [(i, e)])
                if local:
                    self._admit_spell(index, a, local)
                groups.pop(None, None)
            # A price belongs to the declaration. Resolve each group once
            # before alternative triggers fan out into independent actions.
            checked = []
            for label, values in groups.items():
                payment = None
                if label:
                    try:
                        options = [pmt for pmt in a.payments if pmt.id == label]
                        if len(options) != 1 or options[0].line != a.line:
                            raise RuleViolation(
                                'Missing or ambiguous payment',
                                code='payment-scope',
                                expected=f'One payment with id {label!r} on the owning line {a.line}.',
                                observed=f'Payment ids and lines: {[(p.id, p.line) for p in a.payments]!r}',
                            )
                        fields = _cost(options[0])
                        proof = self.check_price(a, options[0], fields['cost'], tuple(fields['sacrifice_guards']))
                        if proof:
                            fields['cost'] = proof.cost
                        payment = _instruction_cost(fields, proof.bindings if proof else None)
                        if CANONICAL and proof:
                            payment['price_bindings'] = proof.restrictions
                    except ValueError as error:
                        # Distinct prices can fail the same check. If the
                        # named price is absent, cite the references to it.
                        pointers = [
                            f'/abilities/{index}/payments/{i}' for i, pmt in enumerate(a.payments) if pmt.id == label
                        ] or [self.effect_pointer(index, i) + '/payment' for i, _ in values]
                        for pointer in pointers:
                            self.gap(a.line, _reason(error), pointer=pointer, error=error, code='invalid-payment')
                        continue
                checked.append((payment, values))
            for route, entry in enumerate(routes):
                for payment, values in checked:
                    try:
                        new = self.route(index, a, route, entry, payment, values)
                        for name, supplies in new.items():
                            exported.setdefault(name, []).extend(supplies)
                    except _TriggerGap as error:
                        gap = ac.Gap(line=a.line, reason=_reason(error))
                        if len(routes) > 1 and gap not in self.doc.unsupported:
                            self.partial_triggers.setdefault(index, set()).add(gap)
                        self.gap(
                            a.line,
                            gap.reason,
                            pointer=f'/abilities/{index}/triggers/{route}'
                            if isinstance(a, ac.TriggeredAbility)
                            else f'/abilities/{index}',
                            error=error,
                            code='invalid-trigger',
                        )
                    except ValueError as error:
                        self.gap(a.line, _reason(error), pointer=self._route_pointer(index, a, error), error=error)
            self.exports.update(exported)
        # corpus_rules.resolve expands every matching printed list member at once.
        # A second receipt can corroborate a distinct position, never create more triggers.
        expanded: set[tuple[int, str, int, str]] = set()
        for ki, keyword in enumerate(self.doc.keywords):
            try:
                use = self.keyword_use(keyword)
                if use.name == 'cumulative-upkeep' and use.clause:
                    # A separately cited fee must be the entire printed price.
                    # The shared keyword rule still verifies and expands the full line.
                    printed = _printed(self.lines[keyword.line - 1])
                    if printed.partition('—')[2] == use.clause:
                        use = use.model_copy(update={'clause': printed})
                # Expansion can supply several actions from one keyword. Only printed
                # list members can justify a higher source occurrence.
                if keyword.occurrence > 1:
                    items = printed_keyword_items(self.lines[keyword.line - 1])
                    if keyword.occurrence > len(items):
                        self.gap(
                            keyword.line,
                            'Keyword occurrence exceeds the printed list',
                            pointer=f'/keywords/{ki}/occurrence',
                            code='keyword-occurrence',
                            expected=f'At most {len(items)} printed keyword occurrences on this line.',
                            observed=str(keyword.occurrence),
                        )
                        continue
                remaining = set()
                if (
                    CANONICAL
                    and isinstance(keyword.keyword, ac.PrintedKeyword)
                    and use.clause
                    and not (keyword.id or keyword.conditions or keyword.requires or keyword.source_clause)
                ):
                    claim = keyword.line, use.name, keyword.occurrence, use.clause
                    if claim in expanded:
                        expanded.remove(claim)
                        continue
                    members = printed_keyword_items(self.lines[keyword.line - 1])
                    if keyword.occurrence <= len(members) and members[keyword.occurrence - 1] == use.clause:
                        remaining = {
                            (keyword.line, use.name, i, text)
                            for i, text in enumerate(members, 1)
                            if i > keyword.occurrence and text.casefold() == use.receipt
                        }
                self.keyword(keyword, use)
                expanded.update(remaining)
                self.number += 1
            except ValueError as error:
                self.gap(keyword.line, _reason(error), pointer=f'/keywords/{ki}', error=error, code='keyword')


class _Compiler(Routes):
    """Project the verified assignments into the instruction reader."""

    def __init__(self, doc: ac.Extraction, lines: list[str], name: str, *, token_definition: bool):
        super().__init__(doc, lines, name, token_definition=token_definition)
        self.rows: list[Action] = []

    def prepare(self, a: ac.Ability) -> ac.Ability:
        if a.restrictions or any(effect.restrictions for effect in a.effects):
            raise ValueError('Static restrictions require direct graph construction')
        if any(isinstance(effect, ev.AttackingEntryResult) for effect in a.effects):
            raise ValueError('An entry tied to the attacked player requires direct graph construction')
        if any(isinstance(effect, ev.RuleResult) for effect in a.effects):
            raise ValueError('A typed provision requires the direct graph builder')
        # The archived instruction reader cannot suppress a displaced result.
        # Do not present the original and replacement as independent actions.
        if any(isinstance(effect, ev.ReplacementResult) for effect in a.effects):
            raise ValueError('Replacement evidence requires direct graph construction')
        return a

    def custom(self, token: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
        return _custom(token)

    def keyword(self, citation: ac.Keyword, use: keyword_rules.KeywordUse) -> None:
        self.admit(Action(line=citation.line, keyword=use), {})

    @staticmethod
    def _project(effect: Effect) -> Effect:
        output = effect.output
        if isinstance(output, DealerEndpoint):
            port = Endpoint.model_validate(output.model_dump(exclude={'dealer_from'}))
            return Effect.model_validate({**effect.model_dump(by_alias=True), 'output': port})
        return effect

    def check(self, base: dict, effect: Effect, number: int) -> None:
        if not effect.earthbend and not base.get('casting') and not base.get('missing_trigger'):
            trial = Action(effects=[self._project(effect)], **base)
            for branch in trial.expand(
                number, self.lines, source_name=self.name, continuations=_continuations(trial, self.lines)
            ):
                qualify_branch(branch, self.lines[branch.line - 1])
                if branch.missing_response(self.lines):
                    raise ValueError('Counter omits its targeting restriction')

    def commit(
        self, base: dict, effects: list[Effect], receipts: dict[str, Receipt], bindings: PaymentBindings | None
    ) -> None:
        if bindings:
            # The owner also identifies derived payment branches in compile().
            key = next(iter(receipts))
            receipts[key] = receipts[key].model_copy(update={'bindings': bindings})
        base.pop('_verified_cast', None)
        self.admit(Action(effects=[self._project(e) for e in effects], **base), receipts)

    def snapshot(self) -> ResolvedCard:
        return ResolvedCard(
            instructions=self.rows,
            unsupported=sorted({g.line for g in self.gaps}),
            ignored=sorted(
                n for n in {*self.doc.ignored, *self.empty_lines} if not any(g.line == n for g in self.gaps)
            ),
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

    def admit(self, row: Action, receipts: dict[str, Receipt]) -> None:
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

    def creator(self, a: ac.TriggeredAbility, line: int) -> str:
        """A later step can depend on the earlier action without reusing its selected object."""
        ref = a.created_by
        if not ref or not isinstance(ref.origin, str) or ref.via or ref.role not in (None, 'action'):
            raise ValueError('Missing or ambiguous creator for a delayed trigger')
        raw, _ = review(self.snapshot().compile(), self.lines, self.events)
        keys = []
        for b in raw.supported_branches(self.lines, independent_effects=True, verified=self.snapshot().prices()):
            receipt = self.evidence.get(b.branch)
            if not receipt or receipt.effect is None or b.line != line or not b.output:
                continue
            source = self.doc.abilities[receipt.ability]
            if (
                isinstance(source, ac.SpellAbility)
                and source.id == ref.origin
                and source.line == line
                and not (b.cost or b.mode or b.conditions or b.requires or source.choices or source.additional)
            ):
                keys.append(b.branch)
        if len(keys) != 1:
            raise ValueError('No unique admitted spell result for this delayed trigger')
        return keys[0]

    def run(self) -> ResolvedCard:
        self.visit()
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


def validate_citations(extraction: ac.Extraction, lines: list[str]) -> None:
    """An ignored line cannot supply an ability or be counted twice."""
    cited = {a.line for a in [*extraction.abilities, *extraction.keywords, *extraction.unsupported]}
    ignored = set(extraction.ignored)
    if any(n > len(lines) for n in cited | ignored) or len(ignored) != len(extraction.ignored) or cited & ignored:
        raise ValueError('Invalid or conflicting numbered source lines')


def resolve_card(
    extraction: ac.Extraction, lines: list[str], *, source_name: str, token_definition: bool = False
) -> ResolvedCard:
    """Compile a structurally valid response against its exact numbered face lines."""
    if CANONICAL:
        raise ValueError('Canonical declarations require the direct graph builder')
    validate_citations(extraction, lines)
    return _Compiler(extraction, lines, source_name, token_definition=token_definition).run()


# Keep the public compiler entrypoint for offline diagnostics.
compile_abilities = resolve_card
