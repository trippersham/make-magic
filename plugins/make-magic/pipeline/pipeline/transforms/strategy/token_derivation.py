"""Bind verified token instructions to holders before the ordinary Event join.

A token row stands for the output of one branch, with multiplicity. Distinct
creation routes can share copiable values while retaining their own identities.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation
from pipeline.transforms.strategy.fragments import _SUPERTYPES, compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.mana_rules import ManaProduction
from pipeline.transforms.strategy.token_card import TokenCard, token_name
from pipeline.transforms.strategy.token_rules import Definition, Life, Mana, TokenSpec, definitions

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


class Death(BaseModel):
    """Optional evidence for one death. All references are zero-based deck positions."""

    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    victim: int = Field(ge=0)
    actor: Literal['you', 'opponent'] | None = None
    dealer: int | None = Field(default=None, ge=0)
    damaged: int | None = Field(default=None, ge=0)
    dealer_controller: Literal['you', 'opponent'] | None = None
    this_turn: bool | None = None

    def observe(self, cards: list[dict]) -> Observation:
        facts = self.model_dump(exclude_none=True)
        facts['object'] = facts.pop('victim')
        facts['token'] = False  # A deck position identifies a printed card, never a created holder.
        objects = {}
        for role in ('object', 'dealer', 'damaged'):
            if role in facts:
                index = facts[role]
                if index >= len(cards):
                    raise ValueError(f'{role} lies outside the deck')
                facts[role] = str(index)
                objects[str(index)] = cards[index]
        return Observation('permanent-dies', facts, objects)


@dataclass(frozen=True)
class ManaRoute:
    """The maker supplies an intrinsic ability. A continuous grant has a different source."""

    source: AbilityKey
    ability: Mana


@dataclass(frozen=True)
class Token:
    """A created holder with provenance. An original can be a deck object or a token maker."""

    maker: AbilityKey
    type_line: str
    actor: Literal['you', 'opponent', 'either']
    quantity: int | None
    tapped: bool | None
    rules: tuple[str, ...]
    power: int | None
    toughness: int | None
    keywords: tuple[str, ...] = ()
    original: int | AbilityKey | None = None
    mana: tuple[ManaRoute, ...] = ()
    life: Life | None = None

    colors: tuple[str, ...] | None = None
    mana_value: float | None = None
    name: str | None = None
    unresolved_rule: bool = False
    card_id: str | None = None
    mana_cost: str | None = None

    def subject(self) -> dict:
        """Only copiable characteristics may qualify filters on the new holder."""
        return {
            'name': token_name(self.name, self.type_line) if self.card_id else self.name or self.type_line,
            'type_line': self.type_line,
            'power': self.power,
            'toughness': self.toughness,
            'cmc': self.mana_value,
            **({'mana_cost': self.mana_cost} if self.mana_cost is not None else {}),
            'colors': list(self.colors) if self.colors is not None else None,
        }

    def can_pay_sacrifice(self, result: Ability) -> bool | None:
        """Check the object for a single sacrifice requirement, not the entire payment."""
        if self.unresolved_rule or not result.cost or result.cost.sacrifice is None:
            return None
        return conjunction(
            (
                None if self.actor == 'either' else self.actor == 'you',
                result.cost.sacrifice_token is not False,
                compile_fragment(result.cost.sacrifice)(self.subject()),
            )
        )


@dataclass(frozen=True)
class Candidate:
    """One surviving object as seen by a selection at resolution."""

    card: dict
    actor: Literal['you', 'opponent', 'either'] | None
    token: bool | None
    maker: AbilityKey | None = None


def selection_result(
    action: Ability, remaining: list[Candidate] | None, *, paid: bool | None = None, mode: str | None = None
) -> bool | None:
    """Can this instruction copy any of the supplied survivors?

    None means missing evidence. An empty list asserts that none survived.
    A payment premise covers the cost on this branch only.
    """
    rule = definitions().get(action.rule or '')
    if not rule or not rule.selection:
        return None
    if paid is False:
        return False
    checks = []
    if action.mode:
        checks.append(None if mode is None else mode == action.mode)
    if action.cost or action.ability_line:
        checks.append(paid)
    match = None if remaining is None else False
    for obj in remaining or ():
        result = conjunction(
            (
                obj.token,
                True if action.template is None else None if obj.maker is None else obj.maker == action.template,
                None if obj.actor in (None, 'either') else obj.actor == rule.controller,
                compile_fragment(rule.selection)(obj.card),
            )
        )
        if result is True:
            match = True
            break
        if result is None:
            match = None
    return conjunction((*checks, match))


def _granted(token: Token, grants: list[Ability]) -> tuple[ManaRoute, ...]:
    routes = []
    for grant in grants:
        if not grant.output or not grant.mana:
            continue
        # A battlefield token cannot exile itself from hand. CR 605.1a excludes loyalty abilities.
        cost = grant.mana.cost
        if cost.exile_self_from_hand or cost.loyalty is not None:
            continue
        holder = str(grant.position)
        obs = Observation(
            grant.output.event,
            {'source': holder, 'object': 'token', 'actor': token.actor, 'token': True, 'origin': 'battlefield'},
            {'token': token.subject()},
        )
        if obs.check(grant.output, holder=holder, producer=True) is True:
            routes.append(ManaRoute(grant.key, grant.mana))
    return tuple(routes)


def token_mana_abilities(
    tokens: Iterable[Token], sources: dict[AbilityKey, Ability], *, grants_only: bool = False
) -> Iterator[Ability]:
    """One activation per verified route on each holder, independent of creation and multiplicity."""
    for token in tokens:
        for route in token.mana:
            if grants_only and route.source == token.maker:
                continue
            source = sources[route.source]
            mana = route.ability
            granted = route.source != token.maker
            producer = Ability(
                source.card,
                source.position,
                source.line,
                f'token-mana@{source.branch}',
                source.evidence,
                source.oracle_id,
                output=Endpoint(event='mana-produced', subject='self', actor=token.actor, fragment='', token=True),
                holder=token.maker,
                granted_by=route.source if granted else None,
                conditions=source.conditions if granted else (),
                rule=source.rule,
                kind='activated',
                cost=mana.cost,
                is_mana_ability=True,
                production=ManaProduction(symbol=mana.symbol, spell_filter=mana.spell_filter),
            )

            if CANONICAL and granted:
                # The producer key includes both the grant and its recipient. Each
                # quoted definition supplies one activation in that scope.
                action = (producer.key, 1)
                producer = replace(producer, action_id=action, payment_id=action)
            yield producer


def _intrinsic_keywords(refs: list[Ability], original: int | None) -> tuple[str, ...]:
    # A printing's keyword index can include grants to other objects. Copy
    # only keyword properties of the identified original (CR 707.2).
    if original is None:
        return ()
    return tuple(
        ref.property_name
        for ref in refs
        if ref.position == original
        and ref.holder is None
        and ref.granted_by is None
        and ref.property_name
        and ref.keyword_rule == ref.property_name
    )


def death_copy_type(exception: str, original: dict) -> str:
    """CR 205.4b, 707.9. Replacing card types and subtypes preserves supertypes."""
    head = original.get('type_line', '').partition('—')[0]
    supers = [word for word in head.split() if word.casefold() in _SUPERTYPES]
    return ' '.join([*supers, exception])


def _copied_mana(source: Ability, victim: int, refs: list[Ability]) -> Iterator[Ability]:
    """Keep a complete self-tap mana action separate from the added activation."""
    from pipeline.transforms.strategy.ability_compiler import simple_mana
    from pipeline.transforms.strategy.token_rules import Cost

    for ref in refs:
        if (
            ref.position != victim
            or ref.holder
            or ref.granted_by
            or not ref.production
            or not ref.declaration
            or len(ref.declaration.effects) != 1
            or not simple_mana(ref.declaration, ref.printed_result)
            or ref.conditions
            or not ref.is_mana_ability
            or ref.cost != Cost(tap=True)
            or not ref.payment_id
        ):
            continue
        prices = [
            p
            for p in refs
            if p.payment_id == ref.payment_id
            and p.payment_component
            and p.declaration is ref.declaration
            and p.source_id == ref.source_id
            and p.output
            and p.output.event == 'became-tapped'
            and p.output.subject == 'self'
        ]
        if len(prices) != 1:
            continue
        result = replace(ref, holder=source.key)
        action = (result.key, 1)
        for part in (*prices, result):
            # The copied action belongs to the token even when its creator
            # and the original permanent are on different sides.
            assert part.output and source.output
            port = part.output.model_copy(update={'actor': source.output.actor, 'token': True})
            yield replace(part, output=port, holder=source.key, action_id=action, payment_id=action)


def _inherited(source: Ability, victim: int, refs: list[Ability]) -> list[Ability]:
    """Rebind supported self-entry effects to the new object, never the dead creature."""
    result = []
    for ref in refs:
        trigger = ref.trigger
        if ref.position != victim or not trigger or trigger.subject != 'self':
            continue
        if trigger.event not in ('creature-enters-battlefield', 'permanent-enters-battlefield', 'artifact-enters'):
            continue
        if not ref.output or ref.output.subject != 'player' or ref.binds_input:
            continue
        result.append(
            replace(
                ref,
                holder=source.key,
                # The copy inherits the printed instruction, never the original object's payment.
                action_id=(source.key, ref.action_id[1]) if ref.action_id else None,
                payment_id=(source.key, ref.payment_id[1]) if ref.payment_id else None,
                trigger=trigger.model_copy(update={'event': 'permanent-enters-battlefield'}),
            )
        )
    return result


def granted_ward(refs: list[Ability], cards: list[dict]) -> Iterator[Ability]:
    """Instantiate the shared Ward rule once per qualifying printed holder and issuer."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy import corpus_triggers
    from pipeline.transforms.strategy.direct_graph import rule_edges

    for grant in refs:
        port = grant.output
        if not port or port.granted_keyword != 'ward' or not port.grant_amount:
            continue
        result = grant.printed_result
        if (
            not isinstance(grant.declaration, ac.StaticAbility)
            or grant.declaration.modifies
            or not isinstance(result, ev.GrantResult)
            or result.until != 'while-source-applies'
            or port.subject != 'deck'
            or port.actor != 'you'
            or port.origin != 'battlefield'
            or grant.holder
            or grant.granted_by
            or grant.requires
            or grant.after
            or grant.optional
            or grant.restrictions
        ):
            continue
        clause = f'Ward {{{port.grant_amount}}}'
        row = corpus_triggers.resolve('Ward', clause, 1)
        for position, card in enumerate(cards):
            if not card.get('name'):
                continue
            facts = {
                'source': grant.object_id,
                'object': str(position),
                'actor': 'you',
                'token': False,
                'origin': 'battlefield',
            }
            objects = {grant.object_id: cards[grant.position], str(position): card}
            if Observation(port.event, facts, objects).check(port, holder=grant.object_id, producer=True) is not True:
                continue
            for edge in rule_edges(row, [grant.evidence], card, position, 1, keyword='ward'):
                yield replace(
                    edge,
                    line=grant.line,
                    branch=f'grant@{grant.key}-{edge.branch}',
                    granted_by=grant.key,
                    action_id=(grant.key, position),
                    source_clause=clause,
                    conditions=(*grant.conditions, *edge.conditions),
                )


def _granted_fabricate(refs: list[Ability], cards: list[dict], gaps: set[int]) -> list[Ability]:
    """Derive the alternatives on each eligible printed holder, retaining the grant as evidence."""
    result = []
    for grant in refs:
        port = grant.output
        if not port or port.granted_keyword != 'fabricate':
            continue
        rule = definitions().get('fabricate')
        if not rule or not rule.type_line or not rule.trigger:
            gaps.add(grant.position)
            continue
        source = str(grant.position)
        for pos, card in enumerate(cards):
            if not card.get('name') or compile_fragment('t:creature')(card) is not True:
                continue
            facts = {'source': source, 'object': str(pos), 'actor': 'you', 'token': False, 'origin': 'battlefield'}
            obs = Observation(port.event, facts, {source: cards[grant.position], str(pos): card})
            eligible = obs.check(port, holder=source, producer=True)
            if eligible is None:
                gaps.add(grant.position)
            if eligible is not True:
                continue
            trigger = Endpoint(event=rule.trigger, subject='self', actor='you', fragment='', token=False)
            base = Ability(
                card['name'],
                pos,
                grant.line,
                f'grant@{grant.key}',
                grant.evidence,
                card.get('oracle_id'),
                trigger=trigger,
                granted_by=grant.key,
                keyword_rule=port.granted_keyword,
                conditions=(
                    *grant.conditions,
                    f'{grant.card} must grant Fabricate {port.grant_amount} as {card["name"]} enters.',
                ),
            )
            token = Endpoint(
                event='token-created', subject='created', actor='you', fragment='', token_type=rule.type_line
            )
            counters = Endpoint(event='counter-placed', subject='self', actor='you', fragment='')
            result.extend(
                (
                    replace(
                        base,
                        branch=base.branch + '-tokens',
                        mode='tokens',
                        output=token,
                        rule='fabricate',
                        quantity=port.grant_amount,
                    ),
                    replace(
                        base,
                        branch=base.branch + '-counters',
                        mode='counters',
                        output=counters,
                        relation='same',
                        counter_kind=rule.counter_kind,
                        quantity=port.grant_amount if CANONICAL else None,
                    ),
                )
            )
    return result


def expand_tokens(
    refs: list[Ability],
    cards: list[dict],
    observation: Observation | None,
    *,
    token_cards: dict[str, TokenCard] | None = None,
    bind: Callable[[Token, TokenCard, Ability, dict, set[int]], Iterable[Ability]] | None = None,
) -> tuple[list[Ability], list[Token], set[int]]:
    """Bind each custom holder once. Only a predefined token can follow it."""
    catalog = token_cards if token_cards is not None else {}
    gaps: set[int] = set()

    def intrinsic(routes: list[Ability], holders: list[Token]) -> list[Ability]:
        if bind is None:
            return []
        makers = {a.key: a for a in routes}
        bound: list[Ability] = []
        for token in holders:
            if token.card_id:
                maker = makers[token.maker]
                bound.extend(bind(token, catalog[token.card_id], maker, cards[maker.position], gaps))
        return bound

    # Only continuous grants qualify. Phase triggers can have a kind without an Event.
    grants = [
        a for a in refs if a.mana and a.output and a.output.event == 'ability-granted' and not a.trigger and not a.kind
    ]
    sources = [*refs, *_granted_fabricate(refs, cards, gaps)]
    abilities, tokens = _derive(sources, cards, observation, catalog, grants, gaps)
    bound = intrinsic(abilities, tokens)
    if any(a.output and a.output.event == 'token-created' for a in bound):
        # Do not revisit printed makers, selections or grants. A predefined
        # child supplies its own activation, never a third creation pass.
        bound, children = _derive(bound, cards, None, catalog, grants, gaps)
        bound.extend(intrinsic(bound, children))
        tokens.extend(children)
    abilities.extend(bound)
    return abilities, tokens, gaps


def template_condition(card: str, branch: str) -> str:
    """Explain which maker supplies the original token on a selection branch."""
    return f'A token from {card} ({branch}) must remain under your control.'


def _derive(
    refs: list[Ability],
    cards: list[dict],
    observation: Observation | None,
    token_cards: dict[str, TokenCard],
    grants: list[Ability],
    gaps: set[int],
) -> tuple[list[Ability], list[Token]]:
    """Derive bounded selection routes from admitted makers, then let the graph project entry."""
    from pipeline.transforms.strategy.replacement_rules import copied_source

    catalog = definitions()
    abilities = []
    tokens = []
    makers: list[tuple[Ability, Token]] = []
    selections: list[tuple[Ability, Definition]] = []
    for source in refs:
        # Intrinsic payments can cite the maker's rule without making another token.
        if source.holder and not (source.output and source.output.event == 'token-created'):
            abilities.append(source)
            continue
        rule = catalog.get(source.rule) if source.rule else None
        added = catalog.get(source.added_ability) if source.added_ability else None
        if (source.rule and not rule) or (source.added_ability and not added):
            gaps.add(source.position)
        if rule and rule.selection:
            selections.append((source, rule))
            abilities.append(source)
            continue
        out = source.output
        if not out or out.event != 'token-created' or not out.token_type:
            abilities.append(source)
            continue
        original = None
        lineage = copied_source(source)
        if source.keyword_rule == 'offspring':
            # CR 702.175. The printed holder supplies the copy, but the keyword
            # fixes its stats at 1/1 even when the original is larger.
            face = cards[source.position]
            types = face.get('type_line')
            if source.holder or source.granted_by or not types or '//' in types:
                gaps.add(source.position)
                abilities.append(replace(source, trigger=None, output=None))
                continue
            lineage = source.position
            out = out.model_copy(update={'token_type': types, 'token_colors': face.get('colors')})
            source = replace(source, output=out)
        if lineage is not None:
            # A copied permanent keeps its own mana cost. A generic token
            # definition would incorrectly make even a known copy cost zero.
            if not isinstance(lineage, int) or lineage != source.position:
                gaps.add(source.position)
                abilities.append(replace(source, trigger=None, output=None))
                continue
            original = lineage
            abilities.extend(_inherited(source, original, refs))
        elif rule and rule.type_line:
            out = out.model_copy(
                update={'token_power': rule.power, 'token_toughness': rule.toughness, 'token_colors': rule.colors}
            )
            source = replace(source, output=out)
        elif observation and source.trigger and source.trigger.event == observation.event:
            match = observation.check(source.trigger, holder=str(source.position))
            if match is False:
                abilities.append(replace(source, output=None))
                continue
            if match is True and rule:
                original = int(observation.facts['object'])
                abilities.extend(_inherited(source, original, refs))
        intrinsic = (ManaRoute(source.key, rule.mana),) if rule and rule.mana else ()
        copied = cards[original] if original is not None else {}
        keywords = _intrinsic_keywords(refs, original)
        if original is not None and rule and rule.trigger == 'permanent-dies':
            out = out.model_copy(update={'token_type': death_copy_type(out.token_type or '', copied)})
            source = replace(source, output=out)
            from pipeline.transforms.strategy.death_copy import DeathCopy

            if not CANONICAL or not isinstance(out, DeathCopy):
                abilities.extend(_copied_mana(source, original, refs))
        colors = copied.get('colors', out.token_colors)
        card = None
        if lineage is None and (not source.rule or (rule and rule.type_line)):
            # A death copy derives from its victim. An unverified rule has
            # no definition, even if its supplied type matches a known one.
            spec = rule.token_card if rule else source.token_card or TokenSpec()
            card = TokenCard.from_effect(
                out, spec, tuple(rule.clauses) if rule else (), partial=bool(rule and rule.partial)
            )
            if card.unsupported:
                gaps.add(source.position)
            # A plain Servo and a Fabricate Servo can share copiable
            # facts. Keep each citation, independent of maker order.
            known = token_cards.setdefault(card.card_id, card)
            if card.rules and card.rules != known.rules:
                token_cards[card.card_id] = replace(known, rules=tuple(sorted(set(known.rules) | set(card.rules))))
        token = Token(
            maker=source.key,
            type_line=out.token_type or '',
            actor=out.actor,
            quantity=source.quantity,
            tapped=source.tapped,
            rules=tuple(rule.clauses if rule else ()) + tuple(added.clauses if added else ()),
            power=out.token_power,
            toughness=out.token_toughness,
            keywords=card.keywords if card else keywords,
            mana_cost=copied.get('mana_cost'),
            original=original,
            mana=intrinsic,
            life=added.life if added else rule.life if rule else None,
            colors=card.colors if card else tuple(colors) if colors is not None else None,
            mana_value=card.mana_value if card else copied.get('cmc'),
            name=card.name if card else copied.get('name'),
            card_id=card.card_id if card else None,
            unresolved_rule=source.rule is not None and rule is None,
        )
        token = replace(token, mana=intrinsic + _granted(token, grants))
        tokens.append(token)
        if token.unresolved_rule:
            # Preserve the cited payment, type and independent grants for inspection.
            # The unverified instruction cannot support a join or another selection.
            abilities.append(replace(source, trigger=None, output=None))
        else:
            abilities.append(source)
            makers.append((source, token))

    # A second, distinct selection can choose an existing copy. Preserve
    # its maker key without recursively expanding repeated activations.
    def select(originals: list[tuple[Ability, Token]]) -> list[tuple[Ability, Token]]:
        copies = []
        for selection, rule in selections:
            for maker, token in originals:
                if maker.template and maker.source_id == selection.source_id:
                    continue
                out = maker.output
                assert out
                # Enumerate possibilities under the stated mode and payment. Keep
                # those prerequisites on the resulting branch for every consumer.
                obj = Candidate(token.subject(), token.actor, True)
                match = selection_result(selection, [obj], paid=True, mode=selection.mode)
                if match is None:
                    gaps.add(selection.position)
                if match is not True:
                    continue
                produced = replace(
                    selection,
                    branch=f'{selection.branch}@{maker.key}',
                    template=maker.key,
                    output=out.model_copy(
                        update={'actor': 'you', 'origin': None, 'ordinal': None, 'guards': [], 'fragment': ''}
                    ),
                    quantity=1,
                    conditions=(
                        *selection.conditions,
                        *maker.conditions,
                        template_condition(maker.card, maker.branch),
                    ),
                )
                abilities.append(produced)
                copy = replace(
                    token,
                    maker=produced.key,
                    quantity=1,
                    tapped=None,
                    original=maker.key,
                    rules=(*rule.clauses, *token.rules),
                    mana=tuple(ManaRoute(produced.key, r.ability) for r in token.mana if r.source == maker.key)
                    + _granted(token, grants),
                )
                tokens.append(copy)
                copies.append((produced, copy))
        return copies

    copies = select(makers)
    if CANONICAL and copies and len(selections) > 1:
        select(copies)
    return abilities, tokens


def copy_listeners(graph: CompiledGraph, holder: AbilityKey, creation: Observation | None = None) -> CompiledGraph:
    """Project intrinsic triggers on one verified self-copy for listener queries.

    An individual token can hear another event without recursively adding its
    children to the catalog. Keep the printed maker and its outputs unchanged.
    """
    from pipeline.transforms.strategy.entrant_copy import CopyObservation, copiable_values
    from pipeline.transforms.strategy.replacement_rules import copied_source

    maker = graph._makers.get(holder)
    if (
        not maker
        or not any(edge is maker for edge in graph.abilities)
        or not graph._available(maker)
        or copied_source(maker) != maker.position
        or not any(t.maker == holder and t.original == maker.position for t in graph.tokens)
        or not creation
        or not creation.completed
        or creation.producer_key != holder
        or not maker.trigger
        or not creation.trigger
        or creation.trigger.check(maker.trigger, holder=maker.object_id) is not True
        or graph.bind_pending(maker, replace(creation, completed=False))[0] is not True
    ):
        return graph
    # A maker indexes the printed catalog. Its last known face can differ.
    printed = copiable_values(graph.card_at_rest(maker.position))
    if not isinstance(creation, CopyObservation):
        current = creation.resolution if creation.resolution is not None else creation.objects
        if maker.object_id in current and copiable_values(current[maker.object_id]) != printed:
            return graph
    child = creation.objects.get(creation.facts['object'])
    if not printed.get('oracle_text') or copiable_values(child) != printed:
        return graph
    extra = []
    keys = {a.key for a in graph.abilities}
    for ref in graph.abilities:
        if (
            ref.position != maker.position
            or ref.holder
            or ref.granted_by
            or ref.key in graph._withheld
            or not ref.trigger
            or ref.kind != 'triggered'
            or ref.cost
            or ref.payment_id
            or ref.trigger_from
        ):
            continue
        bound = replace(ref, holder=holder, action_id=(holder, ref.action_id[1]) if ref.action_id else None)
        if ref.replacement:
            key, index = ref.replacement.group
            bound = replace(
                bound, replacement=replace(ref.replacement, group=((*key[:2], f'{key[2]}@{holder}'), index))
            )
        if bound.key not in keys:
            extra.append(bound)
    return replace(graph, abilities=(*graph.abilities, *extra))
