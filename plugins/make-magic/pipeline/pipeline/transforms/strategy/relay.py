"""Within-card edge relay-node derivation (Phase 2).

For each curated edge-category attribute in the deck's ``nodes`` set, this
module injects the attribute as a **relay node** in the event graph:

- **consumer** of its ``trigger_event`` (the event the card's trigger ability
  fires on)
- **producer** of its ``produced_event`` (the event the card's effect ability
  generates)

This reuses the EXISTING ``produced_by x triggers -> event_edges``
construction from :func:`.strategy_graph.compute_facts` — no new edge type.  Within-card
edges now let loops compose across cards through the event layer
``elect_engine_units`` already walks.

Separation invariant
--------------------
The relay injection is a **SEPARATE code path** from the default
``compute_facts`` / ``resolve()`` path.  The default path stays byte-identical
(the P0 oracle's engine SHA and resolve SHA are unchanged).  The augmented path
is invoked only by the forthcoming on-demand engine-identification flow.

Example: Queza + Lich's Mastery
-------------------------------
Queza matches two curated edge attrs:

- ``draw-to-drain``: trigger=``draw-a-card``, effect=``life-loss-drain``
- ``draw-to-gain``:  trigger=``draw-a-card``, effect=``lifegain``

Lich's Mastery matches:

- ``gain-to-draw``: trigger=``lifegain``, effect=``draw-a-card``

After relay injection the event graph contains:

- ``draw-a-card``:     producer=``gain-to-draw``,
                       consumers={``draw-to-drain``, ``draw-to-gain``}
- ``lifegain``:        producer=``draw-to-gain``,  consumer=``gain-to-draw``
- ``life-loss-drain``: producer=``draw-to-drain``   (payoff endpoint, no consumers)

The cycle ``gain-to-draw -> draw-to-gain -> gain-to-draw`` (through events
``draw-a-card`` and ``lifegain``) closes — this is the Queza engine.

Provisional-edge channel (ADR 0026 — the one unified walk)
---------------------------------------------------------
Under the unified event graph (issue #83), ``elect_engine_units`` detects loops
with ONE sorted-Tarjan SCC pass over the CardAttribute | Event graph. This module
is the **provisional-edge channel** that feeds that one walk: it augments the
catalog's ``event_edges`` with the within-card edge attrs sourced from the curated
registry (``edge_roles.py``) AND the runtime :class:`ProvisionalAttributeStore`
(ADR-0017 spellbook/haiku edges). Because the SCC pass consumes the
``event_edges`` argument, those injected within-card edges participate in cycle
detection automatically — ``engine_report``'s RESOLVED/PROVISIONAL label and
``combo_edges`` keep working, now with true-SCC recursion instead of the retired
``producers & consumers`` heuristic. Catalog ``RelayEntry`` event→event edges are
read straight from ``assets.events`` inside the walk (Phase 1 authors none).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from typing import Any

from pipeline.transforms.strategy import _graph
from pipeline.transforms.strategy.assets import StrategyAssets, is_land
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, candidate_events
from pipeline.transforms.strategy.derive_card_attributes import derive_full_card_attributes
from pipeline.transforms.strategy.derive_card_events import RelayEntry
from pipeline.transforms.strategy.edge_roles import EventEffect, get_role
from pipeline.transforms.strategy.engine_types import EngineIsolation
from pipeline.transforms.strategy.machine_vocab import ProvisionalAttributeStore
from pipeline.transforms.strategy.strategy_graph import determine_node_admitted, elect_engine_units


def catalog_relay_directions(events: dict[str, dict[str, Any]]) -> dict[str, set[tuple[str, str]]]:
    """Map each catalog relay gate to the ``(from_event, owning_event)`` directions it carries.

    A :class:`.derive_card_events.RelayEntry` ``(from_event, gate)`` on
    ``events[owning].produced_by`` is the gated event→event edge ``from_event → owning``.
    A gate CardAttribute's declared role ``(trigger_event, produced_event)`` AGREES with
    that relay iff it equals ``(from_event, owning)``.

    This is the single source of the role-matched-liveness predicate (ADR 0017 /
    ADR 0026): a store (haiku) entry whose name collides with a catalog gate is a LIVE
    carrier of that relay only when its role is one of these directions. The report's
    ``gate_carriers`` (:func:`.engine_report.identify_engines`) and the catalog-relay
    injection in :func:`build_relay_augmented_event_edges` both read it, so the two
    paths cannot disagree on which store slug makes a gate live.
    """
    dirs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for owning, spec in events.items():
        for ref in spec.get('produced_by', ()):
            if isinstance(ref, RelayEntry):
                dirs[ref.gate].add((ref.from_event, owning))
    return dict(dirs)


def _get_role_with_store(
    attr_name: str,
    store: ProvisionalAttributeStore | None,
    matched_store_attrs: frozenset[str] | None = None,
) -> EventEffect | None:
    """Look up an edge role from curated roles first, then the machine store.

    The curated registry (:func:`get_role`) is checked first.  If it returns
    ``None`` AND a non-empty *store* is provided, the store's attributes are
    checked for a matching name with ``trigger_event``/``produced_event`` set,
    and a synthetic :class:`EventEffect` is constructed on the fly.

    A store entry's role is injected only when the entry's query actually matched
    a card in THIS deck. ``matched_store_attrs`` names the store entries whose
    query matched (computed by :func:`.engine_report.identify_engines`, the caller
    that evaluates store queries against the deck). A store name can be in ``nodes``
    for a DIFFERENT reason — a native CardAttribute of the same slug put it there —
    so without this gate a zero-match store entry would hijack that native node's
    role and silently rewrite the named cycle. ``None`` (the structural callers that
    pass no match map) keeps the ungated two-tier waterfall.

    With an empty or ``None`` store this is identical to ``get_role(attr_name)``.
    """
    curated = get_role(attr_name)
    if curated is not None:
        return curated
    if store is None or store.is_empty:
        return None
    if matched_store_attrs is not None and attr_name not in matched_store_attrs:
        return None
    machine_attr = store.get(attr_name)
    if machine_attr is None:
        return None
    if not machine_attr.trigger_event or not machine_attr.produced_event:
        return None
    return EventEffect(
        trigger_event=machine_attr.trigger_event,
        produced_event=machine_attr.produced_event,
        provenance=machine_attr.provenance,
    )


def build_relay_augmented_event_edges(
    nodes: set[str],
    events: dict[str, dict],
    *,
    store: ProvisionalAttributeStore | None = None,
    matched_store_attrs: frozenset[str] | None = None,
    gate_carriers: frozenset[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Build event-edges with relay-node injection from within-card edge attrs.

    Identical to the ``compute_facts`` event-edge construction, EXCEPT: for each
    curated edge-category attribute in *nodes*, the attribute is injected as:

    - a **consumer** of its ``trigger_event`` (appended to ``triggers``)
    - a **producer** of its ``produced_event`` (appended to ``produced_by``)

    This makes within-card edges visible to the event graph so loops can compose
    across cards (Queza consumes draw, produces drain+gain; a gain-to-draw card
    consumes gain, produces draw -> cycle closes).

    Parameters
    ----------
    nodes
        The active attribute nodes from ``compute_facts`` (attrs with >= 3
        support cards or commander attrs).
    events
        ``assets.events`` — the event catalog dict (keys = event slugs,
        values have ``produced_by`` and ``triggers`` lists).
    matched_store_attrs
        The store entries whose query matched a card in this deck; a store role is
        injected only for a matched entry (see :func:`_get_role_with_store`). ``None``
        keeps the ungated waterfall.
    gate_carriers
        The role-matched LIVE gate set a catalog relay is injected against — the native
        carriers plus the matched store slugs whose role agrees with the relay direction
        (computed once by :func:`.engine_report.identify_engines`, shared with the SCC
        walk's ``gate_present``). A catalog relay's gate-attr leg is injected only when the
        gate is an active node AND a live carrier, so a same-named wrong-role store slug
        that was admitted into *nodes* cannot supply a phantom return leg. ``None`` (the
        structural callers) falls back to bare node presence (``gate in nodes``).

    Returns
    -------
    list[tuple[str, str, str]]
        Event edges as ``(producer_attr, consumer_attr, event_name)`` triples,
        same shape as the default ``event_edges`` in ``compute_facts``.
    """
    # Copy the catalog's producer/consumer lists so we never mutate the originals.
    # The catalog lists may carry RelayEntry objects (ADR 0026 catalog relays); keep
    # only the string refs here — the relays are injected as attr legs just below, and
    # ``refs_to_nodes`` would drop the RelayEntry objects anyway.
    augmented_produced: dict[str, list[str]] = {}
    augmented_triggered: dict[str, list[str]] = {}
    for evname, ev in events.items():
        augmented_produced[evname] = [r for r in ev['produced_by'] if isinstance(r, str)]
        augmented_triggered[evname] = [r for r in ev['triggers'] if isinstance(r, str)]

    def _inject(attr: str, tev: str, eev: str) -> None:
        """Inject *attr* as a consumer of *tev* and a producer of *eev* (relay node)."""
        if tev not in augmented_triggered or eev not in augmented_produced:
            return
        if attr not in augmented_triggered[tev]:
            augmented_triggered[tev].append(attr)
        if attr not in augmented_produced[eev]:
            augmented_produced[eev].append(attr)

    # (1) Catalog relay edges (ADR 0026): a RelayEntry on ``<owning>.produced_by`` names
    # ``(from_event, gate)`` — the gate CardAttribute consumes ``from_event`` and produces
    # the owning event. This is the within-card edge that was the curated ``edge_roles``
    # sidecar before Phase 2; it is now authored in the catalog, so the relay-augmented
    # engine_report reads it here (keeping the named cycle + relay hubs) while the catalog
    # also feeds the one SCC walk's event→event relay edges directly. The gate-attr leg is
    # injected when its gate is an active node AND (when ``gate_carriers`` is supplied) a
    # ROLE-MATCHED live carrier: ``identify_engines`` admits a store (haiku) slug into
    # ``nodes`` by name+query match, so a same-named slug carrying the WRONG role would, on
    # bare ``gate in nodes``, supply a phantom return leg (the Queza ``gain-to-draw`` hijack).
    # Gating on ``gate_carriers`` (native carriers plus role-matched matched-store gates) keeps
    # that slug from reviving the relay. ``None`` (structural callers) falls back to presence.
    for evname, ev in events.items():
        for ref in ev.get('produced_by', ()):
            if not isinstance(ref, RelayEntry) or ref.gate not in nodes:
                continue
            if gate_carriers is not None and ref.gate not in gate_carriers:
                continue
            _inject(ref.gate, ref.from_event, evname)

    # (2) Provisional store / curated edge roles from attrs present in nodes.
    # Sorted iteration for determinism (the injection order does not affect the
    # cross-product, but the produced_by/triggers append order is stable).
    for attr in sorted(nodes):
        role = _get_role_with_store(attr, store, matched_store_attrs)
        if role is None:
            continue
        _inject(attr, role.trigger_event, role.produced_event)

    # Build event_edges from augmented sets — same cross-product as compute_facts.
    def refs_to_nodes(refs: list[str]) -> list[str]:
        return [r for r in refs if r in nodes]

    event_edges: list[tuple[str, str, str]] = []
    for evname in events:
        for p in refs_to_nodes(augmented_produced[evname]):
            for c_ in refs_to_nodes(augmented_triggered[evname]):
                if p != c_:
                    event_edges.append((p, c_, evname))

    return event_edges


def _cyclic_paths(graph: ConditionalGraph) -> set[int]:
    """Find returns through compatible occurrences of abilities.

    Each vertex is a particular join, including its participant. Collapsing
    vertices to ability keys before checking downstream can splice together
    incompatible participants. Native actions and terminal effects cannot recur.
    """
    # downstream returns members of graph.paths. Index those occurrences rather
    # than hashing their predicates or merging duplicate cards by name.
    # An activation target or a prerequisite for the next combat is not
    # a trigger. The player may still inspect those conditional paths.
    # The selected face owns the label on its numbered line. Other pipes
    # can delimit parts of the ability itself.
    indices = {
        id(p): i
        for i, p in enumerate(graph.paths)
        if p.source.trigger
        and p.target.output
        and re.match(
            r'^(?:[^.:]+ — )?when(?:ever)? ', p.source.evidence.removeprefix(f'{p.source.card} | '), re.IGNORECASE
        )
    }
    links = {
        (i, indices[id(step)])
        for i in indices.values()
        for step in graph.downstream(graph.paths[i])
        if id(step) in indices
    }
    components = _graph.strongly_connected_components(indices.values(), links)
    return {i for group in components for i in group if len(group) > 1 or (i, i) in links}


def _project_branches(
    graph: ConditionalGraph,
    cyclic: set[int],
    cards: list[dict],
    carriers: dict[str, set[int]],
    events: dict[str, dict],
    nodes: set[str],
    weights: defaultdict[str, float],
    cmd_weight: float,
    gates: set[str],
) -> dict[str, dict]:
    """Require a return path through the actual abilities before closing a catalog relay.

    Two separate abilities on a single holder are distinct vertices. An
    ordinary witnessed conversion can contribute an output producer without
    creating an unconditional Event-to-Event shortcut in the SCC walk.
    """
    active: dict[tuple[str, str], set[int]] = defaultdict(set)
    loops: dict[tuple[str, str], set[int]] = defaultdict(set)
    for i, path in enumerate(graph.paths):
        ref = path.target
        if not ref.output:
            continue
        role = (path.event, ref.output.event)
        active[role].add(ref.position)
        if i in cyclic:
            loops[role].add(ref.position)
    result = events.copy()
    incomplete = set(graph.incomplete)
    represented = set()
    for output, spec in events.items():
        kept = []
        for entry in spec['produced_by']:
            if isinstance(entry, RelayEntry) and entry.gate in gates:
                owners = carriers.get(entry.gate)
                role = (entry.from_event, output)
                if owners and not owners & incomplete and not owners & loops[role]:
                    continue
                if owners and owners & loops[role]:
                    represented.add(role)
            kept.append(entry)
        if kept != spec['produced_by']:
            result[output] = {**spec, 'produced_by': kept}

    for (trigger, output), positions in sorted(active.items()):
        if output not in result or (trigger, output) in represented:
            continue
        # Group only identical directions. One card counts once even if
        # twenty-eight spells can supply the same cast trigger.
        name = f'{trigger}-to-{output}'
        if name in carriers or name in nodes or name in gates:
            continue
        closing = loops[trigger, output]
        cmd = any(cards[i].get('role') == 'commander' for i in positions)
        admitted = determine_node_admitted(sum(not is_land(cards[i]) for i in positions), cmd)
        if not admitted and not closing:
            continue
        carriers[name] = positions
        weights[name] = sum(cmd_weight if cards[i].get('role') == 'commander' else 1.0 for i in sorted(positions))
        entries = list(result[output]['produced_by'])
        if admitted:
            nodes.add(name)
            entries.append(name)
        if closing:
            gates.add(name)
            entries.append(RelayEntry(from_event=trigger, gate=name))
        result[output] = {**result[output], 'produced_by': entries}
    return result


def _qualified_pairs(
    edges: list[tuple[str, str, str]],
    carriers: dict[str, set[int]],
    assets: StrategyAssets,
    graph: ConditionalGraph,
    store_names: frozenset[str],
) -> tuple[list[tuple[str, str, str]], StrategyAssets]:
    """Project supported card pairs onto covered catalog legs for engine isolation.

    A catalog producer describes an ability. Normal use of the same printed
    card (e.g. casting a free-cast enabler) cannot stand in for that ability.
    Keep the broad candidate when a carrier lacks an extraction or the store
    owns the slug. Only graph.paths supplies individual positive witnesses.
    """
    sources: dict[str, set[int]] = defaultdict(set)
    listeners: dict[str, set[int]] = defaultdict(set)
    incomplete = set(graph.incomplete)
    for ref in graph.abilities:
        if ref.position in incomplete:
            continue
        if ref.trigger:
            listeners[ref.trigger.event].add(ref.position)
        if ref.output:
            for event in candidate_events(ref.output):
                sources[event].add(ref.position)
    witnesses: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for path in graph.paths:
        if path.source.line:
            witnesses[path.event].add((path.source.position, path.target.position))

    def supported(producer: str, consumer: str, event: str) -> bool:
        if producer in store_names or consumer in store_names:
            return True
        left, right = carriers[producer], carriers[consumer]
        if (left | right) & incomplete:
            return True
        # A broad attribute can include both producers and listeners (land
        # ramp itself carries landfall). Bind only the claimed direction.
        left = left & sources[event]
        right = right & listeners[event]
        if not left or not right:
            return True
        return any(i in left and j in right for i, j in witnesses[event])

    kept = [edge for edge in edges if supported(*edge)]
    if len(kept) == len(edges):
        return edges, assets

    # The SCC walk also reads catalog legs directly. Withhold an unsupported
    # leg only if it has lost every partner. Preserve standalone relay entries.
    events = assets.events.copy()
    for index, key in enumerate(('produced_by', 'triggers')):
        removed = {(e[2], e[index]) for e in edges} - {(e[2], e[index]) for e in kept}
        for event, slug in sorted(removed):
            spec = events[event]
            events[event] = {**spec, key: [ref for ref in spec[key] if ref != slug]}
    return kept, replace(assets, events=events)


def elect_engine_units_with_relay(
    nodes: set[str],
    events: dict[str, dict],
    attr_weight: defaultdict[str, float],
    assets: StrategyAssets,
    cards: list[dict],
    *,
    store: ProvisionalAttributeStore | None = None,
    earned_archetypes: set[str] | None = None,
    combo_event_edges: list[tuple[str, str]] | None = None,
    matched_store_attrs: frozenset[str] | None = None,
    gate_carriers: frozenset[str] | None = None,
    conditional: ConditionalGraph | None = None,
) -> EngineIsolation:
    """Run ``elect_engine_units`` over the relay-augmented event graph.

    This is the on-demand engine-identification entry point.  It builds event
    edges **with** relay-node injection (within-card edges visible) and feeds
    them to the SAME ``elect_engine_units`` function the default path uses.

    The default ``compute_facts`` path is NOT affected — it builds event edges
    from the catalog alone, without relay injection.

    Superset-of-resolve contract (#83 MAJOR-4)
    ------------------------------------------
    The on-demand report must report at least what ``resolve()`` reports: its
    election runs over the relay-augmented store edges under the SAME
    archetype-substantiveness gate ``resolve()`` applies. The gate is threaded
    straight through to the inner ``elect_engine_units`` exactly as
    ``strategy_graph.compute_facts`` passes it (``augmented_edges`` plays the role
    of ``event_edges``, a superset of resolve's catalog cross-product). The caller
    (:func:`.engine_report.identify_engines`) computes it the same way ``resolve()``
    does and passes ``combo_event_edges=None`` in both views (the combo-certified
    families are deferred — see ``combo_event_edges`` below), so the report's
    recursive set is exactly a superset of resolve's.

    Parameters
    ----------
    nodes, attr_weight, assets, cards
        Same as passed to ``elect_engine_units`` by ``compute_facts``.
    events
        ``assets.events`` — the event catalog dict.
    store
        Optional :class:`ProvisionalAttributeStore` for machine-authored edge roles.
        When non-empty, machine-authored attributes' trigger/effect roles
        are injected into the relay graph alongside curated roles.
    earned_archetypes
        The deck's archetypes that clear their ``Requirement.satisfied`` bar, used
        for the ARCHETYPE-substantiveness election gate (ADR 0021 B6). ``None`` (the
        default) disables that grain — the backward-compatible behavior for callers
        that only want the structure-only relay walk.
    combo_event_edges
        Optional per-deck event→event injection seam for the 7 combo-certified
        families (ADR 0026 §4), which are DEFERRED to #90. The shipped engine passes
        ``None`` (the default), adding no combo edges; the seam is retained — and
        exercised by ``test_relay`` — so #90 re-adds a vetted family layer without
        re-plumbing.
    matched_store_attrs
        The store entries whose query actually matched a card in this deck (computed
        by :func:`.engine_report.identify_engines`). A store entry's role is injected
        only when its name is in this set, so a zero-match store query never rewrites
        the named cycle of a same-slug native node. ``None`` (the default) keeps the
        ungated waterfall for structural callers that do not evaluate store queries.
    gate_carriers
        The ROLE-MATCHED live carrier set a catalog relay gate's liveness is tested
        against: the genuine native carriers (present attrs frozen BEFORE any store
        injection) PLUS the matched store slugs whose declared role agrees with the
        catalog relay direction (both computed by :func:`.engine_report.identify_engines`
        via :func:`catalog_relay_directions`). A correct-role matched store slug is a live
        carrier; a same-named wrong-role or zero-match slug — which ``identify_engines``
        also adds to ``attr_weight`` by query match — is not, so it cannot revive a catalog
        gate and mint a phantom recursive engine. It is threaded into both the SCC walk's
        ``gate_present`` and :func:`build_relay_augmented_event_edges`'s relay injection, so
        the two liveness tests agree. ``None`` (the default) lets ``elect_engine_units``
        fall back to ``set(attr_weight)``.

    Returns
    -------
    dict
        The engine-isolation dict, same shape as ``elect_engine_units`` output.
    """
    carriers: dict[str, set[int]] = defaultdict(set)
    commander_return = None
    cyclic = _cyclic_paths(conditional) if conditional and conditional.abilities else set()
    if conditional:
        commanders = {i for i, card in enumerate(cards) if card.get('role') == 'commander'}
        # Only commander evidence supersedes the catalog probe. A complete
        # record can be empty, and a partial one can still supply a branch.
        covered = commanders.difference(conditional.incomplete)
        if covered or any(a.position in commanders for a in conditional.abilities):
            commander_return = any(conditional.paths[i].target.position in commanders for i in cyclic)

    if conditional and conditional.abilities:
        for pos, card in enumerate(cards):
            for attr in derive_full_card_attributes(card, assets):
                carriers[attr].add(pos)
        # The shared catalog and the caller's mass table stay immutable.
        nodes, attr_weight = nodes.copy(), attr_weight.copy()
        gates = set(attr_weight if gate_carriers is None else gate_carriers)
        events = _project_branches(
            conditional, cyclic, cards, carriers, events, nodes, attr_weight, assets.cfg.cmd_weight, gates
        )
        assets = replace(assets, events=events)
        gate_carriers = frozenset(gates)
    augmented_edges = build_relay_augmented_event_edges(
        nodes, events, store=store, matched_store_attrs=matched_store_attrs, gate_carriers=gate_carriers
    )
    if conditional and conditional.abilities:
        augmented_edges, assets = _qualified_pairs(
            augmented_edges, carriers, assets, conditional, matched_store_attrs or frozenset()
        )
    isolation = elect_engine_units(
        nodes,
        augmented_edges,
        attr_weight,
        assets,
        cards,
        earned_archetypes,
        combo_event_edges,
        gate_carriers,
        _commander_return=commander_return,
    )
    if isolation['commander_loop'] is not None:
        basis = 'a catalog path' if commander_return is None else 'a conditional cycle through a commander ability'
        isolation['note'] += f'. Commander reaches_back_to lists structural paths. The closes flag requires {basis}.'
    return isolation
