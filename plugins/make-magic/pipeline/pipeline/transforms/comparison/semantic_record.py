"""Normalize one resolved deck for comparison and offline reproducibility."""

from __future__ import annotations

from typing import Any

from pipeline.transforms.strategy.naming import headline_strategy

_FLOAT_DP = 6


def engine_units(rec: dict[str, Any]) -> dict[str, Any]:
    """Read the engine data shared by comparison layers and reproducibility checks."""
    return rec['facts']['engines']['engine_units']


def _attributes_layer(rec: dict[str, Any]) -> list[str]:
    return sorted(rec['facts']['attributes_present'])


def _events_layer(rec: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    for e in engine_units(rec)['engines']:
        out[e['event']] = {
            'producers': sorted(e['producers']),
            'consumers': sorted(e['consumers']),
        }
    return out


def _eventeffects_layer(rec: dict[str, Any]) -> list[list[str]]:
    return sorted([list(pair) for pair in engine_units(rec)['forward_chains']])


def _engines_layer(rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    eu = engine_units(rec)
    by_event = {e['event']: e for e in eu['engines']}
    out: dict[str, dict[str, Any]] = {}
    for u in eu['ranked_units']:
        ev = u['event']
        full = by_event.get(ev, {})
        out[ev] = {
            'producers': sorted(full.get('producers', [])),
            'consumers': sorted(full.get('consumers', [])),
            'payoff_archetypes': sorted(u.get('payoff_archetypes', [])),
            'mass': round(float(u['mass']), _FLOAT_DP),
            'kind': 'recursive-engine' if u.get('recursive') else 'static-payoff',
        }
    return out


def _archetype_identity_layer(rec: dict[str, Any]) -> dict[str, Any]:
    ai = [
        {
            'strategy': d['strategy'],
            'weighted_quantity': round(float(d['weighted_quantity']), _FLOAT_DP),
            'share': round(float(d['share']), _FLOAT_DP),
        }
        for d in (rec.get('archetype_identity') or [])
    ]
    ranked = [[a, round(float(w), _FLOAT_DP), bool(rm)] for a, w, rm in (rec.get('ranked_identity') or [])]
    return {
        'archetype_identity': ai,
        'ranked_identity': ranked,
        'combo_identity': rec.get('combo_identity'),
        'headline': headline_strategy(rec),
        'pre_combo_name': rec.get('pre_combo_name'),
        'confidence': rec.get('confidence'),
        'bracket': rec.get('bracket'),
        'n_win_combos': rec.get('n_win_combos'),
        'n_detected_combos': rec.get('n_detected_combos'),
    }


def _pool_layer(deck: dict[str, Any]) -> list[list[Any]]:
    return sorted([[c.get('name'), c.get('oracle_id')] for c in deck.get('cards', [])])


def build_record(deck: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Assemble the normalized per-deck record from a resolve() record + its deck.

    Preserve rank order and normalize unordered collections without mutating either input.
    """
    return {
        'attributes': _attributes_layer(rec),
        'events': _events_layer(rec),
        'eventeffects': _eventeffects_layer(rec),
        'archetype_identity': _archetype_identity_layer(rec),
        'engines': _engines_layer(rec),
        'pool': _pool_layer(deck),
    }
