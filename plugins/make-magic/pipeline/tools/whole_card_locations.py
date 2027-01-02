"""Structural diagnostics for failed offline upgrades. Never retain operands or messages."""

import re
from collections.abc import Iterator
from typing import Any

from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.guard_migration import upgrade_guard
from pipeline.transforms.strategy.structured_author import GenerationError


def _pointer(parts) -> str:
    return ''.join('/' + str(p).replace('~', '~0').replace('/', '~1') for p in parts)


def _walk(node: Any, path: str = '') -> Iterator[tuple[str, Any]]:
    yield path, node
    if isinstance(node, dict | list):
        for key, child in node.items() if isinstance(node, dict) else enumerate(node):
            yield from _walk(child, path + _pointer([key]))


def _typed(error: ValidationError, nodes: dict) -> dict[str, str]:
    """Union labels are not wire keys. Preserve the result and the supplied grant operands."""
    found = {}
    for issue in error.errors(include_input=False, include_context=False, include_url=False):
        loc, code = issue['loc'], issue['type']
        path = _pointer(loc)
        if path and path in nodes:
            found[path] = code
        elif code == 'value_error' and 'abilities' in loc and 'effects' not in loc:
            # Cross-result validators report a union branch instead of an operand.
            owner = _pointer(loc[: loc.index('abilities') + 2])
            if owner in nodes:
                found[owner] = code
        elif 'effects' in loc:
            end = loc.index('effects') + 2
            owner = _pointer(x for x in loc[:end] if not str(x).startswith('function-after['))
            if owner not in nodes:
                continue
            found[owner] = 'invalid-union'
            if loc[-2:] == ('NumberedGrant', 'amount') and code == 'missing' and f'{owner}/grant_amount' in nodes:
                from typing import get_args

                from pipeline.transforms.strategy import keyword_names

                if nodes.get(f'{owner}/granted_keyword') in get_args(keyword_names.NumberedGrantName):
                    found[f'{owner}/grant_amount'] = code
            if 'GrantResult' in loc[end:] and 'grant' in loc[end:] and code != 'missing':
                field = {
                    'amount': 'grant_amount',
                    'keyword': 'granted_keyword',
                    'ability': 'granted_ability',
                    'inherit': 'inherit',
                }.get(str(loc[-1]))
                if field and nodes.get(f'{owner}/{field}') is not None:
                    found.setdefault(f'{owner}/{field}', code)
    return found


def failure_locations(document: dict, error: ValueError | GenerationError, *, version: int) -> list[dict[str, str]]:
    """Use the input version of this pass, including v34 for every canonical bridge."""
    nodes = dict(_walk(document))
    found = {}
    if version == 28:
        for path, node in nodes.items():
            if isinstance(node, dict) and ('bind' in node or 'mv_above' in node):
                try:
                    upgrade_guard(node)
                except ValueError:
                    found[path] = 'guard'
    converter = getattr(migration, 'migrate_requirements', None)
    if found:
        return [{'pointer': p, 'code': code} for p, code in found.items()]
    if isinstance(error, ValidationError):
        found = _typed(error, nodes)
    elif isinstance(error, GenerationError):
        match = re.fullmatch(r'Author schema violation at \$((?:\.\w+|\[\d+\])+) \((\w+)\)', str(error))
        if match:
            found[_pointer(re.findall(r'\w+', match[1]))] = match[2]
    elif converter and str(error) == 'Cannot migrate incomplete result dependencies':
        for path, node in nodes.items():
            if isinstance(node, dict) and not {'after', 'check', 'requires'} <= node.keys():
                for key in ('after', 'check'):
                    if key in node:
                        found[f'{path}/{key}'] = 'incomplete-dependencies'
    elif converter and str(error) == 'Expected an unqualified operation success':
        # Let the converter decide each reference independently of its rejected siblings.
        for path, node in nodes.items():
            if path.endswith('/after') and isinstance(node, list):
                for index, ref in enumerate(node):
                    if not isinstance(ref, dict):
                        continue
                    effect = {'after': [ref], 'check': [], 'requires': []}
                    try:
                        converter({'abilities': [{'effects': [effect]}], 'tokens': []})
                    except ValueError:
                        found[f'{path}/{index}'] = 'after'
    else:
        head = str(error).partition('\n')[0]
        path = head.partition(': ')[0] if head.startswith('/') else head.rpartition(' at ')[2]
        if path:
            found[path] = 'migration'
    return [{'pointer': p, 'code': code} for p, code in found.items() if p in nodes]
