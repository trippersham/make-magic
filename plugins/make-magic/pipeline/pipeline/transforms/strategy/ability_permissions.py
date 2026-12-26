"""Distinguish printed allowances and continuous displays from named reveal operations."""

from typing import Self

from pydantic import model_validator

from pipeline.transforms.strategy.ability_events import PlayResult, RevealResult
from pipeline.transforms.strategy.ability_participants import Object, Ref
from pipeline.transforms.strategy.card_rules import Branch
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.corpus_spells import _COUNTS
from pipeline.transforms.strategy.instructions import Effect

type Permission = PlayResult | RevealResult


class PermissionEffect(Effect):
    """Only the typed compiler can create this evidence. The archived schema stays closed."""

    permission: Permission


class PermissionBranch(Branch):
    """Carry the exact declaration through source and action binding, outside the Event ports."""

    permission: Permission

    @model_validator(mode='after')
    def standalone(self) -> Self:
        if self.output or self.trigger or self.activation or self.cost or self.targets or self.source_clause:
            raise ValueError('A standalone permission cannot produce an Event or carry a separate action')
        return self


def _check_play(play: PlayResult, obj: Object, body: str, kind: str) -> None:
    """Verify each declared constraint. Any unexplained qualifier keeps the claim unresolved."""
    if play.from_top:
        if play.actor != 'you' or play.attribute or play.additional_plays or play.until != 'while-source-applies':
            raise ValueError('A zone permission cannot grant extra plays')
        scope = 'from the top of your library'
    else:
        if not play.attribute or not play.additional_plays or obj.zone:
            raise ValueError('An additional play needs a count and no zone selection')
        if kind == 'spell' and play.until == 'end-of-turn':
            scope = 'this turn'
        elif kind == 'static' and play.until == 'while-source-applies':
            scope = 'on each of their turns' if play.actor == 'either' else 'on each of your turns'
        else:
            raise ValueError('Unsupported duration for an additional play')

    # A timing clause may precede or follow the command. Do not discard
    # other words at either boundary, including a conditional prefix.
    if body.endswith(' ' + scope):
        body = body.removesuffix(' ' + scope)
    elif not play.from_top and body.startswith(scope + ', '):
        body = body.removeprefix(scope + ', ')
    else:
        raise ValueError('Unverified timing or library position')
    actor, _, selection = body.partition(' may play ')
    if (play.actor, actor) not in (('you', 'you'), ('either', 'each player')):
        raise ValueError('Unverified play actor')
    if count := play.additional_plays:
        word, _, selection = selection.partition(' additional ')
        if word != str(count) and (1 if word == 'an' else _COUNTS.get(word)) != count:
            raise ValueError('Unverified number of additional plays')

    # Compare the complete noun phrase to the already compiled type terms.
    # The original fragment, including its restrictions, stays authoritative.
    terms = obj.fragment.casefold().split()
    noun = 'land' if play.additional_plays == 1 else 'lands'
    *qualifiers, last = selection.split(' ')
    if last != noun or 't:land' not in terms or not all(term.startswith('t:') for term in terms):
        raise ValueError('Unsupported land selector')
    terms.remove('t:land')
    if sorted(term.removeprefix('t:') for term in terms) != sorted(qualifiers):
        raise ValueError('The land selector must retain every printed restriction')


def _check_named_reveal(value: RevealResult, body: str, kind: str) -> None:
    """Corroborate the declared position without choosing a card or evaluating X."""
    if kind == 'triggered':
        header, _, body = body.partition(', ')
        if not header.startswith(('when ', 'whenever ', 'at ')):
            raise ValueError('Missing reveal trigger clause')
    elif kind == 'activated':
        _, _, body = body.partition(': ')

    command = body.partition('. ')[0]
    if command == 'reveal the top card of your library':
        return

    selection, where, definition = command.partition(', where x is ')
    if where:
        # Only an exact citation on this result can preserve the symbolic restriction.
        if (
            not definition
            or selection != 'reveal the top x cards of your library'
            or not any(clause.casefold().removesuffix('.') == command for clause in value.conditions)
        ):
            raise ValueError('Missing or conflicting reveal count evidence')
        return

    count = command.removeprefix('reveal the top ').removesuffix(' cards of your library')
    if command != f'reveal the top {count} cards of your library' or not (
        count == 'x' or _COUNTS.get(count, 0) > 1 or (count.isdecimal() and int(count) > 1)
    ):
        raise ValueError('Unverified top-library reveal command')


def printed_permission(value: Permission, text: str, kind: str, *, from_library: bool = False) -> Permission | None:
    """CR 305.2. An allowance and a zone permission are separate from the actual play."""
    body = _printed(text).casefold().removesuffix('.')
    obj = value.subject
    allowance = isinstance(value, PlayResult) and (value.attribute or value.additional_plays)
    if not (allowance or value.from_top):
        words = body.split()
        if isinstance(value, PlayResult) and 'additional' in words and ' land' in body:
            raise ValueError('Missing additional play evidence')
        # An earlier selection can supply a card even after a move.
        # Require a receipt for that library selection, even through a reference.
        direct_reveal = isinstance(value, RevealResult) and (
            'reveal the top ' in body
            or 'from the top ' in body.partition('reveal ')[2].partition('.')[0]
            or (isinstance(obj, Ref) and not from_library)
        )
        if 'top' in words and 'library' in body and (kind == 'static' or isinstance(obj, Object) or direct_reveal):
            raise ValueError('Missing library position')
        return None

    if (
        not isinstance(obj, Object)
        or obj.controller is not None
        or obj.guards
        or obj.destination
        or obj.snapshot != 'objects'
        or obj.token
        or value.guards
        or value.check
        or value.after
        or value.payment
        or value.mode
        or value.requires
    ):
        raise ValueError('Unsupported restriction on a permission or top-library selection')
    if isinstance(value, RevealResult) and kind in ('spell', 'activated', 'triggered'):
        if not value.result_id or obj.zone != 'library' or obj.fragment:
            raise ValueError('A top reveal needs a named, unrestricted library selection')
        _check_named_reveal(value, body, kind)
        return None  # Ordinary Event lowering retains the result and its dependents.
    if value.result_id:
        raise ValueError('A standalone permission cannot name a selected result')
    if value.from_top and (kind != 'static' or obj.zone != 'library'):
        raise ValueError('A continuous top-card effect needs a static library selector')
    if isinstance(value, PlayResult):
        _check_play(value, obj, body, kind)
    else:
        # RevealResult has no actor or duration slot. Admit only the controller's
        # continuous display of one unrestricted card, never a reveal command.
        actor, _, display = body.partition(' with ')
        if actor not in ('play', 'you play') or obj.fragment or display != 'the top card of your library revealed':
            raise ValueError('Unverified continuous reveal')
    return value
