"""Check printed land allowances and continuous top-card evidence without supplying a use."""

from typing import Self

from pydantic import model_validator

from pipeline.transforms.strategy.ability_events import PlayResult, RevealResult
from pipeline.transforms.strategy.ability_participants import Object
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


def printed_permission(value: Permission, text: str, kind: str) -> Permission | None:
    """CR 305.2. An allowance and a zone permission are separate from the actual play."""
    body = _printed(text).casefold().removesuffix('.')
    obj = value.subject
    allowance = isinstance(value, PlayResult) and (value.attribute or value.additional_plays)
    if not (allowance or value.from_top):
        # A named card can already have moved from the library. A direct
        # choice with missing evidence cannot stand in for a top card.
        words = body.split()
        if isinstance(value, PlayResult) and 'additional' in words and ' land' in body:
            raise ValueError('Missing additional play evidence')
        if 'top' in words and 'library' in body and (kind == 'static' or isinstance(obj, Object)):
            raise ValueError('Missing library position')
        return None

    if (
        not isinstance(obj, Object)
        or obj.controller is not None
        or obj.guards
        or obj.destination
        or obj.snapshot != 'objects'
        or obj.token
        or value.result_id
        or value.guards
        or value.check
        or value.after
        or value.payment
        or value.mode
        or value.requires
    ):
        raise ValueError('Unsupported restriction or selected result on a standalone permission')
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
