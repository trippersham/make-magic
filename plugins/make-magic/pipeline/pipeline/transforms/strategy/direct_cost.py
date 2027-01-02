"""Verify a static casting permission with a linked sacrifice (CR 118.8, 601.2)."""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_compiler import _cost
from pipeline.transforms.strategy.ability_events import RegulateResult, RequiredEvent, RuleResult, SpellResult
from pipeline.transforms.strategy.ability_participants import Spell
from pipeline.transforms.strategy.card_rules import payment_bindings
from pipeline.transforms.strategy.cel_program import compile_scoped
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.conditional_edges import _PERMANENT
from pipeline.transforms.strategy.contingent_payments import _component
from pipeline.transforms.strategy.fragments import _CARD_TYPES
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_regulation import AllowOrigin, CastRule, Timing
from pipeline.transforms.strategy.source_citations import citation_body

_PERMANENT_SPELL = f'{_PERMANENT} -t:land'
_ORIGIN = {'hand': 'your hand', 'graveyard': 'your graveyard', 'exile': 'exile'}
_OTHER_COSTS = ' in addition to paying its other costs'


def _spell(spell: Spell) -> tuple[str, Spell]:
    """Render the declared selector for corroboration. Only the permanent shorthand needs expansion."""
    origin = _ORIGIN.get(spell.zone or '')
    if spell.controller != 'you' or spell.guards or not origin:
        raise ValueError('Unverified caster or casting zone')
    if spell.fragment in ('is:permanent', _PERMANENT_SPELL):
        # Even a land with a second permanent type cannot be cast.
        kind = 'permanent'
        spell = spell.model_copy(update={'fragment': _PERMANENT_SPELL})
    else:
        field, _, kind = spell.fragment.partition(':')
        if field != 't' or kind not in _CARD_TYPES or kind == 'land':
            raise RuleViolation(
                'Unverified spell type',
                code='spell-fragment',
                expected='A castable type fragment t:<card type> other than land, or is:permanent.',
                observed=f'spell.fragment={spell.fragment!r}',
            )
    article = 'an' if kind[0] in 'aeiou' else 'a'
    return f'you may cast {article} {kind} spell from {origin}', spell


def _regulation(result: RuleResult, body: str) -> None:
    """Keep the cast as a proposal. Its grant and sacrifice share a single declaration."""
    rule = result.rule
    if isinstance(result, RegulateResult) and not isinstance(result.regulate.disposition, AllowOrigin):
        raise RuleViolation(
            'An additional sacrifice pays for permission to cast from a zone',
            code='sacrifice-permission',
            suffix='/effects/0/regulate/disposition/kind',
            expected='Bind the payment to the allow-origin grant and preserve its timing, limits and eligibility.',
            observed=result.regulate.disposition.kind,
        )
    if (
        not isinstance(rule, CastRule)
        or not isinstance(rule.disposition, AllowOrigin)
        or rule.duration != 'while-source-applies'
        or rule.clause.casefold().removesuffix('.') != body
        or not rule.eligibility
    ):
        raise ValueError('A paid origin grant needs the complete casting clause and its eligibility')
    offer = body.partition(' by sacrificing ')[0]
    origin = _ORIGIN.get(rule.disposition.origin)
    if not origin or not offer.endswith(f' from {origin}'):
        raise ValueError('The paid origin grant must identify the casting zone')
    if ' '.join(offer.partition(',')[0].split()) != 'once during each of your turns':
        return
    # Eligibility alone cannot establish a turn window. Require a turn
    # relationship on every successful arm, leaving the comparison to CEL.
    timing = compile_scoped(rule.timing, Timing) if rule.timing else None
    if (
        not timing
        or not any(
            timing.requires_same('turn_player', player, different=different)
            for player in ('actor', 'controller')
            for different in (False, True)
        )
        or not rule.limit
        or rule.limit.scope != 'grant'
        or rule.limit.maximum != 1
        or rule.limit.reset != 'turn'
    ):
        raise ValueError('A once-per-own-turn offer needs a turn_player comparison and a turn limit on this grant')


def validate(ability: ac.Ability, text: str) -> ac.StaticAbility | None:
    """Return a checked route, or None for a price outside this rule.

    Check the printed scope even when the declaration omits both payment
    and reference. Only an explicit selector can supply the spell filter.
    """
    body = text.rpartition(' | ')[2].strip().casefold().removesuffix('.')
    if 'cast ' not in body or 'by sacrificing ' not in body:
        return None
    if (
        not isinstance(ability, ac.StaticAbility)
        or ability.modifies
        or ability.choices
        or ability.source_clause
        or ability.occurrence != 1
        or any(isinstance(r, RequiredEvent) for r in ability.requires)
        or ability.moves_library
        or len(ability.payments) != 1
        or len(ability.effects) != 1
    ):
        raise ValueError('A paid casting permission needs one static offer and one price')

    payment = ability.payments[0]
    cast = ability.effects[0]
    if CANONICAL and isinstance(cast, SpellResult):
        raise RuleViolation(
            'A static casting permission does not perform a cast',
            code='sacrifice-permission',
            expected=(
                'Use effects[].regulate for this proposed cast. Bind its allow-origin disposition to the '
                'price, eligibility, timing and any usage limit. Do not emit spell-cast.'
            ),
            observed=f'static result={cast.event}, payment={cast.payment!r}',
        )
    if (
        not (isinstance(cast, RuleResult) or (isinstance(cast, SpellResult) and cast.event == 'spell-cast'))
        or cast.line not in (None, ability.line)
        or payment.line != ability.line
        or cast.payment != payment.id
        # A regulation offers the route. Its payment can be mandatory on use.
        # A cast result has no such offer and still needs the explicit election.
        or (isinstance(cast, SpellResult) and not payment.optional)
        or payment.sacrifice_guards
        or cast.mode
        or cast.guards
        or cast.check
        or cast.after
        or cast.requires
    ):
        raise RuleViolation(
            'Unverified sacrifice link for casting permission',
            code='sacrifice-permission',
            expected=(
                'Link the sacrifice on this line to the allow-origin grant as the price of using it. '
                'Preserve the offer restrictions.'
            ),
            observed=(
                f'result={type(cast).__name__}, payment={cast.payment!r}, price={payment.id!r}, '
                f'optional={payment.optional}, price line={payment.line}, result line={cast.line or ability.line}, '
                f'sacrifice guards={len(payment.sacrifice_guards)}, mode={cast.mode!r}, '
                f'guards={len(cast.guards)}, checks={len(cast.check)}, '
                f'after={len(cast.after)}, requires={len(cast.requires)}'
            ),
        )

    offer, _, price = body.partition(' by sacrificing ')
    if not price.endswith(_OTHER_COSTS) or payment.cost.sacrifice is None or payment.cost.sacrifice_self:
        raise ValueError('Missing additional sacrifice cost')

    # Verify the selection against the wire cost, then consume every field
    # of the same normalized cost the graph will use for the payment.
    component = _component(f'sacrifice {price.removesuffix(_OTHER_COSTS)}', payment.cost.as_cost(), name='')
    if not payment_bindings(component, _cost(payment)['cost']):
        raise ValueError('Incomplete or conflicting sacrifice payment')
    if isinstance(cast, RuleResult):
        _regulation(cast, body)
        return ability

    if not isinstance(cast.subject, Spell):
        raise ValueError('A paid casting permission needs a spell selector')
    command, spell = _spell(cast.subject)
    # A leading restriction must remain attached to the whole action.
    if offer != command and not any(
        offer == f'{citation_body(c.casefold(), body)}, {command}' for c in ability.conditions
    ):
        raise ValueError('Casting permission conflicts with the printed scope')
    return ability.model_copy(update={'effects': [cast.model_copy(update={'subject': spell})]})
