"""Verify a static casting permission with a linked sacrifice (CR 118.8, 601.2)."""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_compiler import _cost
from pipeline.transforms.strategy.ability_events import RequiredEvent, SpellResult
from pipeline.transforms.strategy.ability_participants import Spell
from pipeline.transforms.strategy.card_rules import payment_bindings
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.conditional_edges import _PERMANENT
from pipeline.transforms.strategy.contingent_payments import _component
from pipeline.transforms.strategy.fragments import _CARD_TYPES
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
    if (
        not isinstance(cast, SpellResult)
        or cast.event != 'spell-cast'
        or not isinstance(cast.subject, Spell)
        or cast.line not in (None, ability.line)
        or payment.line != ability.line
        or cast.payment != payment.id
        or not payment.optional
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
                'Use one spell-cast result with a spell selector, linked by payment to the '
                'optional sacrifice on the same line. Preserve the printed restriction on the '
                'offer.'
            ),
            observed=(
                f'result={type(cast).__name__}, payment={cast.payment!r}, price={payment.id!r}, '
                f'optional={payment.optional}, price line={payment.line}, result line={cast.line or ability.line}, '
                f'sacrifice guards={len(payment.sacrifice_guards)}, mode={cast.mode!r}, '
                f'guards={len(cast.guards)}, checks={len(cast.check)}, '
                f'after={len(cast.after)}, requires={len(cast.requires)}'
            ),
        )

    command, spell = _spell(cast.subject)
    offer, _, price = body.partition(' by sacrificing ')
    # A leading restriction must remain attached to the whole action.
    if offer != command and not any(
        offer == f'{citation_body(c.casefold(), body)}, {command}' for c in ability.conditions
    ):
        raise ValueError('Casting permission conflicts with the printed scope')
    if not price.endswith(_OTHER_COSTS) or payment.cost.sacrifice is None or payment.cost.sacrifice_self:
        raise ValueError('Missing additional sacrifice cost')

    # Verify the selection against the wire cost, then consume every field
    # of the same normalized cost the graph will use for the payment.
    component = _component(f'sacrifice {price.removesuffix(_OTHER_COSTS)}', payment.cost.as_cost(), name='')
    if not payment_bindings(component, _cost(payment)['cost']):
        raise ValueError('Incomplete or conflicting sacrifice payment')
    return ability.model_copy(update={'effects': [cast.model_copy(update={'subject': spell})]})
