"""Rules governing proposed actions. A grant never supplies the action it permits."""

from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self, get_args

from pydantic import ConfigDict, Field, PositiveInt, model_validator

from pipeline.transforms.strategy import cel_program
from pipeline.transforms.strategy.ability_participants import Closed, Text
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.linked_exile import LinkedExile
from pipeline.transforms.strategy.provision_permissions import PermanentType
from pipeline.transforms.strategy.result_references import ResultName

type Origin = Literal['graveyard', 'hand', 'exile', 'command', 'library']
Player = Annotated[str, Field(min_length=1, json_schema_extra={'domain': 'player'})]


class Actors(Closed):
    actor: Player
    controller: Player


class Eligibility(Actors):
    """The actor's relation to this controller is independent of turn timing."""

    opponent: bool


ObjectIdentity = Annotated[str, Field(min_length=1, json_schema_extra={'domain': 'object'})]


class Casting(Eligibility):
    subject: ObjectIdentity
    holder: ObjectIdentity
    origin_player: Player
    origin: Origin
    mana_value: int = Field(ge=0)
    permanent_spell: bool


class Activating(Eligibility):
    """Characteristics belong to the source of the proposed activation, never the issuer."""

    mana_ability: bool
    if CANONICAL:
        source_zone: Literal['battlefield', 'hand', 'library', 'graveyard', 'exile', 'stack', 'command']
        source_types: list[PermanentType] = Field(max_length=len(get_args(PermanentType)))


class Timing(Actors):
    turn_player: Player


class Usage(Closed):
    prior: int = Field(ge=0)
    maximum: PositiveInt


def names(model: type[Closed]) -> str:
    return ', '.join(model.model_fields)


def under_limit(prior: int | None, maximum: int) -> bool | None:
    """Use evidence about a proposed set of uses without maintaining a counter."""
    data: dict[str, object] = {'maximum': maximum}
    if prior is not None:
        data['prior'] = prior
    return cel_program.evaluate_scoped('prior < maximum', Usage, data)


def within_limit(matches: list[bool | None], maximum: int) -> bool | None:
    """Only uncertain matches that could change the outcome leave the cap unknown."""
    certain = matches.count(True)
    possible = certain + matches.count(None)
    if certain and not under_limit(certain - 1, maximum):
        return False
    if possible and not under_limit(possible - 1, maximum):
        return None
    return True


class ActivationLimit(Closed):
    """On the owning activated Ability's requires. One cap covers its payments and all results."""

    model_config = ConfigDict(
        {
            'json_schema_extra': {
                'examples': [
                    {
                        'kind': 'activation-limit',
                        'clause': 'Activate only once each turn.',
                        'maximum': 1,
                        'reset': 'turn',
                    }
                ]
            }
        }
    )
    kind: Literal['activation-limit']
    clause: Text = Field(
        description='Cite the activation limit itself. Declare a separate timing condition if printed.'
    )
    maximum: PositiveInt = Field(
        description='Activations of this Ability on this holder. Control changes do not reset it.'
    )
    if TYPE_CHECKING or CANONICAL:
        reset: Literal['turn', 'holder'] = Field(
            description=(
                'A turn cap resets each turn. A holder cap lasts for this ability on this object. '
                'The shared Exhaust rule already supplies one use per holder. Author the ordinary activation '
                'and its full cost and results. No additional limit or current count is needed for Exhaust.'
            )
        )
    else:
        reset: Literal['turn'] = Field(
            description='A new turn starts a new allowance. Never predict the current count.'
        )


class Allowance(Closed):
    """Limit the operation through this grant or across all routes for one player."""

    scope: Literal['grant', 'player'] = Field(
        description='Use grant for a single source allowance, player for an overall cap.'
    )
    maximum: PositiveInt = Field(description='Maximum actual uses, independent of the number of resulting Events.')
    reset: Literal['turn'] = Field(description='Compare proposed uses in the same turn. Do not track prior plays.')


class Prohibit(Closed):
    """Disallow the matched action across all routes."""

    kind: Literal['prohibit']


class ProhibitMana(Closed):
    """Forbid spending mana on this cast, including increases and additional costs.

    For the printed restriction on this spell use subject == holder. This
    does not waive a price and is independent of any permission to cast.
    """

    kind: Literal['prohibit-mana']


class AllowOrigin(Closed):
    """Permit a spell from this zone, leaving timing and payment unchanged."""

    kind: Literal['allow-origin']
    origin: Origin = Field(
        description='Zone the proposed cast must originate from. The card and controller still have to qualify.'
    )


class AllowTiming(Closed):
    """Permit instant timing for a cast from an independently legal origin."""

    kind: Literal['allow-timing']


class AllowContribution(Closed):
    """One other player may pay part or all of the final generic component before the caster."""

    kind: Literal['allow-generic-contribution']


class Commander(Closed):
    """The triggered ability's controller may choose one commander they own in command."""

    if CANONICAL:
        __doc__ = "Choose one commander the ability's controller owns in command."

    kind: Literal['commander']


class ExiledCard(Closed):
    """Reuse one named card exiled by this action. A fallback is a separate movement."""

    kind: Literal['exiled-card']
    exiled: ResultName = Field(
        description=(
            'Name the earlier card-exiled result on this same action. Require its success in requires.'
            if CANONICAL
            else 'Earlier card-exiled result on this same action. Cite it in after.'
        )
    )
    payment: Literal['bargain'] | None = Field(description='Printed keyword price enabling only this offer, if any.')
    face_down: bool = Field(description='Keep the card private when the exile is face down.')
    fallback: ResultName | None = Field(
        description='Name the later card-moved-from-exile result if the card is not cast this way.'
    )


# The same rooted JSON pointer locates immediate and linked exile diagnostics.
BINDING_POINTER = '/regulate/disposition/binding' if CANONICAL else '/provision/consequence/binding'


class AllowImmediate(Closed):
    """Offer one cast as this Ability resolves, without creating a spell-cast Event.

    Use this consequence with duration during-resolution and limit null.
    The permission itself represents the option. Leave optional null on
    the provision. Cite the granting clause on the resolving Ability.
    A waiver preserves taxes, additional payments and spending prohibitions.

    For exiled-card, exile the single search result with role found.
    Both the offer and any fallback name that exile in after. Put any
    keyword price on the binding and leave the effect's payment null.
    For linked-exile, library names another Ability and its exile result
    on this holder. In both the binding and the effect, set payment to
    the result that exiles the triggering spell. Leave after empty.
    Exclude the current payment from the offered cards.
    """

    if CANONICAL:
        __doc__ = """Offer one cast as this Ability resolves, without creating a spell-cast Event.

        Use duration during-resolution and limit null. The permission represents
        the option. Leave optional null on the rule and cite the granting
        clause on the resolving Ability. Preserve additional costs and prohibitions.
        For exiled-card, exile the single search result with role found. Require
        that exile to succeed for both the offer and any fallback. On the fallback
        set subject.from to that same exile result. Requiring success alone leaves
        the card unidentified. Put a keyword price for the offer in binding.payment.
        Leave the effect's payment null. Preserve limits on the offered spell in
        eligibility, even when its mana cost is waived.
        For linked-exile, library identifies an Ability and its exile on this holder.
        Set payment on the binding and effect to the result exiling the triggering
        spell. Omit a separate success requirement. Exclude that card from the offer.
        """

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'allow-immediate',
                    'origin': 'command',
                    'mana_cost': 'waived',
                    'binding': {'kind': 'commander'},
                },
                {
                    'kind': 'allow-immediate',
                    'origin': 'exile',
                    'mana_cost': 'waived',
                    'binding': {
                        'kind': 'exiled-card',
                        'exiled': 'away',
                        'payment': None,
                        'face_down': False,
                        'fallback': 'return',
                    },
                },
                {
                    'kind': 'allow-immediate',
                    'origin': 'exile',
                    'mana_cost': 'waived',
                    'binding': {
                        'kind': 'linked-exile',
                        'actor': 'trigger-caster',
                        'library': {'ability': 'seed', 'result': 'initial'},
                        'payment': 'deposit',
                        'exclude': 'current-payment',
                        'card_filter': '',
                    },
                },
            ]
        }
    )
    kind: Literal['allow-immediate']
    origin: Literal['command', 'exile']
    mana_cost: Literal['waived']
    binding: Commander | ExiledCard | LinkedExile = Field(
        description='Bind the exact offered card or the eligible group linked to this source.',
        examples=[{'kind': 'commander'}],
    )

    @model_validator(mode='after')
    def matching_origin(self) -> Self:
        if isinstance(self.binding, Commander) != (self.origin == 'command'):
            raise ValueError('The proposed origin must match the offered card')
        return self


class Rule[Operation](Closed):
    """Supply one regulation as a provision. Neither the rule nor a query is a cast or activation."""

    if TYPE_CHECKING or not CANONICAL:
        kind: Literal['regulate']
    else:
        __doc__ = 'A rule on a proposed action, owned by the issuing Ability.'
        kind: ClassVar[Literal['regulate']] = 'regulate'
    if TYPE_CHECKING or CANONICAL:
        operation: Operation
    clause: Text = Field(description='Exact printed clause granting or restricting this action on the owning Ability.')
    duration: Literal['while-source-applies', 'while-on-stack', 'end-of-turn', 'during-resolution'] = Field(
        description='Lifetime of the rule at its source. A separate timing condition restricts when it may be used.'
    )
    timing: Text | None = Field(
        description=f'Boolean CEL window over {names(Timing)}. Null means no extra timing constraint.'
    )
    limit: Allowance | None = Field(
        description='Printed allowance or null. Put an intrinsic activation cap on its Ability instead.'
    )

    if not (TYPE_CHECKING or CANONICAL):
        operation: Operation

    @model_validator(mode='after')
    def check_scope(self) -> Self:
        immediate = isinstance(self, CastRule) and isinstance(self.disposition, AllowImmediate)
        if immediate != (self.duration == 'during-resolution'):
            raise ValueError('Only an immediate cast can bind a single resolution window')
        if immediate and self.limit:
            raise ValueError('A one-time offer cannot create a turn allowance')
        if self.timing is not None:
            cel_program.compile_scoped(self.timing, Timing)
        if (
            self.limit
            and self.limit.scope == 'grant'
            and (
                isinstance(self, ActivationRule)
                or (isinstance(self, CastRule) and isinstance(self.disposition, Prohibit))
            )
        ):
            raise ValueError('An outright prohibition supplies no grant to count')
        return self


class CastRule(Rule[Literal['cast']]):
    """Regulate a proposed cast. Test the chosen face and origin. A permission grants only its stated exception."""

    if CANONICAL:
        __doc__ = """Regulate a proposed cast. Test the chosen face and origin.
        A limit on casts per player uses prohibit with limit.scope player.
        A limit on a permission uses limit.scope grant. A limit on casts
        never changes mana cost. Use price reductions only for a lower price.
        Use allow-origin for permission to cast from a zone. Link a required
        payment on the granting effect. Keep timing and limits on the grant.
        Use allow-immediate when a resolving ability offers a specific cast.
        A linked-paid-exile-offer requires an activation and a separate mana
        ability that put paid spells into its linked exile group.
        An alternative-mana-payment replaces this source spell's own price
        through a static ability. A generic-price-reduction only lowers a price.
        """

    model_config = ConfigDict(
        {
            'json_schema_extra': {
                'examples': [
                    {
                        **({} if CANONICAL else {'kind': 'regulate'}),
                        'operation': 'cast',
                        'clause': 'During each of your turns, you may cast one spell from your graveyard.',
                        'duration': 'while-source-applies',
                        'timing': 'actor == turn_player',
                        'limit': {'scope': 'grant', 'maximum': 1, 'reset': 'turn'},
                        'eligibility': 'actor == controller && actor == origin_player',
                        ('disposition' if CANONICAL else 'consequence'): {
                            'kind': 'allow-origin',
                            'origin': 'graveyard',
                        },
                    }
                ]
            }
        }
    )
    eligibility: Text | None = Field(
        description=f'Boolean CEL over {names(Casting)}. Null matches every cast. '
        'Use opponent for an opponent of the source controller.'
    )
    if TYPE_CHECKING or CANONICAL:
        disposition: Prohibit | ProhibitMana | AllowOrigin | AllowTiming | AllowContribution | AllowImmediate = Field(
            description='Ban spending or casting, allow origin, timing, one immediate cast, or generic contributions. '
            'For printed Assist use the keyword instead.',
            examples=[{'kind': 'allow-generic-contribution'}],
        )
    else:
        consequence: Prohibit | ProhibitMana | AllowOrigin | AllowTiming | AllowContribution | AllowImmediate = Field(
            description='Ban spending or casting, allow origin, timing, one immediate cast, or generic contributions. '
            'For printed Assist use the keyword instead.',
            examples=[{'kind': 'allow-generic-contribution'}],
        )

        @property
        def disposition(
            self,
        ) -> Prohibit | ProhibitMana | AllowOrigin | AllowTiming | AllowContribution | AllowImmediate:
            return self.consequence

    @model_validator(mode='after')
    def checked(self) -> Self:
        if isinstance(self.disposition, ProhibitMana) and self.limit:
            raise ValueError('A mana spending ban has no usage allowance')
        if self.eligibility is not None:
            cel_program.compile_scoped(self.eligibility, Casting)
        return self


class ActivationRule(Rule[Literal['activate']]):
    """Regulate activations. Excluding mana abilities requires evidence about the selected activation."""

    model_config = ConfigDict(
        {
            'json_schema_extra': {
                'examples': [
                    {
                        **({} if CANONICAL else {'kind': 'regulate'}),
                        'operation': 'activate',
                        'clause': 'Players cannot activate nonmana abilities.',
                        'duration': 'while-source-applies',
                        'timing': None,
                        'limit': None,
                        'eligibility': '!mana_ability',
                        ('disposition' if CANONICAL else 'consequence'): {'kind': 'prohibit'},
                    }
                ]
            }
        }
    )
    eligibility: Text | None = Field(
        description=f'Boolean CEL over {names(Activating)}. Null matches every activation. '
        'Use opponent for an opponent of the source controller.'
        + (
            ' Match the proposed permanent with source_zone == "battlefield" && "artifact" in source_types.'
            if CANONICAL
            else ''
        )
    )
    if TYPE_CHECKING or CANONICAL:
        disposition: Prohibit = Field(
            description='Prohibit the selected activations. Triggered abilities are independent.'
        )
    else:
        consequence: Prohibit = Field(
            description='Prohibit the selected activations. Triggered abilities are independent.'
        )

        @property
        def disposition(self) -> Prohibit:
            return self.consequence

    @model_validator(mode='after')
    def checked(self) -> Self:
        if self.eligibility is not None:
            cel_program.compile_scoped(self.eligibility, Activating)
        return self
