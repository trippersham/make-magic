"""Rules governing proposed actions. A grant never supplies the action it permits."""

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, PositiveInt, model_validator

from pipeline.transforms.strategy import cel_program
from pipeline.transforms.strategy.ability_participants import Closed, Text

type Origin = Literal['graveyard', 'hand', 'exile', 'command', 'library']
Player = Annotated[str, Field(min_length=1, json_schema_extra={'domain': 'player'})]


class Actors(Closed):
    actor: Player
    controller: Player


class Eligibility(Actors):
    """The actor's relation to this controller is independent of turn timing."""

    opponent: bool


class Casting(Eligibility):
    origin_player: Player
    origin: Origin
    mana_value: int = Field(ge=0)
    permanent_spell: bool


class Activating(Eligibility):
    mana_ability: bool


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
    reset: Literal['turn'] = Field(description='A new turn starts a new allowance. Never predict the current count.')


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


class AllowOrigin(Closed):
    """Permit a spell from this zone, leaving timing and payment unchanged."""

    kind: Literal['allow-origin']
    origin: Origin = Field(
        description='Zone the proposed cast must originate from. The card and controller still have to qualify.'
    )


class AllowTiming(Closed):
    """Permit instant timing for a cast from an independently legal origin."""

    kind: Literal['allow-timing']


class Rule(Closed):
    """Supply one regulation as a provision. Neither the rule nor a query is a cast or activation."""

    kind: Literal['regulate']
    clause: Text = Field(description='Exact printed clause granting or restricting this action on the owning Ability.')
    duration: Literal['while-source-applies', 'while-on-stack', 'end-of-turn'] = Field(
        description='Lifetime of the rule at its source. A separate timing condition restricts when it may be used.'
    )
    timing: Text | None = Field(
        description=f'Boolean CEL window over {names(Timing)}. Null means no extra timing constraint.'
    )
    limit: Allowance | None = Field(
        description='Printed allowance or null. Put an intrinsic activation cap on its Ability instead.'
    )

    @model_validator(mode='after')
    def check_scope(self) -> Self:
        if self.timing is not None:
            cel_program.compile_scoped(self.timing, Timing)
        if (
            self.limit
            and self.limit.scope == 'grant'
            and (
                isinstance(self, ActivationRule)
                or (isinstance(self, CastRule) and isinstance(self.consequence, Prohibit))
            )
        ):
            raise ValueError('An outright prohibition supplies no grant to count')
        return self


class CastRule(Rule):
    """Regulate a proposed cast. Test the chosen face and origin. A permission grants only its stated exception."""

    model_config = ConfigDict(
        {
            'json_schema_extra': {
                'examples': [
                    {
                        'kind': 'regulate',
                        'clause': 'You may cast spells from your graveyard during your turn.',
                        'duration': 'while-source-applies',
                        'timing': 'actor == turn_player',
                        'limit': None,
                        'operation': 'cast',
                        'eligibility': 'actor == controller && actor == origin_player',
                        'consequence': {'kind': 'allow-origin', 'origin': 'graveyard'},
                    }
                ]
            }
        }
    )
    operation: Literal['cast']
    eligibility: Text | None = Field(
        description=f'Boolean CEL over {names(Casting)}. Null matches every cast. '
        'Use opponent for an opponent of the source controller.'
    )
    consequence: Prohibit | AllowOrigin | AllowTiming = Field(
        description='Ban, relax origin, or relax timing. Never infer a free payment.'
    )

    @model_validator(mode='after')
    def checked(self) -> Self:
        if self.eligibility is not None:
            cel_program.compile_scoped(self.eligibility, Casting)
        return self


class ActivationRule(Rule):
    """Regulate activations. Excluding mana abilities requires evidence about the selected activation."""

    model_config = ConfigDict(
        {
            'json_schema_extra': {
                'examples': [
                    {
                        'kind': 'regulate',
                        'clause': 'Players cannot activate nonmana abilities.',
                        'duration': 'while-source-applies',
                        'timing': None,
                        'limit': None,
                        'operation': 'activate',
                        'eligibility': '!mana_ability',
                        'consequence': {'kind': 'prohibit'},
                    }
                ]
            }
        }
    )
    operation: Literal['activate']
    eligibility: Text | None = Field(
        description=f'Boolean CEL over {names(Activating)}. Null matches every activation. '
        'Use opponent for an opponent of the source controller.'
    )
    consequence: Prohibit = Field(description='Prohibit the selected activations. Triggered abilities are independent.')

    @model_validator(mode='after')
    def checked(self) -> Self:
        if self.eligibility is not None:
            cel_program.compile_scoped(self.eligibility, Activating)
        return self
