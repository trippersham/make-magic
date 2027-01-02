"""The full response schema used for intrinsic card authoring and admission."""

from functools import cache

from jsonschema import Draft202012Validator

from pipeline.transforms.strategy.guard_migration import archived_instructions
from pipeline.transforms.strategy.instructions import AuthorResponse


@cache
def validator(events: frozenset[str]) -> Draft202012Validator:
    """Keep the wire contract aligned with the reader and its installed Event catalog."""
    schema = AuthorResponse.model_json_schema(by_alias=True, mode='validation')
    schema['$schema'] = 'https://json-schema.org/draft/2020-12/schema'
    definitions = schema['$defs']
    definitions['Endpoint']['properties']['event']['enum'] = sorted(events)
    # TokenSpec defers its instructions to the same compiler to break a Python
    # import cycle. The wire format can reuse the definition directly. A holder
    # may have abilities, but cannot introduce a second custom token definition.
    definitions['TokenSpec']['properties']['instructions']['items'] = {
        '$ref': '#/$defs/Instruction',
        'properties': {'effects': {'items': {'properties': {'token_card': {'type': 'null'}}}}},
    }
    definitions['Instruction']['oneOf'] = [
        {'required': ['keyword'], 'properties': {'keyword': {'type': 'object'}}},
        {'required': ['effects'], 'properties': {'effects': {'minItems': 1}}},
    ]
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_response(document: dict, events: set[str]) -> None:
    """Check the isolated instruction replay wire before adding cache fields."""
    upgraded = archived_instructions(document)
    if not isinstance(upgraded, dict):
        raise ValueError('Archived instructions require an object')
    error = next(validator(frozenset(events)).iter_errors(upgraded), None)
    if error:
        # The exception's default message can contain a whole model response.
        raise ValueError(f'Invalid author response at {error.json_path} ({error.validator})')
