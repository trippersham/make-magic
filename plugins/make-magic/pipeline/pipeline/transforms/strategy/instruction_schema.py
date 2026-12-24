"""The full response schema used for intrinsic card authoring and admission."""

from functools import cache

from jsonschema import Draft202012Validator

from pipeline.transforms.strategy.instructions import AuthorResponse


@cache
def validator(events: frozenset[str]) -> Draft202012Validator:
    """Keep the wire contract aligned with the reader and its installed Event catalog."""
    schema = AuthorResponse.model_json_schema(by_alias=True, mode='validation')
    schema['$schema'] = 'https://json-schema.org/draft/2020-12/schema'
    definitions = schema['$defs']
    definitions['Endpoint']['properties']['event']['enum'] = sorted(events)
    # Pydantic checks patterned dictionary keys, while JSON Schema permits
    # unmatched keys unless the schema explicitly closes the dictionary.
    definitions['Guard']['properties']['bind']['additionalProperties'] = False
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
    # Guard's Python before-validator checks operand shapes before numeric
    # coercion. Express the same constraints for clients validating plain JSON.
    scalar = {'$ref': '#/$defs/_Scalar'}
    threshold = {'anyOf': [{'type': 'number'}, {'type': 'string', 'pattern': r'^\$[a-z][a-z0-9_]*$'}]}
    definitions['_Rule'] = {
        'anyOf': [
            scalar,
            {
                'type': 'object',
                'minProperties': 1,
                'maxProperties': 1,
                'additionalProperties': False,
                'properties': {
                    'eq': scalar,
                    'ne': scalar,
                    'min': threshold,
                    'max': threshold,
                    'in': {'type': 'array', 'minItems': 1, 'items': scalar},
                },
            },
        ]
    }
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_response(document: dict, events: set[str]) -> None:
    """Check the author's original structure, before introducing any cache fields."""
    error = next(validator(frozenset(events)).iter_errors(document), None)
    if error:
        # The exception's default message can contain a whole model response.
        raise ValueError(f'Invalid author response at {error.json_path} ({error.validator})')
