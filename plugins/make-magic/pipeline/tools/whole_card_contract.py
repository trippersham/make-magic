"""Check the ordered structured-author request offline, optionally against an installed wheel."""

import json
import re
import subprocess
import sys
import sysconfig
import tomllib
from hashlib import sha256
from importlib.metadata import distributions
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def _capture(root: Path) -> dict:
    """Capture exactly what author_card sends, without starting a provider."""
    import pipeline

    if Path(pipeline.__file__).resolve().parent != root / 'pipeline':
        raise ValueError('pipeline imported outside requested installation')
    from pipeline.transforms.strategy import card_extraction, machine_vocab

    class Capture:
        def generate(self, prompt: str, *, schema: dict) -> str:
            self.schema = json.dumps(schema, separators=(',', ':'))
            self.prompt = prompt
            return '{"abilities":[],"keywords":[],"tokens":[],"unsupported":[],"ignored":[1]}'

    source = {'name': 'Study', 'oracle_id': 'fixture', 'type_line': 'Sorcery', 'oracle_text': 'Draw two cards.'}
    data = card_extraction.card_input(source)
    capture = Capture()
    card_extraction.author_card(data, capture)
    if marker := re.search(r'{{[^{}]+}}', capture.prompt):
        raise ValueError(f'unresolved prompt marker {marker.group()}')
    if not capture.prompt.endswith('\nCard data:\n' + json.dumps(data, ensure_ascii=False)):
        raise ValueError('missing prompt source')
    if root == ROOT:
        version = tomllib.loads((root / 'pyproject.toml').read_text())['project']['version']
    else:
        (dist,) = distributions(path=[str(root)], name='make-magic-pipeline')
        version = dist.version
    return {
        'schema': capture.schema,
        'prompt': capture.prompt,
        'contract': machine_vocab.author_contract(),
        'extraction': machine_vocab.EXTRACTION_VERSION,
        'derivation': machine_vocab.DERIVATION_VERSION,
        'package': version,
    }


def _probe(root: Path) -> dict:
    """Ignore PYTHONPATH and editable .pth files. Share only installed dependencies."""
    from pipeline.transforms.strategy.graph_builder import CANONICAL, direct_enabled

    # Validate the process selection before probing either installation.
    env = {'MAKE_MAGIC_GRAPH_BUILDER': 'direct'} if direct_enabled() else {}
    if CANONICAL:
        env['MAKE_MAGIC_AUTHOR_CONTRACT'] = 'canonical'
    command = [sys.executable, '-I', '-S', '-B', __file__, sysconfig.get_path('purelib')]
    result = subprocess.run(command, cwd=root, env=env, capture_output=True)
    if result.returncode:
        raise ValueError(f'pipeline contract probe failed in {root}\n{result.stderr.decode()}')
    return json.loads(result.stdout)


def _validate(schema: dict) -> dict:
    """Follow each local definition once. Example dictionaries are data, never subschemas."""
    from jsonschema import Draft202012Validator

    from pipeline.transforms.strategy.ability_contract import participant_key
    from pipeline.transforms.strategy.graph_builder import CANONICAL

    definitions = schema['$defs']
    required_examples = (
        'Cost',
        'ActionRestriction',
        'SourcePresence',
        'ActivationLimit',
        'ActivationRule',
        'CastRule',
        'CopyTargets',
        'ReturnOriginal',
        'ExchangeControl',
    )
    if CANONICAL:
        required_examples += ('Cycling', 'NumberedKeyword', 'Populate')
    for name in required_examples:
        if not definitions.get(name, {}).get('examples'):
            raise ValueError(f'{name} lost its author guidance examples')
    selection = participant_key()
    field_examples = (
        ('SpellAbility', selection),
        ('TriggeredAbility', selection),
        ('ActivatedAbility', selection),
        ('TriggeredAbility', 'triggers'),
        ('JointParticipant', 'joint_condition'),
        ('PendingReplacement', 'disposition'),
    )
    if CANONICAL:
        field_examples += (('ResponseOnly', 'response'), ('Guard', 'condition'))
    for name, field in field_examples:
        declaration = definitions.get(name, {}).get('properties', {}).get(field, {})
        guidance = declaration.get('examples')
        # An empty selection can be legal without showing how to declare a participant.
        if not isinstance(guidance, list) or not any(
            value.strip() if isinstance(value, str) else value for value in guidance
        ):
            raise ValueError(f'{name}.{field} lost its author guidance examples')
    # Pydantic may qualify a definition name to disambiguate modules. Use its wire discriminator.
    multipliers = [
        node for node in definitions.values() if node.get('properties', {}).get('kind', {}).get('const') == 'multiply-x'
    ]
    if len(multipliers) != 1 or not multipliers[0].get('examples'):
        raise ValueError('multiply-x lost its author guidance examples')
    abilities = {arm['$ref'] for arm in definitions['Ability']['anyOf']}
    seen: set[str] = set()
    event_order: set[tuple[str, str]] = set()
    examples = []
    counts = {'objects': 0, 'fields': 0, 'definitions': len(definitions), 'examples': 0}
    forbidden = {'oneOf', 'allOf', 'discriminator', 'default', 'if', 'then', 'else', 'not', 'patternProperties'}

    retired = {'provision', 'consequence', 'modifies', 'after', 'check', 'moves_library', 'sacrifice_guards'}

    def visit(node: dict, path: str) -> None:
        if invalid := node.keys() & forbidden:
            raise ValueError(f'{path} unsupported keywords {sorted(invalid)}')
        if '$ref' in node:
            ref = node['$ref']
            name = ref.removeprefix('#/$defs/')
            if len(node) != 1 or name == ref or name not in definitions:
                raise ValueError(f'{path} invalid reference {ref}')
            if name not in seen:
                seen.add(name)
                visit(definitions[name], name)
            return
        if 'examples' in node:
            examples.append((path, node))
        if node.get('type') == 'object' or 'properties' in node:
            fields = node['properties']
            if CANONICAL and (obsolete := retired.intersection(fields)):
                raise ValueError(f'{path} exposes retired author fields {sorted(obsolete)}')
            if CANONICAL and not node.get('description', '').strip():
                raise ValueError(f'{path} lost its author guidance description')
            if node.get('additionalProperties') is not False or node.get('required') != list(fields):
                raise ValueError(f'{path} must be closed with every field required in declaration order')
            first = next(iter(fields), None)
            if ('event' in fields and first != 'event') or (f'#/$defs/{path}' in abilities and first != 'kind'):
                raise ValueError(f'{path} must lead with its discriminator')
            if CANONICAL and 'operation' in fields and 'disposition' in fields and first != 'operation':
                raise ValueError(f'{path} must lead with its discriminator')
            if 'event' in fields:
                for left, right in combinations(fields, 2):
                    if (right, left) in event_order:
                        raise ValueError(f'{path} reverses shared Event fields {left} and {right}')
                    event_order.add((left, right))
            counts['objects'] += 1
            counts['fields'] += len(fields)
            for key, child in fields.items():
                visit(child, f'{path}.{key}')
        if node.get('type') == 'array' and (not isinstance(node.get('items'), dict) or not node['items']):
            raise ValueError(f'{path} must constrain its array items')
        if 'items' in node:
            visit(node['items'], path + '[]')
        for i, arm in enumerate(node.get('anyOf', [])):
            visit(arm, f'{path}.anyOf[{i}]')

    visit(schema, 'Extraction')
    if missing := definitions.keys() - seen:
        raise ValueError(f'unreachable definitions {sorted(missing)}')
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    if CANONICAL:
        from jsonschema import ValidationError, validators

        def ordered(validator, properties, instance, schema):
            # Check demonstrations only. Provider replies remain ordinary unordered JSON.
            if isinstance(instance, dict) and list(instance) != list(properties):
                yield ValidationError('Example must follow the declared property order')
            yield from Draft202012Validator.VALIDATORS['properties'](validator, properties, instance, schema)

        validator = validators.extend(Draft202012Validator, {'properties': ordered})(schema)
    for path, node in examples:
        local = validator.evolve(schema=node)
        for i, value in enumerate(node['examples']):
            if error := next(local.iter_errors(value), None):
                raise ValueError(f'{path}.examples[{i}] fails {error.validator} at {error.json_path}')
            counts['examples'] += 1
    if CANONICAL:
        # The provider schema only establishes shape. Exercise the payment projection
        # too, since a model-valid operation can still be missing from the consumer.
        from pipeline.transforms.strategy.ability_contract import Cost

        for i, price in enumerate(definitions['Cost']['examples']):
            try:
                declared = Cost.model_validate_json(json.dumps(price))
                ports = declared.payment_order()
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Cost.examples[{i}] failed payment projection') from exc
            if len(ports) != len(price['events']):
                raise ValueError(f'Cost.examples[{i}] lost a payment component')
    return counts


def _compare(source: dict, installed: dict) -> None:
    """Compare compact schema strings so reordering alone breaks parity."""
    for key, value in source.items():
        if installed.get(key) != value:
            raise ValueError(f'wheel differs from source in {key}')


def _install(work: Path) -> Path:
    """Use cached build dependencies and discard the temporary installation with the wheel."""
    from tools.whole_card_inventory import require_storage

    # The wheel takes 17 MiB and the package under 30 MiB. Hard links avoid a second unpacked copy.
    require_storage(work, 60 * 1024**2)
    options = ['--offline', '--python', sys.executable]
    subprocess.run(['uv', 'build', '--wheel', *options, '--out-dir', work], cwd=ROOT, check=True)
    (wheel,) = work.glob('*.whl')
    site = work / 'installed'
    subprocess.run(
        [
            'uv',
            'pip',
            'install',
            *options,
            '--cache-dir',
            work / 'cache',
            '--link-mode',
            'hardlink',
            '--no-deps',
            '--target',
            site,
            wheel,
        ],
        cwd=work,
        check=True,
    )
    return site


def check_contract(*, wheel: bool) -> dict:
    """Return a compact report only after validating the full request and any requested parity check."""
    source = _probe(ROOT)
    schema = source['schema'].encode()
    if sha256(schema).hexdigest() != source['contract']:
        raise ValueError('author fingerprint differs from emitted schema')
    counts = _validate(json.loads(schema))
    if wheel:
        with TemporaryDirectory() as work:
            _compare(source, _probe(_install(Path(work))))
    prompt = source.pop('prompt').encode()
    del source['schema']
    return {
        **source,
        **counts,
        'schema_bytes': len(schema),
        'prompt_bytes': len(prompt),
        'prompt_sha256': sha256(prompt).hexdigest(),
        'wheel': wheel,
    }


if __name__ == '__main__':
    # -S leaves out site-packages and its editable hooks. Add only the selected roots.
    sys.path.extend([str(Path.cwd()), sys.argv[1]])
    print(json.dumps(_capture(Path.cwd())))
