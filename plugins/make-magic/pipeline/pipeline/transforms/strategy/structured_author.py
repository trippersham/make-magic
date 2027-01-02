"""Transport for card extraction. A prompt-only backend cannot author a card."""

import errno
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol, runtime_checkable

from jsonschema import Draft202012Validator


class GenerationError(RuntimeError):
    """No reliable structured response was available for admission."""


class AuthorLaunchError(GenerationError):
    """The OS rejected the executable before the author could receive the prompt."""


class AuthorInterrupted(GenerationError):
    """Keep any reply bytes when communication fails without an exit status."""

    def __init__(self, raw: bytes):
        super().__init__('Structured author interrupted')
        self.raw = raw


@runtime_checkable
class StructuredAuthor(Protocol):
    def generate(self, prompt: str, *, schema: dict[str, Any]) -> str: ...


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise GenerationError('Duplicate field in structured result')
    return obj


def _invalid_constant(value: str) -> None:
    """Python's decoder accepts NaN and infinities unless explicitly disabled."""
    raise GenerationError('Invalid JSON number in structured response')


def decode_document(raw: bytes) -> Any:
    """Reject ambiguous fields at every level, including on a cache hit."""
    try:
        return json.loads(raw.decode(), object_pairs_hook=_unique, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise GenerationError('Malformed structured response') from exc


def checked_document(raw: bytes, schema: dict[str, Any]) -> str:
    """Verify the same schema sent to the provider. Do not echo source data in errors."""
    document = decode_document(raw)
    error = next(Draft202012Validator(schema).iter_errors(document), None)
    if error:
        raise GenerationError(f'Author schema violation at {error.json_path} ({error.validator})')
    return raw.decode()


@dataclass(frozen=True)
class Delivery:
    """Retain the first output, including partial output on timeout, before admission."""

    raw: bytes
    diagnostics: str
    status: int | None

    @property
    def used_tools(self) -> bool:
        return bool(re.search(r'^(?:exec|tool \S+\()', self.diagnostics, re.MULTILINE))

    def validate(self, schema: dict[str, Any]) -> str:
        if self.status != 0 or self.used_tools or not self.raw:
            raise GenerationError(f'Structured author failed (exit {self.status}, tools {self.used_tools})')
        return checked_document(self.raw, schema)


@dataclass(frozen=True)
class CodexAuthor:
    """Run in an empty working directory with no repository context or writable project."""

    model: str
    effort: str = 'high'
    executable: str = 'codex'
    timeout: int = 720

    def request(self, prompt: str, *, schema: dict[str, Any]) -> Delivery:
        """Supply the complete provider contract as a file. Never fall back to JSON mode."""
        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            work = base / 'empty'
            work.mkdir()
            out = base / 'reply'
            contract = base / 'schema.json'
            contract.write_text(json.dumps(schema, separators=(',', ':')), encoding='utf-8')
            command = [
                self.executable,
                'exec',
                '--ephemeral',
                '--skip-git-repo-check',
                '--sandbox',
                'read-only',
                '--color',
                'never',
                '-m',
                self.model,
                '-c',
                f'model_reasoning_effort={json.dumps(self.effort)}',
                '--output-schema',
                str(contract),
                '-o',
                str(out),
                '-',
            ]
            try:
                proc = subprocess.run(
                    command,
                    input=prompt.encode(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    cwd=work,
                    timeout=self.timeout,
                    check=False,
                )
                status, log = proc.returncode, proc.stderr
            except subprocess.TimeoutExpired as exc:
                status, log = None, exc.stderr or b''
            except OSError as exc:
                # run() also communicates with the child. A pipe failure cannot prove
                # non-delivery. Even a launch error is inconclusive if a reply exists.
                if out.exists():
                    raise AuthorInterrupted(out.read_bytes()) from exc
                if isinstance(exc, (FileNotFoundError, PermissionError, NotADirectoryError)) or exc.errno in (
                    errno.ENOEXEC,
                    errno.E2BIG,
                    errno.ETXTBSY,
                ):
                    raise AuthorLaunchError('Could not launch the structured author') from exc
                raise AuthorInterrupted(b'') from exc
            return Delivery(out.read_bytes() if out.is_file() else b'', log.decode(errors='replace'), status)

    def generate(self, prompt: str, *, schema: dict[str, Any]) -> str:
        return self.request(prompt, schema=schema).validate(schema)


@dataclass(frozen=True)
class ClaudeAuthor:
    """The CLI must return the structured object separately from its prose result."""

    model: str
    timeout: int = 240

    def generate(self, prompt: str, *, schema: dict[str, Any]) -> str:
        command = [
            'claude',
            '-p',
            '--output-format',
            'json',
            '--model',
            self.model,
            '--tools',
            '',
            '--json-schema',
            json.dumps(schema, separators=(',', ':')),
        ]
        try:
            with TemporaryDirectory() as directory:
                result = subprocess.run(
                    command,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    cwd=directory,
                    timeout=self.timeout,
                    check=True,
                )
            envelope = json.loads(result.stdout, object_pairs_hook=_unique, parse_constant=_invalid_constant)
        except (OSError, subprocess.SubprocessError, ValueError, RecursionError) as exc:
            raise GenerationError('Claude structured output failed') from exc
        # A complete-looking object can accompany a failed or truncated turn.
        # Some CLI responses supply only structured_output.
        if (
            not isinstance(envelope, dict)
            or envelope.get('type', 'result') != 'result'
            or envelope.get('subtype', 'success') != 'success'
            or envelope.get('is_error', False) is not False
            or envelope.get('stop_reason') in ('max_tokens', 'refusal', 'model_context_window_exceeded')
            or 'structured_output' not in envelope
        ):
            raise GenerationError('Claude did not supply a structured card response')
        return checked_document(json.dumps(envelope['structured_output']).encode(), schema)
