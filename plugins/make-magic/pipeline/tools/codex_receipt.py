"""Bind a Codex request to its first delivery without storing diagnostics or interpreting JSON."""

import re
import shutil
import subprocess
from collections.abc import Set
from hashlib import file_digest
from pathlib import Path

from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery
from tools.mechanical_capture import CaptureError, Response

# Only this CLI framing has been verified against the control capture.
_VERSION = '0.177.1'

_MODEL = re.compile(r'[\w.-]+')
_EFFORT = re.compile(r'[a-z]+')
_SESSION = re.compile(r'[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}')
# The campaign pins the executable. Check the observed envelope and policy here, including
# the optional approval notice. Never search past an unknown preamble for a plausible header.
_HEADER = re.compile(
    r'(?:WARNING: This thread is configured to ask a human for approval\.[^\r\n]*\n'
    r'(?:- To review [^\r\n]*\n- To change [^\r\n]*\n- To disable [^\r\n]*\n)?)?'
    rf'OpenAI Codex v{re.escape(_VERSION)}\n--------\n'
    r'workdir: (?:/[^\r\n]*/|[A-Za-z]:\\[^\r\n]*\\)empty\n'
    rf'model: ({_MODEL.pattern})\nprovider: openai\napproval: on-request\nsandbox: read-only\n'
    rf'reasoning effort: ({_EFFORT.pattern})\nreasoning summaries: none\n'
    rf'session id: ({_SESSION.pattern})\n--------\nuser\n'
)
_HOOKS = 'hook: UserPromptSubmit\nhook: UserPromptSubmit Completed\n'
# Match the capture protocol's 18-digit bound before converting untrusted counts to integers.
_USAGE = re.compile(r'tokens used\n([0-9]{1,18}|[0-9]{1,3}(?:,[0-9]{3}){1,5})\n?')
_TOOL = re.compile(
    r'^[ \t]*(?:exec\b|tool[ \t]+\S+\(|web search\b)|"type"\s*:\s*"(?:command_execution|mcp_tool_call|web_search)"',
    re.I | re.M,
)
# Require the entire refusal event. Local disk and connection errors can mention quota.
_QUOTA = re.compile(r'ERROR: usage limit reached\n?')


def identify_cli() -> dict[str, str]:
    """Fingerprint the live executable before a claim. Dispatch with the resolved path."""
    executable = shutil.which('codex')
    if not executable:
        raise CaptureError('Codex executable unavailable')
    try:
        path = Path(executable).resolve(strict=True)
        before = path.stat()
        with path.open('rb') as binary:
            digest = file_digest(binary, 'sha256').hexdigest()
        result = subprocess.run(
            [str(path), '--version'], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=True
        )
        if result.stdout.removesuffix('\n') != f'codex-cli {_VERSION}':
            raise CaptureError('Unverified Codex CLI version')
        after = path.stat()
        if not path.samefile(executable) or before.st_ino != after.st_ino or before.st_ctime_ns != after.st_ctime_ns:
            raise CaptureError('Codex executable changed during preflight')
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise CaptureError('Cannot verify Codex executable') from exc
    return {'executable': str(path), 'version': _VERSION, 'sha256': digest}


def request_receipt(author: CodexAuthor, prompt: str, schema: dict) -> Response:
    """Make one request. Only a proven failure to start releases the claim."""
    # The pinned offline reader predates these live transport exceptions.
    from pipeline.transforms.strategy.structured_author import AuthorInterrupted, AuthorLaunchError

    try:
        delivery = author.request(prompt, schema=schema)
    except AuthorLaunchError:
        return Response('nondelivery')
    except AuthorInterrupted as exc:
        return Response('ambiguous', exc.raw)
    return receipt_for(delivery, prompt=prompt)


def _evidence(events: str, raw: bytes) -> tuple[bool | None, int | None]:
    """Scan only the events before the answer. Keep usage even when a tool disqualifies it."""
    before, marker, _ = events.partition('codex\n')
    usage = None
    if marker:
        # Match the final echoed answer, since intermediate messages can precede tools.
        # On truncation, exclude the entire possible answer from the tool scan.
        try:
            answer = 'codex\n' + raw.decode().replace('\r\n', '\n') + '\n'
        except UnicodeDecodeError:
            pass
        else:
            prefix, matched, suffix = events.rpartition(answer)
            if matched:
                before = prefix
                usage = _USAGE.fullmatch(suffix)

    tokens = int(usage[1].replace(',', '')) if usage else None
    if _TOOL.search(re.sub(r'\x1b\[[0-9;]*m', '', before)):
        return True, tokens
    if (usage and not before) or not events or re.fullmatch(r'ERROR: [^\r\n]*\n?', events):
        return False, tokens
    return None, tokens


def receipt_for(delivery: Delivery, *, prompt: str) -> Response:
    """Keep every byte even on timeout. Only a bound, empty, failed request can signal quota."""
    raw, code = delivery.raw, delivery.status
    log = delivery.diagnostics.replace('\r\n', '\n')
    header = _HEADER.match(log)
    model, effort, session = header.groups() if header else ('', '', '')
    status = 'delivered' if raw else 'ambiguous'
    tool = tokens = None
    echo = prompt.replace('\r\n', '\n') + '\n'
    if header and log.startswith(echo, header.end()):
        events = log[header.end() + len(echo) :].removeprefix(_HOOKS)
        tool, tokens = _evidence(events, raw)
        if not raw and tool is False and type(code) is int and code == 1 and _QUOTA.fullmatch(events):
            status = 'quota'
    return Response(status, raw, model, effort, session, tool, tokens, code is None, code)


def ready(response: Response, *, model: str, effort: str, seen: Set[str]) -> bool:
    """Check a sealed receipt before schema validation. The campaign owns session reservations."""
    return (
        response.status == 'delivered'
        and isinstance(response.raw, bytes)
        and bool(response.raw)
        and type(response.exit_code) is int
        and response.exit_code == 0
        and response.timed_out is False
        and response.tool is False
        and isinstance(response.session, str)
        and _SESSION.fullmatch(response.session) is not None
        and response.session not in seen
        and _MODEL.fullmatch(model) is not None
        and _EFFORT.fullmatch(effort) is not None
        and response.model == model
        and response.effort == effort
        and type(response.tokens) is int
        and 0 <= response.tokens < 10**18
    )
