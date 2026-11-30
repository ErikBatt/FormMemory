"""Recognize common secrets at the memory and model-request boundaries."""

import re


_LABEL = re.compile(
    r"\b(?:pass[ _-]*word|pass[ _-]*phrase|passcode|pin|api[ _-]*(?:key|secret|token)|"
    r"private[ _-]*key|client[ _-]*secret|(?:access|refresh|session|auth(?:entication)?|bearer)[ _-]*token|"
    r"session[ _-]*cookie|(?:login|access|temporary|authentication)[ _-]*credentials?|"
    r"(?:one[ _-]*time|single[ _-]*use|temporary|verification|authentication|security|access|2fa|mfa)[ _-]*code|otp)\b",
    re.I,
)
_VALUE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|(?:gh[pousr]_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{12,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|"
    r"bearer[ \t]+[A-Za-z0-9._~-]{8,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I,
)
_AUTHORIZATION = re.compile(r"^\s*(?:authorization|credentials?)(?:\s*:|\s*$)", re.I)


def _separate_words(text: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).replace("_", " ")


def credential_label(label: str) -> bool:
    return bool(_LABEL.search(_separate_words(label)) or _AUTHORIZATION.search(label))


def contains_credential(text: str) -> bool:
    return bool(_VALUE.search(text) or credential_label(text))


def redact_credentials(text: str) -> str:
    """Omit recognizable credential lines, including simple label/value layouts."""
    lines = []
    value_follows = False
    private_key = False
    for line in text.splitlines():
        label = _separate_words(line.strip().rstrip(":"))
        if re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", line, re.I):
            private_key = True
        if private_key or value_follows or contains_credential(line):
            lines.append("[credential-like text omitted]")
        else:
            lines.append(line)
        if re.search(r"-----END [A-Z ]*PRIVATE KEY-----", line, re.I):
            private_key = False
        if line.strip():
            match = _LABEL.search(label)
            value_follows = bool(not value_follows and (
                (match and match.end() == len(label)) or _AUTHORIZATION.fullmatch(label)
                or (line.rstrip().endswith(":") and credential_label(line))
            ))
    return "\n".join(lines)
