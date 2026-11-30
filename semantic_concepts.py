"""Stable labels and conservative value identity for profile knowledge."""

from enum import StrEnum
import re
import unicodedata


class FactLabel(StrEnum):
    LEGAL_NAME = "legal_name"
    DBA = "dba"
    INDUSTRY = "industry"
    REGISTRATION_STATE = "registration_state"
    YEAR_ESTABLISHED = "year_established"
    BUSINESS_ADDRESS = "business_address"
    MAILING_ADDRESS = "mailing_address"
    OWNER = "owner"
    OPERATIONS_MANAGER = "operations_manager"
    BILLING_CONTACT = "billing_contact"
    GENERAL_CONTACT = "general_contact"
    TELEPHONE = "telephone"
    EMAIL = "email"
    EMPLOYEE_COUNT = "employee_count"
    SERVICES = "services"


BUSINESS_LABELS = frozenset(FactLabel)
_REQUIREMENT_MARKER = re.compile(r"\s*(?:\((?:required|optional|not required)\)|\*+)\s*$", re.I)
_CONCEPT_TOKEN = re.compile(r"(?<!\w)[+\-−](?=\d)|[^\W_]+(?:\.\d+)?|[^\w\s()[\],:.\-]")


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def concept_key(label: str) -> str:
    """Canonicalize wording while retaining qualifiers and meaningful symbols."""
    label = unicodedata.normalize("NFKC", _REQUIREMENT_MARKER.sub("", label.strip())).replace("_", " ")
    tokens = _CONCEPT_TOKEN.findall(label)
    # A short uppercase or mixed-case abbreviation can be a case-sensitive unit or code.
    return "_".join(token if len(token) <= 4 and (token.isupper() or (token[0].islower() and not token.islower()))
                    else token.casefold() for token in tokens)


def value_key(label: str, value: str, *, profile: bool) -> str:
    if profile and label not in BUSINESS_LABELS:
        # Leading zeros, case, units and punctuation can all carry meaning.
        return value.strip()
    return normalize(value)
