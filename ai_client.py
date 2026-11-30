"""Text-only access to the OpenAI Responses API for FormMemory."""

import json
import math
import os
from dataclasses import dataclass
from time import sleep
from typing import Literal

from openai import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    OpenAI,
)
from openai.types.responses import Response
from pydantic import BaseModel, ValidationError


DEFAULT_MODEL = "gpt-5.4-mini"
_QUOTA_CODES = {"insufficient_quota", "insufficient_credits", "billing_hard_limit_reached"}
_CODE_EXPLANATIONS = {
    "invalid_json_schema": "OpenAI rejected the Structured Outputs schema.",
    "invalid_schema": "OpenAI rejected the Structured Outputs schema.",
    "model_not_found": "The selected model is unavailable to this project or the model name is incorrect.",
    "unsupported_model": "The selected model does not support this request.",
    "model_not_supported": "The selected model does not support this request.",
    "missing_required_parameter": "OpenAI expected a required request parameter that was missing.",
    "unknown_parameter": "OpenAI did not recognize a request parameter.",
    "unsupported_parameter": "OpenAI does not support this parameter for the selected model or endpoint.",
    "unsupported_value": "OpenAI does not support the value supplied for this parameter.",
    "invalid_type": "A request parameter had a type the endpoint does not accept.",
    "invalid_value": "OpenAI rejected the value of a request parameter.",
    "context_length_exceeded": "The request exceeded the model's context limit.",
    "insufficient_permissions": "Check that the restricted key and your project role can create Responses API requests.",
    "insufficient_scope": "Check that the restricted key and your project role can create Responses API requests.",
    "missing_scope": "Check that the restricted key and your project role can create Responses API requests.",
}
_SAFE_ERROR_CODES = _CODE_EXPLANATIONS.keys() | _QUOTA_CODES | {
    "invalid_api_key", "invalid_request_error", "invalid_request", "invalid_parameter", "invalid_service_tier",
    "permission_denied", "model_access", "rate_limit_exceeded", "slow_down", "server_error",
    "server_is_overloaded", "organization_usage_limit_exceeded",
}
_SAFE_PARAMETERS = (
    "text.format.schema.additionalProperties", "text.format.schema.properties", "text.format.schema.required",
    "text.format.schema", "text.format.name", "text.format.type", "text.format.strict", "text.format", "text",
    "model", "input", "instructions", "max_output_tokens", "service_tier", "store", "tools",
)


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class AIResult[T]:
    value: T
    usage: TokenUsage | None


@dataclass(frozen=True)
class HTTPErrorDetails:
    status: int
    code: str | None
    parameter: str | None
    explanation: str | None


class AIError(RuntimeError):
    """A caller-safe error. The message does not include the request or API body."""

    def __init__(self, kind: str, message: str, usage: TokenUsage | None = None):
        super().__init__(message)
        self.kind = kind
        self.usage = usage
        self.http: HTTPErrorDetails | None = None


def _safe_http_details(error: APIStatusError | APIResponseValidationError) -> HTTPErrorDetails:
    # API fields can echo input or key material. Emit known labels and our own wording only.
    code = error.code if isinstance(error.code, str) and error.code in _SAFE_ERROR_CODES else None
    parameter = error.param
    safe_parameter = None
    if isinstance(parameter, str):
        for candidate in _SAFE_PARAMETERS:
            if parameter == candidate or parameter.startswith((candidate + ".", candidate + "[")):
                safe_parameter = candidate
                break

    explanation = _CODE_EXPLANATIONS.get(code)
    if safe_parameter == "service_tier" and error.status_code == 400:
        explanation = "Check that standard processing ('default') is allowed in your FormMemory project settings."
    elif explanation is None and safe_parameter and safe_parameter.startswith("text.format"):
        explanation = "OpenAI rejected part of the Structured Outputs configuration."
    elif explanation is None and safe_parameter == "max_output_tokens":
        explanation = "OpenAI rejected the configured output token limit."

    # Some scope errors have no machine code or parameter. Recognize the signal without repeating the message.
    message = error.body.get("message") if isinstance(error.body, dict) else None
    message = message.casefold() if isinstance(message, str) else ""
    if "missing scopes:" in message and "model.request" in message:
        explanation = "The key or project role is missing the permission to create Responses API requests (model.request)."
    elif explanation is None and message.startswith(("invalid schema", "invalid json schema")):
        explanation = "OpenAI rejected the Structured Outputs schema."

    reported_parameter = safe_parameter
    if safe_parameter and safe_parameter != parameter:
        reported_parameter = f"{safe_parameter} (additional detail withheld)"
    elif parameter and safe_parameter is None:
        reported_parameter = "unrecognized (withheld)"

    return HTTPErrorDetails(
        status=error.status_code,
        code=code or ("unrecognized (withheld)" if error.code else None),
        parameter=reported_parameter,
        explanation=explanation,
    )


def _request_error(error: APIError) -> tuple[AIError, bool]:
    if isinstance(error, APITimeoutError):
        return AIError("timeout", "The OpenAI request timed out."), True
    if isinstance(error, APIConnectionError):
        return AIError("network", "Could not reach OpenAI. Check your internet connection."), True
    if isinstance(error, APIResponseValidationError):
        return AIError("invalid_response", "OpenAI returned an unreadable response."), False
    if isinstance(error, APIStatusError):
        if error.status_code == 401:
            return AIError("authentication", "OpenAI rejected the API key. Check the key for the FormMemory project."), False
        if error.status_code == 403:
            return AIError("permission", "The OpenAI project key does not have access to this request or model."), False
        if error.code in _QUOTA_CODES or error.status_code == 402:
            return AIError("insufficient_credit", "Check the OpenAI project's available credits and spending limits."), False
        if error.status_code == 408:
            return AIError("timeout", "The OpenAI request timed out."), True
        if error.status_code == 429:
            return AIError("rate_limit", "OpenAI is receiving too many requests. Wait before trying again."), True
        if error.status_code >= 500:
            return AIError("service", "The OpenAI service is temporarily unavailable."), True
        if error.status_code == 404:
            return AIError("not_found", "OpenAI could not find the requested model or resource for this project."), False
        if error.status_code in (400, 422):
            return AIError("invalid_request", "OpenAI rejected the request."), False
    return AIError("api_error", "The OpenAI request failed."), False


class AIClient:
    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: Literal["medium"] | None = None,
        max_output_tokens: int = 512,
        max_retries: int = 0,
        timeout_seconds: float = 30.0,
    ):
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise AIError("missing_credentials", "Set OPENAI_API_KEY privately in your Windows PowerShell session.")

        selected = model if model is not None else os.environ.get("FORMMEMORY_OPENAI_MODEL", DEFAULT_MODEL)
        self.model = selected.strip()
        self._reasoning = {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}
        if not self.model:
            raise ValueError("Select a nonempty OpenAI model name.")
        if type(max_output_tokens) is not int or max_output_tokens < 16:
            raise ValueError("The output token limit must be an integer of at least 16.")
        if type(max_retries) is not int or not 0 <= max_retries <= 2:
            raise ValueError("Choose between zero and two retries.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("The request timeout must be a positive number of seconds.")

        self._max_output_tokens = max_output_tokens
        self._max_retries = max_retries
        self._client = OpenAI(
            api_key=key,
            base_url="https://api.openai.com/v1",
            http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False),
            timeout=timeout_seconds,
            max_retries=0,
        )

    def close(self) -> None:
        self._client.close()

    def text(self, prompt: str, *, instructions: str | None = None) -> AIResult[str]:
        return self._request(prompt, instructions)

    def structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, instructions: str | None = None,
    ) -> AIResult[T]:
        """Use a Pydantic object schema with required fields and extra='forbid'."""
        response = self._request(prompt, instructions, schema)
        try:
            value = schema.model_validate_json(response.value, strict=True)
        except ValidationError:
            raise AIError("invalid_output", "The response did not match the expected format.", response.usage) from None
        return AIResult(value, response.usage)

    def _request(
        self, prompt: str, instructions: str | None, schema: type[BaseModel] | None = None,
    ) -> AIResult[str]:
        if not isinstance(prompt, str) or (instructions is not None and not isinstance(instructions, str)):
            raise ValueError("Send the prompt and instructions as plain text.")

        # Build the Responses text.format explicitly so status/refusal can be checked before parsing JSON.
        format_options = {}
        if schema is not None:
            format_options = {"text": {"format": {
                "type": "json_schema", "name": schema.__name__, "strict": True, "schema": schema.model_json_schema(),
            }}}

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.responses.create(
                    model=self.model, input=prompt, instructions=instructions, store=False, tools=[],
                    max_output_tokens=self._max_output_tokens, service_tier="default", **self._reasoning, **format_options,
                )
            except APIError as error:
                public_error, retryable = _request_error(error)
                if isinstance(error, (APIStatusError, APIResponseValidationError)):
                    public_error.http = _safe_http_details(error)
            except json.JSONDecodeError:
                raise AIError("invalid_response", "OpenAI returned an unreadable response.") from None
            else:
                return _read_response(response)

            if not retryable or attempt == self._max_retries:
                raise public_error
            sleep(0.5 * 2**attempt)

        raise AssertionError("The request loop must return or raise on the final attempt.")


def _read_response(response: Response) -> AIResult[str]:
    try:
        usage = TokenUsage(response.usage.input_tokens, response.usage.output_tokens) if response.usage else None
        if response.status != "completed":
            if response.status == "incomplete":
                details = response.incomplete_details
                if details and details.reason == "max_output_tokens":
                    raise AIError("incomplete", "The response reached the output token limit before finishing.", usage)
                raise AIError("incomplete", "OpenAI returned an unfinished response.", usage)
            raise AIError("invalid_response", "OpenAI did not return a completed response.", usage)

        content_items = (content for item in response.output if item.type == "message" for content in item.content)
        if any(content.type == "refusal" for content in content_items):
            raise AIError("refused", "The model declined to answer the request.", usage)
        text = response.output_text
    except (AttributeError, TypeError):
        raise AIError("invalid_response", "OpenAI returned an unreadable response.") from None
    if not isinstance(text, str) or not text.strip():
        raise AIError("invalid_response", "OpenAI returned no usable text.", usage)
    return AIResult(text, usage)
