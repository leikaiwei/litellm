"""
DeepSeek Anthropic-compatible messages transformation config.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import AnthropicError, validated_object_list, validated_object_mapping
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.bedrock.common_utils import (
    normalize_json_schema_custom_types_to_object,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.utils import is_known_non_reasoning_model

DEEPSEEK_ANTHROPIC_API_BASE: Final = "https://api.deepseek.com/anthropic"
_DEEPSEEK_CUSTOM_TOOL_ALLOWED_FIELDS: Final = frozenset(
    {
        "cache_control",
        "description",
        "input_schema",
        "name",
    }
)

_TOOL_LIST: Final = TypeAdapter(list[object])
_FIELDS: Final = TypeAdapter(dict[str, object])
DEEPSEEK_EFFORT_LEVELS: Final = ("none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max")


@dataclass(frozen=True, slots=True)
class _InvalidEffort:
    field: str
    effort: object


def _without(params: Mapping[str, object], key: str) -> Mapping[str, object]:
    return {name: value for name, value in params.items() if name != key}


def _with_output_config_effort(
    params: Mapping[str, object], alias_effort: str | None, drop_params: bool
) -> Mapping[str, object] | _InvalidEffort:
    output_config: Final = params.get("output_config")
    if output_config is not None and not isinstance(output_config, dict):
        return params
    fields: Final = _FIELDS.validate_python(output_config or {})
    caller_effort: Final = fields.get("effort")
    if caller_effort is None and alias_effort is None:
        return params
    alias_decides: Final = caller_effort not in DEEPSEEK_EFFORT_LEVELS
    if alias_decides and caller_effort is not None and not drop_params:
        return _InvalidEffort(field="output_config.effort", effort=caller_effort)
    effort: Final = alias_effort if alias_decides else caller_effort
    remaining: Final = {**_without(fields, "effort"), **({} if effort is None else {"effort": effort})}
    alias_clears_thinking: Final = alias_decides and effort == "none"
    kept: Final = _without(params, "thinking") if alias_clears_thinking else params
    return {**_without(kept, "output_config"), **({"output_config": remaining} if remaining else {})}


def _deepseek_effort_params(params: Mapping[str, object], drop_params: bool) -> Mapping[str, object] | _InvalidEffort:
    alias: Final = params.get("reasoning_effort")
    if not isinstance(alias, str):
        return _with_output_config_effort(params, None, drop_params)
    if alias in DEEPSEEK_EFFORT_LEVELS:
        return _with_output_config_effort(_without(params, "reasoning_effort"), alias, drop_params)
    if not drop_params:
        return _InvalidEffort(field="reasoning_effort", effort=alias)
    return _with_output_config_effort(_without(params, "reasoning_effort"), None, drop_params)


def _deepseek_request_params(
    model: str, custom_llm_provider: str, params: Mapping[str, object], drop_params: bool
) -> Mapping[str, object] | _InvalidEffort:
    if is_known_non_reasoning_model(model, custom_llm_provider):
        return params
    return _deepseek_effort_params(params, drop_params)


_PLACEHOLDER_THINKING_BLOCK: Final = MappingProxyType({"type": "thinking", "thinking": " "})
_SCHEMA_ADAPTER: Final = TypeAdapter(dict[str, object])


def _is_deepseek_thinking_block_error(error_text: str) -> bool:
    """
    检测 DeepSeek Anthropic 兼容 /v1/messages 因 assistant 历史里的 thinking 块
    而返回的 400。

    fallback 时（如 qwen/claude 回退到 deepseek）另一模型产的推理内容被原样回放，
    命中两类 400（错误串实测自 api.deepseek.com/anthropic）：
      - "unknown variant `redacted_thinking`, expected one of ..., `thinking`"
        DeepSeek 不认 Anthropic 原生 redacted_thinking 变体
      - "The `content[].thinking` in the thinking mode must be passed back to the API."
        thinking 模式下含 tool_use 的 assistant 消息必须带 thinking 块
    """
    if not error_text:
        return False
    lower: Final = error_text.lower()
    if "redacted_thinking" in lower:
        return True
    if "unknown variant" in lower and "thinking" in lower:
        return True
    return "must be passed back" in lower and "thinking" in lower


def _repair_assistant_message_for_deepseek(message: object) -> object:
    """
    修复单条 assistant 消息使 DeepSeek 接受：
      - redacted_thinking 块 -> 占位 thinking 块（DeepSeek 不认 redacted_thinking）
      - 含 tool_use 但无 thinking 块时 -> 前置占位 thinking 块
        （thinking 模式下 DeepSeek 要求这类消息回传 thinking）
    非 assistant、或 content 非 list 的消息原样返回。
    """
    fields: Final = validated_object_mapping(message)
    if fields is None or fields.get("role") != "assistant":
        return message
    if not isinstance(fields.get("content"), list):
        return message
    content: Final = validated_object_list(fields.get("content")) or ()

    converted: Final = tuple(
        dict(_PLACEHOLDER_THINKING_BLOCK) if message_field(block, "type") == "redacted_thinking" else block
        for block in content
    )
    has_thinking: Final = any(message_field(block, "type") == "thinking" for block in converted)
    has_tool_use: Final = any(message_field(block, "type") == "tool_use" for block in converted)
    new_content: Final = (
        [dict(_PLACEHOLDER_THINKING_BLOCK), *converted] if has_tool_use and not has_thinking else list(converted)
    )
    return {**fields, "content": new_content}


def _sanitize_tool_for_deepseek(tool: object) -> object:
    fields: Final = validated_object_mapping(tool)
    if fields is None or fields.get("type") not in (None, "custom") or "name" not in fields:
        return tool
    sanitized: Final = {key: value for key, value in fields.items() if key in _DEEPSEEK_CUSTOM_TOOL_ALLOWED_FIELDS}
    if not isinstance(sanitized.get("input_schema"), dict):
        return sanitized
    input_schema: Final = _SCHEMA_ADAPTER.validate_python(sanitized["input_schema"])
    normalize_json_schema_custom_types_to_object(input_schema)
    return {**sanitized, "input_schema": input_schema}


def sanitize_tools_for_deepseek(tools: Sequence[object]) -> Sequence[object]:
    return [_sanitize_tool_for_deepseek(tool) for tool in tools]


def deepseek_anthropic_base(api_base: str | None) -> str:
    configured: Final = DeepSeekAnthropicMessagesConfig.get_api_base(api_base=api_base).rstrip("/")
    if configured.endswith("/v1/messages") and "/anthropic/" in configured:
        return configured.removesuffix("/v1/messages")
    stripped: Final = configured.removesuffix("/v1/messages").removesuffix("/v1").removesuffix("/beta")
    if stripped.endswith("/anthropic") or "/anthropic/" in stripped:
        return stripped
    return join_api_base(stripped, "anthropic")


class DeepSeekAnthropicMessagesConfig(AnthropicMessagesConfig):
    """
    DeepSeek exposes an Anthropic-compatible Messages API at
    https://api.deepseek.com/anthropic.

    It accepts the native Anthropic Messages conversation shape, including
    thinking blocks in assistant history, but rejects Anthropic's explicit
    custom-tool discriminator (`{"type": "custom"}`).

    Its reasoning models read `output_config.effort` natively, ignore
    `budget_tokens`, and accept any `temperature`, so the Claude-specific
    effort and temperature reshaping only applies to models the cost map
    lists without reasoning.
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "deepseek"

    def should_strip_billing_metadata(self) -> bool:
        return True

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str("DEEPSEEK_API_KEY") or litellm.api_key

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        return (
            api_base
            or get_secret_str("DEEPSEEK_ANTHROPIC_API_BASE")
            or get_secret_str("DEEPSEEK_API_BASE")
            or DEEPSEEK_ANTHROPIC_API_BASE
        )

    def validate_anthropic_messages_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],
        litellm_params: object,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        dynamic_api_key: Final = self.get_api_key(api_key=api_key)

        if "x-api-key" not in headers and "authorization" not in headers and dynamic_api_key is not None:
            headers["x-api-key"] = dynamic_api_key

        if "anthropic-version" not in headers:
            headers["anthropic-version"] = "2023-06-01"
        if "content-type" not in headers:
            headers["content-type"] = "application/json"

        return headers, api_base

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: object,
        litellm_params: object,
        stream: bool | None = None,
    ) -> str:
        return join_api_base(deepseek_anthropic_base(api_base), "v1/messages")

    def _translate_adaptive_effort_for_non_adaptive_model(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: the base hook edits the request params in place
        max_tokens: int | None,
        custom_llm_provider: str,
    ) -> None:
        if not is_known_non_reasoning_model(model, custom_llm_provider):
            return None
        return super()._translate_adaptive_effort_for_non_adaptive_model(
            model=model,
            optional_params=optional_params,
            max_tokens=max_tokens,
            custom_llm_provider=custom_llm_provider,
        )

    @staticmethod
    def _drop_incompatible_temperature_for_thinking(
        model: str,
        optional_params: dict[str, object],  # mutable-ok: the base hook edits the request params in place
        custom_llm_provider: str,
    ) -> None:
        if not is_known_non_reasoning_model(model, custom_llm_provider):
            return None
        return AnthropicMessagesConfig._drop_incompatible_temperature_for_thinking(  # pyright: ignore[reportUnknownMemberType]  # the base hook takes a bare dict
            model=model,
            optional_params=optional_params,
            custom_llm_provider=custom_llm_provider,
        )

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: list[dict],
        anthropic_messages_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> dict[str, object]:
        effort_params: Final = _deepseek_request_params(
            model,
            self._resolved_provider,
            _FIELDS.validate_python(anthropic_messages_optional_request_params),
            drops_unsupported_params(litellm_params.drop_params),
        )
        if isinstance(effort_params, _InvalidEffort):
            raise AnthropicError(
                message=(
                    f"Invalid {effort_params.field}: {effort_params.effort!r}. DeepSeek accepts one of: "
                    f"{', '.join(repr(level) for level in DEEPSEEK_EFFORT_LEVELS)}"
                ),
                status_code=400,
            )
        anthropic_messages_request: Final = _FIELDS.validate_python(
            super().transform_anthropic_messages_request(
                model=model,
                messages=messages,
                anthropic_messages_optional_request_params=dict(effort_params),
                litellm_params=litellm_params,
                headers=headers,
            )
        )
        tools: Final = anthropic_messages_request.get("tools")
        if not isinstance(tools, list):
            return anthropic_messages_request
        sanitized: Final = {
            **anthropic_messages_request,
            "tools": sanitize_tools_for_deepseek(_TOOL_LIST.validate_python(tools)),
        }
        return sanitized

    def should_retry_anthropic_messages_on_http_error(
        self,
        e: httpx.HTTPStatusError,
        litellm_params: Mapping[str, object],
        request_body: object = None,
        caller_messages: Sequence[object] = (),
    ) -> bool:
        """
        除父类的无效签名恢复外，额外覆盖 DeepSeek 因外来 thinking 块导致的 400。

        fallback 到 DeepSeek 时（qwen/claude -> deepseek），assistant 历史带着另一
        模型产的 thinking 块（含 DeepSeek 不认的 redacted_thinking），或含 tool_use
        却缺 thinking 块，DeepSeek 拒绝；修复 thinking 块后重试即可恢复。
        请求体透传父类，保留调用方明确要求的 thinking 绑定错误。
        """
        if super().should_retry_anthropic_messages_on_http_error(
            e=e, litellm_params=litellm_params, request_body=request_body, caller_messages=caller_messages
        ):
            return True
        return e.response.status_code == 400 and _is_deepseek_thinking_block_error(e.response.text)

    def transform_anthropic_messages_request_on_http_error(
        self,
        e: httpx.HTTPStatusError,
        request_data: dict[str, object],  # mutable-ok: HTTP 重试调用方丢弃返回值，要求原地修复请求
    ) -> dict[str, object]:  # mutable-ok: 保持父类返回同一可变请求对象的接口
        """
        命中 DeepSeek thinking 块 400 时修复 assistant 历史后重试：redacted_thinking
        转为占位 thinking 块，含 tool_use 却无 thinking 块的消息前置占位 thinking 块。
        父类的签名错误场景由 super() 处理。
        """
        super().transform_anthropic_messages_request_on_http_error(e=e, request_data=request_data)
        if e.response.status_code == 400 and _is_deepseek_thinking_block_error(e.response.text):
            messages: Final = validated_object_list(request_data.get("messages"))
            if messages is not None:
                request_data["messages"] = [  # rebind-ok: HTTP 重试调用方丢弃返回值，要求原地修复请求
                    _repair_assistant_message_for_deepseek(m) for m in messages
                ]
        return request_data
