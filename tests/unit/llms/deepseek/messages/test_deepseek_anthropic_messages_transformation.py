from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import TypeAdapter
import httpx

import litellm
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.deepseek.messages.transformation import (
    DeepSeekAnthropicMessagesConfig,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.utils import ModelInfoLookupMiss, ProviderConfigManager, lookup_catalog_model_info

_FIELDS: Final = TypeAdapter(dict[str, object])


def _http_status_error(status_code: int, body: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.deepseek.com/anthropic/v1/messages")
    response = httpx.Response(status_code, content=body.encode(), request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


def test_deepseek_provider_uses_anthropic_messages_config():
    config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="deepseek-v4-pro",
        provider=litellm.LlmProviders.DEEPSEEK,
    )

    assert isinstance(config, DeepSeekAnthropicMessagesConfig)
    assert config.custom_llm_provider == "deepseek"


def test_deepseek_anthropic_messages_config_defaults():
    config = DeepSeekAnthropicMessagesConfig()

    assert config.custom_llm_provider == "deepseek"
    assert config.get_api_base() == "https://api.deepseek.com/anthropic"


def test_anthropic_provider_keeps_default_config_for_deepseek_named_model():
    config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="deepseek-v4-pro",
        provider=litellm.LlmProviders.ANTHROPIC,
    )

    assert isinstance(config, AnthropicMessagesConfig)
    assert not isinstance(config, DeepSeekAnthropicMessagesConfig)


def test_deepseek_anthropic_messages_url_defaults_to_anthropic_endpoint():
    config = DeepSeekAnthropicMessagesConfig()

    assert (
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/anthropic/v1",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/anthropic",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/v1",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/v1/messages",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )


def test_deepseek_anthropic_messages_headers_use_deepseek_key():
    config = DeepSeekAnthropicMessagesConfig()

    headers, api_base = config.validate_anthropic_messages_environment(
        headers={},
        model="deepseek-v4-pro",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="sk-deepseek",
        api_base="https://example.test/anthropic",
    )

    assert api_base == "https://example.test/anthropic"
    assert headers["x-api-key"] == "sk-deepseek"
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["content-type"] == "application/json"


@pytest.mark.parametrize("model", ["deepseek-v4-pro", "deepseek-chat"])
def test_deepseek_anthropic_messages_preserves_thinking_and_sanitizes_custom_tools(model: str) -> None:
    config = DeepSeekAnthropicMessagesConfig()
    messages = [
        {
            "role": "user",
            "content": "Use the tool.",
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I should call the tool.",
                    "signature": "sig",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_123",
                    "name": "get_weather",
                    "input": {"city": "Sao Paulo"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_123",
                    "content": "Sunny",
                }
            ],
        },
    ]

    request = config.transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={
            "max_tokens": 100,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [
                {
                    "type": "custom",
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {"type": "object"},
                },
                {
                    "type": "web_search_20260209",
                    "name": "web_search",
                    "max_uses": 1,
                },
            ],
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert request["messages"] == messages
    assert request["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert request["tools"][0] == {
        "name": "get_weather",
        "description": "Get weather",
        "input_schema": {"type": "object"},
    }
    assert request["tools"][1]["type"] == "web_search_20260209"


def _deepseek_messages_request(
    optional_params: Mapping[str, object], drop_params: bool | None = None, model: str = "deepseek-v4-pro"
) -> Mapping[str, object]:
    return DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        anthropic_messages_optional_request_params={"max_tokens": 32000, **optional_params},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )


@pytest.mark.parametrize("effort", ["max", "low", "none", "ultra"])
def test_deepseek_anthropic_messages_forwards_effort_as_sent(effort: str) -> None:
    request: Final = _deepseek_messages_request({"output_config": {"effort": effort}})

    assert request["output_config"] == {"effort": effort}
    assert "thinking" not in request


def test_deepseek_anthropic_messages_forwards_adaptive_thinking_with_effort() -> None:
    request: Final = _deepseek_messages_request({"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}})

    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "max"}


def test_deepseek_anthropic_messages_keeps_temperature_with_effort_none() -> None:
    request: Final = _deepseek_messages_request({"output_config": {"effort": "none"}, "temperature": 0})

    assert request["output_config"] == {"effort": "none"}
    assert request["temperature"] == 0


@pytest.mark.parametrize("effort", ["max", "none"])
def test_deepseek_anthropic_messages_sends_reasoning_effort_as_output_config_effort(effort: str) -> None:
    request: Final = _deepseek_messages_request({"reasoning_effort": effort})

    assert request["output_config"] == {"effort": effort}
    assert "reasoning_effort" not in request
    assert "thinking" not in request


def test_deepseek_anthropic_messages_prefers_output_config_effort_over_reasoning_effort() -> None:
    request: Final = _deepseek_messages_request({"output_config": {"effort": "low"}, "reasoning_effort": "max"})

    assert request["output_config"] == {"effort": "low"}
    assert "reasoning_effort" not in request


@pytest.mark.parametrize(
    ("optional_params", "field"),
    [
        ({"output_config": {"effort": "turbo"}}, "output_config.effort"),
        ({"reasoning_effort": "turbo"}, "reasoning_effort"),
        ({"output_config": {"effort": "high"}, "reasoning_effort": "turbo"}, "reasoning_effort"),
    ],
)
def test_deepseek_anthropic_messages_rejects_unknown_effort_with_400(
    optional_params: Mapping[str, object], field: str
) -> None:
    with pytest.raises(AnthropicError) as error:
        _deepseek_messages_request(optional_params)

    assert error.value.status_code == 400
    assert f"Invalid {field}: 'turbo'" in error.value.message


@pytest.mark.parametrize(
    "optional_params",
    [{"output_config": {"effort": "turbo"}}, {"reasoning_effort": "turbo"}],
)
def test_deepseek_anthropic_messages_drops_unknown_effort_under_drop_params(
    optional_params: Mapping[str, object],
) -> None:
    request: Final = _deepseek_messages_request(optional_params, drop_params=True)

    assert "output_config" not in request
    assert "reasoning_effort" not in request


def test_deepseek_anthropic_messages_keeps_other_output_config_fields_when_dropping_effort() -> None:
    output_format: Final = {"type": "json_schema", "schema": {"type": "object"}}
    request: Final = _deepseek_messages_request(
        {"output_config": {"effort": "turbo", "format": output_format}}, drop_params=True
    )

    assert request["output_config"] == {"format": output_format}


def test_deepseek_anthropic_messages_adds_reasoning_effort_beside_other_output_config_fields() -> None:
    output_format: Final = {"type": "json_schema", "schema": {"type": "object"}}
    request: Final = _deepseek_messages_request({"output_config": {"format": output_format}, "reasoning_effort": "max"})

    assert request["output_config"] == {"format": output_format, "effort": "max"}


def test_deepseek_anthropic_messages_falls_back_to_reasoning_effort_when_dropping_unknown_effort() -> None:
    request: Final = _deepseek_messages_request(
        {"output_config": {"effort": "turbo"}, "reasoning_effort": "low"}, drop_params=True
    )

    assert request["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("thinking", [{"type": "enabled", "budget_tokens": 1024}, {"type": "adaptive"}])
def test_deepseek_anthropic_messages_reasoning_effort_none_clears_thinking(thinking: Mapping[str, object]) -> None:
    request: Final = _deepseek_messages_request({"thinking": thinking, "reasoning_effort": "none"})

    assert request["output_config"] == {"effort": "none"}
    assert "thinking" not in request


def test_deepseek_anthropic_messages_keeps_thinking_with_output_config_effort_none() -> None:
    thinking: Final = {"type": "enabled", "budget_tokens": 1024}
    request: Final = _deepseek_messages_request(
        {"thinking": thinking, "output_config": {"effort": "none"}, "reasoning_effort": "none"}
    )

    assert request["output_config"] == {"effort": "none"}
    assert request["thinking"] == thinking


def test_deepseek_anthropic_messages_drops_unknown_reasoning_effort_but_keeps_output_config_effort() -> None:
    request: Final = _deepseek_messages_request(
        {"output_config": {"effort": "high"}, "reasoning_effort": "turbo"}, drop_params=True
    )

    assert request["output_config"] == {"effort": "high"}
    assert "reasoning_effort" not in request


def test_deepseek_anthropic_messages_forwards_non_object_output_config_unchanged() -> None:
    request: Final = _deepseek_messages_request({"output_config": "high", "reasoning_effort": "max"})

    assert request["output_config"] == "high"
    assert "reasoning_effort" not in request


def test_deepseek_anthropic_messages_drops_adaptive_thinking_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}, model=model
    )

    assert "thinking" not in request
    assert "output_config" not in request


def test_deepseek_anthropic_messages_maps_reasoning_effort_to_thinking_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request({"reasoning_effort": "high"}, model=model)

    assert _FIELDS.validate_python(request["thinking"])["type"] == "enabled"
    assert "reasoning_effort" not in request
    assert "output_config" not in request


def test_deepseek_anthropic_messages_drops_unknown_effort_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request({"output_config": {"effort": "turbo"}}, model=model)

    assert "output_config" not in request


def test_deepseek_anthropic_messages_drops_temperature_under_thinking_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request(
        {"temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 1024}}, model=model
    )

    assert "temperature" not in request


def test_deepseek_anthropic_messages_forwards_thinking_for_model_missing_from_cost_map() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    assert isinstance(lookup_catalog_model_info(model, "deepseek"), ModelInfoLookupMiss)

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "none"}}, model=model
    )

    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "none"}


def _register_deepseek_deployment(model: str, model_info: Mapping[str, object]) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "deepseek-unlisted",
                "litellm_params": {"model": f"deepseek/{model}", "api_key": "sk-test"},
                "model_info": dict(model_info),
            }
        ]
    )


def test_deepseek_anthropic_messages_forwards_thinking_for_unlisted_model_served_by_a_router_deployment() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    _register_deepseek_deployment(model, {})

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}, "temperature": 0}, model=model
    )

    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "max"}
    assert request["temperature"] == 0


def test_deepseek_anthropic_messages_keeps_base_handling_for_deployment_declared_without_reasoning() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    _register_deepseek_deployment(model, {"supports_reasoning": False})

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}, model=model
    )

    assert "thinking" not in request
    assert "output_config" not in request


def test_should_retry_on_deepseek_redacted_thinking_400():
    config = DeepSeekAnthropicMessagesConfig()
    error = _http_status_error(
        400,
        '{"error":{"message":"unknown variant `redacted_thinking`, expected one of `text`, `thinking`"}}',
    )

    assert (
        config.should_retry_anthropic_messages_on_http_error(
            e=error, litellm_params={}, request_body={"messages": []}, caller_messages=()
        )
        is True
    )


def test_should_retry_on_deepseek_thinking_must_be_passed_back_400():
    config = DeepSeekAnthropicMessagesConfig()
    error = _http_status_error(
        400,
        '{"error":{"message":"The `content[].thinking` in the thinking mode must be passed back to the API."}}',
    )

    assert config.should_retry_anthropic_messages_on_http_error(e=error, litellm_params={}) is True


@pytest.mark.parametrize("stripped", [True, False])
def test_deepseek_retries_missing_leading_thinking_only_when_stripped(stripped: bool) -> None:
    tool: Final = {"type": "tool_use"}
    thinking: Final = {"type": "thinking", "thinking": "plan"}
    caller: Final = [{"role": "assistant", "content": [thinking, tool] if stripped else [tool]}]
    sent: Final = [{"role": "assistant", "content": [tool]}]

    retry: Final = DeepSeekAnthropicMessagesConfig().should_retry_anthropic_messages_on_http_error(
        e=_http_status_error(400, "must start with a thinking block"),
        litellm_params={},
        request_body={"thinking": {"type": "enabled"}, "messages": sent},
        caller_messages=caller,
    )

    assert retry is stripped


def test_should_not_retry_on_unrelated_400():
    config = DeepSeekAnthropicMessagesConfig()
    error = _http_status_error(
        400,
        '{"error":{"message":"max_tokens is required"}}',
    )

    assert config.should_retry_anthropic_messages_on_http_error(e=error, litellm_params={}, caller_messages=()) is False


@pytest.mark.parametrize(
    ("request_body", "expected"),
    [
        (None, False),
        ({"thinking": {"type": "adaptive"}}, True),
        ({"thinking": {"block_binding": {"prefix_mismatch_behavior": "error"}}}, False),
    ],
)
def test_should_retry_still_handles_signature_error(request_body: object, expected: bool):
    config: Final = DeepSeekAnthropicMessagesConfig()
    error: Final = _http_status_error(
        400,
        "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.",
    )

    assert (
        config.should_retry_anthropic_messages_on_http_error(e=error, litellm_params={}, request_body=request_body)
        is expected
    )


def test_non_400_not_retried():
    config = DeepSeekAnthropicMessagesConfig()
    error = _http_status_error(
        500,
        "unknown variant `redacted_thinking`",
    )

    assert config.should_retry_anthropic_messages_on_http_error(e=error, litellm_params={}) is False


def test_transform_on_error_converts_redacted_thinking_to_placeholder():
    config = DeepSeekAnthropicMessagesConfig()
    request_data = {
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "answer"},
                ],
            },
        ],
    }
    error = _http_status_error(400, "unknown variant `redacted_thinking`")

    result = config.transform_anthropic_messages_request_on_http_error(e=error, request_data=request_data)

    assistant_content = result["messages"][1]["content"]
    assert not any(block.get("type") == "redacted_thinking" for block in assistant_content)
    assert assistant_content == [{"type": "thinking", "thinking": " "}, {"type": "text", "text": "answer"}]


def test_transform_on_error_injects_thinking_for_bare_tool_use():
    config = DeepSeekAnthropicMessagesConfig()
    request_data = {
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "user", "content": "北京天气"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "我查一下"},
                    {"type": "tool_use", "id": "toolu_abc", "name": "get_weather", "input": {"city": "北京"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_abc", "content": "晴"}]},
        ],
    }
    error = _http_status_error(400, "The `content[].thinking` in the thinking mode must be passed back to the API.")

    result = config.transform_anthropic_messages_request_on_http_error(e=error, request_data=request_data)

    assistant_content = result["messages"][1]["content"]
    assert assistant_content[0] == {"type": "thinking", "thinking": " "}
    assert any(block.get("type") == "tool_use" for block in assistant_content)


def test_transform_on_error_redacted_thinking_with_tool_use_stays_valid():
    """混合场景：[redacted_thinking, tool_use] 转换后仍保留 thinking 块，不会退化触发 must-be-passed-back。"""
    config = DeepSeekAnthropicMessagesConfig()
    request_data = {
        "model": "deepseek-v4-pro",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "tool_use", "id": "toolu_x", "name": "f", "input": {}},
                ],
            },
        ],
    }
    error = _http_status_error(400, "unknown variant `redacted_thinking`")

    result = config.transform_anthropic_messages_request_on_http_error(e=error, request_data=request_data)

    assistant_content = result["messages"][0]["content"]
    assert not any(block.get("type") == "redacted_thinking" for block in assistant_content)
    assert any(block.get("type") == "thinking" for block in assistant_content)
    assert any(block.get("type") == "tool_use" for block in assistant_content)


def test_transform_on_error_mutates_request_data_in_place():
    """handler 丢弃返回值、依赖原地修改，锁死这个契约。"""
    config = DeepSeekAnthropicMessagesConfig()
    request_data = {
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque"}]},
        ],
    }
    error = _http_status_error(400, "unknown variant `redacted_thinking`")

    result = config.transform_anthropic_messages_request_on_http_error(e=error, request_data=request_data)

    assert result is request_data
    assert request_data["messages"][0]["content"][0]["type"] == "thinking"


def test_transform_on_error_noop_for_unrelated_400():
    config = DeepSeekAnthropicMessagesConfig()
    request_data = {
        "model": "deepseek-v4-pro",
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "redacted_thinking", "data": "opaque"}],
            },
        ],
    }
    error = _http_status_error(400, "max_tokens is required")

    result = config.transform_anthropic_messages_request_on_http_error(e=error, request_data=request_data)

    assert result["messages"][0]["content"][0]["type"] == "redacted_thinking"


def test_transform_on_error_leaves_plain_text_assistant_untouched():
    """
    实测（api.deepseek.com/anthropic/v1/messages）：thinking 模式下纯文本 assistant
    历史（无 thinking 块、无 tool_use）本就返回 200，must-be-passed-back 只由 tool_use
    缺 thinking 块触发。锁死注入门控：混合历史下只给 tool_use 那条注入占位块，纯文本
    那条原样保留，避免把注入放宽成"每条 assistant 都注入"从而伪造空推理链。
    """
    config = DeepSeekAnthropicMessagesConfig()
    request_data = {
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": [{"type": "text", "text": "2"}]},
            {"role": "user", "content": "北京天气?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "我查一下"},
                    {"type": "tool_use", "id": "toolu_abc", "name": "get_weather", "input": {"city": "北京"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_abc", "content": "晴"}]},
        ],
    }
    error = _http_status_error(400, "The `content[].thinking` in the thinking mode must be passed back to the API.")

    result = config.transform_anthropic_messages_request_on_http_error(e=error, request_data=request_data)

    plain_text_assistant = result["messages"][1]["content"]
    assert plain_text_assistant == [{"type": "text", "text": "2"}]
    tool_use_assistant = result["messages"][3]["content"]
    assert tool_use_assistant[0] == {"type": "thinking", "thinking": " "}
    assert [block["type"] for block in tool_use_assistant] == ["thinking", "text", "tool_use"]
