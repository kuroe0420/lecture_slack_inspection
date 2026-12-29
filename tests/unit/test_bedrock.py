"""DETECTION_MODE=bedrock のテスト。Bedrock も OpenAI も呼ばない"""
import json
from unittest.mock import MagicMock

import pytest

from app_inspect.services.violation_detector import ViolationDetector
from common.bedrock_client import BedrockClient, BedrockResponseError

MODEL = "us.amazon.nova-lite-v1:0"


@pytest.fixture
def articles_file(tmp_path):
    articles = [
        {"id": "11-v", "article": "第11条(v)", "content": "勧誘行為", "category": "勧誘行為"},
        {"id": "11-xiii", "article": "第11条(xiii)", "content": "宣伝広告", "category": "宣伝・勧誘"},
        {"id": "11-xvi", "article": "第11条(xvi)", "content": "その他", "category": "不適切行為"},
    ]
    path = tmp_path / "articles.json"
    path.write_text(json.dumps({"articles": articles}, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _response(tool_name, tool_input, stop_reason="tool_use"):
    return {
        "output": {"message": {"content": [{"toolUse": {"name": tool_name, "input": tool_input}}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 10, "outputTokens": 5},
    }


def _decision(decision="warn", candidates=("11-xiii",), **kw):
    return _response(
        "warn_decision_cands",
        {"decision": decision, "candidates": list(candidates), "reason": "一次の理由"},
        **kw,
    )


def _article(article_id="11-xiii"):
    return _response("article_choice", {"article_id": article_id, "reason": "二次の理由"})


def _detect(articles_file, responses, text="テスト投稿"):
    runtime = MagicMock()
    runtime.converse.side_effect = responses
    detector = ViolationDetector(
        openai_client=BedrockClient(runtime=runtime),
        judge_model=MODEL,
        articles_path=articles_file,
        detection_mode="bedrock",
    )
    return detector.detect(text), runtime


def test_warn_calls_twice_and_sets_article(articles_file):
    result, runtime = _detect(articles_file, [_decision(), _article()])
    assert runtime.converse.call_count == 2
    assert result.is_violation is True
    assert result.method == "Bedrock"
    assert result.article_id == "11-xiii"
    assert result.category == "宣伝・勧誘"
    assert result.reason == "[11-xiii 第11条(xiii)] [bedrock] 二次の理由"


def test_safe_calls_once(articles_file):
    result, runtime = _detect(articles_file, [_decision("safe", [])])
    assert runtime.converse.call_count == 1
    assert result.failed is False
    assert result.is_violation is False
    assert result.article_id is None


def test_tool_is_forced_and_article_ids_are_in_schema(articles_file):
    _, runtime = _detect(articles_file, [_decision("safe")])
    kwargs = runtime.converse.call_args.kwargs
    assert kwargs["modelId"] == MODEL
    assert kwargs["inferenceConfig"]["temperature"] == 0
    assert kwargs["toolConfig"]["toolChoice"] == {"tool": {"name": "warn_decision_cands"}}
    schema = kwargs["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert set(schema) == {"type", "properties", "required"}
    assert schema["properties"]["candidates"]["items"]["enum"] == ["11-v", "11-xiii", "11-xvi"]


@pytest.mark.parametrize(
    "response",
    [
        _response("warn_decision_cands", {"candidates": [], "reason": "x"}),
        _decision("maybe"),
        {"output": {"message": {"content": [{"text": "warn"}]}}, "stopReason": "end_turn"},
        _decision(stop_reason="max_tokens"),
    ],
    ids=["no_decision", "unknown_value", "tool_not_used", "truncated"],
)
def test_broken_output_is_a_failure_not_safe(articles_file, response):
    result, _ = _detect(articles_file, [response])
    assert result.reason.startswith("LLM判定エラー")
    assert result.failed is True
    assert result.is_violation is False


def test_invalid_and_duplicate_candidates_are_removed(articles_file):
    _, runtime = _detect(
        articles_file, [_decision(candidates=["zzz", "11-v", "11-v", "11-xiii"]), _article("11-v")]
    )
    second = runtime.converse.call_args_list[1].kwargs
    schema = second["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert schema["properties"]["article_id"]["enum"] == ["11-v", "11-xiii"]


@pytest.mark.parametrize(
    "second",
    [RuntimeError("throttled"), _article("zzz")],
    ids=["api_error", "article_not_in_candidates"],
)
def test_second_call_failure_keeps_warning_with_first_candidate(articles_file, second):
    result, _ = _detect(articles_file, [_decision(candidates=["11-v", "11-xiii"]), second])
    assert result.is_violation is True
    assert result.article_id == "11-v"
    assert "一次の理由" in result.reason


def test_bedrock_mode_does_not_call_openai(mocker, articles_file):
    post = mocker.patch("app_inspect.services.violation_detector.requests.post")
    _detect(articles_file, [_decision(), _article()])
    post.assert_not_called()


def test_post_text_is_passed_as_is(articles_file):
    text = "これは {{text}} と {{articles_text}} を含む投稿"
    _, runtime = _detect(articles_file, [_decision(), _article()], text=text)
    for call in runtime.converse.call_args_list:
        assert text in call.kwargs["messages"][0]["content"][0]["text"]


def test_tool_input_must_be_object():
    runtime = MagicMock()
    runtime.converse.return_value = _response("t", "not a dict")
    with pytest.raises(BedrockResponseError):
        BedrockClient(runtime=runtime).invoke_tool(MODEL, "p", "t", "d", {"type": "object"})


@pytest.mark.parametrize("app", ["app_inspect", "app_batch"])
def test_config_in_bedrock_mode_does_not_read_openai_key(mocker, monkeypatch, app):
    config = __import__(f"{app}.services.config", fromlist=["load_config"])
    monkeypatch.setenv("DETECTION_MODE", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "us.amazon.nova-micro-v1:0")
    mocker.patch.object(config, "get_parameter_by_name", return_value="dummy")
    get_secret = mocker.patch.object(config, "get_secret", return_value="secret")
    mocker.patch.object(config, "load_signing_secret", return_value="s", create=True)

    cfg = config.load_config("T1")

    assert cfg.openai_api_key == ""
    assert cfg.bedrock_model_id == "us.amazon.nova-micro-v1:0"
    assert cfg.bedrock_region == "us-east-1"
    assert "OPENAI_API_KEY_PARAM_NAME" not in [c.args[0] for c in get_secret.call_args_list]


def test_batch_uses_bedrock_model(mocker, monkeypatch):
    from app_batch import handler

    monkeypatch.setenv("DETECTION_MODE", "bedrock")
    run = mocker.patch.object(handler, "run_moderation")
    run.return_value.is_violation = False
    cfg = MagicMock(use_mock_openai=False, bedrock_model_id=MODEL)
    llm = MagicMock()

    handler._moderate(cfg, llm, "本文")

    run.assert_called_once_with(llm, MODEL, "本文")
