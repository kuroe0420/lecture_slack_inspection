import json
from unittest.mock import MagicMock

import pytest

from app_batch import handler as batch
from app_inspect import handler
from app_inspect.services.inspection_flow import handle_new_message, handle_edited_message
from app_inspect.services.models import InspectEvent
from app_inspect.services.moderation import moderation_failure, run_moderation
from common.observability import build_context


@pytest.mark.parametrize("mode, payload", [
    ("llm_score", {}), ("llm_score", {"violation_score": -1}),
    ("llm_score", {"violation_score": False}), ("luna", {}),
    ("luna", {"decision": "unknown"}),
])
def test_invalid_verdict_is_failure(monkeypatch, mode, payload):
    monkeypatch.setenv("DETECTION_MODE", mode)
    client = MagicMock()
    response = client.chat.completions.create.return_value
    response.choices[0].message.content = json.dumps(payload)
    assert run_moderation(client, "model", "sample").failed is True


def test_invalid_probability_uses_successful_fallback(mocker, monkeypatch):
    monkeypatch.setenv("DETECTION_MODE", "decisions")
    post = mocker.patch("app_inspect.services.violation_detector.requests.post")
    post.return_value.json.return_value = {"answers": [
        {"name": "verdict", "type": "choice",
         "probabilities": [{"value": "warn", "probability": -1}]},
        {"name": "article", "type": "choice", "probabilities": []},
    ]}
    client = MagicMock()
    response = client.chat.completions.create.return_value
    response.choices[0].message.content = json.dumps({"decision": "safe"})
    result = run_moderation(client, "model", "sample")
    assert result.method == "LLM-fallback"
    assert result.failed is False and result.is_violation is False


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize("link_available", [False, True])
def test_failed_judgment_only_notifies_admin(edited, link_available):
    slack, notion = MagicMock(), MagicMock()
    cfg = MagicMock(alert_private_channel_id="ADMIN", min_severity_to_alert="high")
    event = InspectEvent("edited_message" if edited else "new_message",
                         "T1", "C1", "U1", "1.2", "private text")
    link = "https://example.invalid/post"
    if link_available:
        slack.chat_getPermalink.return_value = {"permalink": link}
    else:
        slack.chat_getPermalink.side_effect = TimeoutError()
    slack.chat_postMessage.return_value = {"ok": True}
    handle = handle_edited_message if edited else handle_new_message
    response = handle(context=None, cfg=cfg, inspect_event=event, slack_client=slack,
                      notion=notion, moderate_text=lambda _: moderation_failure())
    assert response["body"] == "moderation_failed"
    assert not notion.mock_calls
    slack.chat_postMessage.assert_called_once()
    sent = slack.chat_postMessage.call_args.kwargs
    assert sent["channel"] == "ADMIN" and "blocks" not in sent
    assert "判定できなかった" in sent["text"] and event.text not in sent["text"]
    assert (link if link_available else "channel=C1 ts=1.2") in sent["text"]


def test_failed_delivery_is_logged(mocker):
    log = mocker.patch("app_inspect.services.inspection_flow.log_error")
    slack = MagicMock()
    slack.chat_postMessage.return_value = {"ok": False}
    response = handle_new_message(
        context=None, cfg=MagicMock(), slack_client=slack, notion=MagicMock(),
        inspect_event=InspectEvent("new_message", "T", "C", "U", "2", "sample"),
        moderate_text=lambda _: moderation_failure(),
    )
    assert response["body"] == "notification_failed"
    log.assert_called_once()


def test_bedrock_initialization_failure(mocker, monkeypatch):
    monkeypatch.setenv("DETECTION_MODE", "bedrock")
    mocker.patch.object(handler, "BedrockClient", side_effect=TimeoutError())
    cfg = MagicMock(use_mock_openai=False)
    notion = MagicMock()
    notion.query_workspace_page_id.return_value = None
    moderate = handler._build_moderation_executor(
        build_context({}, None, "app_inspect"), cfg, notion, "T",
    )
    assert moderate("sample").failed is True


@pytest.mark.parametrize("dry_run", [False, True])
def test_batch_reports_failed_posts(mocker, dry_run):
    mocker.patch.object(batch, "load_config", return_value=MagicMock(
        use_mock_openai=True, max_messages_per_invoke=10, sleep_ms=0,
    ))
    slack = mocker.patch.object(batch, "WebClient")
    notion = mocker.patch.object(batch, "NotionClient")
    mocker.patch.object(batch, "iter_channel_messages", return_value=[{"ts": "1", "text": "x"}])
    mocker.patch.object(batch, "_moderate", return_value=moderation_failure())
    result = batch.lambda_handler({"team_id": "T", "channel_id": "C", "dry_run": dry_run}, None)
    assert result["failed_ts"] == ["1"] and result["failed_count"] == 1
    assert result["violations"] == 0 and "判定できなかった" in result["notice"]
    assert not notion.return_value.mock_calls
    slack.return_value.chat_postMessage.assert_not_called()
