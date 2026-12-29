"""Amazon Bedrock (Converse API) をツールの強制使用で呼ぶ薄いクライアント

Nova は JSON Schema による出力指定に対応していないため、ツールを 1 つ定義して使用を強制し、
ツールの入力を構造化した出力として受け取る。出力はスキーマと異なることがあるため、値の検査は呼ぶ側で行う。
"""
import logging
import os

import boto3
from botocore.config import Config

logger = logging.getLogger(__name__)

DEFAULT_REGION = "us-east-1"
DEFAULT_MODEL_ID = "us.amazon.nova-lite-v1:0"
MAX_TOKENS = 500
# この停止理由のときは、ツールの入力があっても途中で切れている可能性があるので使わない
_BAD_STOP_REASONS = {
    "max_tokens",
    "content_filtered",
    "guardrail_intervened",
    "malformed_model_output",
    "malformed_tool_use",
}


class BedrockResponseError(Exception):
    """応答からツールの入力を取り出せない"""


def is_bedrock_mode() -> bool:
    return (os.environ.get("DETECTION_MODE") or "").strip().lower() == "bedrock"


class BedrockClient:
    def __init__(
        self,
        region: str = DEFAULT_REGION,
        runtime=None,
        connect_timeout: int = 1,
        read_timeout: int = 6,
        max_attempts: int = 2,
    ):
        self._region = region or DEFAULT_REGION
        self._runtime = runtime
        self._config = Config(
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            retries={"total_max_attempts": max_attempts, "mode": "standard"},
        )

    def _client(self):
        if self._runtime is None:
            self._runtime = boto3.client(
                "bedrock-runtime", region_name=self._region, config=self._config
            )
        return self._runtime

    def invoke_tool(
        self, model_id: str, prompt: str, tool_name: str, description: str, schema: dict
    ) -> dict:
        """prompt を送り、tool_name のツールの入力を辞書で返す"""
        resp = self._client().converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0, "maxTokens": MAX_TOKENS},
            toolConfig={
                "tools": [
                    {
                        "toolSpec": {
                            "name": tool_name,
                            "description": description,
                            "inputSchema": {"json": schema},
                        }
                    }
                ],
                "toolChoice": {"tool": {"name": tool_name}},
            },
        )

        usage = resp.get("usage") or {}
        logger.info(
            "bedrock usage model=%s in=%s out=%s",
            model_id, usage.get("inputTokens"), usage.get("outputTokens"),
        )

        stop_reason = resp.get("stopReason")
        if stop_reason in _BAD_STOP_REASONS:
            raise BedrockResponseError(f"unexpected stopReason: {stop_reason}")

        for block in ((resp.get("output") or {}).get("message") or {}).get("content") or []:
            tool_use = block.get("toolUse")
            if tool_use and tool_use.get("name") == tool_name:
                tool_input = tool_use.get("input")
                if isinstance(tool_input, dict):
                    return tool_input
                raise BedrockResponseError("tool input is not an object")

        raise BedrockResponseError(f"tool was not used (stopReason: {stop_reason})")
