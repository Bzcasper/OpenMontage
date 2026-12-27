"""Offline contract tests for the Qwen2API -> Grok2API image provider."""

from __future__ import annotations

import json as jsonlib
from pathlib import Path

import requests

from tools.graphics.grok_qwen_image import GrokQwenImage


class _Response:
    def __init__(self, payload=None, content=b"", status_code=200, text=None, json_error=False):
        self._payload = payload or {}
        self.content = content
        self.status_code = status_code
        self.text = text if text is not None else content.decode("utf-8", errors="replace")
        self.headers = {"content-type": "application/json"}
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("not regular JSON")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _configure(monkeypatch):
    monkeypatch.setenv("QWEN2API_API_KEY", "qwen-test")
    monkeypatch.setenv("GROK2API_API_KEY", "grok-test")
    monkeypatch.setenv("QWEN2API_BASE_URL", "http://qwen.test")
    monkeypatch.setenv("GROK2API_BASE_URL", "http://grok.test")
    monkeypatch.setenv("GROK2API_MEDIA_BASE_URL", "http://grok.test")


def test_qwen_refines_before_grok_renders(monkeypatch, tmp_path):
    _configure(monkeypatch)
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, json))
        if url == "http://qwen.test/v1/chat/completions":
            return _Response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": jsonlib.dumps(
                                    {
                                        "critique": {
                                            "subject": "specified",
                                            "camera": "needed a lens choice",
                                        },
                                        "refined_prompt": "A lone masked traveler in a blue impossible city, 35mm low-angle wide shot",
                                        "negative_prompt": "text, logos, duplicate figure",
                                    }
                                )
                            }
                        }
                    ]
                }
            )
        return _Response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "![image](http://127.0.0.1:8000/v1/media/images/sample.png)"
                        }
                    }
                ]
            }
        )

    def fake_get(url, timeout):
        assert url == "http://grok.test/v1/media/images/sample.png"
        return _Response(content=b"FAKE_IMAGE")

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(requests, "get", fake_get)

    output = tmp_path / "sample.png"
    result = GrokQwenImage().execute(
        {
            "prompt": "A trickster crosses impossible architecture",
            "negative_prompt": "writing",
            "aspect_ratio": "16:9",
            "output_path": str(output),
        }
    )

    assert result.success, result.error
    assert output.read_bytes() == b"FAKE_IMAGE"
    assert [call[0] for call in calls] == [
        "http://qwen.test/v1/chat/completions",
        "http://grok.test/v1/images/generations",
    ]
    assert calls[0][1]["model"] == "qwen3.8-max"
    assert calls[1][1]["model"] == "grok-imagine-image-2.0"
    assert calls[1][1]["aspect_ratio"] == "16:9"
    assert calls[1][1]["resolution"] == "1k"
    assert "35mm low-angle wide shot" in calls[1][1]["prompt"]
    assert result.data["pre_caption"] == "A trickster crosses impossible architecture"
    assert result.data["post_caption"].startswith("A lone masked traveler")
    assert result.data["critique"]["camera"] == "needed a lens choice"
    assert result.artifacts == [str(output)]
    metadata_path = tmp_path / "sample.png.metadata.json"
    assert metadata_path.is_file()
    metadata = jsonlib.loads(metadata_path.read_text())
    assert metadata["qwen_model"] == "qwen3.8-max"
    assert metadata["image_model"] == "grok-imagine-image-2.0"
    assert metadata["post_caption"].startswith("A lone masked traveler")
    assert result.data["metadata_files"] == [str(metadata_path)]


def test_tool_fails_closed_when_qwen_refinement_is_missing(monkeypatch, tmp_path):
    _configure(monkeypatch)

    def fake_post(url, headers, json, timeout):
        return _Response({"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(requests, "post", fake_post)
    result = GrokQwenImage().execute(
        {"prompt": "frame", "output_path": str(tmp_path / "missing.png")}
    )

    assert not result.success
    assert result.error
    assert "omitted refined_prompt" in result.error
    assert not (tmp_path / "missing.png").exists()


def test_multi_output_paths_are_unique():
    paths = GrokQwenImage._output_paths("/tmp/frame.png", 3)
    assert [Path(path).name for path in paths] == [
        "frame_1.png",
        "frame_2.png",
        "frame_3.png",
    ]


def test_media_url_rewrite_is_scoped(monkeypatch):
    monkeypatch.setenv("GROK2API_MEDIA_BASE_URL", "http://127.0.0.1:28011")
    assert GrokQwenImage._rewrite_media_url(
        "http://grok2api:8000/v1/media/images/a.png"
    ) == "http://127.0.0.1:28011/v1/media/images/a.png"
    assert GrokQwenImage._rewrite_media_url(
        "https://cdn.example.com/a.png"
    ) == "https://cdn.example.com/a.png"


def test_sse_transport_is_reassembled():
    response = _Response(
        json_error=True,
        text=(
            'data: {"choices":[{"delta":{"content":"{\\"refined_"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"prompt\\":\\"frame\\"}"}}]}\n\n'
            "data: [DONE]\n"
        ),
    )
    parsed = GrokQwenImage._response_json(response, "Qwen2API")
    assert parsed["choices"][0]["message"]["content"] == '{"refined_prompt":"frame"}'


def test_transient_qwen_502_is_retried(monkeypatch, tmp_path):
    _configure(monkeypatch)
    attempts = {"qwen": 0}
    monkeypatch.setattr("tools.graphics.grok_qwen_image.time.sleep", lambda _seconds: None)

    def fake_post(url, headers, json, timeout):
        if url == "http://qwen.test/v1/chat/completions":
            attempts["qwen"] += 1
            if attempts["qwen"] == 1:
                return _Response(status_code=502)
            return _Response(
                {
                    "choices": [
                        {
                            "message": {
                                "content": jsonlib.dumps(
                                    {
                                        "critique": {},
                                        "refined_prompt": "A corrected cinematic frame",
                                        "negative_prompt": "text",
                                    }
                                )
                            }
                        }
                    ]
                }
            )
        return _Response({"data": [{"url": "https://cdn.test/frame.jpg"}]})

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, timeout: _Response(content=b"IMAGE"),
    )

    result = GrokQwenImage().execute(
        {"prompt": "frame", "output_path": str(tmp_path / "frame.jpg")}
    )
    assert result.success, result.error
    assert attempts["qwen"] == 2
