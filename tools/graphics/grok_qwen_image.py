"""Qwen2API-directed Grok2API image generation.

Qwen2API is used as the cinematic prompt director and QA pass. Grok2API is
used directly as the image renderer through its OpenAI-compatible image API.
This mirrors the proven two-provider n8n pattern without pretending that the
local Qwen2API service exposes a native image endpoint.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)


class GrokQwenImage(BaseTool):
    """Refine a hero-frame prompt with Qwen2API, then render with Grok2API."""

    name = "grok_qwen_image"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "grok2api+qwen2api"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = ["requests"]
    install_instructions = (
        "Set QWEN2API_API_KEY (or QWEN2API_VIDEO_KEY) and GROK2API_API_KEY. "
        "Optional endpoints: QWEN2API_BASE_URL and GROK2API_BASE_URL."
    )
    agent_skills = ["grok-media"]

    capabilities = [
        "generate_image",
        "refine_image_prompt",
        "qwen2api_prompt_qa",
        "grok2api_image_generation",
    ]
    supports = {
        "multiple_outputs": True,
        "aspect_ratio": True,
        "prompt_refinement": True,
        "prompt_audit_metadata": True,
    }
    best_for = [
        "cinematic hero frames needing a model-assisted prompt QA pass",
        "surreal concept art rendered through Grok2API",
        "OpenMontage assets that must preserve pre/critique/post prompt metadata",
    ]
    not_good_for = [
        "offline generation",
        "native Qwen image rendering",
        "strict seeded reproducibility",
    ]
    input_schema = {
        "type": "object",
        "required": ["prompt", "output_path"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": "Pre-caption describing the intended cinematic frame",
            },
            "negative_prompt": {
                "type": "string",
                "default": "",
                "description": "Unwanted visual attributes or artifacts",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["1:1", "3:2", "16:9", "9:16"],
                "default": "16:9",
            },
            "qwen_model": {
                "type": "string",
                "default": "qwen3.8-max",
                "description": "Model exposed by the direct Qwen2API service",
            },
            "image_model": {
                "type": "string",
                "default": "grok-imagine-image-2.0",
                "description": "Model exposed by the direct Grok2API image endpoint",
            },
            "resolution": {
                "type": "string",
                "enum": ["1k", "2k"],
                "default": "1k",
                "description": "Grok2API native image resolution tier",
            },
            "n": {
                "type": "integer",
                "minimum": 1,
                "maximum": 4,
                "default": 1,
            },
            "output_path": {
                "type": "string",
                "description": "Image output path under the OpenMontage project",
            },
            "scene_id": {
                "type": "string",
                "description": "Optional scene identifier for Backlot event attribution",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1,
        ram_mb=512,
        vram_mb=0,
        disk_mb=200,
        network_required=True,
    )
    retry_policy = RetryPolicy(
        max_retries=2,
        backoff_seconds=3,
        retryable_errors=["rate_limit", "timeout", "connection"],
    )
    idempotency_key_fields = [
        "prompt",
        "negative_prompt",
        "aspect_ratio",
        "resolution",
        "qwen_model",
        "image_model",
        "n",
    ]
    side_effects = [
        "calls Qwen2API for prompt refinement",
        "calls Grok2API directly for image generation",
        "writes generated image file(s) to output_path",
        "writes prompt-audit metadata sidecars beside generated images",
    ]
    user_visible_verification = [
        "Inspect every image for composition, continuity, anatomy, and artifacts",
        "Confirm the Qwen pre/critique/post prompt triplet is preserved in asset metadata",
    ]

    @staticmethod
    def _qwen_key() -> str | None:
        return (
            os.environ.get("QWEN2API_API_KEY")
            or os.environ.get("QWEN2API_VIDEO_KEY")
            or os.environ.get("QWEN_API_KEY")
            or (os.environ.get("API_TOKENS", "").split(",")[0] or None)
        )

    @staticmethod
    def _grok_key() -> str | None:
        return os.environ.get("GROK2API_API_KEY")

    def get_status(self) -> ToolStatus:
        if self._qwen_key() and self._grok_key():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        # Grok Imagine is conventionally billed at about $0.02/image. The
        # self-hosted Qwen2API prompt pass has no separately metered tool cost.
        return int(inputs.get("n", 1)) * 0.02

    @staticmethod
    def _clean_json_content(content: Any) -> dict[str, Any]:
        if not isinstance(content, str):
            raise ValueError("Qwen2API returned non-text prompt refinement")
        cleaned = content.replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            first = cleaned.find("{")
            last = cleaned.rfind("}")
            if first < 0 or last <= first:
                raise ValueError("Qwen2API response did not contain a JSON object")
            parsed = json.loads(cleaned[first : last + 1])
        if not isinstance(parsed, dict):
            raise ValueError("Qwen2API refinement JSON was not an object")
        return parsed

    @staticmethod
    def _response_json(response: Any, provider: str) -> dict[str, Any]:
        """Parse JSON or OpenAI-compatible SSE without silently bypassing it."""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                return payload
        except (ValueError, json.JSONDecodeError):
            pass

        text = str(getattr(response, "text", "") or "").strip()
        if not text and getattr(response, "content", b""):
            text = response.content.decode("utf-8", errors="replace").strip()

        # Some proxy versions send data: frames even when stream=false.
        streamed_content: list[str] = []
        last_payload: dict[str, Any] | None = None
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            last_payload = event
            if event.get("error"):
                error = event["error"]
                message = error.get("message") if isinstance(error, dict) else error
                raise ValueError(f"{provider} SSE error: {message}")
            choices = event.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0] if isinstance(choices[0], dict) else {}
                message = choice.get("message")
                if isinstance(message, dict) and message.get("content"):
                    return event
                delta = choice.get("delta")
                if isinstance(delta, dict) and delta.get("content"):
                    streamed_content.append(str(delta["content"]))

        if streamed_content:
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "".join(streamed_content)}}
                ]
            }
        if last_payload is not None:
            return last_payload

        # A few gateway builds return one plain JSON object with a text/* MIME.
        if text:
            try:
                payload = json.loads(text)
                if isinstance(payload, dict):
                    return payload
            except json.JSONDecodeError:
                pass

        content_type = response.headers.get("content-type", "unknown") if hasattr(response, "headers") else "unknown"
        prefix = text[:240].replace("\n", " ")
        raise ValueError(
            f"{provider} returned non-JSON content (HTTP {getattr(response, 'status_code', '?')}, "
            f"content-type {content_type}): {prefix!r}"
        )

    @staticmethod
    def _post_with_retry(
        requests_module: Any,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: int,
    ) -> Any:
        """Retry only transient transport/provider statuses, never 4xx validation."""
        transient_statuses = {429, 500, 502, 503, 504}
        response: Any = None
        for attempt in range(3):
            response = requests_module.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if response.status_code not in transient_statuses:
                response.raise_for_status()
                return response
            if attempt < 2:
                time.sleep(3 * (2**attempt))
        response.raise_for_status()
        return response

    @staticmethod
    def _extract_image(data: dict[str, Any]) -> tuple[str | None, str | None]:
        """Return (url, base64) from direct-image or chat-style responses."""
        image_url: str | None = None
        image_b64: str | None = None

        direct = data.get("data")
        if isinstance(direct, list) and direct:
            item = direct[0] if isinstance(direct[0], dict) else {}
            image_url = item.get("url")
            image_b64 = item.get("b64_json")

        image_url = data.get("image_url") or data.get("url") or image_url

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            content = message.get("content")
            if isinstance(content, str):
                b64_match = re.search(
                    r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=]+)",
                    content,
                )
                if b64_match:
                    image_b64 = b64_match.group(1)
                url_match = re.search(r"https?://[^\s\)\"'\]]+", content)
                if url_match:
                    image_url = url_match.group(0).rstrip(".,;'")
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "image_url":
                        value = part.get("image_url")
                        image_url = value.get("url") if isinstance(value, dict) else value
                    if part.get("type") == "image":
                        source = part.get("source", {})
                        if isinstance(source, dict) and source.get("data"):
                            image_b64 = source["data"]

        return image_url, image_b64

    @staticmethod
    def _output_paths(output_path: str, count: int) -> list[Path]:
        path = Path(output_path)
        if count == 1:
            return [path]
        base = path.with_suffix("")
        suffix = path.suffix or ".png"
        return [base.parent / f"{base.name}_{index + 1}{suffix}" for index in range(count)]

    @staticmethod
    def _rewrite_media_url(url: str) -> str:
        media_base = os.environ.get("GROK2API_MEDIA_BASE_URL")
        if not media_base:
            return url
        aliases = (
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://grok2api:8000",
        )
        for alias in aliases:
            if url.startswith(alias):
                return media_base.rstrip("/") + url[len(alias) :]
        return url

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        qwen_key = self._qwen_key()
        grok_key = self._grok_key()
        if not qwen_key or not grok_key:
            return ToolResult(success=False, error=self.install_instructions)

        import requests

        started = time.time()
        pre_caption = str(inputs["prompt"]).strip()
        negative_prompt = str(inputs.get("negative_prompt", "")).strip()
        aspect_ratio = str(inputs.get("aspect_ratio", "16:9"))
        qwen_model = str(inputs.get("qwen_model", "qwen3.8-max"))
        image_model = str(
            inputs.get("image_model", "grok-imagine-image-2.0")
        )
        resolution = str(inputs.get("resolution", "1k"))
        count = int(inputs.get("n", 1))
        qwen_base = os.environ.get("QWEN2API_BASE_URL", "http://127.0.0.1:28765")
        grok_base = os.environ.get("GROK2API_BASE_URL", "http://127.0.0.1:28011")

        try:
            qwen_response = self._post_with_retry(
                requests,
                url=f"{qwen_base.rstrip('/')}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {qwen_key}",
                    "Content-Type": "application/json",
                },
                payload={
                    "model": qwen_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a cinematic hero-frame prompt director. Return ONLY valid "
                                "JSON with keys critique, refined_prompt, and negative_prompt. Audit "
                                "the draft across Subject, Subject Motion, Scene, Spatial Framing, and "
                                "Camera. Replace vague emotional adjectives with visible causes such "
                                "as lighting, lens, palette, geometry, atmosphere, and composition. "
                                "Preserve the requested concept and do not introduce typography."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Refine this pre-caption for a single {aspect_ratio} cinematic still. "
                                f"Pre-caption: {pre_caption}\n"
                                f"Negative constraints: {negative_prompt or 'none supplied'}"
                            ),
                        },
                    ],
                    "temperature": 0.25,
                    "stream": False,
                    "response_format": {"type": "json_object"},
                },
                timeout=120,
            )
            qwen_data = self._response_json(qwen_response, "Qwen2API")
            qwen_content = qwen_data["choices"][0]["message"]["content"]
            refinement = self._clean_json_content(qwen_content)
            post_caption = str(refinement.get("refined_prompt", "")).strip()
            critique = refinement.get("critique", {})
            refined_negative = str(
                refinement.get("negative_prompt") or negative_prompt
            ).strip()
            if not post_caption:
                raise ValueError("Qwen2API refinement omitted refined_prompt")

            render_prompt = (
                f"{post_caption}\nAspect ratio: {aspect_ratio}. "
                "Single cinematic frame, edge-to-edge composition, no borders, no captions, "
                "no logos, no written text."
            )
            if refined_negative:
                render_prompt += f" Avoid: {refined_negative}."

            output_paths = self._output_paths(str(inputs["output_path"]), count)
            artifacts: list[str] = []
            provider_urls: list[str | None] = []
            metadata_files: list[str] = []

            for index, output_path in enumerate(output_paths):
                variation_prompt = render_prompt
                if count > 1:
                    variation_prompt += (
                        f" This is variation {index + 1} of {count}; preserve the concept while "
                        "varying secondary geometry and atmospheric detail."
                    )
                image_response = self._post_with_retry(
                    requests,
                    url=f"{grok_base.rstrip('/')}/v1/images/generations",
                    headers={
                        "Authorization": f"Bearer {grok_key}",
                        "Content-Type": "application/json",
                    },
                    payload={
                        "model": image_model,
                        "prompt": variation_prompt,
                        "aspect_ratio": aspect_ratio,
                        "resolution": resolution,
                        "n": 1,
                        "response_format": "url",
                        "stream": False,
                    },
                    timeout=240,
                )
                image_data = self._response_json(image_response, "Grok2API")
                image_url, image_b64 = self._extract_image(image_data)
                if not image_url and not image_b64:
                    raise ValueError("Grok2API response contained no image URL or base64 data")

                output_path.parent.mkdir(parents=True, exist_ok=True)
                if image_b64:
                    output_path.write_bytes(base64.b64decode(image_b64))
                    provider_urls.append(None)
                else:
                    assert image_url is not None
                    provider_urls.append(image_url)
                    download_url = self._rewrite_media_url(image_url)
                    download = requests.get(download_url, timeout=180)
                    download.raise_for_status()
                    output_path.write_bytes(download.content)
                metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
                metadata_path.write_text(
                    json.dumps(
                        {
                            "provider": "grok2api+qwen2api",
                            "generation_mode": "qwen_prompt_refine_then_grok_text_to_image",
                            "qwen_model": qwen_model,
                            "image_model": image_model,
                            "aspect_ratio": aspect_ratio,
                            "resolution": resolution,
                            "pre_caption": pre_caption,
                            "critique": critique,
                            "post_caption": post_caption,
                            "negative_prompt": refined_negative,
                            "provider_image_url": provider_urls[-1],
                            "output": str(output_path),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                metadata_files.append(str(metadata_path))
                artifacts.append(str(output_path))

        except Exception as exc:
            return ToolResult(
                success=False,
                error=f"Qwen2API-directed Grok2API image generation failed: {exc}",
                duration_seconds=round(time.time() - started, 2),
                model=image_model,
            )

        return ToolResult(
            success=True,
            data={
                "provider": "grok2api+qwen2api",
                "qwen_model": qwen_model,
                "image_model": image_model,
                "generation_mode": "qwen_prompt_refine_then_grok_text_to_image",
                "pre_caption": pre_caption,
                "critique": critique,
                "post_caption": post_caption,
                "negative_prompt": refined_negative,
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
                "output": artifacts[0],
                "outputs": artifacts,
                "provider_image_urls": provider_urls,
                "metadata_files": metadata_files,
                "images_generated": len(artifacts),
            },
            artifacts=artifacts,
            cost_usd=self.estimate_cost(inputs),
            duration_seconds=round(time.time() - started, 2),
            model=image_model,
        )
