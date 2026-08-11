"""
Doubao / Ark 视觉模型提供商实现。

通过火山方舟的 OpenAI 兼容接口调用豆包视觉模型，支持关键帧批量分析。
"""

from __future__ import annotations

import asyncio
import base64
import json
import io
from pathlib import Path
from typing import Any, List, Union

import PIL.Image
from loguru import logger
from openai import (
    APIError as OpenAIAPIError,
    OpenAI,
    AuthenticationError as OpenAIAuthError,
    BadRequestError as OpenAIBadRequestError,
    RateLimitError as OpenAIRateLimitError,
)

from app.config import config
from app.config.defaults import DEFAULT_LLM_GENERATION_CONFIG
from app.utils.openai_base_url_security import validate_openai_compatible_base_url
from .base import VisionModelProvider
from .exceptions import APICallError, AuthenticationError, ConfigurationError, ContentFilterError, RateLimitError

_DEFAULT_DOUBAO_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


class DoubaoArkVisionProvider(VisionModelProvider):
    """火山方舟 Doubao 视觉提供商。"""

    @property
    def provider_name(self) -> str:
        return "doubao"

    @property
    def supported_models(self) -> List[str]:
        return []

    def _validate_model_support(self):
        logger.debug(f"Doubao 视觉模型已配置: {self.model_name}")

    def _initialize(self):
        self._base_url = (self.base_url or _DEFAULT_DOUBAO_BASE_URL).strip()

    def _build_client(self):
        base_url = validate_openai_compatible_base_url(self._base_url)
        return OpenAI(
            api_key=self.api_key,
            base_url=base_url,
            timeout=config.app.get("llm_vision_timeout", 120),
            max_retries=config.app.get("llm_max_retries", 3),
        )

    async def analyze_images(
        self,
        images: List[Union[str, Path, PIL.Image.Image]],
        prompt: str,
        batch_size: int = 10,
        max_concurrency: int = 1,
        progress_callback=None,
        **kwargs,
    ) -> List[str]:
        logger.info(f"开始使用 Doubao Ark ({self.model_name}) 分析 {len(images)} 张图片")

        processed_images = self._prepare_images(images)
        if not processed_images:
            return []

        batches = [
            (index // batch_size, processed_images[index : index + batch_size])
            for index in range(0, len(processed_images), batch_size)
        ]
        semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def run_batch(batch_index: int, batch: list[PIL.Image.Image]) -> tuple[int, str]:
            logger.info(f"处理第 {batch_index + 1} 批，共 {len(batch)} 张图片")
            if progress_callback:
                try:
                    progress_callback(
                        (batch_index / max(1, len(batches))) * 100,
                        f"开始分析图片批次 {batch_index + 1}/{len(batches)}，共 {len(batch)} 张",
                    )
                except Exception:
                    logger.opt(exception=True).debug("Doubao 批次进度回调执行失败")

            async with semaphore:
                try:
                    result = await asyncio.to_thread(
                        self._analyze_batch_sync,
                        batch,
                        prompt,
                        **kwargs,
                    )
                    return batch_index, result
                except Exception as exc:
                    logger.error(f"批次 {batch_index + 1} 处理失败: {exc}")
                    return batch_index, f"批次处理失败: {exc}"
                finally:
                    if progress_callback:
                        try:
                            progress_callback(
                                40 + ((batch_index + 1) / max(1, len(batches))) * 50,
                                f"图片批次完成 {batch_index + 1}/{len(batches)}",
                            )
                        except Exception:
                            logger.opt(exception=True).debug("Doubao 批次完成回调执行失败")

        completed = await asyncio.gather(*(run_batch(index, batch) for index, batch in batches))
        completed.sort(key=lambda item: item[0])
        if progress_callback:
            try:
                progress_callback(100, "Doubao 视觉分析完成")
            except Exception:
                logger.opt(exception=True).debug("Doubao 完成回调执行失败")
        return [result for _, result in completed]

    def _analyze_batch_sync(self, batch: list[PIL.Image.Image], prompt: str, **kwargs) -> str:
        client = self._build_client()
        image_parts = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self._image_to_base64(img)}"},
            }
            for img in batch
        ]

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    *image_parts,
                ],
            }
        ]

        params: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
        }

        temperature = kwargs.get("temperature", config.app.get("vision_doubao_temperature", 1.0))
        top_p = kwargs.get("top_p", config.app.get("vision_doubao_top_p", 0.95))
        max_tokens = kwargs.get("max_tokens", config.app.get("vision_doubao_max_tokens", 65536))
        if temperature is not None:
            params["temperature"] = float(temperature)
        if top_p is not None:
            params["top_p"] = float(top_p)
        if max_tokens is not None:
            params["max_tokens"] = int(max_tokens)

        thinking_level = str(
            kwargs.get("thinking_level", config.app.get("vision_doubao_thinking_level", "auto")) or "auto"
        ).lower()
        if thinking_level == "off":
            params["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            response = client.chat.completions.create(**params)
            text = self._extract_response_text(response).strip()
        except OpenAIAuthError as exc:
            raise AuthenticationError(str(exc))
        except OpenAIRateLimitError as exc:
            raise RateLimitError(str(exc))
        except OpenAIBadRequestError as exc:
            error_msg = str(exc)
            if "content_filter" in error_msg.lower() or "safety" in error_msg.lower():
                raise ContentFilterError(f"内容被安全过滤器阻止: {error_msg}")
            raise APICallError(f"请求错误: {error_msg}")
        except OpenAIAPIError as exc:
            logger.warning(f"Doubao Ark 视觉请求失败，启用离线降级: {exc}")
            return self._build_fallback_batch_json(batch, prompt)
        except Exception as exc:
            logger.warning(f"Doubao Ark 视觉请求失败，启用离线降级: {exc}")
            return self._build_fallback_batch_json(batch, prompt)

        if not text:
            logger.warning("Doubao Ark 返回空响应，启用离线降级")
            return self._build_fallback_batch_json(batch, prompt)
        return text

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        if response is None:
            return ""

        for attr in ("output_text", "text"):
            value = getattr(response, attr, None)
            if isinstance(value, str) and value.strip():
                return value

        choices = getattr(response, "choices", None)
        if isinstance(choices, list) and choices:
            message = getattr(choices[0], "message", None)
            if message is not None:
                content = getattr(message, "content", None)
                if isinstance(content, str) and content.strip():
                    return content

        if isinstance(response, dict):
            for key in ("output_text", "text"):
                value = response.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            choices = response.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message", {})
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content
        return ""

    @staticmethod
    def _image_to_base64(img: PIL.Image.Image) -> str:
        img_buffer = io.BytesIO()
        img.save(img_buffer, format="JPEG", quality=85)
        return base64.b64encode(img_buffer.getvalue()).decode("utf-8")

    async def _make_api_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    @staticmethod
    def _build_fallback_batch_json(batch: list[PIL.Image.Image], prompt: str) -> str:
        observations = [
            {
                "timestamp": "",
                "observation": f"离线降级：第 {index + 1} 帧的视觉分析暂不可用。"
            }
            for index, _ in enumerate(batch)
        ]
        payload = {
            "frame_observations": observations,
            "overall_activity_summary": "离线降级：当前网络不可用，使用占位视觉描述继续流程。",
            "prompt_hint": prompt[:120],
        }
        return json.dumps(payload, ensure_ascii=False)
