#!/usr/bin/env python3
"""
NarratoAI 命令行流水线：参数文件驱动，支持「用已有脚本」或「重新生成脚本」+ 成片。

用法:
  uv run python scripts/run_pipeline.py
  uv run python scripts/run_pipeline.py -p scripts/pipeline_params.toml
  uv run python scripts/run_pipeline.py --check-only
  uv run python scripts/run_pipeline.py --script-source generate
  uv run python scripts/run_pipeline.py --script-source existing

参数文件关键开关:
  script_source = "generate" | "existing"
  generate_mode = "auto" | "short"     # generate 时
  render_video  = true | false
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

# 保证从项目根或 scripts/ 运行都能 import app.*
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

from loguru import logger

from app.config import config
from app.models import const
from app.models.schema import VideoClipParams
from app.services import state as sm
from app.services import task as tm
from app.utils import check_script, utils

STEP_LABELS = {
    0: "初始化",
    1: "加载剪辑脚本",
    2: "生成 TTS 配音",
    3: "按脚本裁剪视频片段",
    4: "合并配音和字幕",
    5: "合并视频片段",
    6: "合成最终视频",
}

SCRIPT_SOURCE_EXISTING = "existing"
SCRIPT_SOURCE_GENERATE = "generate"
GENERATE_MODE_AUTO = "auto"
GENERATE_MODE_SHORT = "short"

# 会传入 VideoClipParams 的字段（其余为流水线自身选项）
PARAM_FIELDS = {
    "video_clip_json",
    "video_clip_json_path",
    "video_origin_path",
    "video_origin_paths",
    "original_subtitle_path",
    "original_subtitle_paths",
    "video_aspect",
    "video_language",
    "voice_name",
    "voice_volume",
    "voice_rate",
    "voice_pitch",
    "tts_engine",
    "bgm_name",
    "bgm_type",
    "bgm_file",
    "sonilo_sfx_enabled",
    "subtitle_enabled",
    "subtitle_mask_enabled",
    "subtitle_auto_transcribe_enabled",
    "subtitle_auto_transcribe_backend",
    "subtitle_auto_transcribe_api_url",
    "subtitle_auto_transcribe_firered_api_url",
    "subtitle_auto_transcribe_api_key",
    "subtitle_auto_transcribe_hotword",
    "subtitle_auto_transcribe_enable_spk",
    "font_name",
    "font_size",
    "text_fore_color",
    "text_back_color",
    "stroke_color",
    "stroke_width",
    "subtitle_position",
    "custom_position",
    "n_threads",
    "tts_volume",
    "original_volume",
    "bgm_volume",
    "draft_name",
}


class PipelineError(Exception):
    """流水线可定位错误。"""

    def __init__(self, step: str, message: str, cause: BaseException | None = None):
        self.step = step
        self.message = message
        self.cause = cause
        super().__init__(f"[{step}] {message}")


def _banner(title: str) -> None:
    line = "=" * 64
    print(f"\n{line}\n  {title}\n{line}", flush=True)


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}", flush=True)


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}", flush=True)


def _info(msg: str) -> None:
    print(f"  [..]   {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}", flush=True)


def resolve_path(raw: str | None, base: Path = ROOT) -> str:
    if raw is None or str(raw).strip() == "":
        return ""
    p = Path(str(raw).strip())
    if not p.is_absolute():
        p = (base / p).resolve()
    return str(p)


def load_params_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PipelineError("读取参数", f"参数文件不存在: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    try:
        if suffix in {".toml", ".tml"}:
            data = tomllib.loads(text)
        elif suffix == ".json":
            data = json.loads(text)
        else:
            try:
                data = tomllib.loads(text)
            except Exception:
                data = json.loads(text)
    except Exception as e:
        raise PipelineError("读取参数", f"无法解析参数文件 {path}: {e}", e) from e

    if not isinstance(data, dict):
        raise PipelineError("读取参数", "参数文件顶层必须是对象/表")

    return data


def normalize_script_source(value: Any) -> str:
    raw = str(value or SCRIPT_SOURCE_GENERATE).strip().lower()
    aliases = {
        "existing": SCRIPT_SOURCE_EXISTING,
        "reuse": SCRIPT_SOURCE_EXISTING,
        "use_existing": SCRIPT_SOURCE_EXISTING,
        "file": SCRIPT_SOURCE_EXISTING,
        "old": SCRIPT_SOURCE_EXISTING,
        "generate": SCRIPT_SOURCE_GENERATE,
        "new": SCRIPT_SOURCE_GENERATE,
        "regen": SCRIPT_SOURCE_GENERATE,
        "regenerate": SCRIPT_SOURCE_GENERATE,
        "auto": SCRIPT_SOURCE_GENERATE,
    }
    source = aliases.get(raw, raw)
    if source not in {SCRIPT_SOURCE_EXISTING, SCRIPT_SOURCE_GENERATE}:
        raise PipelineError(
            "读取参数",
            f"script_source 无效: {value!r}，请用 existing 或 generate",
        )
    return source


def normalize_generate_mode(value: Any) -> str:
    raw = str(value or GENERATE_MODE_AUTO).strip().lower()
    aliases = {
        "auto": GENERATE_MODE_AUTO,
        "documentary": GENERATE_MODE_AUTO,
        "docu": GENERATE_MODE_AUTO,
        "画面": GENERATE_MODE_AUTO,
        "short": GENERATE_MODE_SHORT,
        "混剪": GENERATE_MODE_SHORT,
        "short_drama": GENERATE_MODE_SHORT,
    }
    mode = aliases.get(raw, raw)
    if mode not in {GENERATE_MODE_AUTO, GENERATE_MODE_SHORT}:
        raise PipelineError(
            "读取参数",
            f"generate_mode 无效: {value!r}，请用 auto（推荐）或 short",
        )
    return mode


def apply_config_defaults(raw: dict[str, Any]) -> dict[str, Any]:
    """用 config.toml / 合理默认值补齐未填写字段。"""
    data = dict(raw)

    data["script_source"] = normalize_script_source(
        data.get("script_source", SCRIPT_SOURCE_GENERATE)
    )
    data["generate_mode"] = normalize_generate_mode(
        data.get("generate_mode", GENERATE_MODE_AUTO)
    )
    if "render_video" not in data:
        data["render_video"] = True
    if "custom_clips" not in data:
        data["custom_clips"] = 5
    if not data.get("drama_type"):
        data["drama_type"] = "逆袭/复仇"
    if "frame_interval" not in data:
        data["frame_interval"] = config.frames.get("frame_interval_input", 3)
    if "vision_batch_size" not in data:
        data["vision_batch_size"] = config.frames.get("vision_batch_size", 10)
    if "vision_max_concurrency" not in data:
        data["vision_max_concurrency"] = config.frames.get("vision_max_concurrency", 2)

    if not data.get("tts_engine"):
        data["tts_engine"] = config.ui.get("tts_engine", "edge_tts")

    if not data.get("voice_name"):
        engine = data["tts_engine"]
        if engine == "edge_tts":
            data["voice_name"] = config.ui.get(
                "edge_voice_name", "zh-CN-XiaoxiaoNeural-Female"
            )
        else:
            data["voice_name"] = config.ui.get(
                "voice_name", "zh-CN-XiaoxiaoNeural-Female"
            )

    if not data.get("font_name"):
        data["font_name"] = config.ui.get("font_name", "SourceHanSansCN-Regular.otf")

    if "n_threads" not in data:
        data["n_threads"] = config.app.get("n_threads", 8)

    return data


def normalize_paths(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)

    for key in (
        "video_origin_path",
        "video_clip_json_path",
        "script_output_path",
        "original_subtitle_path",
        "bgm_file",
    ):
        if key in out and out[key]:
            out[key] = resolve_path(out[key])

    for list_key in ("video_origin_paths", "original_subtitle_paths"):
        values = out.get(list_key) or []
        if isinstance(values, str):
            values = [values]
        out[list_key] = [resolve_path(v) for v in values if str(v).strip()]

    single = out.get("video_origin_path") or ""
    multi = out.get("video_origin_paths") or []
    if multi and not single:
        out["video_origin_path"] = multi[0]
    elif single and not multi:
        out["video_origin_paths"] = [single]

    sub_single = out.get("original_subtitle_path") or ""
    sub_multi = out.get("original_subtitle_paths") or []
    if sub_multi and not sub_single:
        out["original_subtitle_path"] = sub_multi[0]
    elif sub_single and not sub_multi:
        out["original_subtitle_paths"] = [sub_single]

    return out


def build_video_params(data: dict[str, Any]) -> VideoClipParams:
    payload = {k: v for k, v in data.items() if k in PARAM_FIELDS and v is not None}
    try:
        return VideoClipParams(**payload)
    except Exception as e:
        raise PipelineError("构建参数", f"VideoClipParams 校验失败: {e}", e) from e


def _check_llm_keys_for_generate(mode: str) -> list[str]:
    """检查生成脚本所需的 API 配置，返回缺失项描述。"""
    missing: list[str] = []
    text_provider = str(config.app.get("text_llm_provider", "openai")).lower()
    text_key = config.app.get(f"text_{text_provider}_api_key")
    text_model = config.app.get(f"text_{text_provider}_model_name")
    if not text_key or not text_model:
        missing.append(
            f"文本模型: text_{text_provider}_api_key / text_{text_provider}_model_name"
        )

    if mode == GENERATE_MODE_AUTO:
        vision_provider = str(config.app.get("vision_llm_provider", "openai")).lower()
        vision_key = config.app.get(f"vision_{vision_provider}_api_key")
        vision_model = config.app.get(f"vision_{vision_provider}_model_name")
        if not vision_key or not vision_model:
            missing.append(
                f"视觉模型: vision_{vision_provider}_api_key / "
                f"vision_{vision_provider}_model_name"
            )
    return missing


def _preview_script(script_path: str, max_items: int = 5) -> None:
    content = Path(script_path).read_text(encoding="utf-8")
    result = check_script.check_format(content)
    if not result.get("success"):
        raise PipelineError(
            "校验脚本",
            f"脚本格式错误: {result.get('message')} | {result.get('details')}",
        )
    clips = json.loads(content)
    _ok(f"脚本: {script_path} ({len(clips)} 个片段)")
    for i, clip in enumerate(clips[:max_items], start=1):
        narr = str(clip.get("narration") or "")[:40]
        _info(
            f"  #{clip.get('_id', i)} OST={clip.get('OST')} "
            f"{clip.get('timestamp')} | {narr}"
        )
    if len(clips) > max_items:
        _info(f"  ... 共 {len(clips)} 段")


def preflight(data: dict[str, Any], *, will_render: bool) -> list[str]:
    """返回警告列表；致命错误直接抛 PipelineError。"""
    _banner("预检 (Preflight)")
    warnings: list[str] = []

    script_source = data["script_source"]
    generate_mode = data["generate_mode"]
    render_video = bool(data.get("render_video", True)) and will_render

    _ok(f"脚本来源: {script_source}")
    if script_source == SCRIPT_SOURCE_GENERATE:
        _ok(f"生成模式: {generate_mode}")
        if generate_mode == GENERATE_MODE_AUTO:
            _info("auto = 看画面自动写解说（对应页面「自动生成」），无需选类型")
        else:
            _info(
                f"short = 短剧混剪；drama_type={data.get('drama_type')!r} "
                "（只影响文案风格，可省略）"
            )
    _ok(f"生成后成片: {'是' if render_video else '否（只出脚本）'}")

    video = data.get("video_origin_path") or ""
    videos = data.get("video_origin_paths") or []
    if not video and not videos:
        _fail("未配置 video_origin_path / video_origin_paths")
        raise PipelineError("预检", "原视频路径为空")

    for vp in videos or [video]:
        if not vp:
            continue
        if not os.path.isfile(vp):
            _fail(f"视频不存在: {vp}")
            raise PipelineError("预检", f"视频文件不存在: {vp}")
        size_mb = os.path.getsize(vp) / (1024 * 1024)
        _ok(f"视频: {vp} ({size_mb:.1f} MB)")

    if script_source == SCRIPT_SOURCE_EXISTING:
        script = data.get("video_clip_json_path") or ""
        if not script:
            _fail("existing 模式必须配置 video_clip_json_path")
            raise PipelineError("预检", "剪辑脚本路径为空")
        if not os.path.isfile(script):
            _fail(f"脚本不存在: {script}")
            raise PipelineError("预检", f"剪辑脚本不存在: {script}")
        try:
            _preview_script(script)
        except PipelineError:
            raise
        except Exception as e:
            raise PipelineError("预检", f"脚本校验失败: {e}", e) from e
    else:
        missing = _check_llm_keys_for_generate(generate_mode)
        if missing:
            for item in missing:
                _fail(f"缺少配置: {item}")
            raise PipelineError(
                "预检",
                "生成脚本需要在 config.toml 配置 LLM。"
                + "；".join(missing),
            )
        _ok("LLM 配置已检测到（生成脚本可用）")

        if generate_mode == GENERATE_MODE_SHORT:
            subtitles = data.get("original_subtitle_paths") or []
            if not subtitles:
                _fail("short 模式需要 original_subtitle_path（字幕）")
                raise PipelineError(
                    "预检",
                    "短剧混剪需要字幕文件，请配置 original_subtitle_path",
                )
            for sp in subtitles:
                if not os.path.isfile(sp):
                    _fail(f"字幕不存在: {sp}")
                    raise PipelineError("预检", f"字幕文件不存在: {sp}")
                _ok(f"字幕: {sp}")

        out = data.get("script_output_path") or ""
        if out:
            _info(f"新脚本将保存到: {out}")
        else:
            _info("新脚本将自动保存到 resource/scripts/auto_*.json")

    for sp in data.get("original_subtitle_paths") or []:
        if script_source == SCRIPT_SOURCE_GENERATE and generate_mode == GENERATE_MODE_SHORT:
            continue  # 上面已检查
        if sp and not os.path.isfile(sp):
            msg = f"字幕文件不存在（将忽略）: {sp}"
            _warn(msg)
            warnings.append(msg)
        elif sp:
            _ok(f"字幕: {sp}")

    if render_video:
        engine = data.get("tts_engine") or ""
        voice = data.get("voice_name") or ""
        _ok(f"TTS: engine={engine}, voice={voice}")
        _ok(
            f"画幅: {data.get('video_aspect')}, "
            f"字幕={data.get('subtitle_enabled')}, BGM={data.get('bgm_type')}"
        )

        font_name = data.get("font_name") or ""
        if font_name:
            font_path = Path(utils.font_dir()) / font_name
            if font_path.is_file():
                _ok(f"字体: {font_path}")
            else:
                msg = f"字体文件未找到: {font_path}（成片字幕可能回退系统字体）"
                _warn(msg)
                warnings.append(msg)

        try:
            from app.utils import ffmpeg_utils

            if ffmpeg_utils.check_ffmpeg_installation():
                _ok("FFmpeg: 已安装且可用")
            else:
                msg = "未检测到 FFmpeg，成片步骤可能失败"
                _warn(msg)
                warnings.append(msg)
        except Exception as e:
            msg = f"FFmpeg 检测异常: {e}"
            _warn(msg)
            warnings.append(msg)
    else:
        _info("跳过成片相关检查（render_video=false）")

    if warnings:
        _info(f"预检完成，{len(warnings)} 条警告")
    else:
        _ok("预检全部通过")
    return warnings


def default_script_output_path(mode: str) -> str:
    scripts_dir = ROOT / "resource" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(scripts_dir / f"auto_{mode}_{stamp}.json")


def save_script_json(items: list[dict], output_path: str) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(path.resolve())


def generate_script_auto(data: dict[str, Any]) -> str:
    """对应页面「自动生成」：抽帧 + 视觉分析 + 文案。"""
    from app.services.documentary.frame_analysis_service import (
        DocumentaryFrameAnalysisService,
    )

    video_path = data["video_origin_path"]
    output_path = data.get("script_output_path") or default_script_output_path("auto")

    _banner("生成剪辑脚本 (auto / 自动生成)")
    _info(f"视频: {video_path}")
    _info(f"输出: {output_path}")
    _info(
        f"抽帧间隔={data.get('frame_interval')}s, "
        f"batch={data.get('vision_batch_size')}, "
        f"并发={data.get('vision_max_concurrency')}"
    )

    def on_progress(progress: float, message: str = "") -> None:
        try:
            value = float(progress)
        except (TypeError, ValueError):
            value = 0
        if 0.0 <= value <= 1.0:
            value *= 100
        value = max(0, min(100, int(round(value))))
        msg = message or "处理中"
        print(f"  [脚本 {value:3d}%] {msg}", flush=True)

    t0 = time.time()
    service = DocumentaryFrameAnalysisService()
    try:
        script_items = asyncio.run(
            service.generate_documentary_script(
                video_path=video_path,
                video_theme=str(data.get("video_theme") or ""),
                custom_prompt=str(data.get("custom_prompt") or ""),
                frame_interval_input=data.get("frame_interval"),
                vision_batch_size=data.get("vision_batch_size"),
                max_concurrency=data.get("vision_max_concurrency"),
                progress_callback=on_progress,
            )
        )
    except Exception as e:
        logger.exception("自动生成脚本失败")
        raise PipelineError("生成脚本(auto)", str(e), e) from e

    if not script_items:
        raise PipelineError("生成脚本(auto)", "模型返回空脚本")

    saved = save_script_json(script_items, output_path)
    _ok(f"新脚本已保存: {saved}（{len(script_items)} 段，用时 {time.time() - t0:.1f}s）")
    _preview_script(saved)
    return saved


def generate_script_short(data: dict[str, Any]) -> str:
    """对应页面「短剧混剪」：依赖字幕 + 文本模型。"""
    from app.services.SDP.generate_script_short import generate_script_result

    output_path = data.get("script_output_path") or default_script_output_path("short")
    subtitle_paths = data.get("original_subtitle_paths") or []
    video_paths = data.get("video_origin_paths") or [data.get("video_origin_path")]
    text_provider = str(config.app.get("text_llm_provider", "openai")).lower()
    api_key = config.app.get(f"text_{text_provider}_api_key")
    model_name = config.app.get(f"text_{text_provider}_model_name")
    base_url = config.app.get(f"text_{text_provider}_base_url", "")

    _banner("生成剪辑脚本 (short / 短剧混剪)")
    _info(f"视频: {video_paths}")
    _info(f"字幕: {subtitle_paths}")
    _info(f"drama_type={data.get('drama_type')!r}（文案风格，可选）")
    _info(f"输出: {output_path}")

    t0 = time.time()
    # 多字幕时合并内容再生成（与 WebUI 逻辑对齐的简化版：用第一份或拼接）
    subtitle_file = subtitle_paths[0]
    if len(subtitle_paths) > 1:
        parts = []
        for p in subtitle_paths:
            parts.append(Path(p).read_text(encoding="utf-8", errors="ignore"))
        combined = "\n\n".join(parts)
        result = generate_script_result(
            api_key=api_key,
            model_name=model_name,
            output_path=output_path,
            base_url=base_url,
            custom_clips=int(data.get("custom_clips") or 5),
            provider=text_provider,
            video_paths=video_paths,
            short_name=str(data.get("video_theme") or ""),
            drama_genre=str(data.get("drama_type") or "逆袭/复仇"),
            subtitle_content=combined,
        )
    else:
        result = generate_script_result(
            api_key=api_key,
            model_name=model_name,
            output_path=output_path,
            base_url=base_url,
            custom_clips=int(data.get("custom_clips") or 5),
            provider=text_provider,
            video_paths=video_paths,
            short_name=str(data.get("video_theme") or ""),
            drama_genre=str(data.get("drama_type") or "逆袭/复仇"),
            subtitle_file_path=subtitle_file,
            srt_path=subtitle_file,
        )

    if result.get("status") != "success":
        raise PipelineError(
            "生成脚本(short)",
            result.get("message") or "短剧混剪脚本生成失败",
        )

    script_items = result.get("script") or []
    if not script_items:
        raise PipelineError("生成脚本(short)", "模型返回空脚本")

    # generate_script_result 通常已写入文件；再统一校验/规范化一次
    saved = save_script_json(script_items, output_path)
    _ok(f"新脚本已保存: {saved}（{len(script_items)} 段，用时 {time.time() - t0:.1f}s）")
    _preview_script(saved)
    return saved


def generate_script(data: dict[str, Any]) -> str:
    mode = data["generate_mode"]
    if mode == GENERATE_MODE_AUTO:
        return generate_script_auto(data)
    if mode == GENERATE_MODE_SHORT:
        return generate_script_short(data)
    raise PipelineError("生成脚本", f"不支持的 generate_mode: {mode}")


class ProgressWatcher(threading.Thread):
    """轮询任务状态，打印步骤变化，方便定位卡点。"""

    def __init__(self, task_id: str, interval: float = 1.0):
        super().__init__(daemon=True)
        self.task_id = task_id
        self.interval = interval
        # 注意：不能命名为 _stop，会覆盖 Thread._stop()
        self._stop_event = threading.Event()
        self.last_key: tuple | None = None
        self.started_at = time.time()
        self.step_entered_at = time.time()
        self.current_step = 0

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            task = sm.state.get_task(self.task_id) or {}
            state = task.get("state")
            progress = task.get("progress", 0)
            step = int(task.get("step_current") or 0)
            message = task.get("message") or ""
            ffmpeg_p = task.get("ffmpeg_progress")
            key = (state, progress, step, message, ffmpeg_p)

            if key != self.last_key:
                now = time.time()
                if step != self.current_step:
                    if self.current_step:
                        spent = now - self.step_entered_at
                        _info(f"步骤 {self.current_step} 用时 {spent:.1f}s")
                    self.current_step = step
                    self.step_entered_at = now

                label = STEP_LABELS.get(step, f"步骤{step}")
                elapsed = now - self.started_at
                ffmpeg_txt = f", ffmpeg={ffmpeg_p}%" if ffmpeg_p is not None else ""
                print(
                    f"  [{elapsed:7.1f}s] step={step}/6 ({label}) "
                    f"progress={progress}%{ffmpeg_txt} | {message}",
                    flush=True,
                )
                self.last_key = key

            if state in (const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED):
                break
            self._stop_event.wait(self.interval)


def setup_logging(task_id: str) -> Path:
    log_dir = ROOT / "storage" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"pipeline_{task_id}.log"

    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
        colorize=True,
    )
    logger.add(
        str(log_path),
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <7} | {name}:{function}:{line} | {message}",
        encoding="utf-8",
    )
    return log_path


def run_render(params: VideoClipParams, task_name: str = "cli") -> dict[str, Any]:
    task_id = (
        f"{task_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    log_path = setup_logging(task_id)

    _banner(f"开始成片任务 {task_id}")
    _info(f"完整日志: {log_path}")
    _info(f"任务目录: {utils.task_dir(task_id)}")
    _info(f"使用脚本: {params.video_clip_json_path}")

    watcher = ProgressWatcher(task_id)
    watcher.start()
    t0 = time.time()
    error: BaseException | None = None
    result: dict[str, Any] | None = None

    try:
        result = tm.start_subclip_unified(task_id=task_id, params=params)
    except Exception as e:
        error = e
        logger.exception("成片流水线异常")
        try:
            current = sm.state.get_task(task_id) or {}
            sm.state.update_task(
                task_id,
                state=const.TASK_STATE_FAILED,
                progress=int(current.get("progress") or 0),
                message=str(e),
                step_current=int(current.get("step_current") or 0),
            )
        except Exception:
            pass
    finally:
        time.sleep(0.3)
        watcher.request_stop()
        watcher.join(timeout=3)

    elapsed = time.time() - t0
    task = sm.state.get_task(task_id) or {}
    step = int(task.get("step_current") or 0)
    label = STEP_LABELS.get(step, f"步骤{step}")

    if error is not None or task.get("state") == const.TASK_STATE_FAILED:
        _banner("成片失败")
        _fail(f"卡在 / 失败于: step={step}/6 ({label})")
        _fail(f"消息: {task.get('message') or error}")
        if error is not None:
            _info("异常堆栈已写入日志，摘要如下:")
            print(traceback.format_exc(), flush=True)
        _info(f"总耗时: {elapsed:.1f}s")
        _info(f"日志: {log_path}")
        _info(f"任务目录: {utils.task_dir(task_id)}")
        raise PipelineError(label, str(task.get("message") or error), error)

    _banner("成片成功")
    videos = (result or {}).get("videos") or task.get("videos") or []
    for v in videos:
        exists = os.path.isfile(v) if isinstance(v, str) else False
        size = f"{os.path.getsize(v) / (1024 * 1024):.1f} MB" if exists else "缺失"
        _ok(f"成片: {v} ({size})")
    _ok(f"总耗时: {elapsed:.1f}s")
    _info(f"日志: {log_path}")
    return {
        "task_id": task_id,
        "videos": videos,
        "elapsed": elapsed,
        "log_path": str(log_path),
        "task_dir": utils.task_dir(task_id),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NarratoAI CLI：参数文件驱动，支持生成/复用脚本 + 成片",
    )
    parser.add_argument(
        "-p",
        "--params",
        default=str(ROOT / "scripts" / "pipeline_params.toml"),
        help="参数文件路径 (toml/json)，默认 scripts/pipeline_params.toml",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只做预检，不真正生成",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="同 --check-only",
    )
    parser.add_argument(
        "--script-source",
        choices=["existing", "generate"],
        default=None,
        help="覆盖参数文件中的 script_source",
    )
    parser.add_argument(
        "--generate-mode",
        choices=["auto", "short"],
        default=None,
        help="覆盖参数文件中的 generate_mode",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="只生成/准备脚本，不做成片",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    params_path = Path(args.params)
    if not params_path.is_absolute():
        params_path = (Path.cwd() / params_path).resolve()

    print(f"NarratoAI CLI Pipeline\n参数文件: {params_path}", flush=True)

    try:
        raw = load_params_file(params_path)
        raw = apply_config_defaults(raw)

        # CLI 覆盖参数文件
        if args.script_source:
            raw["script_source"] = normalize_script_source(args.script_source)
        if args.generate_mode:
            raw["generate_mode"] = normalize_generate_mode(args.generate_mode)
        if args.no_render:
            raw["render_video"] = False

        raw = normalize_paths(raw)

        dry = bool(args.check_only or args.dry_run or raw.get("dry_run"))
        will_render = bool(raw.get("render_video", True)) and not dry

        preflight(raw, will_render=bool(raw.get("render_video", True)))

        if dry:
            _banner("Dry-run / Check-only")
            _ok("预检通过，未执行生成（去掉 --check-only / dry_run 后才会真正跑）")
            return 0

        # -------- 脚本阶段 --------
        if raw["script_source"] == SCRIPT_SOURCE_GENERATE:
            # generate 时先初始化日志，便于脚本阶段也有文件日志
            setup_logging(
                f"script-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                f"{uuid.uuid4().hex[:6]}"
            )
            script_path = generate_script(raw)
            raw["video_clip_json_path"] = script_path
            raw["script_output_path"] = script_path
        else:
            _banner("使用已有剪辑脚本")
            _ok(raw["video_clip_json_path"])
            _preview_script(raw["video_clip_json_path"])

        # -------- 成片阶段 --------
        if not raw.get("render_video", True):
            _banner("结束（未成片）")
            _ok(f"剪辑脚本: {raw['video_clip_json_path']}")
            _info("如需成片，将 render_video = true 或去掉 --no-render")
            return 0

        video_params = build_video_params(raw)
        run_render(video_params, task_name=str(raw.get("task_name") or "cli"))
        return 0

    except PipelineError as e:
        _banner("中止")
        _fail(str(e))
        return 1
    except KeyboardInterrupt:
        _banner("用户中断")
        _warn("已取消")
        return 130
    except Exception as e:
        _banner("未捕获异常")
        _fail(str(e))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
