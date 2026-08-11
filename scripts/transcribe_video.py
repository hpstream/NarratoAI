#!/usr/bin/env python3
"""
视频/音频 → SRT 字幕 测试脚本

用法：
  # 1) 先启动本地 ASR（另一个终端）：
  uv run python scripts/local_asr_server.py

  # 2) 转写视频：
  uv run python scripts/transcribe_video.py resource/videos/夫妻买东西趣事.mp4
  uv run python scripts/transcribe_video.py /path/to/video.mp4 -o resource/srt/out.srt

  # 不启服务，直接本进程转写（同样用 faster-whisper）：
  uv run python scripts/transcribe_video.py video.mp4 --direct

说明：
  - 默认连 http://127.0.0.1:7867（与 config.toml 的 firered 配置一致）
  - 成功后会把 .srt 写到 resource/srt/，可直接给 short 模式用
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import config
from app.services import fun_asr_subtitle as fasr
from app.utils import utils


def resolve_path(raw: str) -> Path:
    p = Path(raw.strip()).expanduser()
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
        if not p.exists():
            p = (ROOT / raw.strip()).resolve()
    return p


def default_output_path(video: Path) -> Path:
    srt_dir = Path(utils.subtitle_dir())
    srt_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return srt_dir / f"{video.stem}_{stamp}.srt"


def check_health(api_url: str) -> dict:
    try:
        return fasr.request_local_firered_asr_health(api_url=api_url)
    except Exception as exc:
        raise SystemExit(
            f"[FAIL] 本地 ASR 不可用: {api_url}\n"
            f"  原因: {exc}\n"
            f"  请先启动: uv run python scripts/local_asr_server.py\n"
            f"  或改用:  uv run python scripts/transcribe_video.py VIDEO --direct"
        ) from exc


def transcribe_via_service(video: Path, output: Path, api_url: str) -> str:
    print(f"[..] 健康检查 {api_url} ...", flush=True)
    health = check_health(api_url)
    print(f"[OK] 服务: {health}", flush=True)
    print(f"[..] 转写中: {video}", flush=True)
    result = fasr.create_with_local_firered_asr(
        local_file=str(video),
        subtitle_file=str(output),
        api_url=api_url,
        timeout=1200.0,
    )
    if not result or not os.path.isfile(result):
        raise SystemExit("[FAIL] 转写完成但未生成字幕文件")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_url = str(config.fun_asr.get("firered_api_url") or "http://127.0.0.1:7867")
    parser = argparse.ArgumentParser(description="视频转写为 SRT 字幕")
    parser.add_argument("video", help="视频或音频路径")
    parser.add_argument("-o", "--output", default="", help="输出 .srt 路径")
    parser.add_argument(
        "--api-url",
        default=default_url,
        help=f"本地 ASR 地址（默认 {default_url}）",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="不走 HTTP，本进程直接用 faster-whisper 转写",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LOCAL_ASR_MODEL", "small"),
        help="--direct 时的模型名",
    )
    parser.add_argument(
        "--language",
        default="zh",
        help="语言代码，默认 zh；auto 为自动检测",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    video = resolve_path(args.video)
    if not video.is_file():
        print(f"[FAIL] 文件不存在: {video}", flush=True)
        return 1

    output = Path(args.output).expanduser() if args.output else default_output_path(video)
    if not output.is_absolute():
        output = (ROOT / output).resolve()
    if output.suffix.lower() != ".srt":
        output = output.with_suffix(".srt")

    language = None if str(args.language).lower() in {"auto", "detect", ""} else args.language

    print("=" * 60, flush=True)
    print("  视频 → 字幕 测试", flush=True)
    print(f"  输入: {video}", flush=True)
    print(f"  输出: {output}", flush=True)
    print(f"  模式: {'direct' if args.direct else 'http-service'}", flush=True)
    print("=" * 60, flush=True)

    if args.direct:
        # 内联 direct，避免循环 import 问题
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            print("[FAIL] 未安装 faster-whisper，请执行: uv sync --extra local-asr", flush=True)
            return 1

        print(f"[..] 加载模型 {args.model} ...", flush=True)
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
        print(f"[..] 转写中 ...", flush=True)
        segments_iter, info = model.transcribe(
            str(video),
            language=language,
            vad_filter=True,
            beam_size=5,
        )
        sentences = []
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            start_ms = int(round(float(seg.start) * 1000))
            end_ms = int(round(float(seg.end) * 1000))
            if end_ms <= start_ms:
                end_ms = start_ms + 500
            sentences.append(
                {
                    "text": text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )
        if not sentences:
            print("[FAIL] 未识别到语音（可能是纯画面/无对白视频）", flush=True)
            return 1
        srt = fasr.firered_asr_result_to_srt({"sentences": sentences})
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(srt, encoding="utf-8")
        result_path = str(output)
        print(f"[OK] 语言: {getattr(info, 'language', language)}", flush=True)
    else:
        result_path = transcribe_via_service(video, output, args.api_url)

    content = Path(result_path).read_text(encoding="utf-8")
    lines = [ln for ln in content.splitlines() if ln.strip()]
    preview = "\n".join(lines[:12])
    print(f"[OK] 字幕已保存: {result_path}", flush=True)
    print(f"[OK] 约 {content.count('-->')} 条字幕", flush=True)
    print("--- 预览 ---", flush=True)
    print(preview, flush=True)
    if len(lines) > 12:
        print("...", flush=True)
    print("\n下一步:", flush=True)
    print("  1) short 模式把 original_subtitle_path 指到这个 srt", flush=True)
    print("  2) 或 WebUI 保持 local_asr_server 运行后点一键转写", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
