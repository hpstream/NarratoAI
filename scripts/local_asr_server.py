#!/usr/bin/env python3
"""
本地 ASR 服务（兼容 NarratoAI 的 FireRed 接口约定）

用途：
  - 不装官方 FireRed 大整合包时，也能在本机提供 http://127.0.0.1:7867
  - WebUI「一键转写」选 FireRed 本地后端即可打到本服务
  - CLI: uv run python scripts/transcribe_video.py video.mp4

依赖：
  uv sync --extra local-asr

启动：
  uv run python scripts/local_asr_server.py
  uv run python scripts/local_asr_server.py --port 7867 --model small
"""

from __future__ import annotations

import argparse
import cgi
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 懒加载模型，首次请求时再下载
_model = None
_model_lock = threading.Lock()
_model_name = "small"
_device = "auto"
_compute_type = "default"


def _log(msg: str) -> None:
    print(msg, flush=True)


def get_model():
    global _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "未安装 faster-whisper。请先执行: uv sync --extra local-asr"
            ) from exc

        device = _device
        compute_type = _compute_type
        if device == "auto":
            # Apple Silicon / CPU 用 int8 更省内存
            device = "cpu"
            if compute_type == "default":
                compute_type = "int8"
        elif compute_type == "default":
            compute_type = "int8" if device == "cpu" else "float16"

        _log(f"[ASR] 加载模型 model={_model_name} device={device} compute_type={compute_type} ...")
        _model = WhisperModel(_model_name, device=device, compute_type=compute_type)
        _log("[ASR] 模型加载完成")
        return _model


def extract_audio_wav(media_path: str, wav_path: str) -> None:
    """用 ffmpeg 抽 16k 单声道 wav，失败则直接用原文件让 faster-whisper 读。"""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        media_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        wav_path,
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        # 回退：复制原文件，让 av/faster-whisper 自己解码
        shutil.copyfile(media_path, wav_path)


def transcribe_media(media_path: str, language: str | None = "zh") -> dict[str, Any]:
    model = get_model()
    with tempfile.TemporaryDirectory(prefix="local_asr_") as tmp:
        wav_path = os.path.join(tmp, "audio.wav")
        try:
            extract_audio_wav(media_path, wav_path)
            audio_input = wav_path if os.path.isfile(wav_path) else media_path
        except Exception:
            audio_input = media_path

        segments_iter, info = model.transcribe(
            audio_input,
            language=language if language else None,
            vad_filter=True,
            beam_size=5,
        )
        sentences: list[dict[str, Any]] = []
        texts: list[str] = []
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
                    "begin_time": start_ms,
                    "end_time": end_ms,
                }
            )
            texts.append(text)

    full_text = "".join(texts) if any("\u4e00" <= c <= "\u9fff" for t in texts for c in t) else " ".join(texts)
    return {
        "ok": True,
        "service": "local-faster-whisper",
        "backend": "firered-compat",
        "model": _model_name,
        "language": getattr(info, "language", language),
        "text": full_text,
        "sentences": sentences,
        # 也提供 OpenAI verbose 风格，方便 FunASR 兼容路径
        "segments": [
            {
                "start": s["start_ms"] / 1000.0,
                "end": s["end_ms"] / 1000.0,
                "text": s["text"],
            }
            for s in sentences
        ],
    }


class ASRHandler(BaseHTTPRequestHandler):
    server_version = "NarratoLocalASR/1.0"

    def log_message(self, fmt: str, *args) -> None:
        _log(f"[HTTP] {self.address_string()} - {fmt % args}")

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in {"/", "/health", "/healthz"}:
            self._send_json(
                {
                    "status": "ok",
                    "service": "local-faster-whisper",
                    "backend": "firered-compat",
                    "model": _model_name,
                    "endpoints": {"asr": "/asr", "health": "/health"},
                }
            )
            return
        self._send_json({"detail": f"not found: {path}"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in {"/asr", "/v1/audio/transcriptions"}:
            self._send_json({"detail": f"not found: {path}"}, status=404)
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json(
                {"detail": "请使用 multipart/form-data 上传 file 字段"},
                status=400,
            )
            return

        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": content_type,
                },
            )
        except Exception as exc:
            self._send_json({"detail": f"解析上传失败: {exc}"}, status=400)
            return

        file_item = form["file"] if "file" in form else None
        if file_item is None or not getattr(file_item, "file", None):
            self._send_json({"detail": "缺少 file 字段"}, status=400)
            return

        language = None
        if "language" in form:
            language = str(form.getvalue("language") or "").strip() or None
        # 默认中文；传 empty/auto 则自动检测
        if language in {None, ""}:
            language = "zh"
        if language in {"auto", "detect"}:
            language = None

        suffix = Path(getattr(file_item, "filename", "") or "audio.wav").suffix or ".wav"
        try:
            with tempfile.NamedTemporaryFile(prefix="asr_upload_", suffix=suffix, delete=False) as tmp:
                tmp_path = tmp.name
                shutil.copyfileobj(file_item.file, tmp)
            _log(f"[ASR] 开始转写: {getattr(file_item, 'filename', tmp_path)}")
            result = transcribe_media(tmp_path, language=language)
            _log(f"[ASR] 完成，句子数={len(result.get('sentences') or [])}")
            self._send_json(result)
        except Exception as exc:
            _log(f"[ASR] 失败: {exc}\n{traceback.format_exc()}")
            self._send_json({"detail": str(exc)}, status=500)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NarratoAI 本地 ASR（FireRed 兼容）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7867, help="端口，默认 7867 对齐 FireRed")
    parser.add_argument(
        "--model",
        default=os.environ.get("LOCAL_ASR_MODEL", "small"),
        help="faster-whisper 模型: tiny/base/small/medium/large-v3",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("LOCAL_ASR_DEVICE", "auto"),
        help="cpu / cuda / auto",
    )
    parser.add_argument(
        "--compute-type",
        default=os.environ.get("LOCAL_ASR_COMPUTE_TYPE", "default"),
        help="int8 / float16 / default",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="启动时预加载模型（首次会下载）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    global _model_name, _device, _compute_type
    args = parse_args(argv)
    _model_name = args.model
    _device = args.device
    _compute_type = args.compute_type

    if args.preload:
        get_model()

    server = ThreadingHTTPServer((args.host, args.port), ASRHandler)
    _log("=" * 60)
    _log("  NarratoAI 本地 ASR 已启动（FireRed 兼容）")
    _log(f"  地址: http://{args.host}:{args.port}")
    _log(f"  健康检查: http://{args.host}:{args.port}/health")
    _log(f"  转写接口: POST http://{args.host}:{args.port}/asr")
    _log(f"  模型: {args.model}")
    _log("  页面测试: 保持本窗口运行，WebUI 选 FireRed 本地后端")
    _log("  CLI 测试: uv run python scripts/transcribe_video.py <视频>")
    _log("  Ctrl+C 停止")
    _log("=" * 60)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _log("\n已停止")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
