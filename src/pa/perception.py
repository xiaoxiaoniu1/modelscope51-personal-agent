"""Real multimodal perception pipeline: two-tier image frame-diff + Vision/Tesseract OCR & Whisper ASR."""

from __future__ import annotations

import hashlib
import math
import platform
import re
import shutil
import struct
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from pa.schema import Modality, SignalEnvelope

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHISPER_MODEL = REPO_ROOT / "models" / "ggml-small-q5_1.bin"
VISION_SWIFT_SRC = REPO_ROOT / "scripts" / "macos_vision_ocr.swift"
VISION_BIN_CACHE = REPO_ROOT / "models" / "macos_vision_ocr"

WHISPER_INITIAL_PROMPT = (
    "以下是普通话实验室与办公语音：组会、科研楼、201会议室、302会议室、九点半、十点、"
    "3090服务器、共享盘、显存、CUDA、AI Agent实习一面、腾讯会议、顺丰冷链。"
)


@dataclass(slots=True)
class PerceptionResult:
    event_id: str
    modality: str
    evidence_ref: str
    skipped_by_tier1: bool
    skipped_by_tier2: bool
    extracted_text: str
    frame_hash: str
    latency_ms: int
    engine: str


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return f"sha256:{h.hexdigest()[:16]}"


def compute_wav_rms(path: Path) -> float:
    """Fast PCM energy check (VAD pre-gate) to skip dead-silence clips in <1 ms."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            return 1000.0
        raw = wf.readframes(wf.getnframes())
        if not raw:
            return 0.0
        count = len(raw) // 2
        samples = struct.unpack(f"<{count}h", raw[: count * 2])
        sq = sum(s * s for s in samples) / max(1, count)
        return math.sqrt(sq)


def ensure_macos_vision_binary() -> Path | None:
    """Compile macos_vision_ocr.swift once into a native Mach-O binary (~40ms per OCR call)."""
    if platform.system() != "Darwin" or not VISION_SWIFT_SRC.exists():
        return None
    if shutil.which("swiftc") is None:
        return None
    VISION_BIN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    if (
        not VISION_BIN_CACHE.exists()
        or VISION_BIN_CACHE.stat().st_mtime < VISION_SWIFT_SRC.stat().st_mtime
    ):
        subprocess.run(
            ["swiftc", "-O", str(VISION_SWIFT_SRC), "-o", str(VISION_BIN_CACHE)],
            check=True,
            capture_output=True,
            text=True,
        )
    return VISION_BIN_CACHE


def run_ocr(image_path: Path) -> tuple[str, str]:
    """Extract text from screenshot using native Apple Vision on macOS, or RapidOCR/Tesseract on Linux."""
    vision_bin = ensure_macos_vision_binary()
    if vision_bin is not None:
        proc = subprocess.run(
            [str(vision_bin), str(image_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return _clean_ocr_text(proc.stdout), "apple-vision"

    # Cross-platform fallback 1: RapidOCR (if installed on Linux server)
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        ocr = RapidOCR()
        res, _ = ocr(str(image_path))
        text = " | ".join(item[1] for item in (res or []))
        return _clean_ocr_text(text), "rapidocr"
    except ImportError:
        pass

    # Cross-platform fallback 2: Tesseract CLI
    tess = shutil.which("tesseract")
    if tess is not None:
        proc = subprocess.run(
            [tess, str(image_path), "stdout", "-l", "chi_sim+eng"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return _clean_ocr_text(proc.stdout), "tesseract"

    raise RuntimeError(f"No OCR engine available to process {image_path}")


def run_whisper_asr(audio_path: Path, model_path: Path | None = None) -> tuple[str, str]:
    """Transcribe 16kHz WAV audio via whisper.cpp (`whisper-cli`) or `faster-whisper` fallback."""
    rms = compute_wav_rms(audio_path)
    if rms < 35.0:
        return "", "vad-silence-gate"

    w_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    m_path = model_path or DEFAULT_WHISPER_MODEL
    if w_bin is not None and m_path.exists():
        proc = subprocess.run(
            [
                w_bin,
                "-m",
                str(m_path),
                "-f",
                str(audio_path),
                "-l",
                "zh",
                "-nt",
                "-np",
                "--prompt",
                WHISPER_INITIAL_PROMPT,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return _clean_asr_text(proc.stdout), "whisper.cpp"

    try:
        from faster_whisper import WhisperModel  # type: ignore

        wm = WhisperModel("small", device="auto", compute_type="int8")
        segments, _ = wm.transcribe(
            str(audio_path), language="zh", initial_prompt=WHISPER_INITIAL_PROMPT
        )
        text = "".join(seg.text for seg in segments)
        return _clean_asr_text(text), "faster-whisper"
    except ImportError as exc:
        raise RuntimeError(
            f"Neither whisper-cli (with {m_path}) nor faster-whisper is installed."
        ) from exc


def _clean_ocr_text(raw: str) -> str:
    txt = re.sub(r"\s+", " ", raw).strip()
    # Normalize full-width colons in timestamps like 09：30 -> 09:30
    txt = re.sub(r"(\d)\s*[：:]\s*(\d)", r"\1:\2", txt)
    return txt


def _clean_asr_text(raw: str) -> str:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    txt = " ".join(lines)
    txt = re.sub(r"\[[^\]]*\]", "", txt).strip()
    return txt


def _normalize_for_text_diff(text: str) -> str:
    return re.sub(r"[\s|·•,，。!！?？\-—_]+", "", text).lower()


class MultimodalPerceptionPipeline:
    """
    Stateful perception preprocessor implementing Two-Tier Visual Denoising & VAD+Whisper ASR:
    - Tier 1 (Image): Exact pixel SHA-256 match against previous frame of same source -> 0ms skip!
    - Tier 2 (Image): If pixels changed (e.g. mouse cursor moved) -> run OCR; if normalized OCR text
                      equals previous frame's OCR text -> mark unchanged frame_hash so downstream L1 folds it!
    - Audio: RMS VAD silence check -> Whisper ASR transcription + real measured `ready_time_ms`.
    """

    def __init__(self, whisper_model_path: Path | None = None) -> None:
        self.whisper_model_path = whisper_model_path
        self._prev_pixel_sha_by_source: dict[str, str] = {}
        self._prev_norm_ocr_by_source: dict[str, str] = {}
        self._prev_semantic_hash_by_source: dict[str, str] = {}

    def process_envelope(
        self,
        env: SignalEnvelope,
        trace_dir: Path,
        update_ready_time: bool = True,
    ) -> tuple[SignalEnvelope, PerceptionResult]:
        if env.modality == Modality.TEXT or not env.evidence_ref:
            return env, PerceptionResult(
                event_id=env.event_id,
                modality=env.modality.value,
                evidence_ref=env.evidence_ref,
                skipped_by_tier1=False,
                skipped_by_tier2=False,
                extracted_text=env.observed_text,
                frame_hash=env.frame_hash,
                latency_ms=max(0, env.ready_time_ms - env.ingest_time_ms),
                engine="text-passthrough",
            )

        media_path = (trace_dir / env.evidence_ref).resolve()
        if not media_path.exists():
            raise FileNotFoundError(f"Media file not found: {media_path}")

        t0 = time.monotonic_ns()

        if env.modality == Modality.IMAGE:
            pixel_sha = compute_file_sha256(media_path)
            is_in_order = env.event_time_ms >= int(
                self._prev_pixel_sha_by_source.get(f"{env.source}:ts", "0")
            )

            # Tier 1: Exact byte/pixel SHA-256 deduplication (0 OCR cost!)
            if is_in_order and self._prev_pixel_sha_by_source.get(env.source) == pixel_sha:
                sem_hash = self._prev_semantic_hash_by_source[env.source]
                elapsed_ms = max(1, int((time.monotonic_ns() - t0) / 1_000_000))
                new_env = SignalEnvelope.from_dict(
                    {
                        **env.to_dict(),
                        "observed_text": "",
                        "frame_hash": sem_hash,
                        "ready_time_ms": (env.ingest_time_ms + elapsed_ms)
                        if update_ready_time
                        else env.ready_time_ms,
                    }
                )
                return new_env, PerceptionResult(
                    event_id=env.event_id,
                    modality="image",
                    evidence_ref=env.evidence_ref,
                    skipped_by_tier1=True,
                    skipped_by_tier2=False,
                    extracted_text="[Tier-1 像素未变，跳过 OCR]",
                    frame_hash=sem_hash,
                    latency_ms=elapsed_ms,
                    engine="sha256-skip",
                )

            # Pixels changed -> Run real OCR
            ocr_text, engine_name = run_ocr(media_path)
            norm_text = _normalize_for_text_diff(ocr_text)
            sem_hash = f"ocrsha:{hashlib.sha256(norm_text.encode('utf-8')).hexdigest()[:16]}"
            elapsed_ms = max(1, int((time.monotonic_ns() - t0) / 1_000_000))

            # Tier 2: Pixels changed (e.g. cursor moved), but OCR semantic text did NOT change!
            skipped_t2 = (
                is_in_order and self._prev_norm_ocr_by_source.get(env.source) == norm_text
            )
            if is_in_order:
                self._prev_pixel_sha_by_source[env.source] = pixel_sha
                self._prev_pixel_sha_by_source[f"{env.source}:ts"] = str(env.event_time_ms)
                self._prev_norm_ocr_by_source[env.source] = norm_text
                self._prev_semantic_hash_by_source[env.source] = sem_hash

            new_env = SignalEnvelope.from_dict(
                {
                    **env.to_dict(),
                    "observed_text": ocr_text,
                    "frame_hash": sem_hash,
                    "ready_time_ms": (env.ingest_time_ms + elapsed_ms)
                    if update_ready_time
                    else env.ready_time_ms,
                }
            )
            return new_env, PerceptionResult(
                event_id=env.event_id,
                modality="image",
                evidence_ref=env.evidence_ref,
                skipped_by_tier1=False,
                skipped_by_tier2=skipped_t2,
                extracted_text=ocr_text,
                frame_hash=sem_hash,
                latency_ms=elapsed_ms,
                engine=engine_name,
            )

        if env.modality == Modality.AUDIO:
            asr_text, engine_name = run_whisper_asr(media_path, self.whisper_model_path)
            elapsed_ms = max(1, int((time.monotonic_ns() - t0) / 1_000_000))
            new_env = SignalEnvelope.from_dict(
                {
                    **env.to_dict(),
                    "observed_text": asr_text,
                    "ready_time_ms": (env.ingest_time_ms + elapsed_ms)
                    if update_ready_time
                    else env.ready_time_ms,
                }
            )
            return new_env, PerceptionResult(
                event_id=env.event_id,
                modality="audio",
                evidence_ref=env.evidence_ref,
                skipped_by_tier1=False,
                skipped_by_tier2=False,
                extracted_text=asr_text,
                frame_hash="",
                latency_ms=elapsed_ms,
                engine=engine_name,
            )

        return env, PerceptionResult(
            event_id=env.event_id,
            modality=env.modality.value,
            evidence_ref=env.evidence_ref,
            skipped_by_tier1=False,
            skipped_by_tier2=False,
            extracted_text=env.observed_text,
            frame_hash=env.frame_hash,
            latency_ms=0,
            engine="passthrough",
        )
