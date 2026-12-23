"""
Coarse-to-Fine Multimodal Perception Pipeline (Upgrade 3a):
- Tier 1 (Image): Exact pixel SHA-256 skip in ~1ms
- Tier 2 (Image): OCR semantic text-diff skip when only non-text pixels (e.g. cursor) changed
- Tier 3 (Fine ROI Grounding): Inspects line-level OCR confidence & bounding boxes; automatically crops,
  2.2x super-resolves, autocontrasts, and sharpens low-confidence ROIs (< confidence_threshold) for re-verification!
- Audio: RMS VAD silence gate + Whisper ASR transcription
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import shutil
import struct
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from pa.schema import Modality, SignalEnvelope

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHISPER_MODEL = REPO_ROOT / "models" / "ggml-small-q5_1.bin"
VISION_SWIFT_SRC = REPO_ROOT / "scripts" / "macos_vision_ocr.swift"
VISION_BIN_CACHE = REPO_ROOT / "models" / "macos_vision_ocr"

WHISPER_INITIAL_PROMPT = ""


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
    min_confidence: float = 1.0
    fine_roi_rechecked: bool = False


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return f"sha256:{h.hexdigest()[:16]}"


def compute_wav_rms(path: Path) -> float:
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


def run_ocr_detailed(image_path: Path, confidence_threshold: float = 0.82) -> tuple[str, str, float, bool]:
    """
    Run OCR returning (cleaned_text, engine_name, min_confidence, fine_roi_rechecked).
    When line-level confidence falls below `confidence_threshold`, automatically triggers
    Coarse-to-Fine 2.2x ROI crop + contrast/sharpen enhancement and re-verifies that region!
    """
    vision_bin = ensure_macos_vision_binary()
    if vision_bin is not None:
        proc = subprocess.run(
            [str(vision_bin), str(image_path), "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        items = json.loads(proc.stdout.strip() or "[]")
        if not items:
            return "", "apple-vision", 1.0, False

        lines: list[str] = []
        min_conf = 1.0
        rechecked = False
        img_obj: Image.Image | None = None

        for item in items:
            txt = str(item.get("text", "")).strip()
            conf = float(item.get("confidence", 1.0))
            bbox = item.get("bbox") or [0.0, 0.0, 1.0, 1.0]
            has_alnum_cjk = bool(re.search(r"[0-9A-Za-z\u4e00-\u9fff]", txt))
            if has_alnum_cjk:
                min_conf = min(min_conf, conf)

            # Coarse-to-Fine ROI re-verification on low-confidence text regions containing real text/digits!
            if has_alnum_cjk and conf < confidence_threshold and len(txt) >= 2:
                if img_obj is None:
                    img_obj = Image.open(image_path).convert("RGB")
                refined = _fine_recheck_vision_roi(vision_bin, img_obj, bbox)
                if refined:
                    txt = refined
                    rechecked = True
            if txt:
                lines.append(txt)

        return _clean_ocr_text(" | ".join(lines)), "apple-vision", round(min_conf, 3), rechecked

    # Cross-platform fallback 1: RapidOCR
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        ocr = RapidOCR()
        res, _ = ocr(str(image_path))
        items_r = res or []
        confs = [float(item[2]) for item in items_r] if items_r else [1.0]
        text = " | ".join(str(item[1]) for item in items_r)
        return _clean_ocr_text(text), "rapidocr", round(min(confs), 3), False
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
            return _clean_ocr_text(proc.stdout), "tesseract", 0.85, False

    raise RuntimeError(f"No OCR engine available to process {image_path}")


def _fine_recheck_vision_roi(
    vision_bin: Path,
    img: Image.Image,
    norm_bbox: list[float],
) -> str:
    """Crop Vision bounding box (bottom-left origin), pad 12px, upscale 2.2x + autocontrast + sharpen, and re-OCR."""
    w, h = img.size
    bx, by, bw, bh = [float(v) for v in norm_bbox]
    # Apple Vision normalized bbox has origin at bottom-left
    left = max(0, int(bx * w) - 12)
    right = min(w, int((bx + bw) * w) + 12)
    top = max(0, int((1.0 - (by + bh)) * h) - 10)
    bottom = min(h, int((1.0 - by) * h) + 10)
    if right - left < 8 or bottom - top < 8:
        return ""

    crop = img.crop((left, top, right, bottom))
    upscaled = crop.resize((int(crop.width * 2.2), int(crop.height * 2.2)), Image.Resampling.LANCZOS)
    enhanced = ImageOps.autocontrast(upscaled, cutoff=1).filter(ImageFilter.SHARPEN)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tf:
        enhanced.save(tf.name, format="PNG")
        proc = subprocess.run(
            [str(vision_bin), tf.name],
            check=False,
            capture_output=True,
            text=True,
        )
        return _clean_ocr_text(proc.stdout) if proc.returncode == 0 else ""


def run_ocr(image_path: Path) -> tuple[str, str]:
    txt, eng, _, _ = run_ocr_detailed(image_path)
    return txt, eng


def run_whisper_asr(
    audio_path: Path, model_path: Path | None = None, initial_prompt: str = ""
) -> tuple[str, str]:
    rms = compute_wav_rms(audio_path)
    if rms < 35.0:
        return "", "vad-silence-gate"

    w_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    m_path = model_path or DEFAULT_WHISPER_MODEL
    if w_bin is not None and m_path.exists():
        args = [w_bin, "-m", str(m_path), "-f", str(audio_path), "-l", "zh", "-nt", "-np"]
        if initial_prompt.strip():
            args.extend(["--prompt", initial_prompt.strip()])
        proc = subprocess.run(args, check=True, capture_output=True, text=True)
        return _clean_asr_text(proc.stdout), "whisper.cpp"

    try:
        from faster_whisper import WhisperModel  # type: ignore

        wm = WhisperModel("small", device="auto", compute_type="int8")
        segments, _ = wm.transcribe(
            str(audio_path), language="zh", initial_prompt=initial_prompt.strip() or None
        )
        text = "".join(seg.text for seg in segments)
        return _clean_asr_text(text), "faster-whisper"
    except ImportError as exc:
        raise RuntimeError(
            f"Neither whisper-cli (with {m_path}) nor faster-whisper is installed."
        ) from exc


def _clean_ocr_text(raw: str) -> str:
    txt = re.sub(r"\s+", " ", raw).strip()
    txt = re.sub(r"(\d)\s*[：:]\s*(\d)", r"\1:\2", txt)
    return txt


_TRAD_TO_SIMP = str.maketrans(
    "點實習組會議廢復機變號車檢醫診師試麥鐘場備剛請為門開關電腦報錯務時間處線鐵廳樓課學術進發過還後裏裡東棟櫃臺體統網際",
    "点实习组会议废复机变号车检医诊师试麦钟场备刚请为门开关电脑报错务时间处线铁厅楼课学术进发过还后里里东栋柜台体统网际",
)


def _clean_asr_text(raw: str) -> str:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    txt = " ".join(lines)
    txt = re.sub(r"\[[^\]]*\]", "", txt).strip()
    txt = txt.translate(_TRAD_TO_SIMP)
    txt = re.sub(r"\b([A-Za-z])-(\d{1,3})\b", r"\1\2", txt)
    return txt


def _normalize_for_text_diff(text: str) -> str:
    return re.sub(r"[\s|·•,，。!！?？\-—_]+", "", text).lower()


class MultimodalPerceptionPipeline:
    """Stateful perception preprocessor with Two-Tier Visual Denoising, Coarse-to-Fine ROI Recheck & Whisper ASR."""

    def __init__(
        self, whisper_model_path: Path | None = None, confidence_threshold: float = 0.82,
        whisper_prompt: str = "",
    ) -> None:
        self.whisper_model_path = whisper_model_path
        self.whisper_prompt = whisper_prompt
        self.confidence_threshold = confidence_threshold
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

            ocr_text, engine_name, min_conf, roi_rechecked = run_ocr_detailed(
                media_path, confidence_threshold=self.confidence_threshold
            )
            norm_text = _normalize_for_text_diff(ocr_text)
            sem_hash = f"ocrsha:{hashlib.sha256(norm_text.encode('utf-8')).hexdigest()[:16]}"
            elapsed_ms = max(1, int((time.monotonic_ns() - t0) / 1_000_000))

            skipped_t2 = is_in_order and self._prev_norm_ocr_by_source.get(env.source) == norm_text
            if is_in_order:
                self._prev_pixel_sha_by_source[env.source] = pixel_sha
                self._prev_pixel_sha_by_source[f"{env.source}:ts"] = str(env.event_time_ms)
                self._prev_norm_ocr_by_source[env.source] = norm_text
                self._prev_semantic_hash_by_source[env.source] = sem_hash

            meta = dict(env.metadata)
            meta["ocr_min_confidence"] = min_conf
            meta["fine_roi_rechecked"] = roi_rechecked
            new_env = SignalEnvelope.from_dict(
                {
                    **env.to_dict(),
                    "observed_text": ocr_text,
                    "frame_hash": sem_hash,
                    "metadata": meta,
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
                min_confidence=min_conf,
                fine_roi_rechecked=roi_rechecked,
            )

        if env.modality == Modality.AUDIO:
            asr_text, engine_name = run_whisper_asr(media_path, self.whisper_model_path, self.whisper_prompt)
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
