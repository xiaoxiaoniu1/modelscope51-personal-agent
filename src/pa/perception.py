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
import os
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
    asr_rechecked: bool = False
    media_sha256: str = ""
    raw_text: str = ""


def compute_file_sha256(path: Path, *, full: bool = False) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest if full else f"sha256:{digest[:16]}"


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
    # A shared, read-only model cache can only supply a prebuilt helper.
    if not os.access(VISION_BIN_CACHE.parent, os.W_OK):
        return VISION_BIN_CACHE if VISION_BIN_CACHE.is_file() else None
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
            [tess, str(image_path), "stdout", "-l", "chi_sim+eng", "tsv"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            text, min_conf = _tesseract_result(proc.stdout)
            return text, "tesseract", min_conf, False

    raise RuntimeError(f"No OCR engine available to process {image_path}")


def _tesseract_result(output: str) -> tuple[str, float]:
    if not output.startswith("level\t"):
        return _clean_ocr_text(output), 0.85
    words, scores = [], []
    for line in output.splitlines()[1:]:
        fields = line.split("\t", 11)
        if len(fields) == 12 and fields[0] == "5" and fields[11].strip():
            words.append(fields[11])
            if re.search(r"[0-9A-Za-z\u4e00-\u9fff]", fields[11]):
                scores.append(float(fields[10]) / 100)
    return _clean_ocr_text(" ".join(words)), round(min(scores, default=0.0), 3)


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
    text, engine, *_ = run_whisper_asr_detailed(audio_path, model_path, initial_prompt)
    return text, engine


def _whisper_cpp_pass(args: list[str], options: list[str]) -> tuple[str, list[float]]:
    with tempfile.TemporaryDirectory() as directory:
        prefix = str(Path(directory) / "transcript")
        proc = subprocess.run([*args, "-ojf", "-of", prefix, *options],
                              check=True, capture_output=True, text=True)
        try:
            segments = json.loads(Path(prefix + ".json").read_text(encoding="utf-8"))["transcription"]
            probs = [float(token["p"]) for segment in segments for token in segment.get("tokens", [])
                     if "p" in token and not token.get("text", "").strip().startswith("[")]
            if probs:
                text = "".join(segment.get("text", "") for segment in segments) or proc.stdout
                return _clean_asr_text(text), probs
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return _clean_asr_text(proc.stdout), []


ASRResult = tuple[str, str, float, float, bool]
ASRWithRaw = tuple[str, str, float, float, bool, str]
AudioCache = dict[tuple[str, str, float], ASRWithRaw]


def _run_whisper_cpp(audio_path: Path, model: Path, binary: str, initial_prompt: str,
                     low_conf_threshold: float = 0.30, *, cpu: bool = False) -> ASRWithRaw:
    args = [binary, "-m", str(model), "-f", str(audio_path), "-l", "zh", "-nt", "-np"]
    if cpu:
        args.append("-ng")
    engine = "whisper.cpp-cpu" if cpu else "whisper.cpp"
    prompt = initial_prompt.strip()
    text, probs = _whisper_cpp_pass(args, ["--prompt", prompt] if prompt else [])
    raw_text = text
    if not probs:
        return text, engine, 1.0, 1.0, False, raw_text
    mean_conf, min_conf = sum(probs) / len(probs), min(probs)
    if min_conf < low_conf_threshold:
        with wave.open(str(audio_path), "rb") as wav:
            duration_s = wav.getnframes() / wav.getframerate()
        if 0.3 <= duration_s < 6.0:
            ac = max(128, ((int(duration_s * 50) + 64 + 31) // 32) * 32)
            options = ["--audio-ctx", str(ac), "-mc", "0", "-bs", "5", "-bo", "5"]
            try:
                retry, scores = _whisper_cpp_pass(args, options)
            except subprocess.CalledProcessError:
                # The first pass is usable. Do not start another pair of CPU attempts.
                return text, engine, mean_conf, min_conf, True, raw_text
            if scores and (mean := sum(scores) / len(scores)) > mean_conf:
                text, mean_conf, min_conf = retry, mean, min(scores)
            return text, engine, mean_conf, min_conf, True, raw_text
    return text, engine, mean_conf, min_conf, False, raw_text


def run_whisper_asr_detailed(
    audio_path: Path, model_path: Path | None = None, initial_prompt: str = "", low_conf_threshold: float = 0.30,
    *, include_raw: bool = False, cpu: bool = False,
) -> ASRResult | ASRWithRaw:
    """Preserve the five-value API unless the caller requests the first pass."""
    if compute_wav_rms(audio_path) < 35.0:
        result = ("", "vad-silence-gate", 1.0, 1.0, False, "")
        return result if include_raw else result[:5]

    w_bin = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    m_path = model_path or DEFAULT_WHISPER_MODEL
    if cpu or (w_bin is not None and m_path.exists()):
        result = _run_whisper_cpp(audio_path, m_path, w_bin or "whisper-cpp", initial_prompt,
                                  low_conf_threshold, cpu=cpu)
        return result if include_raw else result[:5]

    try:
        from faster_whisper import WhisperModel  # type: ignore

        wm = WhisperModel("small", device="auto", compute_type="int8")
        segments, _ = wm.transcribe(
            str(audio_path), language="zh", initial_prompt=initial_prompt.strip() or None
        )
        text = _clean_asr_text("".join(seg.text for seg in segments))
        result = (text, "faster-whisper", 1.0, 1.0, False, text)
        return result if include_raw else result[:5]
    except ImportError as exc:
        raise RuntimeError(
            f"Neither whisper-cli (with {m_path}) nor faster-whisper is installed."
        ) from exc


def _clean_ocr_text(raw: str) -> str:
    txt = re.sub(r"\s+", " ", raw).strip()
    txt = re.sub(r"(\d)\s*[：:]\s*(\d)", r"\1:\2", txt)
    return txt


_TRAD = (
    "佈併來係個們側備傳傷僅價億優兒內兩別刪則剛劃劇劉動務匯區協卻參吳員問喚單嘗國圖團堅報場墻"
    "壓壞夠夾孫學室實審寫將專尋對導層師帳帶幣幫廠廢廣廳張強彈後從復態慮懇應懷戀戰換擇擔據擴攜"
    "敗數斷於時暫曆曉書會東條棟楊業樂樓標樣橋機檔檢檯櫃權歡歲歷歸淚減準滿漢潛為無煩熱燈燒營狀"
    "獲環產當療發盡眾睜碩確碼禮稅稱節簡簽約紅級終組結絡給統綁經綜綠維網緊線緣緩練縣縮總織繞繫"
    "繳繼續羅義習聯聲職聽腦臨臺與舉舊華萬葉藥處虛號術裏裝裡見規視覺觀訂計訊討訓記訪設許診詢試"
    "話該詳認語誠誤說課調談請論諮諾講謝證識議護讀變讓負貨責買費貼資賊購賽趕趙趨車較載輕輛輸轉"
    "辦這連週進遊運過達違遞遠適遲遷選還邊醫鈴銀銷錄錢錯鍵鎖鐘鐵長門閃開間閱關陳陽隊階際隨險隱"
    "雜離難雲電響頁頂項順須預頓領頭頻顆題額願類顧顯風飛飯養餘館馬驗體髮鮮麥麵麼黃點黨齊齡龍況盤嗎"
)
_SIMP = (
    "布并来系个们侧备传伤仅价亿优儿内两别删则刚划剧刘动务汇区协却参吴员问唤单尝国图团坚报场墙"
    "压坏够夹孙学室实审写将专寻对导层师帐带币帮厂废广厅张强弹后从复态虑恳应怀恋战换择担据扩携"
    "败数断于时暂历晓书会东条栋杨业乐楼标样桥机档检台柜权欢岁历归泪减准满汉潜为无烦热灯烧营状"
    "获环产当疗发尽众睁硕确码礼税称节简签约红级终组结络给统绑经综绿维网紧线缘缓练县缩总织绕系"
    "缴继续罗义习联声职听脑临台与举旧华万叶药处虚号术里装里见规视觉观订计讯讨训记访设许诊询试"
    "话该详认语诚误说课调谈请论咨诺讲谢证识议护读变让负货责买费贴资贼购赛赶赵趋车较载轻辆输转"
    "办这连周进游运过达违递远适迟迁选还边医铃银销录钱错键锁钟铁长门闪开间阅关陈阳队阶际随险隐"
    "杂离难云电响页顶项顺须预顿领头频颗题额愿类顾显风飞饭养余馆马验体发鲜麦面么黄点党齐龄龙况盘吗"
)
assert len(_TRAD) == len(_SIMP)
_TRAD_TO_SIMP = str.maketrans(_TRAD, _SIMP)


def _clean_asr_text(raw: str) -> str:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    txt = " ".join(lines)
    txt = re.sub(r"\[[^\]]*\]", "", txt).strip()
    txt = txt.translate(_TRAD_TO_SIMP)
    txt = re.sub(r"(?<![A-Za-z0-9])([A-Za-z])-(\d{1,3})(?![A-Za-z0-9])", r"\1\2", txt)
    return txt


def _normalize_for_text_diff(text: str) -> str:
    return re.sub(r"[\s|·•,，。!！?？\-—_]+", "", text).lower()


class MultimodalPerceptionPipeline:
    """Stateful perception preprocessor with Two-Tier Visual Denoising, Coarse-to-Fine ROI Recheck & Whisper ASR."""

    def __init__(
        self, whisper_model_path: Path | None = None, confidence_threshold: float = 0.82,
        whisper_prompt: str = "", asr_recheck_threshold: float = 0.30,
        *, audio_cache: AudioCache | None = None,
    ) -> None:
        self.whisper_model_path = whisper_model_path
        self.whisper_prompt = whisper_prompt
        self.asr_recheck_threshold = asr_recheck_threshold
        self._audio_cache = audio_cache if audio_cache is not None else {}
        self.confidence_threshold = confidence_threshold
        self._prev_pixel_sha_by_source: dict[str, str] = {}
        self._prev_norm_ocr_by_source: dict[str, str] = {}
        self._prev_semantic_hash_by_source: dict[str, str] = {}
        self._prev_ocr_confidence: dict[str, float] = {}

    def _transcribe(self, path: Path, media_sha256: str, *, cpu: bool = False) -> ASRWithRaw:
        key = media_sha256, self.whisper_prompt, self.asr_recheck_threshold
        if key not in self._audio_cache:
            result = run_whisper_asr_detailed(
                path, self.whisper_model_path, self.whisper_prompt, self.asr_recheck_threshold,
                include_raw=True, cpu=cpu,
            )
            self._audio_cache[key] = result if len(result) == 6 else (*result, result[0])
        return self._audio_cache[key]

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
            pixel_sha = compute_file_sha256(media_path, full=True)
            is_in_order = env.event_time_ms >= int(
                self._prev_pixel_sha_by_source.get(f"{env.source}:ts", "0")
            )

            if is_in_order and self._prev_pixel_sha_by_source.get(env.source) == pixel_sha:
                sem_hash = self._prev_semantic_hash_by_source[env.source]
                min_conf = self._prev_ocr_confidence[env.source]
                elapsed_ms = max(1, int((time.monotonic_ns() - t0) / 1_000_000))
                new_env = SignalEnvelope.from_dict(
                    {
                        **env.to_dict(),
                        "observed_text": "",
                        "frame_hash": sem_hash,
                        "metadata": {**env.metadata, "confidence": min_conf, "ocr_min_confidence": min_conf,
                                     "media_sha256": pixel_sha},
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
                    min_confidence=min_conf,
                    media_sha256=pixel_sha,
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
                self._prev_ocr_confidence[env.source] = min_conf

            meta = dict(env.metadata)
            meta["media_sha256"] = pixel_sha
            meta["ocr_min_confidence"] = min_conf
            meta["confidence"] = min_conf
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
                media_sha256=pixel_sha,
            )

        if env.modality == Modality.AUDIO:
            digest = compute_file_sha256(media_path, full=True)
            asr_text, engine_name, mean_conf, min_conf, rechecked, raw_text = self._transcribe(media_path, digest)
            elapsed_ms = max(1, int((time.monotonic_ns() - t0) / 1_000_000))
            new_env = SignalEnvelope.from_dict(
                {
                    **env.to_dict(),
                    "observed_text": asr_text,
                    "metadata": {**env.metadata, "confidence": round(mean_conf, 3),
                                 "media_sha256": digest, "asr_raw_text": raw_text,
                                 "asr_min_confidence": round(min_conf, 3), "asr_rechecked": rechecked},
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
                min_confidence=round(min_conf, 3),
                asr_rechecked=rechecked,
                media_sha256=digest,
                raw_text=raw_text,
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
