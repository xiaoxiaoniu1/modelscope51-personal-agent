"""Offline, prompt-driven simulation of an interruptible generation backend."""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING

from pa.reducer import (
    _ALERT_RE, _ASSIGN_RE, _URGENT_RE, clean_title, extract_location, is_low_value_ack,
    match_tracked_matter, select_effective_time, strip_ui,
)
from pa.schema import BackendCapabilities, UsageRecord

if TYPE_CHECKING:
    from pa.model import GenerationRequest, GenerationResult


_FAILURE = r"失败|故障|异常|报错|告警|报警|泄漏|超标|离线|超时|退出|\bfail(?:ed)?\b|error|exited|out of memory"
_SUCCESS = r"成功|通过|恢复正常|已解决|正常运行|passed|succeeded"
_CHANGE = rf"取消|作废|重开|重新安排|恢复|改回|调整|变更|延误|{_ASSIGN_RE.pattern}"
_URGENT = re.compile(rf"{_FAILURE}|{_CHANGE}|{_ALERT_RE.pattern}|{_URGENT_RE.pattern}|截止|取件|请于|请在", re.I)
_LOCATION = re.compile(
    r"(?:登机口|检票口|站台|诊室|窗口|候诊区|取件柜|自提柜|会议室|地点|位置)"
    r"\s*(?:由|从|已)?\s*(?:调整|变更|更改|恢复|改|还是)?[到至为回：: ]*([A-Za-z0-9-]+)"
    r"|([A-Za-z]?\d+[A-Za-z]?)\s*(?:号(?:站台|诊室|窗口|会议室|检票口|登机口)|诊室|会议室)"
    r"|(?:改[到至为回]|调整[至为]|恢复[至为]|还是|请到)\s*([A-Za-z]+\d+[A-Za-z]?)(?!\d)"
)


def _policy(text: str) -> dict:
    duration = re.search(r"(\d+|半|一|两|二|三)\s*(小时|分钟)", text)
    ttl = 60
    if duration:
        number, unit = duration.groups()
        amount = int(number) if number.isdigit() else {"半": .5, "一": 1, "两": 2, "二": 2, "三": 3}[number]
        ttl = int(amount * (60 if unit == "小时" else 1))
    focus = re.split(r"[；。]|[，,]\s*(?:其他|其余|剩下|不|忽略)|其他消息", text)[0]
    focus = re.split(r"(?:提醒|通知|关注|打断)(?:我)?", focus, maxsplit=1)
    focus = focus[-1].strip() or focus[0].removesuffix("才")
    polarity = "any"
    if re.search(_FAILURE, focus, re.I):
        polarity = "failure"
    elif re.search(_SUCCESS, focus, re.I):
        polarity = "success"
    focus = re.sub(rf"{_FAILURE}|{_SUCCESS}|变动|更新|消息|发生|出现|的时候|时才|用户指令", " ", focus, flags=re.I)
    topics = re.split(r"[\s、,，：:]+|以及|和|或", focus)
    return {
        "ttl_minutes": ttl,
        "default_route": "ignore" if "忽略" in text else "silent_record" if "静默" in text else "digest",
        "notify_topics": list(dict.fromkeys(t for t in topics if t and t not in ("时", "的")))[:6],
        "condition_polarity": polarity,
        "allow_critical_override": not re.search(r"只|仅", text),
    }


def _facts(line: str) -> str:
    line = re.sub(r"^\s*[-*]?\s*(?:\[[^]]*\]\s*)?", "", line)
    return strip_ui(re.split(r"\s*(?:\|\s*证据[:：]|\((?:ref|status|evidence)=)", line)[0])


def _identity(text: str, known: dict[str, str]) -> tuple[str, str]:
    text = strip_ui(text)
    matched = match_tracked_matter(text, ((key, title, "") for title, key in known.items()), "")
    if matched and not matched[2]:
        return matched[0], matched[1]
    pr = re.search(r"(?:PR|Pull Request)\s*#?\s*(\d+)", text, re.I)
    if pr:
        return f"ci:pr-{pr[1]}", pr[0]
    code = re.search(r"(订单号?|运单|预约号)\s*[:：#]?\s*([a-z0-9-]*\d[a-z0-9-]*)", text, re.I)
    if code:
        kind = "appointment" if code[1] == "预约号" else "order"
        return kind + ":" + code[2].lower(), code[0]
    code = re.search(r"[A-Za-z]{1,3}\d{2,}", text)
    if code and re.search(r"航班|登机|列车|高铁|车次|检票|站台", text):
        kind = "flight" if re.search(r"航班|登机", text) else "train"
        return kind + ":" + code[0].lower(), code[0]
    title = re.split(rf"{_CHANGE}|{_FAILURE}|{_SUCCESS}|\d{{1,2}}[:：]|[，。|：:]", text, maxsplit=1)[0]
    title = clean_title(title.strip().removesuffix("已"))[:16] or text[:16]
    return "topic:" + title.lower().encode().hex(), title


def _question_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    for word in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.update(word[i:i+2] for i in range(len(word) - 1))
    return tokens


def _notification(fact: str, title: str, scheduled: str, location: str) -> str:
    if len(fact) <= 35:
        return fact
    # Condense verbose logs and OCR into evidence present in this observation.
    cues = re.findall(rf"{_FAILURE}|{_SUCCESS}|{_CHANGE}", fact, re.I)
    if cues or scheduled or location:
        return " ".join(dict.fromkeys(filter(None, [title, *cues, scheduled, location])))
    return fact[:35]


def _semantic(text: str) -> dict:
    context, header, signals = text.rpartition("【新到达信号")
    if header:
        signals = re.sub(r"^[^】\n]*】[:：]?", "", signals)
    known = {title.strip(): key for key, title in re.findall(r"key=(\S+).*?title=([^|\n]+)", context)}
    operations = []
    for line in signals.splitlines():
        if not line.strip():
            continue
        source = re.search(r"(?:id=|\[)(ev#\d+)", line)
        fact = _facts(line)
        if is_low_value_ack(fact):
            continue
        key, title = _identity(fact, known)
        known[title] = key
        op = "upsert"
        for cue in re.finditer(r"取消|不开了|重开|重新开放|重新安排|恢复预约|恢复举办|恢复开会|改回|恢复为|还是|作废", fact):
            if cue[0] in ("取消", "不开了"):
                op = "cancel"
            elif cue[0] in ("改回", "恢复为", "还是", "作废"):
                op = "revert"
            else:
                op = "reopen"
        locations = [m[m.lastindex] for m in _LOCATION.finditer(fact)]
        location = locations[-1] if locations else extract_location(fact) or ""
        if location and ("登机口" in fact or key.startswith("flight:")):
            location = "登机口" + location
        scheduled = select_effective_time(fact) or ""
        operations.append({
            "op": op, "matter_key": key, "title": title,
            "scheduled_time": scheduled,
            "location": location, "urgency": "critical" if _URGENT.search(fact) else "normal",
            "notify_text": _notification(fact, title, scheduled, location),
            "source_event_ids": [source[1]] if source else [],
        })
    return {"operations": operations}


class MockLowConcurrencyBackend:
    """Simulate time and token use from the actual input and generated text."""

    def __init__(
        self,
        model_id: str = "mock-qwen3-4b-q4",
        speedup: float = 10.0,
        prefill_tok_per_s: float = 1000 / 0.45,  # OnlineLatencyEstimator's default ms/token
        decode_tok_per_s: float = 55.0,
        base_overhead_ms: float = 35.0,
    ) -> None:
        self.model_id = model_id
        self.speedup = max(0.1, speedup)
        self.prefill_tok_per_s = prefill_tok_per_s
        self.decode_tok_per_s = decode_tok_per_s
        self.base_overhead_ms = base_overhead_ms
        self.capabilities = BackendCapabilities(
            supports_continue_final_message=True, supports_prefix_cache_stats=True, supports_guided_json=True
        )

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
        abort_event: asyncio.Event | None = None,
        assistant_prefix: str = "",
        attempt: int = 1,
    ) -> GenerationResult:
        # Defer the compatibility import so pa.mock_backend can be imported first.
        from pa.model import GenerationResult, PreemptedStreamInterrupt, estimate_tokens

        started = now_ms_fn()
        prompt_tokens = estimate_tokens(req.system_prompt) + estimate_tokens(req.user_prompt) + 8
        prefix_tokens = estimate_tokens(assistant_prefix) if assistant_prefix else 0
        prompt_tokens += prefix_tokens
        cached = prompt_tokens - 4 if assistant_prefix else 0
        reply = self._synthesize_response(req).removeprefix(assistant_prefix)
        target = max(1, min(req.max_tokens - prefix_tokens, estimate_tokens(reply)))
        prefill = self.base_overhead_ms * (0.35 if cached else 1) / 1000
        prefill += (prompt_tokens - cached) / self.prefill_tok_per_s

        async def interrupted(seconds: float) -> bool:
            delay = seconds / self.speedup
            if abort_event is None:
                await asyncio.sleep(delay)
                return False
            try:
                await asyncio.wait_for(abort_event.wait(), delay)
            except TimeoutError:
                return abort_event.is_set()
            return True

        generated = 0
        first = None
        aborted = await interrupted(prefill)
        if not aborted:
            first = now_ms_fn()
            generated = 1
            while generated < target:
                step = min(6, target - generated)
                if await interrupted(step / self.decode_tok_per_s):
                    aborted = True
                    break
                generated += step
        requested = now_ms_fn() if aborted else None
        done = now_ms_fn()
        usage = UsageRecord(
            trace_id=req.trace_id, request_id=req.request_id, attempt=attempt, purpose=req.purpose,
            lane=req.lane, model_id=self.model_id, prompt_tokens=prompt_tokens,
            completion_tokens=generated, cached_tokens=cached, usage_source="mock_simulated",
            submitted_ms=submitted_ms, first_token_ms=first if first is not None else done,
            first_meaningful_token_ms=first, done_ms=done, exec_started_ms=started,
            abort_requested_ms=requested, stream_closed_ms=done if aborted else None,
            status="preempted" if aborted else "resumed_ok" if assistant_prefix else "ok",
        )
        # Same weights as estimate_tokens, without its four-token accounting floor.
        budget = generated * 18
        for i, char in enumerate(reply):
            budget -= 18 if "一" <= char <= "鿿" else 5
            if budget < 0:
                reply = reply[:i]
                break
        if aborted:
            raise PreemptedStreamInterrupt(assistant_prefix + reply, usage)
        return GenerationResult(assistant_prefix + reply, usage)

    @staticmethod
    def _synthesize_response(req: GenerationRequest) -> str:
        text = req.user_prompt
        if req.purpose in ("policy_compile", "policy_parse"):
            return json.dumps(_policy(text), ensure_ascii=False, separators=(",", ":"))
        if req.purpose == "semantic_extract":
            return json.dumps(_semantic(text), ensure_ascii=False, separators=(",", ":"))

        items = [_facts(line) for line in text.splitlines() if line.strip().startswith("- ")]
        if req.purpose == "chat_qa":
            question = re.split(r"用户提问[:：]", text)[-1]
            tokens = [_question_tokens(item) for item in items]
            relevant = []
            for clause in re.split(r"[，,；;？?。]", question):
                query = _question_tokens(clause)
                scores = [len(query & terms) for terms in tokens]
                best = max(scores, default=0)
                if best:
                    winners = [item for item, score in zip(items, scores) if score == best]
                    if not any(item in relevant for item in winners):
                        relevant.extend(winners)
            return "；".join(relevant) or "暂无可确认的事项。"
        if req.purpose in ("digest", "long_digest"):
            return "【稍后汇总】" + "；".join(items or [text])
        if req.purpose == "signal_matter":
            return _facts(re.split(r"新状态[:：]", text)[-1])
        if req.purpose == "signal_direct":
            items = [re.split(r"\n证据[:：]", re.split(r"内容[:：]", text)[-1])[0].strip()]
        if req.purpose in ("signal_direct", "signal_batch"):
            facts = [item for item in items if not is_low_value_ack(item)]
            if not facts:
                return '{"action":"ignore"}'
            important = [item for item in facts if _URGENT.search(item) or select_effective_time(item)]
            return "；".join(important) or '{"action":"digest"}'
        return text
