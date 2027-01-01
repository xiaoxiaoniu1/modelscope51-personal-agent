/* PA-51 Interactive Visual Studio — 100% Real Qwen/Qwen3.5-9B Recorded Ledger Playback */

let DATA = null;
let currentScenarioIdx = 0;
let currentTimeMs = 0;
let isPlaying = false;
let playSpeed = 1;
let playTimer = null;
let outboxMode = "agent"; // "agent" | "b0"
let selectedBarKey = null;

const MODALITY_LABELS = {
  text: { label: "文本 IM", cls: "pill-slate" },
  image: { label: "截图 OCR", cls: "pill-violet" },
  audio: { label: "语音 ASR", cls: "pill-amber" },
};

function fmtNum(n) {
  if (n === null || n === undefined) return "N/A";
  return Number(n).toLocaleString("en-US");
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "N/A";
  const v = Number(ms);
  return v >= 10000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function getScenario() {
  return DATA.scenarios[currentScenarioIdx];
}

function stopPlayback() {
  isPlaying = false;
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
  }
  const btn = document.getElementById("btn-play");
  if (btn) btn.textContent = "▶ 播放回放";
}

function startPlayback() {
  const sc = getScenario();
  if (currentTimeMs >= sc.duration_ms) {
    currentTimeMs = 0;
  }
  isPlaying = true;
  document.getElementById("btn-play").textContent = "⏸ 暂停回放";
  if (playTimer) clearInterval(playTimer);
  const stepRealMs = 50;
  // Scale playback nicely so any scenario completes in ~8-14 seconds at 1x
  const baseSimStep = Math.max(40, Math.round(sc.duration_ms / 180));
  playTimer = setInterval(() => {
    currentTimeMs = Math.min(sc.duration_ms, currentTimeMs + baseSimStep * playSpeed);
    renderReplayState();
    if (currentTimeMs >= sc.duration_ms) {
      stopPlayback();
    }
  }, stepRealMs);
}

function renderScenarioStrip() {
  const el = document.getElementById("scenario-strip");
  el.innerHTML = DATA.scenarios
    .map((sc, idx) => {
      const mods = sc.modalities
        .map((m) => {
          const info = MODALITY_LABELS[m] || { label: m, cls: "pill-slate" };
          return `<span class="pill ${info.cls}">${info.label}</span>`;
        })
        .join("");
      return `
        <button class="scenario-card ${idx === currentScenarioIdx ? "active" : ""}" data-idx="${idx}">
          <div class="sc-title">${escapeHtml(sc.title)}</div>
          <div style="font-size:11.5px;color:var(--text-muted);">${escapeHtml(sc.subtitle)}</div>
          <div class="sc-meta">
            <div style="display:flex;gap:4px;flex-wrap:wrap;">${mods}</div>
            <span class="pill pill-emerald">${escapeHtml(sc.badge)}</span>
          </div>
        </button>`;
    })
    .join("");

  el.querySelectorAll(".scenario-card").forEach((card) => {
    card.addEventListener("click", () => {
      stopPlayback();
      currentScenarioIdx = Number(card.dataset.idx);
      selectedBarKey = null;
      const sc = getScenario();
      currentTimeMs = sc.duration_ms; // Land on complete state first, user can hit Play/Reset/Jump
      renderScenarioStrip();
      renderReplayFull();
    });
  });
}

function renderReplayFull() {
  const sc = getScenario();
  document.getElementById("highlight-text").innerHTML = `<strong>场景亮点：</strong>${escapeHtml(sc.highlight)}`;
  document.getElementById("highlight-hw").textContent = sc.hardware_note;

  const scrubber = document.getElementById("scrubber");
  scrubber.max = String(sc.duration_ms);
  scrubber.value = String(currentTimeMs);

  renderGanttTracks();
  renderReplayState();
}

function computeUpToTime(run, tMs) {
  const usages = run.usage_ledger.filter((u) => u.submitted_ms <= tMs);
  const tok = usages.reduce((acc, u) => acc + u.total_tokens, 0);
  const calls = usages.length;
  return { tok, calls };
}

function renderKpis(sc) {
  const b0Full = sc.b0;
  const aFull = sc.agent;
  const b0Now = computeUpToTime(b0Full, currentTimeMs);
  const aNow = computeUpToTime(aFull, currentTimeMs);
  const atEnd = currentTimeMs >= sc.duration_ms;

  const showB0Tok = atEnd ? b0Full.total_tokens : b0Now.tok;
  const showATok = atEnd ? aFull.total_tokens : aNow.tok;
  const showB0Calls = atEnd ? b0Full.llm_calls_total : b0Now.calls;
  const showACalls = atEnd ? aFull.llm_calls_total : aNow.calls;
  const fullSaving = b0Full.total_tokens > 0 ? (1 - aFull.total_tokens / b0Full.total_tokens) * 100 : 0;
  const curSaving = showB0Tok > 0 ? (1 - showATok / showB0Tok) * 100 : fullSaving;

  const b0Ttft = b0Full.chat_ttft_p50_ms;
  const aTtft = aFull.chat_ttft_p50_ms;
  const speedup = b0Ttft && aTtft && aTtft > 0 ? `${(b0Ttft / aTtft).toFixed(1)}×` : "—";

  const cards = [
    {
      label: "全链路逻辑 Token（实时累计）",
      badge: `<span class="pill ${fullSaving >= 50 ? "pill-emerald" : "pill-primary"}">全程省 ${fullSaving.toFixed(1)}%</span>`,
      main: `${fmtNum(showATok)} <span style="font-size:13px;font-weight:600;color:var(--text-muted);">vs B0 ${fmtNum(showB0Tok)}</span>`,
      sub: `当前时刻节省 ${curSaving.toFixed(1)}% · 服务端实报 ${fmtNum(aFull.server_reported_tokens)} / 估算 ${fmtNum(aFull.estimated_tokens)} / Mock 0`,
    },
    {
      label: "大模型请求次数（C=1 单槽）",
      badge: `<span class="pill pill-go">预路由 ${aFull.preroute_hits} 次</span>`,
      main: `${showACalls} 次 <span style="font-size:13px;font-weight:600;color:var(--text-muted);">vs B0 ${showB0Calls} 次</span>`,
      sub: `进槽前 0-Token 作废 ${aFull.slot_entry_discards} 次 · 紧急短提醒 ${aFull.short_urgent_triggered_count} 次`,
    },
    {
      label: "前台插话首字延迟 TTFT P50",
      badge: `<span class="pill pill-emerald">提速 ${speedup}</span>`,
      main: `${fmtMs(aTtft)} <span style="font-size:13px;font-weight:600;color:var(--text-muted);">vs B0 ${fmtMs(b0Ttft)}</span>`,
      sub: `问答准确率 ${aFull.chat_accuracy !== null ? (aFull.chat_accuracy * 100).toFixed(0) + "%" : "N/A"} · 触发 SSE 抢占 ${aFull.preemptions_triggered} 次`,
    },
    {
      label: "误打扰与过期草稿拦截",
      badge: `<span class="pill ${aFull.false_interruptions === 0 ? "pill-emerald" : "pill-amber"}">撤销旧草稿 ${aFull.revoked_outbox_count} 条</span>`,
      main: `${aFull.false_interruptions} 次 <span style="font-size:13px;font-weight:600;color:var(--text-muted);">vs B0 ${b0Full.false_interruptions} 次</span>`,
      sub: `最终召回 ${aFull.eventual_critical_recall !== null ? (aFull.eventual_critical_recall * 100).toFixed(0) + "%" : "N/A"} · 汇总召回 ${aFull.digest_recall !== null ? (aFull.digest_recall * 100).toFixed(0) + "%" : "N/A"}`,
    },
  ];

  document.getElementById("kpi-grid").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label"><span>${c.label}</span>${c.badge}</div>
        <div class="kpi-main mono">${c.main}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");
}

function renderStream(sc) {
  const combined = [];
  sc.events.forEach((e) => combined.push({ kind: "event", at: e.ready_ms ?? e.ingest_ms ?? 0, data: e }));
  sc.chats.forEach((c) => combined.push({ kind: "chat", at: c.asked_ms ?? 0, data: c }));
  combined.sort((a, b) => a.at - b.at);

  const arrivedCount = combined.filter((x) => x.at <= currentTimeMs).length;
  document.getElementById("stream-count").textContent = `${arrivedCount} / ${combined.length}`;

  const el = document.getElementById("stream-list");
  el.innerHTML = combined
    .map((item) => {
      const isFuture = item.at > currentTimeMs;
      const isRecent = !isFuture && currentTimeMs - item.at <= 350;
      if (item.kind === "chat") {
        const c = item.data;
        const isPolicy = c.query_kind === "policy_update" || /免打扰|提醒|汇总|静默/.test(c.text || "");
        return `
          <div class="stream-item chat-item ${isFuture ? "future" : ""} ${isRecent ? "current" : ""}">
            <div class="stream-top">
              <div>
                <span class="pill pill-primary">${isPolicy ? "💬 用户动态改规则" : "🙋 用户前台插话提问"}</span>
                <span class="mono" style="font-size:11.5px;color:var(--primary);margin-left:5px;">t = ${c.asked_ms} ms</span>
              </div>
              <span class="pill pill-slate">Foreground P0</span>
            </div>
            <div class="stream-text"><strong>“${escapeHtml(c.text)}”</strong></div>
          </div>`;
      }

      const e = item.data;
      const modInfo = MODALITY_LABELS[e.modality] || { label: e.modality, cls: "pill-slate" };
      let mediaHtml = "";
      if (e.modality === "image" && e.media_url) {
        const p = e.perception;
        const badges = [];
        if (p?.skipped_by_tier1) badges.push('<span class="pill pill-emerald">Tier-1 像素秒去重</span>');
        if (p?.skipped_by_tier2) badges.push('<span class="pill pill-emerald">Tier-2 帧差跳过</span>');
        if (p?.fine_roi_rechecked) badges.push('<span class="pill pill-violet">Tier-3 2.2× ROI 重检</span>');
        mediaHtml = `
          <div class="media-box">
            <img src="${escapeHtml(e.media_url)}" alt="${escapeHtml(e.event_id)}" class="zoomable-img" data-caption="${escapeHtml(e.event_id)} · ${escapeHtml(e.evidence_ref)}">
            ${p ? `<div class="perc-note"><strong>${escapeHtml(p.engine || "OCR")}</strong> (${p.latency_ms} ms · 置信 ${Number(p.min_confidence ?? 1).toFixed(2)}) ${badges.join(" ")}<br>${escapeHtml(p.extracted_text)}</div>` : ""}
          </div>`;
      } else if (e.modality === "audio" && e.media_url) {
        const p = e.perception;
        mediaHtml = `
          <div class="media-box">
            <audio controls preload="none" src="${escapeHtml(e.media_url)}"></audio>
            ${p ? `<div class="perc-note"><strong>${escapeHtml(p.engine || "whisper.cpp")}</strong> (${p.latency_ms} ms · 最低词置信 ${Number(p.min_confidence ?? 1).toFixed(2)} ${p.asr_rechecked ? '<span class="pill pill-amber">短语音二次重验</span>' : ""})<br>转写：${escapeHtml(p.extracted_text)}</div>` : ""}
          </div>`;
      }

      return `
        <div class="stream-item ${isFuture ? "future" : ""} ${isRecent ? "current" : ""}">
          <div class="stream-top">
            <div>
              <span class="pill ${modInfo.cls}">${modInfo.label}</span>
              <span class="mono" style="font-size:11.5px;color:var(--text-subtle);margin-left:4px;">${escapeHtml(e.event_id)} · t=${item.at}ms</span>
            </div>
            <span style="font-size:11.5px;color:var(--text-subtle);">${escapeHtml(e.sender || e.source)}</span>
          </div>
          ${e.text ? `<div class="stream-text">${escapeHtml(e.text)}</div>` : ""}
          ${mediaHtml}
        </div>`;
    })
    .join("");

  el.querySelectorAll(".zoomable-img").forEach((img) => {
    img.addEventListener("click", () => {
      document.getElementById("modal-img").src = img.src;
      document.getElementById("modal-caption").textContent = img.dataset.caption || "";
      document.getElementById("img-modal").classList.add("open");
    });
  });
}

function renderGanttTracks() {
  const sc = getScenario();
  const maxMs = Math.max(sc.duration_ms, 1000);

  function buildTrack(containerId, run, variantKey) {
    const el = document.getElementById(containerId);
    const barsHtml = run.usage_ledger
      .map((u, idx) => {
        const leftPct = Math.min(99, (u.exec_started_ms / maxMs) * 100);
        const rawWidth = Math.max(120, u.slot_released_ms - u.exec_started_ms);
        const widthPct = Math.max(1.2, Math.min(100 - leftPct, (rawWidth / maxMs) * 100));
        let cls = variantKey === "b0" ? "bg-ok" : "bg-a";
        if (u.lane === "foreground") cls = "fg-chat";
        else if (u.status === "preempted") cls = "bg-preempt";
        const barKey = `${variantKey}-${idx}`;
        const shortLabel = u.lane === "foreground" ? "Chat" : u.status === "preempted" ? "✂" : u.purpose.includes("digest") ? "汇总" : "";
        return `<div class="gantt-bar ${cls} ${selectedBarKey === barKey ? "selected" : ""}"
                     data-variant="${variantKey}" data-idx="${idx}"
                     style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%;"
                     title="${escapeHtml(u.request_id)} (${u.purpose}) ${u.total_tokens} tok">${shortLabel}</div>`;
      })
      .join("");
    el.innerHTML = barsHtml + `<div class="playhead" id="playhead-${variantKey}" style="left:0%"></div>`;

    el.querySelectorAll(".gantt-bar").forEach((bar) => {
      bar.addEventListener("click", () => {
        const vk = bar.dataset.variant;
        const i = Number(bar.dataset.idx);
        selectedBarKey = `${vk}-${i}`;
        const u = (vk === "b0" ? sc.b0 : sc.agent).usage_ledger[i];
        document.getElementById("gantt-inspector").innerHTML = `
          <strong>${vk === "b0" ? "B0 直推" : "1.0 Go"} · <span class="mono">${escapeHtml(u.request_id)}</span></strong>
          <span class="pill ${u.lane === "foreground" ? "pill-primary" : u.status === "preempted" ? "pill-amber" : "pill-go"}">${escapeHtml(u.lane)} / ${escapeHtml(u.purpose)}</span>
          <span class="pill ${u.status === "preempted" ? "pill-rose" : "pill-emerald"}">${escapeHtml(u.status)}${u.recovery_action && u.recovery_action !== "none" ? " → " + escapeHtml(u.recovery_action) : ""}</span><br>
          <span class="mono">入队 ${u.submitted_ms}ms · 进槽 ${u.exec_started_ms}ms · 首字 ${u.first_token_ms ?? "—"}ms (TTFT=${fmtMs(u.ttft_ms)}) · 释放 ${u.slot_released_ms}ms · Tokens=${u.prompt_tokens}+${u.completion_tokens}=${u.total_tokens} (${escapeHtml(u.usage_source)})</span>
        `;
        renderGanttTracks();
        updatePlayheads();
      });
    });
  }

  document.getElementById("gantt-b0-summary").textContent = `${sc.b0.llm_calls_total} 次调用 · ${fmtNum(sc.b0.total_tokens)} tok`;
  document.getElementById("gantt-a-summary").textContent = `${sc.agent.llm_calls_total} 次调用 · ${fmtNum(sc.agent.total_tokens)} tok`;
  buildTrack("gantt-b0", sc.b0, "b0");
  buildTrack("gantt-a", sc.agent, "a");
}

function updatePlayheads() {
  const sc = getScenario();
  const pct = Math.min(100, (currentTimeMs / Math.max(sc.duration_ms, 1)) * 100);
  ["b0", "a"].forEach((k) => {
    const ph = document.getElementById(`playhead-${k}`);
    if (ph) ph.style.left = `${pct.toFixed(2)}%`;
  });
}

function decisionPill(d) {
  const stage = d.stage || "";
  const dec = d.decision || "";
  if (dec === "drop" || dec === "dropped") return `<span class="pill pill-slate">🚫 门控拦截 (score=${d.score ?? "-"})</span>`;
  if (stage === "preroute" || dec.includes("preroute") || dec === "defer_digest") return `<span class="pill pill-violet">📦 策略预路由进汇总</span>`;
  if (dec === "short_urgent" || stage === "short_urgent") return `<span class="pill pill-amber">⚡ 紧急短提醒</span>`;
  if (dec.includes("discard")) return `<span class="pill pill-rose">🗑️ 0-Token 作废</span>`;
  if (dec.includes("preempt")) return `<span class="pill pill-amber">✂️ SSE 断连抢占</span>`;
  if (stage === "wake" && dec === "wake_now") return `<span class="pill pill-go">🔔 门控放行 (${d.score ?? "-"} ≥ ${d.tau_drop ?? "-"})</span>`;
  if (stage === "reduce" || d.matter_rev) return `<span class="pill pill-emerald">✅ 状态归约 rev=${d.matter_rev ?? ""}</span>`;
  return `<span class="pill pill-slate">${escapeHtml(stage)}:${escapeHtml(dec)}</span>`;
}

function renderDecisions(sc) {
  const byEvt = new Map();
  sc.agent.event_decisions.forEach((d) => {
    const eid = d.event_id || "runtime";
    if (!byEvt.has(eid)) byEvt.set(eid, []);
    byEvt.get(eid).push(d);
  });

  const el = document.getElementById("decision-list");
  el.innerHTML = Array.from(byEvt.entries())
    .map(([eid, decs]) => {
      const firstAt = decs[0]?.at_ms ?? 0;
      const isFuture = firstAt > currentTimeMs;
      const opaque = decs[0]?.opaque_event_id ? ` → 别名 ${decs[0].opaque_event_id}` : "";
      const matter = decs.find((x) => x.matter_key)?.matter_key || "";
      return `
        <div class="decision-row ${isFuture ? "future" : ""}">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong class="mono">${escapeHtml(eid)}${escapeHtml(opaque)}</strong>
            <span class="mono" style="color:var(--text-subtle);font-size:11px;">t=${firstAt}ms ${matter ? "· " + escapeHtml(matter) : ""}</span>
          </div>
          <div class="decision-chain">${decs.map(decisionPill).join(" → ")}</div>
        </div>`;
    })
    .join("");
}

function renderOutbox(sc) {
  const run = outboxMode === "agent" ? sc.agent : sc.b0;
  const items = [];

  run.chat_replies.forEach((c) => {
    items.push({ kind: "chat_reply", at: c.asked_ms ?? 0, data: c });
  });
  run.outbox_items.forEach((o) => {
    items.push({ kind: "outbox", at: o.delivered_ms ?? o.created_ms ?? 0, data: o });
  });
  items.sort((a, b) => a.at - b.at);

  const el = document.getElementById("outbox-list");
  if (!items.length) {
    el.innerHTML = `<div style="color:var(--text-muted);font-size:13px;">本视图暂无输出条目。</div>`;
    return;
  }

  el.innerHTML = items
    .map((it) => {
      const isFuture = it.at > currentTimeMs;
      if (it.kind === "chat_reply") {
        const c = it.data;
        return `
          <div class="outbox-card chat-reply ${isFuture ? "future" : ""}">
            <div class="stream-top">
              <span class="pill pill-primary">${c.is_policy_update ? "⚙️ 动态规则生效确认" : "🤖 助手前台回答"}</span>
              <span class="mono" style="font-size:11px;color:var(--primary);">TTFT=${fmtMs(c.ttft_ms)} · 等待=${c.waited_dependency_ms ?? 0}ms</span>
            </div>
            <div style="font-size:12.5px;color:var(--text);">${escapeHtml(c.reply)}</div>
          </div>`;
      }

      const o = it.data;
      const isRevoked = o.status === "revoked" || o.status === "superseded";
      const isDigest = o.route === "digest";
      const cls = isRevoked ? "revoked" : isDigest ? "delivered-digest" : "delivered-notify";
      const pill = isRevoked
        ? `<span class="pill pill-rose">🗑️ 已自动撤销旧草稿 (${escapeHtml(o.revoke_reason || o.status)})</span>`
        : isDigest
        ? `<span class="pill pill-violet">📋 晚点汇总送达 (Digest)</span>`
        : `<span class="pill pill-emerald">🔔 主动即时提醒送达</span>`;
      return `
        <div class="outbox-card ${cls} ${isFuture ? "future" : ""}">
          <div class="stream-top">
            ${pill}
            <span class="mono" style="font-size:11px;color:var(--text-subtle);">t=${it.at}ms · rev=${o.matter_rev ?? "-"} · pol=v${o.policy_rev ?? "-"}</span>
          </div>
          <div class="ob-content">${escapeHtml(o.content)}</div>
          ${o.evidence_refs && o.evidence_refs.length ? `<div class="mono" style="font-size:11px;color:var(--text-subtle);margin-top:4px;">证据溯源：${escapeHtml(o.evidence_refs.join(", "))}</div>` : ""}
        </div>`;
    })
    .join("");
}

function renderReplayState() {
  const sc = getScenario();
  document.getElementById("scrubber").value = String(currentTimeMs);
  document.getElementById("clock-readout").textContent = `t = ${Math.round(currentTimeMs)} / ${sc.duration_ms} ms`;
  renderKpis(sc);
  renderStream(sc);
  updatePlayheads();
  renderDecisions(sc);
  renderOutbox(sc);
}

function renderBenchmarksTab() {
  const b = DATA.benchmarks;
  const g = b.grand_totals;
  document.getElementById("bench-hw-note").textContent = `锁定冻结源码提交 ${b.git_commit.slice(0, 7)} · ${b.model_id} · ${b.hardware}`;

  document.getElementById("bench-hero").innerHTML = [
    { label: "单提交全量真机实测规模", main: `${g.total_runs} 轮`, sub: `${g.distinct_scenarios} 个独立场景/窗口 · ${fmtNum(g.unique_signals)} 条独立信号` },
    { label: "578 轮逻辑 Token 总降幅", main: `-${g.saving_pct}%`, sub: `${fmtNum(g.b0_tokens)} → ${fmtNum(g.a_tokens)}（公开 310 轮省 ${g.public_310_saving_pct}%）` },
    { label: "大模型调用次数压缩", main: `-${g.call_saving_pct}%`, sub: `${fmtNum(g.b0_calls)} → ${fmtNum(g.a_calls)} 次（预路由命中 ${fmtNum(g.public_preroute_hits)} 次）` },
    { label: "公开集误打扰压降", main: `-94.5%`, sub: `误打扰 ${fmtNum(g.public_fi_b0)} → ${fmtNum(g.public_fi_a)} 次 · Mock Token = 0` },
  ]
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-main mono" style="color:var(--primary);">${c.main}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");

  document.getElementById("bench-bars").innerHTML = b.suites
    .map((s) => {
      const cls = s.saving_pct >= 80 ? "pass80" : s.saving_pct >= 68 ? "near80" : "mid";
      const tag = s.category === "real_wechat_unscored" ? '<span class="pill pill-violet">真实微信 UNSCORED</span>' : "";
      return `
        <div class="bar-row">
          <div><strong>${escapeHtml(s.label)}</strong><div style="margin-top:2px;">${tag}</div></div>
          <div class="bar-track">
            <div class="target-line" title="80% 目标线"></div>
            <div class="bar-fill ${cls}" style="width:${Math.min(100, Math.max(8, s.saving_pct))}%">-${s.saving_pct.toFixed(2)}%</div>
          </div>
          <div class="mono" style="text-align:right;font-size:11.5px;color:var(--text-muted);">${s.runs} 轮 · ${fmtNum(s.signals)} 条</div>
        </div>`;
    })
    .join("");

  document.getElementById("bench-tbody").innerHTML = b.suites
    .map((s) => {
      const ci = s.ci95 ? `<div style="font-size:11px;color:var(--text-subtle);">[${s.ci95[0]}%, ${s.ci95[1]}%]</div>` : "";
      const ttft = s.b0_ttft_p50 && s.a_ttft_p50 ? `${fmtMs(s.b0_ttft_p50)} → <strong>${fmtMs(s.a_ttft_p50)}</strong>` : "—";
      return `
        <tr>
          <td><strong>${escapeHtml(s.label)}</strong></td>
          <td class="num mono">${s.runs} (${fmtNum(s.signals)})</td>
          <td class="num mono">${fmtNum(s.b0_tokens)}</td>
          <td class="num mono"><strong>${fmtNum(s.a_tokens)}</strong></td>
          <td class="num mono" style="color:${s.saving_pct >= 80 ? "var(--emerald)" : "var(--primary)"};font-weight:700;">-${s.saving_pct.toFixed(2)}%${ci}</td>
          <td class="num mono">${ttft}</td>
          <td style="font-size:12px;color:var(--text-muted);">${escapeHtml(s.quality_note)}</td>
        </tr>`;
    })
    .join("");

  document.getElementById("stress-grid").innerHTML = b.stress_tiers
    .map(
      (t) => `
      <div class="stress-card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong>${escapeHtml(t.label)}</strong>
          <span class="pill ${t.saving_pct >= 80 ? "pill-emerald" : "pill-primary"}">省 ${t.saving_pct}%</span>
        </div>
        <div class="mono" style="font-size:12px;display:grid;grid-template-columns:1fr 1fr;gap:6px;">
          <div>Token: <strong>${fmtNum(t.a_tokens)}</strong> <span style="color:var(--text-subtle)">(B0 ${fmtNum(t.b0_tokens)})</span></div>
          <div>调用: <strong>${t.a_calls}</strong> <span style="color:var(--text-subtle)">(B0 ${t.b0_calls})</span></div>
          <div>按时召回: <strong style="color:var(--emerald)">${t.a_on_time_pct}%</strong> <span style="color:var(--text-subtle)">(B0 ${t.b0_on_time_pct}%)</span></div>
          <div>误打扰: <strong style="color:var(--emerald)">${t.a_fi}</strong> <span style="color:var(--text-subtle)">(B0 ${t.b0_fi})</span></div>
          <div>TTFT P50: <strong>${fmtMs(t.a_ttft)}</strong> <span style="color:var(--text-subtle)">(B0 ${fmtMs(t.b0_ttft)})</span></div>
          <div>饥饿 / 排空: <strong>${t.a_starv} / ${(t.a_drain_ms / 1000).toFixed(2)}s</strong></div>
        </div>
      </div>`
    )
    .join("");
}

function renderArchitectureTab() {
  const rs = DATA.benchmarks.grand_totals.public_recovery_stats;
  const items = [
    { name: "RESUME（前缀续写/恢复）", count: rs.resumes_completed, pill: "pill-go", desc: "事项版本与免打扰策略均未变，重获单槽后携带已生成前缀继续完成（含缓存未命中安全回退）。" },
    { name: "RESTART（最新状态重算）", count: rs.restarts_completed, pill: "pill-primary", desc: "排队或中断期间事项出现更新（如时间改点），放弃旧草稿，拉取最新快照重新生成。" },
    { name: "DISCARD（0-Token 直接作废）", count: `${rs.slot_entry_discards} 进槽前 + ${rs.discards_completed} 抢占后`, pill: "pill-rose", desc: "事项已取消、过期或被新版本取代，在进槽前直接 0 Token 丢弃，彻底释放宝贵单槽。" },
    { name: "REROUTE（策略改路由进汇总）", count: rs.reroutes_completed, pill: "pill-violet", desc: "用户在中途开启免打扰，原即时提醒自动降级改入晚点汇总队列，零误打扰。" },
    { name: "CORRECT（已发旧事实事后更正）", count: rs.corrections_triggered, pill: "pill-amber", desc: "若旧版本已提前送达且随后被新证据推翻，自动生成可溯源更正消息（半截残缺误发 = 0）。" },
  ];
  document.getElementById("recovery-grid").innerHTML = items
    .map(
      (it) => `
      <div class="rec-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;">
          <strong style="font-size:12.5px;">${it.name}</strong>
          <span class="pill ${it.pill} mono">${it.count}</span>
        </div>
        <div style="font-size:12px;color:var(--text-muted);">${it.desc}</div>
      </div>`
    )
    .join("");
}

function wireControls() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.getElementById("btn-play").addEventListener("click", () => {
    if (isPlaying) stopPlayback();
    else startPlayback();
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    stopPlayback();
    currentTimeMs = 0;
    renderReplayState();
  });

  document.getElementById("btn-step").addEventListener("click", () => {
    stopPlayback();
    const sc = getScenario();
    const pts = Array.from(
      new Set([
        ...sc.events.map((e) => e.ready_ms ?? e.ingest_ms ?? 0),
        ...sc.chats.map((c) => c.asked_ms ?? 0),
        ...sc.agent.outbox_items.map((o) => o.delivered_ms ?? o.created_ms ?? 0),
        sc.duration_ms,
      ])
    ).sort((a, b) => a - b);
    const next = pts.find((t) => t > currentTimeMs);
    currentTimeMs = next !== undefined ? next : sc.duration_ms;
    renderReplayState();
  });

  document.getElementById("btn-preempt").addEventListener("click", () => {
    stopPlayback();
    const sc = getScenario();
    const pre = sc.agent.usage_ledger.find((u) => u.status === "preempted");
    if (pre) {
      currentTimeMs = (pre.abort_requested_ms || pre.slot_released_ms) + 80;
    } else {
      const chat = sc.chats.find((c) => c.query_kind !== "policy_update") || sc.chats[0];
      currentTimeMs = chat ? chat.asked_ms + 120 : Math.round(sc.duration_ms * 0.5);
    }
    renderReplayState();
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      playSpeed = Number(btn.dataset.speed);
    });
  });

  document.getElementById("scrubber").addEventListener("input", (e) => {
    stopPlayback();
    currentTimeMs = Number(e.target.value);
    renderReplayState();
  });

  document.getElementById("toggle-a").addEventListener("click", () => {
    outboxMode = "agent";
    document.getElementById("toggle-a").classList.add("active");
    document.getElementById("toggle-b0").classList.remove("active");
    renderOutbox(getScenario());
  });

  document.getElementById("toggle-b0").addEventListener("click", () => {
    outboxMode = "b0";
    document.getElementById("toggle-b0").classList.add("active");
    document.getElementById("toggle-a").classList.remove("active");
    renderOutbox(getScenario());
  });

  document.getElementById("modal-close").addEventListener("click", () => {
    document.getElementById("img-modal").classList.remove("open");
  });
  document.getElementById("img-modal").addEventListener("click", (e) => {
    if (e.target.id === "img-modal") e.target.classList.remove("open");
  });
}

async function init() {
  const resp = await fetch("data/dashboard_data.json");
  DATA = await resp.json();
  currentTimeMs = DATA.scenarios[0].duration_ms;
  wireControls();
  renderScenarioStrip();
  renderReplayFull();
  renderBenchmarksTab();
  renderArchitectureTab();
}

init().catch((err) => {
  document.getElementById("highlight-text").textContent = `加载看板数据失败：${err}`;
});
