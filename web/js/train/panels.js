/* 训练工作区的只读面板：运行状态、门禁、数据、事件、样本、指标条。
 *
 * 只读取 `state` 与传入的 summary/payload，不发起请求、不改生命周期，
 * 因此可以被轮询循环安全地重复调用（签名差量渲染）。
 */
import { byId, el, fmtTime, renderSigned } from "../ui.js";
import {
  state, EVENT_KEEP, MAX_EVENT_ROWS, fmtNumber, fmtStep, shortenPath, formatParams, statusBadge,
} from "./state.js";

/* ------------------------------------------------------------------ 详情面板（签名差量） */
export function renderKv(container, rows) {
  const list = el("div", "kv");
  let count = 0;
  rows.forEach(([key, value]) => {
    if (value === undefined || value === null || value === "") return;
    count += 1;
    const line = el("div", "kv-row");
    line.appendChild(el("span", "kv-key", key));
    const valueWrap = el("span", "kv-value");
    if (value instanceof Node) valueWrap.appendChild(value);
    else valueWrap.textContent = String(value);
    line.appendChild(valueWrap);
    list.appendChild(line);
  });
  if (!count) list.appendChild(el("p", "muted", "（无数据）"));
  container.appendChild(list);
}

/**
 * 渲染运行状态面板。
 */
export function renderStatusPanel(summary) {
  const container = byId("status-panel");
  if (!container) return;
  if (!summary) {
    container.dataset.sig = "";
    container.replaceChildren(el("p", "muted", "（选择一个运行）"));
    return;
  }
  const status = summary.status || {};
  const job = summary.job || {};
  const display = summary.display_status || status.status || "unknown";
  const sig = JSON.stringify([display, summary.run_id, status.step, status.best_val, status.pid, status.updated_at, status.error || job.error || ""]);
  renderSigned(container, sig, () => {
    const rows = [];
    rows.push(["状态", statusBadge(display)]);
    rows.push(["运行", summary.run_id]);
    rows.push(["阶段", status.stage || (summary.config || {}).stage]);
    rows.push(["步数", fmtStep(status.step, status.max_steps || (summary.config || {}).max_steps)]);
    rows.push(["最佳 val", fmtNumber(status.best_val !== undefined && status.best_val !== null ? status.best_val : (summary.report || {}).best_val_loss, 4)]);
    rows.push(["PID", status.pid || job.pid]);
    rows.push(["开始", fmtTime(status.started_at || job.started_at)]);
    rows.push(["更新", fmtTime(status.updated_at || summary.updated_at)]);
    rows.push(["checkpoint", status.checkpoint || (summary.report || {}).checkpoint]);
    const errorText = status.error || job.error || (summary.report || {}).error;
    if (errorText) rows.push(["错误", el("span", "error-text", errorText)]);
    const box = el("div");
    renderKv(box, rows);
    return Array.from(box.childNodes);
  });
}

/**
 * 把事件 payload 摘要成一行文本。
 */
export function summarisePayload(payload) {
  if (!payload || typeof payload !== "object") return "";
  const keys = [
    "train_loss", "val_loss", "val_ppl", "best_val", "lr", "grad_norm", "tokens_per_sec",
    "initial_loss", "loss_drop", "passed", "status", "kind", "path", "message", "prompt", "text",
  ];
  const parts = [];
  keys.forEach((key) => {
    const value = payload[key];
    if (value === undefined || value === null || value === "") return;
    if (typeof value === "number") parts.push(`${key}=${fmtNumber(value, 4)}`);
    else if (typeof value === "boolean") parts.push(`${key}=${value ? "true" : "false"}`);
    else if (typeof value === "string" && value.length <= 70) parts.push(`${key}=${value.replace(/\s+/g, " ")}`);
  });
  if (payload.payload && typeof payload.payload === "object") {
    const nested = summarisePayload(payload.payload);
    if (nested) parts.push(nested);
  }
  return parts.join("  ");
}

/**
 * 渲染 mini-run/gate 门槛结果面板。
 */
export function renderGatePanel(summary) {
  const container = byId("gate-panel");
  if (!container) return;
  const sig = summary
    ? JSON.stringify([summary.minirun_report || null, (summary.events || []).filter((e) => e.event === "minirun").slice(-4), summary.early_stop || [], summary.report && summary.report.status])
    : "empty";
  renderSigned(container, sig, () => {
    const box = el("div");
    if (!summary) {
      box.appendChild(el("p", "muted", "（本运行未产生 mini-run 门禁或早停事件）"));
      return Array.from(box.childNodes);
    }
    const report = summary.minirun_report;
    if (report) {
      const header = el("div", "chips");
      header.appendChild(el("span", `chip ${report.passed ? "chip-ok" : "chip-bad"}`, report.passed ? "mini-run PASS" : "mini-run FAIL"));
      header.appendChild(el("span", "chip", `run: ${String(summary.minirun_run_id || "?")}`));
      box.appendChild(header);
      const rows = [
        ["初始 loss", fmtNumber(report.initial_loss, 4)],
        ["期望初始 loss", fmtNumber(report.expected_initial_loss, 4)],
        ["loss 偏差", fmtNumber(report.initial_loss_abs_diff, 4)],
        ["梯度正常", report.gradient_ok === undefined ? "—" : report.gradient_ok ? "是" : "否"],
        ["loss 下降", fmtNumber(report.loss_drop, 4)],
        ["要求下降", fmtNumber(report.min_drop, 4)],
      ];
      const kvBox = el("div", "kv");
      kvBox.style.marginTop = "9px";
      renderKv(kvBox, rows);
      box.appendChild(kvBox);
      return Array.from(box.childNodes);
    }
    const miniEvents = (summary.events || []).filter((event) => event.event === "minirun");
    const earlyStop = summary.early_stop || [];
    if (miniEvents.length) {
      miniEvents.slice(-4).forEach((event) => {
        const payload = event.payload || {};
        const node = el("div", "job-row");
        node.appendChild(el("span", `chip ${payload.passed ? "chip-ok" : "chip-bad"}`, payload.passed ? "PASS" : "FAIL"));
        node.appendChild(el("span", "job-id", `step ${event.step !== undefined ? event.step : "?"}  ${summarisePayload(payload)}`));
        box.appendChild(node);
      });
      return Array.from(box.childNodes);
    }
    if (earlyStop.length) {
      earlyStop.forEach((event) => {
        const payload = event.payload || {};
        const node = el("div", "job-row");
        node.appendChild(el("span", "chip chip-bad", "早停"));
        node.appendChild(el("span", "job-id", `step ${event.step !== undefined ? event.step : "?"}  ${summarisePayload(payload)}`));
        box.appendChild(node);
      });
      return Array.from(box.childNodes);
    }
    const reportNode = summary.report;
    if (reportNode && reportNode.status) {
      const summaryRow = el("div", "kv");
      renderKv(summaryRow, [
        ["训练报告", reportNode.status],
        ["早停", reportNode.stopped_early === undefined ? "—" : reportNode.stopped_early ? "是" : "否"],
        ["patience", reportNode.patience],
      ]);
      box.appendChild(summaryRow);
      return Array.from(box.childNodes);
    }
    box.appendChild(el("p", "muted", "（本运行未产生 mini-run 门禁或早停事件）"));
    return Array.from(box.childNodes);
  });
}

/**
 * 渲染数据详情面板。
 */
export function renderDataPanel(summary) {
  const container = byId("data-panel");
  if (!container) return;
  const sig = summary ? JSON.stringify([summary.config || {}, summary.environment || {}, summary.files || {}]) : "empty";
  renderSigned(container, sig, () => {
    const box = el("div");
    if (!summary) {
      box.appendChild(el("p", "muted", "（无数据）"));
      return Array.from(box.childNodes);
    }
    const config = summary.config || {};
    const environment = summary.environment || {};
    const rows = [
      ["数据集", config.dataset],
      ["数据目录", config.data_dir ? shortenPath(config.data_dir) : null],
      ["模型", config.n_layer && config.n_head && config.n_embd ? `${config.n_layer} 层 / ${config.n_head} 头 / ${config.n_embd} 维` : null],
      ["block / batch", config.block_size ? `${config.block_size} / ${config.batch_size || "?"} × ${config.grad_accum_steps || 1}` : null],
      ["步数上限", config.max_steps],
      ["学习率", config.lr === undefined ? null : fmtNumber(config.lr, 6)],
      ["设备 / dtype", [config.device, config.dtype].filter(Boolean).join(" / ")],
      ["后端", config.backend_type],
      ["随机种子", config.seed],
      ["Python", environment.python_version || environment.python],
      ["PyTorch", environment.torch_version || environment.torch],
      ["参数数量", formatParams(environment.parameters)],
      ["平台", environment.platform],
      ["训练解释器", shortenPath(environment.python_executable || environment.executable)],
    ];
    renderKv(box, rows);
    const files = summary.files || {};
    const chips = el("div", "chips");
    Object.keys(files).forEach((name) => {
      chips.appendChild(el("span", `chip ${files[name] ? "chip-on" : "chip-off"}`, name));
    });
    box.appendChild(chips);
    return Array.from(box.childNodes);
  });
}

/* ------------------------------------------------------------------ 事件 / 样本 */
/** 事件合并：按 index 去重（并发/重放安全），游标只前进不回退。 */
export function applyEvents(payload) {
  if (!payload) return;
  if (typeof payload.next_after === "number") {
    state.lastEventAfter = Math.max(state.lastEventAfter, payload.next_after);
  }
  const fresh = (payload.events || []).filter((event) => {
    const key = event.index !== undefined ? event.index : `${event.ts}|${event.event}|${event.step}`;
    if (state.eventIndex.has(key)) return false;
    state.eventIndex.add(key);
    return true;
  });
  if (fresh.length) {
    state.events = state.events.concat(fresh).slice(-EVENT_KEEP);
    // 索引集合同步裁剪，防止无限增长。
    if (state.eventIndex.size > EVENT_KEEP * 2) {
      state.eventIndex = new Set(state.events.map((event) => event.index !== undefined ? event.index : `${event.ts}|${event.event}|${event.step}`));
    }
    renderEvents();
  }
}

/**
 * 渲染事件列表。
 */
export function renderEvents() {
  const container = byId("event-panel");
  if (!container) return;
  // 只有用户本来就停留在底部时才自动跟随；向上翻阅历史时不再被强行拉回。
  const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 48;
  const follow = state.eventFollow && nearBottom;
  container.replaceChildren();
  const events = state.events.slice(-MAX_EVENT_ROWS);
  if (!events.length) {
    container.appendChild(el("p", "muted", "（暂无事件）"));
    updateEventJumpButton();
    return;
  }
  const frag = document.createDocumentFragment();
  events.forEach((event) => {
    const row = el("div", "event-row");
    row.appendChild(el("span", "event-step", `step ${event.step !== undefined ? event.step : "?"}`));
    const name = String(event.event || "unknown").replace(/[^a-zA-Z_]/g, "");
    row.appendChild(el("span", `event-name event-${name}`, event.event || "?"));
    row.appendChild(el("span", "event-summary", summarisePayload(event.payload)));
    frag.appendChild(row);
  });
  container.appendChild(frag);
  if (follow) container.scrollTop = container.scrollHeight;
  updateEventJumpButton();
}

/**
 * 按滚动位置更新「跳到最新」按钮。
 */
export function updateEventJumpButton() {
  const container = byId("event-panel");
  const button = byId("event-jump-btn");
  if (!container || !button) return;
  const hasEvents = state.events.length > 0;
  const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 48;
  button.hidden = !hasEvents || nearBottom;
}

/**
 * 滚动事件列表到底部。
 */
export function jumpEventsToBottom() {
  const container = byId("event-panel");
  if (!container) return;
  state.eventFollow = true;
  container.scrollTop = container.scrollHeight;
  updateEventJumpButton();
}

export let samplesSig = "";
/**
 * 渲染训练样本卡片。
 */
export function renderSamples(payload) {
  const container = byId("samples");
  if (!container) return;
  const samples = (payload && payload.samples) || [];
  const sig = samples.map((sample) => `${sample.step}|${sample.ts}`).join("|");
  if (sig === samplesSig) return;
  samplesSig = sig;
  container.replaceChildren();
  if (!samples.length) {
    container.appendChild(el("p", "muted", "（等待训练写入 samples.jsonl…）"));
    return;
  }
  samples.slice().reverse().forEach((sample) => {
    const card = el("div", "sample");
    const head = el("div", "sample-head");
    head.appendChild(el("span", "sample-step", `step ${sample.step !== undefined ? sample.step : "?"}`));
    head.appendChild(el("span", null, fmtTime(sample.ts)));
    card.appendChild(head);
    if (sample.prompt) card.appendChild(el("div", "sample-prompt", `Q: ${sample.prompt}`));
    card.appendChild(el("pre", "sample-text",
      sample.text !== undefined ? sample.text
        : sample.sample !== undefined ? sample.sample
        : JSON.stringify(sample, null, 2)));
    container.appendChild(card);
  });
}

