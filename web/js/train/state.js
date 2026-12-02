/* 训练工作区的共享状态与纯工具。
 *
 * `state` 是一个可变对象：面板、抽屉、轮询与动作模块都持有同一个引用，
 * 这样拆分模块不需要引入事件总线，也不会出现两份状态。
 */
import { byId, el, fmtSmart, showToast } from "../ui.js";

export const POLL_MS = 1000;
export const LIST_POLL_MS = 2500;
export const CONNECTION_STALE_MS = 8000;
export const OFFLINE_FAIL_THRESHOLD = 3;
export const RUN_STALE_MS = 60000;
export const MAX_RUN_OPTIONS = 80;
export const MAX_EVENT_ROWS = 50;
export const EVENT_KEEP = 2000;

export const STATUS_LABEL = {
  created: "已创建（未启动）",
  starting: "启动中",
  running: "运行中",
  stopping: "停止中",
  completed: "已完成",
  stopped: "已停止",
  failed: "失败",
  unknown: "未知",
};

export const STAGE_LABEL = { pretrain: "预训练", sft: "SFT" };
export const STAGE_PRESET_DEFAULT = { pretrain: "debug_en", sft: "sft_debug_en" };

export const state = {
  currentRun: null,
  lastEventAfter: 0,
  configs: [],
  jobs: [],
  runs: [],
  presets: {},
  presetNames: [],
  events: [],
  eventIndex: new Set(),
  lastSummary: null,
  lastUpdateOk: 0,
  editorConfig: {},
  editorGeneration: 0,
  stage: "pretrain",
  stageReady: false,
  drawerOpen: false,
  activeView: "train",
  lastListFetch: 0,
  consecutiveFails: 0,
  offline: false,
  lastMetrics: null,
  lastMetricsRow: null,
  subView: "run",
  monitorTab: "events",
  initAlignRun: "",
  eventFollow: true,
  drawerReturnFocus: null,
  releaseDrawerTrap: null,
  failureDismissedFor: null,
  failNotified: {},
  pendingSftFrom: null,
  presetsLoaded: false,
  configsLoaded: false,
  systemLoaded: false,
};

export const fmtNumber = fmtSmart;
export const isNum = (value) => typeof value === "number" && Number.isFinite(value);

/**
 * 格式化 step/max 文本。
 */
export function fmtStep(step, maxSteps) {
  if (step === undefined || step === null || step === "") return "—";
  if (maxSteps === undefined || maxSteps === null || maxSteps === "") return String(step);
  return `${step} / ${maxSteps}`;
}

/**
 * 把长路径压缩为末两段，避免卡片溢出。
 */
export function shortenPath(value) {
  if (!value) return "—";
  const parts = String(value).split(/[\\/]+/).filter(Boolean);
  if (parts.length <= 2) return String(value);
  return `…/${parts.slice(-2).join("/")}`;
}

/**
 * 把参数量格式化为 0.81M 这样的短标签。
 */
export function formatParams(value) {
  if (!isNum(value)) return "—";
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
  return String(value);
}

/**
 * 按运行状态生成徽标。
 */
export function statusBadge(status) {
  let key = String(status || "unknown");
  if (!STATUS_LABEL[key]) key = "unknown";
  return el("span", `st st-${key}`, STATUS_LABEL[key]);
}

/**
 * 在指定区域显示成功/错误反馈。
 */
export function showFeedback(id, message, isError) {
  const node = byId(id);
  if (!node) return;
  node.textContent = message || "";
  node.className = `feedback${isError ? " error" : " ok"}`;
  if (message) showToast(isError ? "error" : "ok", message, "", { duration: isError ? 8000 : 3500 });
}

/**
 * 清除指定区域的反馈。
 */
export function clearFeedback(id) {
  const node = byId(id);
  if (node) {
    node.textContent = "";
    node.className = "feedback";
  }
}

/** 请求序号：同一 key 只认最新一次；旧响应（含晚到）一律丢弃。 */
export const requestSeq = new Map();
/**
 * 为某个请求类别分配递增序号（竞态守卫）。
 */
export function nextSeq(key) {
  const seq = (requestSeq.get(key) || 0) + 1;
  requestSeq.set(key, seq);
  return seq;
}
/**
 * 判断响应是否仍属于最新一次请求。
 */
export function isLatestSeq(key, seq) {
  return requestSeq.get(key) === seq;
}
