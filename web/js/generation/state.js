/* 生成视图的共享状态、状态文案与纯格式化工具。
 *
 * 播放引擎、时间轴/采样流水线、注意力面板与参数对比都读同一份 `state`；
 * 单独成模块后，拆分文件不需要事件总线，也不会出现两份状态。
 */
import { byId, el } from "../ui.js";

/** 同时保留的分支上限（多了面板放不下，也容易看晕）。 */
export const MAX_BRANCHES = 8;
/** 每步向前裁剪的上下文长度，与后端 max_context 默认值一致。 */
export const MAX_CONTEXT = 32;
/** 1× 时每个 token 的揭示间隔 */
export const BASE_REVEAL_MS = 220;

export const state = {
  runs: [],
  branches: [],
  activeId: 0,
  selected: null,
  follow: true,
  running: false,
  layer: 0,
  head: 0,
  seq: 0,
  attentionDemo: null,
  visible: false,
  // 播放引擎：推理实时完成并缓存，UI 按速度逐 token 揭示。
  play: {
    speed: 0.5,
    paused: false,
    revealed: 0,
    timer: null,
    lastReplay: null,
    finished: false,
  },
  // 增量渲染游标
  stripRendered: 0,
  outputRendered: 0,
  outputBranchId: 0,
  stripBranchId: 0,
  pipelineKey: "",
};

export const STATUS_LABEL = {
  idle: "未开始",
  running: "生成中",
  done: "完成",
  stopped: "已停止",
  error: "出错",
};

/* ------------------------------------------------------------------ 小工具 */
export const element = el;

/**
 * 生成弱化提示文本节点。
 */
export function muted(text) {
  return element("p", "muted", text);
}

/**
 * 格式化小数，非法值显示占位符。
 */
export function fmt(value, digits = 4) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "?";
}

/** 百分比显示：大的值给 1 位小数，小的值给更多小数，避免全是 0.0%。 */
export function pct(value) {
  const number = Number(value);
  if (!Number.isFinite(number) || number <= 0) return "0";
  if (number >= 0.1) return `${(number * 100).toFixed(1)}%`;
  return `${(number * 100).toFixed(number >= 0.01 ? 2 : 3)}%`;
}

/** 把 token 的可读表示还原成真实字符（后端用 Python 风格转义）。 */
export function tokenText(raw) {
  const text = raw === undefined || raw === null ? "" : String(raw);
  if (/^\\u[0-9a-fA-F]{4}$/.test(text)) {
    return String.fromCharCode(parseInt(text.slice(2), 16));
  }
  const escapes = { "\\n": "\n", "\\r": "\r", "\\t": "\t", "\\\\": "\\" };
  return Object.prototype.hasOwnProperty.call(escapes, text) ? escapes[text] : text;
}

/** 短标签：空白/控制字符换成可见符号，长的截断。 */
export function tokenLabel(raw) {
  const text = tokenText(raw);
  if (text === "") return "∅";
  if (text === " ") return "␠";
  if (text === "\n") return "↵";
  if (text === "\r") return "␍";
  if (text === "\t") return "⇥";
  if (text.startsWith("<") && text.endsWith(">")) return text;
  return text.length > 4 ? `${text.slice(0, 4)}…` : text;
}

/** 概率色带从 CSS 变量取端点色，亮暗主题自动跟随。 */
export let probStops = null;
/**
 * 按相对概率生成颜色。
 */
export function resetProbColorCache() {
  probStops = null;
}

/**
 * 按相对概率生成颜色。
 */
export function probColor(relative) {
  if (!probStops) {
    const style = getComputedStyle(document.documentElement);
    const parse = (name, fallback) => {
      const raw = style.getPropertyValue(name).trim() || fallback;
      const m = raw.match(/^#([0-9a-f]{6})$/i);
      if (!m) return fallback;
      const hex = m[1];
      return [parseInt(hex.slice(0, 2), 16), parseInt(hex.slice(2, 4), 16), parseInt(hex.slice(4, 6), 16)];
    };
    probStops = [parse("--prob-low", [217, 122, 114]), parse("--prob-mid", [211, 164, 78]), parse("--prob-high", [95, 184, 143])];
  }
  const value = Math.max(0, Math.min(1, Number(relative) || 0));
  const x = value * 2;
  const i = Math.min(1, Math.floor(x));
  const f = x - i;
  const a = probStops[i];
  const b = probStops[i + 1];
  const c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/** 选中概率相对该步最高概率的比值：越接近 1 说明越接近“最优候选”。 */
export function stepRelative(step) {
  const top1 =
    step.sampling && Number.isFinite(Number(step.sampling.top1_prob))
      ? Number(step.sampling.top1_prob)
      : Number(step.prob);
  if (!(top1 > 0)) return 1;
  return Math.max(0, Math.min(1, Number(step.prob) / top1));
}

export function clampIndex(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

/* ------------------------------------------------------------------ 状态 */
export function activeBranch() {
  return state.branches.find((branch) => branch.id === state.activeId) || null;
}

/** 当前分支已揭示（可见）的步数：播放进度与已缓冲步数取小。 */
export function visibleCount(branch) {
  const b = branch || activeBranch();
  if (!b) return 0;
  return Math.min(state.play.revealed, b.steps.length);
}

/**
 * 返回当前选中的生成步骤。
 */
export function selectedStep() {
  const branch = activeBranch();
  const visible = visibleCount(branch);
  if (!branch || !visible) return null;
  const wanted = state.selected === null ? visible : Math.min(state.selected, visible);
  const pool = branch.steps.slice(0, visible);
  return pool.find((step) => step.step === wanted) || pool[pool.length - 1];
}

export function setStatus(text, isError = false) {
  const node = byId("gen-status");
  if (!node) return;
  node.textContent = text || "";
  node.classList.toggle("error", Boolean(isError));
}

/**
 * 更新生成进度文本。
 */
export function setProgress(text) {
  const node = byId("gen-strip-progress");
  if (node) node.textContent = text;
}
