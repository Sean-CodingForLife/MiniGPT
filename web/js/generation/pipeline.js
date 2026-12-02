/* 生成视图 ① 时间轴 + ② 采样流水线：只读渲染，不发起请求。
 *
 * 依赖共享状态（当前分支/已揭示步数/选中步）与纯格式化工具；渲染是增量的，
 * 不会随 token 数全量重绘时间轴。
 */
import { byId } from "../ui.js";
import {
  state, element, activeBranch, visibleCount, selectedStep,
  muted, fmt, pct, tokenLabel, probColor, stepRelative, setProgress,
} from "./state.js";

/* ------------------------------------------------------------------ ① 时间轴 */
export function chipFor(step) {
  const chip = element("button", "gen-chip");
  chip.type = "button";
  chip.dataset.step = String(step.step);
  if (step.finished) chip.classList.add("eos");
  const color = probColor(stepRelative(step));
  chip.title = `#${step.step} 选中 ${tokenLabel(step.token)} · p=${fmt(step.prob)}${step.elapsed_ms ? ` · ${fmt(step.elapsed_ms, 1)} ms` : ""}`;
  chip.appendChild(element("span", "gen-chip-index", `#${step.step}`));
  const token = element("span", "gen-chip-token", tokenLabel(step.token));
  token.style.color = color;
  chip.appendChild(token);
  const bar = element("span", "gen-chip-bar");
  const fill = element("span", "gen-chip-bar-fill");
  fill.style.width = `${Math.max(2, Math.round(stepRelative(step) * 100))}%`;
  fill.style.background = color;
  bar.appendChild(fill);
  chip.appendChild(bar);
  chip.appendChild(element("span", "gen-chip-prob", `p ${pct(step.prob)}`));
  return chip;
}

/**
 * 重建 token 芯片条。
 */
export function rebuildStrip() {
  const root = byId("gen-strip");
  if (!root) return;
  root.replaceChildren();
  state.stripRendered = 0;
  state.stripBranchId = state.activeId;
  const branch = activeBranch();
  if (!branch || (!branch.steps.length && !(branch.meta && branch.meta.forced_tokens))) {
    root.appendChild(muted("生成后每个 token 会出现在这里；颜色越绿表示该步越接近最高概率候选。"));
    if (branch) setProgress(`第 0 / ${branch.params.max_new_tokens} 步`);
    return;
  }
  appendPinnedChips(root, branch);
  syncStrip();
}

/** 增量同步：只追加新揭示的 chip；分支切换或回退时全量重建。 */
export function syncStrip() {
  const root = byId("gen-strip");
  const branch = activeBranch();
  if (!root || !branch) return;
  if (state.stripBranchId !== branch.id) {
    rebuildStrip();
    return;
  }
  const visible = visibleCount(branch);
  if (visible < state.stripRendered) {
    rebuildStrip();
    return;
  }
  if (visible === state.stripRendered) {
    markStripActive();
    return;
  }
  const placeholder = root.querySelector("p.muted");
  if (placeholder) placeholder.remove();
  if (!root.querySelector(".gen-pin-group")) appendPinnedChips(root, branch);
  for (let i = state.stripRendered; i < visible; i += 1) {
    root.appendChild(chipFor(branch.steps[i]));
  }
  state.stripRendered = visible;
  markStripActive();
  if (state.follow) requestAnimationFrame(() => { root.scrollLeft = root.scrollWidth; });
}

/** 分支固定前缀（改选/重抽时锁定的 token）以只读 chip 显示在最左边。 */
export function appendPinnedChips(root, branch) {
  const forced = (branch.meta && branch.meta.forced_tokens) || [];
  if (!forced.length) return;
  const group = element("span", "gen-pin-group");
  group.appendChild(element("span", "gen-pin-label", `固定前缀 ${forced.length}`));
  const chips = element("span", "gen-pin-chips");
  forced.forEach((token, index) => {
    const chip = element("span", "gen-chip pinned", "");
    chip.title = `分支创建时固定的第 ${index + 1} 个 token：${tokenLabel(token)}`;
    chip.appendChild(element("span", "gen-chip-index", `固定${index + 1}`));
    chip.appendChild(element("span", "gen-chip-token", tokenLabel(token)));
    chips.appendChild(chip);
  });
  group.appendChild(chips);
  root.appendChild(group);
}

/**
 * 标记当前激活芯片。
 */
export function markStripActive() {
  const root = byId("gen-strip");
  if (!root) return;
  const selected = selectedStep();
  root.querySelectorAll(".gen-chip").forEach((chip) => {
    chip.classList.toggle("active", Boolean(selected) && chip.dataset.step === String(selected.step));
  });
  const followBtn = byId("gen-follow-btn");
  if (followBtn) followBtn.hidden = state.follow;
}

/* --------------------------------------------------------------- ② 采样流水线 */
export function renderPipeline() {
  const root = byId("gen-pipeline");
  const title = byId("gen-step-title");
  if (!root) return;
  const step = selectedStep();
  const branch = activeBranch();
  const key = step && step.sampling ? `${branch.id}:${step.step}` : "";
  if (key === state.pipelineKey) return;
  state.pipelineKey = key;
  if (!step || !step.sampling) {
    root.replaceChildren(muted("生成后这里显示：候选概率 → 温度 → top-k → top-p → 随机落点 → 选中 token。"));
    if (title) title.textContent = "等待生成";
    return;
  }
  const sampling = step.sampling;
  if (title) {
    title.textContent = `第 ${step.step} 步 · 选中 ${tokenLabel(step.token)} · p=${fmt(step.prob)} · ${fmt(step.elapsed_ms, 1)} ms`;
  }
  root.replaceChildren();
  root.appendChild(pipelineSummary(step, sampling));
  root.appendChild(pipelineTable(step, sampling));
  root.appendChild(pipelineAxis(sampling));
}

/**
 * 汇总一步的采样过程（温度/top-k/top-p）。
 */
export function pipelineSummary(step, sampling) {
  const box = element("div", "gen-sum");
  const sum = (label, value, extraClass) => {
    const span = element("span", extraClass || "", "");
    span.appendChild(element("b", "", label));
    span.appendChild(document.createTextNode(value));
    return span;
  };
  box.appendChild(sum("模式", sampling.mode === "greedy" ? "贪心（T=0，直接取最大）" : "采样（按概率抽签）"));
  box.appendChild(sum("temperature", fmt(sampling.temperature, 2)));
  if (sampling.filters_applied === false) {
    box.appendChild(sum("截断", "未使用（贪心直接取最大，不看 top-k/top-p）"));
  } else {
    box.appendChild(sum("top_k", String(sampling.top_k)));
    box.appendChild(sum("top_p", fmt(sampling.top_p, 2)));
    box.appendChild(
      sum("核内候选", `${sampling.nucleus_count} 个 / 词表 ${sampling.vocab_size}，质量 ${fmt(sampling.nucleus_mass, 3)}`),
    );
  }
  box.appendChild(sum("熵", `${fmt(sampling.entropy_bits, 3)} bit`));
  box.appendChild(sum("top1", pct(sampling.top1_prob)));
  box.appendChild(sum("选中概率", pct(step.prob), "gen-sum-chosen"));
  if (sampling.top_k_threshold_logit !== null && sampling.top_k_threshold_logit !== undefined) {
    box.appendChild(sum("top-k 门槛 logit", fmt(sampling.top_k_threshold_logit, 3)));
  }
  const reroll = element("button", "gen-mini-btn", "重抽这一步");
  reroll.type = "button";
  reroll.dataset.reroll = String(step.step);
  box.appendChild(reroll);
  return box;
}

/**
 * 把采样步骤渲染成表格。
 */
export function pipelineTable(step, sampling) {
  const box = element("div");
  const legend = element("div", "gen-stage-legend");
  ["候选 token", "T=1", "温度后", "top-k 后", "top-p 后", "最终概率", "操作"].forEach((text) => {
    legend.appendChild(element("span", "", text));
  });
  box.appendChild(legend);

  const candidates = sampling.candidates || [];
  const maxRaw = Math.max(1e-9, ...candidates.map((candidate) => candidate.prob_raw));
  const list = element("div", "gen-cand-list");
  candidates.forEach((candidate) => {
    const row = element("div", "gen-cand-row");
    if (candidate.chosen) row.classList.add("chosen");
    if (!candidate.in_top_k) row.classList.add("out-k");
    else if (!candidate.in_top_p) row.classList.add("out-p");
    row.title = `token_id=${candidate.token_id} · logit=${fmt(candidate.logit, 3)} · 区间 [${fmt(candidate.cum_low, 3)}, ${fmt(candidate.cum_high, 3)})`;
    row.appendChild(element("span", "gen-cand-token", tokenLabel(candidate.token)));
    row.appendChild(cell(candidate.prob_t1, "T=1"));
    row.appendChild(cell(candidate.prob_raw, "温度后"));
    row.appendChild(cell(candidate.prob_top_k, "top-k"));
    row.appendChild(cell(candidate.prob_final, "最终"));
    const bar = element("span", "gen-cand-bar");
    const fill = element("span", "gen-cand-bar-fill" + (candidate.chosen ? " chosen" : ""));
    fill.style.width = `${Math.max(1, Math.round((candidate.prob_final / Math.max(1e-9, sampling.top1_prob)) * 100))}%`;
    bar.appendChild(fill);
    bar.title = `原始概率条相对最大值（${pct(maxRaw)} 表示该列最大）`;
    row.appendChild(bar);
    const action = element("span", "gen-cand-action");
    const use = element("button", "gen-mini-btn", "续写");
    use.type = "button";
    use.dataset.branchToken = String(candidate.token_id);
    use.dataset.step = String(step.step);
    use.title = `固定这一步为 ${tokenLabel(candidate.token)}，作为新分支继续生成`;
    action.appendChild(use);
    row.appendChild(action);
    list.appendChild(row);
  });
  box.appendChild(list);
  return box;
}

/**
 * 渲染流水线表格单元格。
 */
export function cell(value, label) {
  const node = element("span", "gen-cand-cell", pct(value));
  if (label) node.dataset.label = label;
  if (!(Number(value) > 0)) node.classList.add("zero");
  return node;
}

/**
 * 绘制采样阈值轴与候选分布。
 */
export function pipelineAxis(sampling) {
  const box = element("div", "gen-axis");
  const head = element("div", "gen-axis-head");
  head.appendChild(element("span", "", "累积分布：把最终概率按 token id 累加，随机数 u 落在哪个区间就选哪个 token"));
  const u = sampling.u;
  head.appendChild(
    element(
      "span",
      "",
      u === null || u === undefined
        ? "贪心模式：没有随机数"
        : `u = ${fmt(u, 4)} → 选中 ${tokenLabel(sampling.candidates.find((c) => c.chosen)?.token)} 的区间 [${fmt(sampling.chosen_cum_low, 3)}, ${fmt(sampling.chosen_cum_high, 3)})`,
    ),
  );
  box.appendChild(head);

  const track = element("div", "gen-axis-track");
  const segments = sampling.nucleus_segments || [];
  if (segments.length) {
    segments.forEach((segment) => {
      const node = element("span", "gen-axis-seg" + (segment.chosen ? " chosen" : ""));
      node.style.left = `${segment.cum_low * 100}%`;
      node.style.width = `${Math.max(0.25, (segment.cum_high - segment.cum_low) * 100)}%`;
      node.style.background = probColor(segment.prob / Math.max(1e-9, sampling.top1_prob));
      node.title = `token_id=${segment.token_id} ${tokenLabel(segment.token)} p=${pct(segment.prob)} 区间 [${fmt(segment.cum_low, 3)}, ${fmt(segment.cum_high, 3)})`;
      track.appendChild(node);
    });
  } else {
    const node = element("span", "gen-axis-seg chosen");
    node.style.left = `${sampling.chosen_cum_low * 100}%`;
    node.style.width = `${Math.max(0.5, (sampling.chosen_cum_high - sampling.chosen_cum_low) * 100)}%`;
    node.style.background = probColor(1);
    track.appendChild(node);
  }
  if (u !== null && u !== undefined) {
    const marker = element("span", "gen-axis-u");
    marker.style.left = `${u * 100}%`;
    marker.title = `u = ${fmt(u, 4)}`;
    track.appendChild(marker);
  }
  box.appendChild(track);

  const scale = element("div", "gen-axis-scale");
  scale.appendChild(element("span", "", "0"));
  scale.appendChild(
    element(
      "span",
      "",
      segments.length ? `核内 ${segments.length} 段（按 token id 顺序）` : `核太大（${sampling.nucleus_count} 个），只画出选中区间`,
    ),
  );
  scale.appendChild(element("span", "", "1"));
  box.appendChild(scale);
  return box;
}
