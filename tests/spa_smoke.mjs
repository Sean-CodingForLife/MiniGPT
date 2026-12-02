/* SPA 运行时冒烟：用 jsdom 装载真实 index.html，导入 app.js 后切换全部路由。
 *
 * 目的：拆分 dashboard.js / generation.js / style.css 之后，静态检查（eslint
 * no-undef、import 解析）不足以证明模块真的能加载、初始化不抛错。这个脚本
 * 在无浏览器的 CI 里给出可信的“页面能起来”证据。
 *
 * 依赖：Node 18+ 与 jsdom（仅测试用）：`npm install --no-save jsdom`。
 * 用法：`node tests/spa_smoke.mjs`；有任何错误退出码为 1。
 */

import { JSDOM } from "jsdom";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const html = fs.readFileSync(path.join(root, "web/index.html"), "utf8");
const dom = new JSDOM(html, {
  url: "http://127.0.0.1:8000/",
  pretendToBeVisual: true,
  runScripts: "outside-only",
});
const { window } = dom;

for (const name of ["window", "document", "navigator", "localStorage", "HTMLElement", "Element", "Node", "Event", "CustomEvent", "HashChangeEvent", "getComputedStyle"]) {
  const value = name === "window" ? window : window[name];
  Object.defineProperty(globalThis, name, { value, writable: true, configurable: true });
}
globalThis.getComputedStyle = window.getComputedStyle.bind(window);
globalThis.requestAnimationFrame = (cb) => window.setTimeout(() => cb(Date.now()), 0);
globalThis.cancelAnimationFrame = (id) => window.clearTimeout(id);
globalThis.matchMedia = window.matchMedia?.bind(window) || (() => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
window.HTMLCanvasElement.prototype.getContext = () =>
  new Proxy({}, { get: () => () => ({}) });

const autoObject = () => new Proxy({}, {
  get(target, key) {
    if (key === Symbol.toPrimitive) return () => "";
    if (!(key in target)) target[key] = autoObject();
    return target[key];
  },
  set(target, key, value) { target[key] = value; return true; },
});
globalThis.Chart = class {
  constructor() { this.data = { datasets: [] }; this.options = autoObject(); this.scales = autoObject(); this.canvas = {}; }
  destroy() {}
  update() {}
  resize() {}
};
globalThis.Chart.defaults = autoObject();
globalThis.Chart.register = () => {};
globalThis.Chart.unregister = () => {};

const payload = (data) => Promise.resolve({
  ok: true,
  status: 200,
  json: async () => data,
  text: async () => JSON.stringify(data),
});
globalThis.fetch = (url) => {
  const u = String(url);
  if (u.includes("/api/v1/health")) return payload({ status: "ok", uptime_s: 1, active_jobs: 0, version: "test" });
  if (u.includes("/api/v1/presets")) return payload({ names: ["debug_en"], presets: { debug_en: {} } });
  if (u.includes("/api/v1/system")) return payload({ python: "3.12", torch_available: true, directories: {} });
  if (u.includes("/api/v1/configs")) return payload({ configs: [] });
  if (u.includes("/api/v1/jobs")) return payload({ jobs: [], active: [], count: 0 });
  if (u.includes("/api/v1/runs")) return payload({ runs: [], count: 0 });
  if (u.includes("/api/v1/projects")) return payload({ projects: [], count: 0 });
  if (u.includes("/api/v1/datasets")) return payload({ datasets: [], count: 0 });
  if (u.includes("/api/v1/evaluations")) return payload({ evaluations: [], count: 0 });
  if (u.includes("/api/v1/exports")) return payload({ exports: [], count: 0 });
  return payload({});
};
window.fetch = globalThis.fetch;

const errors = [];
window.addEventListener("error", (event) => errors.push(String(event.error || event.message)));
process.on("unhandledRejection", (reason) => errors.push("unhandledRejection: " + String(reason)));

await import(pathToFileURL(path.join(root, "web/app.js")).href);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
await wait(300);

const routes = ["#/data", "#/pretrain", "#/sft", "#/eval", "#/generate", "#/compare", "#/export", "#/projects"];
for (const route of routes) {
  window.location.hash = route;
  window.dispatchEvent(new window.HashChangeEvent("hashchange"));
  await wait(120);
}

console.log("ERRORS=" + JSON.stringify(errors));
console.log("FINAL_ROUTE=" + window.location.hash);
console.log("TITLE=" + window.document.title);
process.exit(errors.length ? 1 : 0);
