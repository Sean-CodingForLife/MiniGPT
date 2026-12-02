/* 前端静态检查配置（CI 与本地共用）：只查“一定是 bug”的规则。
 *
 * 依赖只在开发/CI 安装：`npm install --no-save eslint globals jsdom`。
 * 用法：`npx eslint --config tests/eslint.config.mjs web/app.js web/js`
 */
import globals from "globals";

export default [
  {
    files: ["**/*.js"],
    languageOptions: {
      ecmaVersion: 2023,
      sourceType: "module",
      globals: { ...globals.browser, Chart: "readonly" },
    },
    rules: {
      "no-undef": "error",
      "no-redeclare": "error",
      "no-dupe-keys": "error",
      "no-unreachable": "error",
      "no-unused-vars": ["warn", { varsIgnorePattern: "^_", args: "none" }],
    },
  },
];
