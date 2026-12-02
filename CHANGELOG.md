# Changelog

本文件记录可发布版本的变化、迁移动作与回滚方案。版本号与 `pyproject.toml` /
`minigpt.__version__` 保持一致；发布产物与哈希见 `scripts/release.py` 生成的
`release_manifest.json`。

---

## 1.0.0 — 2026-12-02

首个按「结构审计（R01–R19）+ 全生命周期」收敛后的工程版本。**不含模型能力承诺**：
字符级 demo 仍是教学/方法演示，SFT 输出可能为空或语义错误。

### 安全与正确性（审计 P0）

- **导出安全（R01）**：Bundle 改为「加载校验 → 临时目录构建 → 原子替换」，失败不再
  删除旧产物；拒绝导出到 `runs/ data/ configs/ projects/ tests/ web/ minigpt/ …`
  及 checkpoint 自身目录。
- **包完整性（R02）**：`--verify` 无条件下拒绝 `.pyc/.pyo/__pycache__`、未登记文件与
  MANIFEST 路径逃逸；包内运行器禁止写字节码，执行后仍可校验。
- **采样正确性（R03）**：pure 后端 top-k 改为按 logit 排名保留前 k 再重归一。
- **失败闭锁（R04）**：零次成功优化器更新 → `failed`（不写 `last`、不报完成）；
  mini-run 门禁拒绝零更新与非有限梯度。
- **删除安全（R10）**：强制删除前校验 `status.pid`，进程仍存活则 409。
- **pure 协议（R12）**：补齐重复惩罚 / n-gram 封禁 / 停止序列；`dropout>0` 显式报错。
- **并发与 Windows 文件系统（R14 补强）**：并发 `resume` 在锁内先占 run id，
  `_record_from_disk` 不再用旧磁盘快照覆盖 starting 占位；导出/备份/删除对
  `os.replace`/`rmtree` 的短暂占用做重试，删除后等待 delete-pending 结束。
- **推理生命周期（R18/R11）**：启动失败归还并发槽；Bundle `serve.py` 校验
  Host/Origin/Content-Type；参数对比支持服务端取消并 **kill 在跑的 worker**；
  EOS/停止序列结束原因由流式事件判定，多 token 停止序列整段回退。

### 可信度与工程基线（审计 P1）

- **评估（R07/R08/R17）**：SFT tokenizer 在注入前独立比对；非有限 batch 计数、
  告警并写入报告；评估报告记录 `checkpoint_sha256`，模型卡只采纳匹配的指标。
- **恢复（R13/R14）**：SFT 续训优先用 `last.*` 自包含恢复；历史运行物化扁平
  `resolved_config.json`；同一 run 在进程收尾后可再次续训。
- **数据（R15/R16）**：加载时校验分片大小/sha256；`Config.validate()` 拒绝 NaN/Inf；
  `evaluate.py`/`export.py` 尊重显式 `--project_root`；`prepare_sft.py` 把
  tokenizer.json 复制进 SFT 数据目录，旧 `sft_meta` 的绝对路径可按同名兄弟目录回退。
- **Web（R09/R19）**：`--allow-host` + `MINIGPT_WEB_ALLOW_HOSTS`；通配监听放行 IP
  字面量但拒绝任意域名；坏产物按单条降级，不再拖垮列表。
- **测试与分发（R05/R06）**：测试不再依赖被忽略的 `dist/`；wheel 内置
  `bundle_templates/`、`web/`、`requirements.txt`、`LICENSE`，并有安装冒烟。

### 结构重构

- 后端：`minigpt/web/server.py`（约 2500 行）拆为 `constants.py` / `readers.py` /
  `app.py` / `handler.py` / `server.py`（工厂 + 公开入口），全部 < 2000 行；
  `minigpt.web.server` 继续导出公开名称。
- 前端：`dashboard.js` → `train/state.js` + `train/panels.js`；
  `generation.js` → `generation/state.js` + `generation/pipeline.js`；
  `style.css` → `css/{base,shell,generation,views,train,features,responsive}.css`
  （入口只保留有序 `@import`）。所有前端文件 < 2000 行。
- 守卫：`tests/test_frontend_modules.py`（行数/import 解析/入口契约）、
  `tests/test_spa_runtime.py` + `tests/spa_smoke.mjs`（jsdom 装载真实页面，
  切换 8 个路由，零未捕获异常）。

### 运维、发布与验收

- `scripts/healthcheck.py`：巡检卡死/失败/缺产物/磁盘不足，退出码即告警。
- `scripts/backup_runs.py`：带 MANIFEST 的可验证备份 / 校验 / 原子恢复。
- `scripts/acceptance.py`：生成可归档的验收报告（JSON + Markdown）。
- `scripts/benchmark.py`：数据/torch 训练步/pure 前向/生成/API 性能基线。
- `scripts/release.py`：构建 sdist + wheel + `SHA256SUMS` + `release_manifest.json`
  到 `dist/release-<version>/`，支持哈希复核 `--check` 与显式 `--tag --yes`。
- `scripts/multi_seed_eval.py`：多 seed 评估聚合（mean/std/min/max）。
- `scripts/sft_data_qc.py`：训练前 SFT 数据门禁（空值/重复/切分泄漏/长度分布/tokenizer 覆盖率）。
- **英文 SFT 数据质量**：数学/时间/数量答案从数字改写为英文单词（tokenizer 无数字），
  字符覆盖率 95.6% → 99.98%；重训 300 步后 25 条 test empty 0.40 → 0.00、
  char_F1 0.113 → 0.260。
- `SECURITY.md`：安全审计摘要、部署边界、报告流程；与施工合同 §11 同步。
- `.github/workflows/ci.yml`：lint/compile、Ubuntu×2 + Windows 测试矩阵、覆盖率
  70% 下限、前端 eslint + jsdom 冒烟、可选 dist 漂移检查。

### 不兼容变更与迁移

1. **pure 后端 + `dropout>0` 会直接报错**（此前静默忽略）。
   → 用 `--dropout 0`；内置 `pure_*` 预设已固定为 0。
2. **强制删除**要求 `status.pid` 已退出；心跳过期不再足以删除。
3. **Bundle 内出现字节码会导致 `--verify` 失败**（安全策略）。
   → 删除包内 `__pycache__`；包内 `run.py/serve.py` 已禁止写字节码。
4. **域名/反向代理访问必须加白名单**：`--allow-host <域名>` 或
   `MINIGPT_WEB_ALLOW_HOSTS=a,b`；否则 403。
5. **`requirements.lock.txt` 改为 `--require-hashes` 格式**：
   `python -m pip install --require-hashes -r requirements.lock.txt`。
   锁文件按平台生成，换平台请运行 `python scripts/lock_requirements.py`。
6. **`pyproject.toml` 移除 `dev`(pytest) 可选依赖**：测试统一用标准库 unittest。
7. **后端模块路径**：`DashboardApp` 现在定义在 `minigpt.web.app`、
   路由在 `minigpt.web.handler`、读取层在 `minigpt.web.readers`；
   `from minigpt.web.server import DashboardApp, create_server, ApiError` 保持不变。

### 数据与产物兼容性

- checkpoint 格式 `CHECKPOINT_VERSION` 未变，旧 `.pt` / `.mgckpt` 可继续加载与续训。
- Bundle 格式 `minigpt-bundle-v1` 未变；旧包仍可用 `export.py --verify` 校验
  （但若包内已有 `.pyc`，新校验会拒绝，删除即可）。
- `runs/` 产物向后兼容；新增 `checkpoint_sha256` 字段只影响新评估报告。

### 回滚方案

1. **安装包回滚**：按上一版 `release_manifest.json` 里的文件名与 sha256 取回
   wheel/sdist，`pip install --force-reinstall <wheel>`；不要用“最新”覆盖。
2. **源码回滚**：`git checkout <上一版 tag 或 commit>`，重建虚拟环境后跑
   `python -m unittest discover -s tests` 与 `python scripts/acceptance.py --fast`。
3. **产物回滚**：`runs/` 与 `dist/` 是运行产物，回滚代码不会改动它们；
   Bundle 如被新版本替换过，用发布清单里的哈希确认旧包是否仍在备份中。
4. **数据回滚**：数据格式未变；若曾用新版 `prepare*.py` 重建过数据，
   建议从 `scripts/backup_runs.py` 的备份或原始语料重新生成，并核对 sha256。

### 已知边界（不是缺陷）

- 模型能力：0.81M debug 演示；英文 10M 已完成预训练（best val 1.4052）与
  1000 步 SFT patience 早停（best val 1.3632、test answer PPL 6.06、
  20 样本/3-seed 冒烟），未跑满 2000 步上限、未做正式终评；中文空回答率仍高。
  BPE/子词、HF 兼容、分布式训练为明确非目标。
- 看板无鉴权：仅建议可信内网使用；公网部署需自行加反代鉴权与 TLS。
- 纯后端适合 tiny 训练与无 torch 推理，不适合 0.81M/10M 全量训练。
- 性能基线随机器变化，`runs/_perf/` 里的数字只用于同机对比，不是承诺。
