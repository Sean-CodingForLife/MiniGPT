# 安全与部署边界

本文件是 S10 安全审计的可执行摘要；完整威胁模型与控制项见
[`CONSTRUCTION.md`](CONSTRUCTION.md) §11。适用范围：本仓库默认部署形态——
单机、单用户、仅监听回环地址。**本项目不以登录/多租户/公网产品为目标，
默认无需账号；登录不是缺失项，而是明确的范围边界。**

## 支持的部署形态

| 形态 | 支持 | 要求 |
|---|---|---|
| 本机 `127.0.0.1` 看板 | ✅ | 默认；无需额外配置 |
| 可信内网直连 | ⚠️ | 必须 `--allow-host <域名/IP>`；建议反代加 Basic Auth + TLS |
| 公网直接暴露 | ❌ | 看板没有登录/多租户/审计日志，不应直接暴露 |
| 运行不可信来源的 Bundle | ❌ | `run.py`/`serve.py` 是可执行 Python，只应在信任来源后运行 |

## 已验证的控制

- **Web 请求**：校验 `Host` 头（回环 + 显式白名单；通配监听只放行 IP 字面量）；
  写请求校验 `Origin` 与 `Content-Type: application/json`。
- **路径**：`run_id`/配置名白名单 + `resolve()` 后必须仍在 `runs/`/`configs/` 内；
  静态资源同样约束。
- **推理子进程**：固定命令模板、并发槽位、输出行上限、超时/取消 kill；
  取消对比由 worker 线程轮询事件并终止自己的 Popen，避免并发操作句柄。
- **删除/导出**：强制删除先校验 PID；导出拒绝受保护目录，临时目录构建、
  校验后原子替换，失败保留旧产物。
- **Bundle**：校验 MANIFEST sha256、拒绝未登记文件/字节码/路径逃逸；
  包内运行器禁止写字节码。
- **数据与依赖**：数据分片加载时校验 sha256；`requirements.txt` 精确钉版本，
  `requirements.lock.txt` 全量哈希 + `--require-hashes`。
- **配置**：拒绝 NaN/Inf；训练零成功更新标记 `failed`，非有限梯度不写入。

## 安全回归命令

```powershell
# 审计修复 + 依赖策略 + Bundle 守卫 + Web 边界
.\.venv\Scripts\python.exe -m unittest tests.test_audit_fixes tests.test_dependencies tests.test_bundle_guard tests.test_web -v

# 故障注入：硬杀恢复、损坏 checkpoint、写失败、评估中断、死 PID
.\.venv\Scripts\python.exe -m unittest tests.test_fault_injection -v

# 一键验收（含安全、故障注入、备份恢复演练）
.\.venv\Scripts\python.exe scripts/acceptance.py
```

## 报告安全问题

这是本地教学/研究项目，没有公网漏洞赏金流程。发现安全问题请直接联系仓库维护者，
不要在公开 issue 中贴出可利用细节、真实主机路径或数据集内容。修复流程：

1. 先写最小复现与受影响版本；
2. 加回归测试（优先放在 `tests/test_audit_fixes.py` 或 `tests/test_fault_injection.py`）；
3. 修复后跑 `scripts/acceptance.py` 全量；
4. 在 `CHANGELOG.md` 记录影响、迁移动作与回滚方式；
5. 需要发布时走 `scripts/release.py`，不要手工改 `dist/`。

## 明确不做

公网鉴权、多租户、模型包代码沙箱、模型文件加密、审计级操作日志。需要这些能力时，
应在外层网关/容器平台实现，而不是把看板直接暴露。
