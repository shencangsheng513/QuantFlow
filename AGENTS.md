# AGENTS.md — quant-platform 操作护栏

**给下一个改动这个仓库的智能体看。** 这些规则是 2026-09-10 交付审计（intended-vs-implemented）的血泪结论，
违反任何一条都会把已修好的洞重新打开。

## 这个服务是什么

A 股量化平台看板 + 模型审批入口。Flask，端口 8770，正在迁移到腾讯云 CloudBase Run。
**它是生产服务，不是本地脚本。**

## 硬规矩（不许违反）

1. **不许出现任何硬编码绝对路径**（`D:/ML_Projects/...` 之类）。
   一律用 `config.py` 导出的 `BASE_DIR` / `LOGS_DIR` / `MODELS_DIR` / `DATA_DIR`。
   → 有过 5 处 `D:/ML_Projects/quant-platform/...`，容器内全部 404。

2. **不许出现任何明文密钥**——数据库密码、API key、token 一律走环境变量。
   `os.environ.get("XXX", "明文默认值")` 这种写法**尤其禁止**：失败是静默的。
   → `config.py.bak` 曾把 MySQL 密码写成默认值，还被 `COPY .` 打进镜像。

3. **新增任何写操作接口（POST/PUT/DELETE）必须加 `@require_key("write")`**。
   → `/api/approve`、`/api/reject` 曾完全裸奔，任何人可替换生产模型。

4. **监听地址不许改成 `127.0.0.1`**，必须是 `0.0.0.0` + 读 `$PORT`。
   安全性由 `require_key` 和网关承担，不是靠监听地址。
   → 曾因 `127.0.0.1` 导致 CloudBase 流量进不来。

5. **不许提交 `*.bak` / `.env`**，`.dockerignore` 已排除，不要绕过。

6. **SQL 必须用参数化 `%s`**，不许字符串拼接。当前全部合规，保持。

7. **不许引入 `subprocess` / `os.system` / `eval`**，当前为零，保持。

8. **不许删测试、也不许改测试让它变绿。** 测试红了就修代码，不是修测试。
   改完安全相关代码要跑 `python tests/_mutation_check.py` 确认测试仍有效
   （前置的 `preflight()` 不绿就没有 5/5 可谈；[SKIP] 与未捕获一律判红）。

9. **本地启动必须 `HOST=127.0.0.1`**。本机网卡挂公网 IP（153.35.55.197），
   `0.0.0.0` 会把看板直接暴露到公网。只有容器/云部署才用 `0.0.0.0`。

## 已知待办（人类部分）

- [ ] **改 MySQL 密码**：旧密码曾以明文留在仓库与镜像中，需轮换。
- [x] ~~补回归测试：目前零测试~~（2026-09-27 实测已完成：`tests/` 59 条 py + `tests/js/` 22 条 js，
  外加 `_mutation_check.py` 5 格变异。**别再新开一套测试文件**，要加往这三层里加。）
- [x] ~~确认流水线触发方式~~（2026-11-15 落地 `src/pipeline_scheduler.py`：支持交易日定时与非阻塞互斥调度；同步落地 `factor_orthogonal.py` 勒夫丁对称正交与 WLS、`causality_guard.py` 时空因果防穿透与 `circuit_breaker.py` SRE 三级熔断，`tests/` 扩充至 107 项测试全绿）。

## 改动后必做

```bash
cd /d/ML_Projects/quant-platform
python -m unittest discover -s tests        # 59 个回归测试（23 原有 + 36 身份链），必须全过
node --test tests/js/*.test.mjs             # 22 条：真 JS 引擎跑看板内联脚本，断言渲染结果
python tests/_mutation_check.py             # 变异测试：5 格全被捕获才算测试有效
```

- **`_mutation_check.py` 的 5/5 曾经全是假的**（2026-09-27 查明）：五格 expect_test 写成裸
  `test_static_guards.TestX`，子进程 cwd 是项目根 → ModuleNotFoundError → 退码 1，
  而驱动把「退码 1」读成「变异被捕获」，一条真测试都没跑过。现在由
  `preflight()`（每格期望测试必须先在干净源码上跑绿、且真用例数 > 0）
  与「锚点消失即判红」撑着；它自己的区分度证明在仓库外：
  `D:/ML_Projects/_plans/req077_mutcheck_probe.py`（13 格，含两格"删掉判红那一句就必须漏成 0"）。

- 身份链（版本号/审批/三态）那 36 条的**区分度证明**在仓库外：
  `D:/ML_Projects/_plans/req069_mutations.py`（24 条变异，逐条改回病灶形状 → 要求对应层变红并点名）。

- `tests/test_static_guards.py`：**零依赖**，只扫源码与配置，任何环境（含容器构建）都能跑。
  → 钉住硬编码路径 / 明文密钥（含 `os.environ.get("X", "明文")` 与 `... or "明文"` 两种藏法）
    / .dockerignore / 写接口装饰器 / 监听地址来源。
- `tests/test_api_auth.py`：Flask test_client 运行时鉴权测试，需要依赖与 .env 齐全，否则自动 skip。
  → 钉住 401 拦截、**正确 key 必须放行**、fail-closed 503。

**改了安全相关代码后，必须重跑变异测试。** 一个永远绿的测试比没测试更危险。

启动：`QUANT_WRITE_API_KEY=<key> python src/web_app.py`
本地启动务必 `HOST=127.0.0.1`（本机有公网 IP，见下）。
