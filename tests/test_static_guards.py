"""静态守卫 —— 零依赖，任何环境都能跑（含容器构建阶段）。

钉住 2026-09-10 修掉的洞。这批测试**刻意不 import 项目模块**：
它们只扫源码与配置文件，因此在没有数据库、没有 .env 的环境里也能跑，
可以作为 CI / 容器构建的第一道闸。

运行： python -m unittest tests.test_static_guards -v
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 硬编码 Windows 绝对路径（容器内必然失效）
ABS_PATH = re.compile(r'["\']D:[/\\]', re.IGNORECASE)
# 明文密钥赋值：password/key/token = "非空且非环境变量引用"
SECRET = re.compile(
    r'(?:password|passwd|secret|api_key|apikey|token)\s*["\']?\s*[:=]\s*["\']([^"\']+)["\']',
    re.IGNORECASE,
)
# os.environ.get("X", "字面量") / os.environ.get("X") or "字面量"
# —— 当年事故就是这个形状： SECRET 的 `startswith("os.")` 豁免会把它整个放过。
ENV_LITERAL_DEFAULT = re.compile(
    r'''os\.(?:environ\.get|getenv)\(\s*["'][^"']+["']\s*(?:,\s*["']([^"']*)["']\s*\)|\)\s*or\s*["']([^"']*)["'])''',
)


def _code_lines(path):
    """读文件，去掉整行注释与行尾注释，避免把注释里的示例字符串当代码。"""
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        code = line.split("#", 1)[0]
        out.append((i, code))
    return out


SECRET_KW = re.compile(r'(?:password|passwd|secret|api_key|apikey|token)', re.IGNORECASE)


def _secret_literal(code):
    """这一行是否把明文密钥写进了代码？是则返回那段字面量，否则 None。

    纯函数（只吃一行代码），便于真值表用例直接钉住每条豁免的边界。
    两条口径并行，缺一不可：SECRET 只认「关键字 + =/: + 引号」的形状，
    `token = os.environ.get("X") or "明文"` 它看不见；而当年事故
    `"password": os.environ.get("MYSQL_PASSWORD", "明文")` 又被旧的
    「以 os. 开头就豁免」整支放过 —— 两个洞分别由 ENV_LITERAL_DEFAULT 和这段补。
    """
    m = SECRET.search(code)
    if m:
        value = m.group(1)
        # 允许空值、环境变量占位、格式化占位（字面量默认值由下面一段单独查）
        if value and not (value.startswith(("os.", "{", "$")) or "environ" in value):
            return value
    if SECRET_KW.search(code):
        for d in ENV_LITERAL_DEFAULT.finditer(code):
            if d.group(1) or d.group(2):
                return d.group(1) or d.group(2)
    return None


def _py_files():
    for p in ROOT.rglob("*.py"):
        if "__pycache__" in p.parts or "tests" in p.parts:
            continue
        yield p


class TestNoHardcodedAbsolutePaths(unittest.TestCase):
    """H2：曾写死 D:/ML_Projects/... 共 5 处，容器内接口全 404。"""

    def test_no_windows_absolute_path_in_code(self):
        offenders = []
        for f in _py_files():
            for lineno, code in _code_lines(f):
                if ABS_PATH.search(code):
                    offenders.append(f"{f.relative_to(ROOT)}:{lineno}  {code.strip()[:80]}")
        self.assertEqual([], offenders,
                         "发现硬编码 Windows 绝对路径，容器内会失效。请用 config.py 的 BASE_DIR/LOGS_DIR/MODELS_DIR。")


class TestNoPlaintextSecrets(unittest.TestCase):
    """C2：config.py.bak 曾把 MySQL 明文密码写进 os.environ.get 默认值，并被 COPY 进镜像。"""

    def test_no_plaintext_secret_in_code(self):
        offenders = []
        for f in list(_py_files()) + list(ROOT.glob("*.bak")):
            for lineno, code in _code_lines(f):
                lit = _secret_literal(code)
                if lit:
                    offenders.append(f"{f.relative_to(ROOT)}:{lineno}  {code.strip()[:80]}")
        self.assertEqual([], offenders,
                         "发现明文密钥。一律走环境变量，禁止 os.environ.get(..., '明文默认值')。")

    def test_secret_literal_truth_table(self):
        """豁免边界要能被钉住：当年事故就是「走环境变量」那一支里带了明文默认值。"""
        RED = [
            ('    "password": os.environ.get("MYSQL_PASSWORD", "LeakedPassword123"),',
             "事故原句：env 默认值里的明文"),
            ('API_TOKEN = os.environ.get("Q_TOKEN") or "abc123",', "or 写法同义"),
            ('    password = "hunter2"', "裸字面量赋值"),
        ]
        WHITE = [
            '    "password": os.environ.get("MYSQL_PASSWORD", ""),',
            'WRITE_API_KEY = os.environ.get("QUANT_WRITE_API_KEY", "")',
            '    host = os.environ.get("HOST", "0.0.0.0")',   # 非密钥名，不参赛
        ]
        for line, why in RED:
            self.assertTrue(_secret_literal(line), f"{why}：'{line.strip()}' 被判成了合法")
        for line in WHITE:
            self.assertIsNone(_secret_literal(line), f"误伤：'{line.strip()}'")


class TestDockerignoreBlocksSecrets(unittest.TestCase):
    """C2 的镜像侧防线：.bak 与 .env 不得进入构建上下文。"""

    REQUIRED = ("*.bak", ".env")

    def test_dockerignore_exists(self):
        self.assertTrue((ROOT / ".dockerignore").exists(),
                        "缺少 .dockerignore —— 敏感文件会被 COPY 进镜像。")

    def test_dockerignore_has_required_entries(self):
        path = ROOT / ".dockerignore"
        if not path.exists():
            self.skipTest(".dockerignore 不存在（上一个用例已报错）")
        content = path.read_text(encoding="utf-8")
        missing = [e for e in self.REQUIRED
                   if not any(line.strip() == e for line in content.splitlines())]
        self.assertEqual([], missing, f".dockerignore 缺少条目: {missing}")


class TestWriteEndpointsAreGuarded(unittest.TestCase):
    """C1：/api/approve、/api/reject 曾完全裸奔，任何人可替换生产模型。"""

    WRITE_ENDPOINTS = ("api_approve", "api_reject", "api_run_pipeline")

    def _web_app_source(self):
        return (ROOT / "src" / "web_app.py").read_text(encoding="utf-8")

    def test_require_key_decorator_present(self):
        src = self._web_app_source()
        for fn in self.WRITE_ENDPOINTS:
            # 找到函数定义，检查其上方紧邻的装饰器
            m = re.search(r'((?:@[^\n]+\n)*)def ' + fn + r'\b', src)
            self.assertIsNotNone(m, f"找不到 {fn} 的定义")
            decorators = m.group(1)
            self.assertIn("require_key", decorators,
                          f"{fn} 缺少 @require_key('write') —— 写接口会重新裸奔。")

    def test_require_key_is_fail_closed(self):
        """未配置密钥时必须拒绝（503），而不是放行。"""
        src = self._web_app_source()
        block = re.search(r'def require_key.*?(?=\n(?:@app|def |class ))', src, re.S)
        self.assertIsNotNone(block, "找不到 require_key 定义")
        self.assertIn("503", block.group(0),
                      "require_key 未实现 fail-closed —— 忘记配密钥时会放行写请求。")


class TestListenAddressFromEnv(unittest.TestCase):
    """H1：曾写死 127.0.0.1（CloudBase 流量进不来）/ 0.0.0.0（本机公网 IP 暴露）。"""

    def test_host_and_port_read_from_env(self):
        src = (ROOT / "src" / "web_app.py").read_text(encoding="utf-8")
        main = src.split('if __name__ == "__main__":')[-1]
        self.assertIn('os.environ.get("HOST"', main,
                      "监听地址未读 $HOST —— 容器(0.0.0.0)与本地(127.0.0.1)无法区分。")
        self.assertIn('os.environ.get("PORT"', main,
                      "端口未读 $PORT —— CloudBase Run 注入的端口会被忽略。")

    def test_no_hardcoded_bind_address(self):
        src = (ROOT / "src" / "web_app.py").read_text(encoding="utf-8")
        main = src.split('if __name__ == "__main__":')[-1]
        self.assertNotIn('app.run(host="127.0.0.1"', main,
                         "监听地址又写死成 127.0.0.1 了 —— 容器里外部流量会进不来。")


class TestNoShellOrEval(unittest.TestCase):
    """硬规矩：不许引入 subprocess / os.system / eval。2026-09-13 补。

    ALLOWLIST 记本项目**已验证的合法用法**（文件 → 允许的类型）；**eval 永不放行**。
    往 ALLOWLIST 加东西必须写清理由。本项目当前为空。
    """

    ALLOWLIST = {
        # 桌面独立应用壳：用于非控制台环境拉起后台 FastAPI 服务及本地独立 Chromium/Edge App 窗口
        "desktop_app.py": ("subprocess",),
    }
    PATTERNS = (
        # 不匹配裸词 subprocess：会把 docstring 里「提到」subprocess 的行也判违规
        # （2026-09-13 探针自爆验证过）。真实使用必然带 `import` 或 `.`。
        (re.compile(r'\b(?:import|from)\s+subprocess\b|\bsubprocess\s*\.'
                    r'|\bos\.system\s*\(|\bos\.popen\s*\(|\bcommands\.getoutput\s*\('),
         "subprocess"),
        (re.compile(r'(?<![.\w])eval\s*\(|(?<![.\w])exec\s*\('), "eval"),
    )

    def test_no_shell_or_eval(self):
        offenders = []
        for f in _py_files():
            # as_posix()：Windows 下 str(relative_to) 是反斜杠，白名单会匹配不上
            rel = f.relative_to(ROOT).as_posix()
            allowed = self.ALLOWLIST.get(rel, ())
            for ln, code in _code_lines(f):
                for pat, kind in self.PATTERNS:
                    if kind in allowed:
                        continue
                    if pat.search(code):
                        offenders.append(f"{rel}:{ln} [{kind}]: {code.strip()[:60]}")
        self.assertEqual([], offenders,
                         "引入了未在白名单内的 shell/eval（eval 一律不放行）。")


class TestSqlIsParameterized(unittest.TestCase):
    """SQL 的「值」必须参数化 %s。2026-09-13 补。

    两级判定：`%` 拼接 / `.format()` = fail；f-string = warning。
    本项目 `src/data_fetcher.py:151/171`、`expand_data*.py` 共 6 处 f-string 是
    **拼表名**（CREATE TABLE IF NOT EXISTS {table}）且值走 %s —— 正确写法，故只提示不阻断。
    """

    FAIL_PATTERNS = (
        (re.compile(r'execute\w*\s*\([^\n]{0,200}?\.format\s*\('), ".format()"),
        (re.compile(r'execute\w*\s*\([^\n]{0,200}?["\']\s*%\s*[\(\w]'), "% 拼接"),
    )
    WARN_FSTRING = re.compile(r'execute\w*\s*\(\s*[fF]["\']')

    def test_no_sql_value_concatenation(self):
        offenders = []
        for f in _py_files():
            for ln, code in _code_lines(f):
                for pat, kind in self.FAIL_PATTERNS:
                    if pat.search(code):
                        offenders.append(
                            f"{f.relative_to(ROOT)}:{ln} [{kind}]: {code.strip()[:60]}"
                        )
        self.assertEqual([], offenders, "SQL 值出现拼接 —— 必须改参数化 %s。")

    def test_fstring_sql_listed_for_review(self):
        hits = []
        for f in _py_files():
            for ln, code in _code_lines(f):
                if self.WARN_FSTRING.search(code):
                    hits.append(f"{f.relative_to(ROOT)}:{ln}")
        if hits:
            print("\n[WARN] f-string SQL —— 仅允许拼「表名/占位符」，值必须走 %s；表名建议白名单校验：")
            for h in hits:
                print("  " + h)


_JS_FUNC_HEAD = re.compile(r'^        (?:async )?function (\w+)\(', re.M)


def _js_code_lines(src):
    """页内脚本去掉**整行注释**后的文本。

    计数闸不能把注释里的 `return;` 当成一个出口——本仓那两处病灶原话就写在注释里。
    只处理整行注释；行尾注释里的关键字仍会被数到，下面的判据不依赖那种计数。
    """
    keep = [ln for ln in src.splitlines()
            if not ln.strip().startswith(("//", "/*", "*"))]
    return "\n".join(keep)


def _js_func(code, name):
    """按顶层函数头（8 空格缩进）切片，取出那个函数的源码体。"""
    heads = [(m.start(), m.group(1)) for m in _JS_FUNC_HEAD.finditer(code)]
    hit = [i for i, (_, n) in enumerate(heads) if n == name]
    if len(hit) != 1:
        raise AssertionError(
            f"页内顶层函数 {name} 命中 {len(hit)} 次（要恰好 1 次）"
            f"——0 次说明它搬家了、这条闸正在测空气；多次说明取的不是那一个")
    start = heads[hit[0]][0]
    rest = heads[hit[0] + 1:]
    return code[start:rest[0][0]] if rest else code[start:]


class TestFeatimpThreeState(unittest.TestCase):
    """特征重要性那一格（REQ-20260927-084）：三种塌陷不许回来。

    刻意写成**计数闸**而不是"不许出现某句话"的否定式文本闸：
    否定式只拦得住我此刻想到的那一种改法，计数式拦的是"少了一处"这个动作本身。
    语义类判断（这一格该说什么话）在 tests/js/dashboard_featimp.test.mjs 里真跑，
    这里只钉结构：结构一变，那份行为守卫就抠不到函数、当场报错。
    """

    PAGE = ROOT / "dashboard" / "index.html"
    API = ROOT / "src" / "web_app.py"
    GATE = ROOT.parent / ".githooks" / "pre_commit_gate.py"

    def test_every_exit_of_the_loader_writes_the_container(self):
        """旧病灶：`if (!features.length) return;` —— 不写容器就把卡片留在上一轮/空白。"""
        body = _js_func(_js_code_lines(self.PAGE.read_text(encoding="utf-8")),
                        "loadFeatureImportance")
        writes = body.count("el.innerHTML =")
        exits = body.count("return;")
        self.assertGreaterEqual(writes, 3,
                                f"三条出口（查不了 / 这一轮没有 / 出图）该各写一次容器，实测 {writes}")
        self.assertGreaterEqual(writes, exits + 1,
                                f"有出口没写容器：写 {writes} 次但提前 return {exits} 次")

    def test_verdict_box_is_one_pure_function_that_takes_sides(self):
        """哨兵框内必须是纯函数（守卫能在 node 里单跑它），且每条出口都表态 fault。"""
        src = self.PAGE.read_text(encoding="utf-8")
        for sentinel in ("FEATIMP_VERDICT_START", "FEATIMP_VERDICT_END"):
            self.assertEqual(1, src.count(sentinel),
                             f"哨兵 {sentinel} 出现 {src.count(sentinel)} 次，"
                             f"框不住被测的那一份（行为守卫会抠错东西）")
        box = src.split("FEATIMP_VERDICT_START", 1)[1].split("FEATIMP_VERDICT_END", 1)[0]
        box = _js_code_lines(box)
        self.assertIn("function featImpVerdict(", box, "框里得是那个纯函数本身")
        for bad in ("document.", "innerHTML", "await "):
            self.assertNotIn(bad, box, f"纯函数碰了 {bad!r}：行为守卫就没法脱离 DOM 跑它")
        outs = box.count("return {")
        self.assertGreaterEqual(outs, 5, f"出口少到 {outs} 条：三态大概又被合并了")
        self.assertEqual(outs, box.count("fault:"),
                         "有出口没表态 fault ——「查不了」与「这一轮没有」对旧图的处理相反，"
                         "这一格不许由渲染层猜")

    def test_best_key_is_written_by_backend_and_read_by_frontend(self):
        """跨文件耦合：前端读一个后端不发的键，正是本 REQ 的病灶形状。"""
        api = self.API.read_text(encoding="utf-8")
        page = self.PAGE.read_text(encoding="utf-8")
        self.assertGreaterEqual(api.count("best_key"), 2,
                                "后端只剩一处 best_key：多半是 envelope 或匹配函数被删了")
        self.assertGreaterEqual(page.count("best_key"), 1,
                                "前端不再读 best_key：硬选模型那条路回来了")
        self.assertIn("_featimp_envelope(", api)
        self.assertEqual(1, api.count("return jsonify(_featimp_envelope("),
                         "接口这一层只该有一个出口走 envelope，多一个就会各说各话")

    def test_refresh_chain_does_not_gate_featimp_on_models(self):
        """它曾被挂在 renderModelComparison 尾部：/api/models 一坏，这格无声停在旧轮次。"""
        body = _js_code_lines(self.PAGE.read_text(encoding="utf-8"))
        self.assertEqual(1, _js_func(body, "loadData").count("loadFeatureImportance()"),
                         "loadData 里不许两次或零次刷这一格")
        self.assertEqual(0, _js_func(body, "renderModelComparison").count("loadFeatureImportance"),
                         "又挂回渲染函数里了：刷新链路得独立于 /api/models")

    def test_no_hard_picked_model_key_in_the_page(self):
        """页内不许出现"挑一个模型"的字面量：胜出者只能来自后端算好的 best_key。"""
        offenders = []
        for ln, code in enumerate(self.PAGE.read_text(encoding="utf-8").splitlines(), 1):
            if "'xgboost'" in code or '"xgboost"' in code or "models['" in code \
                    or 'models["' in code:
                offenders.append(f"dashboard/index.html:{ln}: {code.strip()}")
        self.assertEqual([], offenders,
                         f"硬选模型的形状回来了：{offenders}")

    def test_behavior_guard_is_reachable_from_the_gate(self):
        """文件存在 ≠ 门禁跑得到它：glob 收了几个、门禁里有没有那条，都要数。"""
        tests = sorted(p.name for p in (ROOT / "tests" / "js").glob("*.test.mjs"))
        for want in ("dashboard_identity.test.mjs", "dashboard_featimp.test.mjs"):
            self.assertIn(want, tests,
                          f"{want} 不在 node --test 收进口径里（现存 {tests}）：等于没跑")
        gate = self.GATE.read_text(encoding="utf-8") if self.GATE.exists() else ""
        self.assertIn("tests/js/*.test.mjs", gate,
                      "门禁里没有那条 node --test glob：新写的行为守卫等于没跑")


class TestGuardsNotWeakened(unittest.TestCase):
    """不许删测试、也不许改测试让它变绿。2026-09-13 补。
    REQUIRED 是本项目**实际的**守卫清单（注意类名与其他项目不同，别照抄别处）。"""

    REQUIRED = (
        "TestNoHardcodedAbsolutePaths",
        "TestNoPlaintextSecrets",
        "TestDockerignoreBlocksSecrets",
        "TestWriteEndpointsAreGuarded",
        "TestListenAddressFromEnv",
        "TestNoShellOrEval",
        "TestSqlIsParameterized",
        "TestFeatimpThreeState",
    )

    def _src(self):
        return Path(__file__).read_text(encoding="utf-8")

    def test_guard_classes_present(self):
        src = self._src()
        miss = [c for c in self.REQUIRED if f"class {c}(" not in src]
        self.assertEqual([], miss, f"守卫类被删除/改名: {miss} —— 不许删测试让它变绿。")

    def test_no_skip_escape(self):
        # 只拦「装饰器级 skip」（会整体禁用守卫）。不拦运行时 self.skipTest ——
        # 那是条件性跳过，有合法场景（如前置资源缺失），拦了会误杀。
        bad = re.findall(r'@unittest\.(?:skip|expectedFailure)\b', self._src())
        self.assertEqual([], bad, "守卫测试被 skip —— 等于没有守卫。")


if __name__ == "__main__":
    unittest.main(verbosity=2)
