"""变异测试：故意把洞改回去，验证回归测试确实会变红。

一个永远通过的测试比没有测试更危险 —— 它会给出虚假的安全感。
用法：python tests/_mutation_check.py

选择器一律写全路径 `tests.test_static_guards.TestX`：子进程 cwd 是项目根，
裸 `test_static_guards.TestX` 是 ModuleNotFoundError（unittest 会把它包成
_FailedTest 跑 1 条再退 1）—— 而「退 1」在本文件里等于「被捕获」，
2026-09-27 实测：这样写时 5/5 全绿，全是加载失败顶出来的假绿。
所以另有 preflight()：每格 expect_test 必须先在**干净源码**上真的跑绿。

用法二：`python tests/_mutation_check.py --inventory` —— 只读清点（见 inventory()），
提交门禁跑的是这一格，不是整节电池。
"""

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

MUTATIONS = [
    {
        # 锚点是 LOG_PATH 的定义行本身（原先指 `log_path = LOG_PATH` 这个局部变量，
        # REQ-069 重写后它不存在了 —— 锚点会静默消失，见本文件对 [SKIP] 的判红）
        "name": "H2 把硬编码路径改回去",
        "file": "src/web_app.py",
        "old": 'LOG_PATH = os.path.join(LOGS_DIR, "pipeline_log.json")',
        "new": 'LOG_PATH = "D:/ML_Projects/quant-platform/logs/pipeline_log.json"',
        "expect_test": "tests.test_static_guards.TestNoHardcodedAbsolutePaths",
    },
    {
        "name": "C1 摘掉 approve 的鉴权装饰器",
        "file": "src/web_app.py",
        "old": '@app.route("/api/approve", methods=["POST"])\n@require_key("write")\n',
        "new": '@app.route("/api/approve", methods=["POST"])\n',
        "expect_test": "tests.test_static_guards.TestWriteEndpointsAreGuarded",
    },
    {
        "name": "H1 监听地址写死 127.0.0.1",
        "file": "src/web_app.py",
        "old": '    host = os.environ.get("HOST", "0.0.0.0")',
        "new": '    host = "127.0.0.1"',
        "expect_test": "tests.test_static_guards.TestListenAddressFromEnv",
    },
    {
        "name": "C2 把明文密码写回 config.py.bak",
        "file": "config.py.bak",
        "old": '    "password": os.environ.get("MYSQL_PASSWORD", ""),',
        "new": '    "password": os.environ.get("MYSQL_PASSWORD", "LeakedPassword123"),',
        "expect_test": "tests.test_static_guards.TestNoPlaintextSecrets",
    },
    {
        "name": "C2 从 .dockerignore 删掉 *.bak",
        "file": ".dockerignore",
        "old": "*.bak\n",
        "new": "",
        "expect_test": "tests.test_static_guards.TestDockerignoreBlocksSecrets",
    },
]


def _run_unittest(selector):
    """返回 (退码, 真跑的用例数)。读不到 Ran 行、或那 1 条是 _FailedTest（选择器指不到
    模块/类时 unittest 造的替身），都算 0 条 —— 0 条不等于跑过。"""
    r = subprocess.run(
        [PY, "-u", "-m", "unittest", selector],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    err = r.stderr or ""
    m = re.search(r"^Ran (\d+) test", err, re.M)
    ran = int(m.group(1)) if m else 0
    if "_FailedTest" in err:
        ran = 0
    return r.returncode, ran


def _selector_resolves(sel):
    """进程内解析一个 unittest 选择器 -> (真用例数, 错误文本)。

    不联网、不起子进程，所以能挂在每次提交上。`_FailedTest` 是 unittest 给
    「模块/类根本不存在」造的替身，它 countTestCases() 也是 1 —— 必须折成 0 条，
    否则"选择器指不到真测试"在计数上看不出来（本文件 2026-09-27 那次假 5/5 的根因）。
    """
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName(sel)
    except Exception as exc:                       # noqa: BLE001 - 清点层不许把红伪装成崩
        return 0, "%s: %s" % (type(exc).__name__, exc)
    cases = []

    def walk(s):
        for item in s:
            if isinstance(item, unittest.TestSuite):
                walk(item)
            else:
                cases.append(item)

    walk(suite)
    failed = [c for c in cases if type(c).__name__ == "_FailedTest"]
    if failed:
        return 0, "unittest 造了 _FailedTest（模块/类根本不存在）"
    return len(cases), ""


def inventory():
    """只读清点：电池的每一格「还能不能测到东西」。

    返回 [(名字, 是否成立, 详情)]。三件事都要成立，缺一这格就是**假绿**：
    ① 目标文件在位；② 锚点在该文件里恰好命中 1 次（0 次=源码改过、锚点已消失；
    多次=`replace(...,1)` 只改第一处，可能改到的不是被测那一处）；
    ③ `expect_test` 指得到至少 1 条真用例。

    本函数**不写文件、不起子进程**（全电池会往 `src/*.py` 落变异再还原，
    而这台机器上常有两个会话同时在改 quant-platform —— 钩子里没法保证
    "变异在位那几秒没人碰同一批文件"）。全电池仍然要手动跑，见套件 AGENTS.md。
    """
    rows = []
    saved_path = list(sys.path)
    saved_mods = set(sys.modules)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        for m in MUTATIONS:
            target = ROOT / m["file"]
            if not target.exists():
                rows.append((m["name"], False, "目标文件不存在: %s" % m["file"]))
                continue
            hits = target.read_text(encoding="utf-8", errors="replace").count(m["old"])
            rows.append((m["name"], hits == 1,
                         "锚点命中 %d 次（要恰好 1 次）: %s" % (hits, m["file"])))
            n, err = _selector_resolves(m["expect_test"])
            rows.append((m["name"], n > 0,
                         "期望测试 %s 收到 %d 条用例%s"
                         % (m["expect_test"], n, ("：" + err) if err else "")))
    finally:
        sys.path[:] = saved_path
        for name in set(sys.modules) - saved_mods:
            sys.modules.pop(name, None)
    return rows


def preflight():
    """分母自证：每格 expect_test 必须在干净源码上真的跑绿且收到 >0 条用例。

    没有这一步，「选择器加载失败」会被当成「变异被捕获」——本文件曾 5/5 全绿而
    五条变异一条都没真跑过测试。
    """
    bad = []
    for sel in sorted({m["expect_test"] for m in MUTATIONS}):
        rc, ran = _run_unittest(sel)
        if rc == 0 and ran > 0:
            print(f"  [OK  ] 期望测试在干净源码上跑绿：{sel}（Ran {ran}）")
        else:
            why = "0 条用例（选择器指不到真测试）" if ran == 0 else f"退码={rc}"
            bad.append(f"{sel} -> {why}")
            print(f"  [FAIL] 期望测试在干净源码上就不绿：{sel}（{why}）")
    return bad


def run_test(selector):
    rc, _ = _run_unittest(selector)
    return rc != 0


def inventory_report(rows):
    """清点结果的打印层 + 退码。

    `--inventory` 与套件门禁那枚 ops-guard **共用这一份**：一个进程里只许有一条
    `自测结果(` 结论行，两处各打一条的话，`ops_guard_verdict` 取"最后一行"就会
    让后面的那行替前面的翻案。
    结论行按套件门禁的默认约定打：**退码 0 不算数**（改坏文件名就能造出一枚永远绿的
    空守卫），必须有一行含 `自测结果(` 且那句里含「全部通过」。红路换成「有红」，
    计数现场数出来不硬编码。
    """
    bad = [(n, d) for n, ok, d in rows if not ok]
    for name, ok, detail in rows:
        print("  [%s] %s  %s" % ("OK  " if ok else "FAIL", name, detail))
    print("自测结果(变异电池清点 %d 格): %s" % (len(rows), "全部通过" if not bad else "有红"))
    for name, detail in bad:
        print("   - %s  [%s]" % (name, detail))
    return 1 if bad else 0


def inventory_main():
    return inventory_report(inventory())


def main():
    # 前置零：只读清点。挡在**落刀之前**——锚点命中 0 次或多次、选择器指不到真用例，
    # 后面那一格要么没改到东西、要么改错了地方，红与绿都不再说明任何事。
    # 打断会落在最后一条变异上，所以清点必须在开头，且跑完再复测一次（见工单）。
    rows = inventory()
    bad = [(n, d) for n, ok, d in rows if not ok]
    if bad:
        print("=== 前置：只读清点 ===")
        for name, ok, detail in rows:
            print("  [%s] %s  %s" % ("OK  " if ok else "FAIL", name, detail))
        print(f"\nFAIL 清点有 {len(bad)} 格不成立，电池中止（一条变异都没写盘）：")
        for name, detail in bad:
            print(f"   {name}  [{detail}]")
        return 1
    print("=== 前置一：只读清点 %d 格全部成立（锚点唯一 + 选择器指得到真用例）===" % len(rows))
    print("=== 前置二：期望测试自己得先在干净源码上跑绿 ===")
    bad = preflight()
    if bad:
        print(f"\nFAIL {len(bad)} 条期望测试不成立，电池中止（跑它等于自欺）：")
        for b in bad:
            print("   " + b)
        return 1
    print()
    results = []
    for m in MUTATIONS:
        target = ROOT / m["file"]
        if not target.exists():
            # 不进 copy2：它对不存在的文件直接抛栈，会把整批崩在半路（连红话都读不到）
            results.append((m["name"], "SKIP", f"目标文件不存在: {m['file']}"))
            continue
        backup = target.with_suffix(target.suffix + ".mutbak")
        shutil.copy2(target, backup)
        try:
            text = target.read_text(encoding="utf-8")
            if m["old"] not in text:
                results.append((m["name"], "SKIP", f"未找到锚点: {m['old'][:40]!r}"))
                continue
            target.write_text(text.replace(m["old"], m["new"], 1), encoding="utf-8")
            caught = run_test(m["expect_test"])
            results.append((m["name"], "PASS" if caught else "FAIL", m["expect_test"]))
        finally:
            shutil.copy2(backup, target)
            backup.unlink()

    # 判定行必须 GBK-safe：本机 python 在中文 Windows 上按 cp936 打印，
    # ✅/❌ 会 UnicodeEncodeError 把整批崩在半路（红话比红更要紧）。
    label = {"PASS": "OK   被捕获", "FAIL": "FAIL 未捕获", "SKIP": "SKIP  锚点没找到"}
    print("\n=== 变异测试结果 ===")
    for name, verdict, detail in results:
        print(f"  [{verdict:4s}] {label[verdict]}  {name}")
        if verdict == "SKIP":
            print(f"            {detail}")

    missed = [n for n, v, _ in results if v == "FAIL"]
    gone = [(n, d) for n, v, d in results if v == "SKIP"]
    print()
    if missed:
        print(f"FAIL {len(missed)} 个变异未被捕获 —— 这些测试是假的，需要修：")
        for n in missed:
            print(f"   {n}")
        return 1
    if gone:
        # 锚点消失不等于这条变异通过了。它等于"这个洞没人看门了"，
        # 而对应的守卫会从"有变异证据"悄悄降级成"只有文本"。
        print(f"FAIL {len(gone)} 个变异的锚点已不存在 —— 这一格没测到，不算绿：")
        for n, d in gone:
            print(f"   {n}  [{d}]")
        print("   源码改过就要回看变异：把锚点指到当前形态的同一处，或换等价洞。")
        return 1
    print(f"OK {len([r for r in results if r[1] == 'PASS'])}/{len(results)} 个变异全部被捕获，测试有效。")
    return 0


if __name__ == "__main__":
    if "--inventory" in sys.argv[1:]:
        sys.exit(inventory_main())
    sys.exit(main())
