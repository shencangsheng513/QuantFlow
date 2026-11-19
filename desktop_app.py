# -*- coding: utf-8 -*-
"""
QuantFlow · 量化金融ML平台 - 独立原生桌面客户端
------------------------------------------------------------
- 零黑窗静默启动：基于 pythonw / WScript 托管，无黑控制台弹窗
- 原生独立桌面窗口：基于 pywebview (Edge WebView2) 呈现，彻底摆脱浏览器地址栏与标签页
- 后台自愈与生命周期托管：自动探活 8770 端口，服务未起时由内置守护线程静默拉起 Flask，关窗自动收割
- 单实例防重入与窗口唤醒：重复点击桌面快捷方式自动激活已有窗口，杜绝端口冲突与多实例乱弹
- 任务栏与原生图标：Win32 API 原生 SetCurrentProcessExplicitAppUserModelID + WM_SETICON
- 窗口状态记忆：自动持久化上次窗口位置与尺寸（window_geom.json，带边界越界保护）
- 显卡防御：强制 WebView2 走安全软件渲染，免疫 GPU TDR 闪退
"""

import os
import sys
import json
import time
import socket
import atexit
import threading
import subprocess
import urllib.request
from pathlib import Path

try:
    import ctypes
    from ctypes import wintypes
except ImportError:
    ctypes = None

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
PORT = 8770
APP_URL = f"http://127.0.0.1:{PORT}"
APP_TITLE = "QuantFlow · 量化金融ML平台"
AUMID = "QuantFlow.Desktop"
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "desktop_app.log"
GEOM_FILE = ROOT / "window_geom.json"
GEOM_MIN_W, GEOM_MIN_H = 1000, 600

# 优先选墨风格图标，fallback 到原有 quantflow.ico
ICON_PATH = ROOT / "quantflow_ink.ico"
if not ICON_PATH.exists():
    ICON_PATH = ROOT / "quantflow.ico"

# 确保项目模块导入路径可用
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 全局单实例 Mutex 句柄保持
_MUTEX_HANDLE = None
_BACKEND_THREAD = None


def _log(msg: str):
    """写本地日志，不依赖控制台 stdout。"""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


# ----- Win32 原生端口查询与单实例保护 -----

if ctypes and sys.platform == "win32":
    class _MIB_TCPROW_OWNER_PID(ctypes.Structure):
        _fields_ = [
            ("dwState", ctypes.c_uint32),
            ("dwLocalAddr", ctypes.c_uint32),
            ("dwLocalPort", ctypes.c_uint32),
            ("dwRemoteAddr", ctypes.c_uint32),
            ("dwRemotePort", ctypes.c_uint32),
            ("dwOwningPid", ctypes.c_uint32),
        ]

    # 严格声明 64 位 Win32 API 签名，杜绝句柄指针被 32 位截断导致访问违例闪退
    kernel32 = ctypes.windll.kernel32
    user32 = ctypes.windll.user32

    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]

    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]

    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    user32.FindWindowW.restype = wintypes.HWND
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]

    user32.ShowWindow.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]

    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]

    user32.LoadImageW.restype = wintypes.HANDLE
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]

    user32.SendMessageW.restype = wintypes.LPARAM
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]


def port_pid(port: int):
    """返回 LISTEN 状态下监听该端口的进程 PID（无则 None）——纯内存调用，零子进程零黑窗。"""
    if ctypes is None or sys.platform != "win32":
        return None
    try:
        AF_INET, TCP_TABLE_OWNER_PID_LISTENER = 2, 3
        iphlpapi = ctypes.windll.iphlpapi
        size = ctypes.c_uint32(0)
        iphlpapi.GetExtendedTcpTable(None, ctypes.byref(size), False,
                                     AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0)
        if size.value == 0:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False,
                                        AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) != 0:
            return None
        count = int.from_bytes(buf[:4], "little")
        row_t = _MIB_TCPROW_OWNER_PID
        for i in range(count):
            row = row_t.from_buffer_copy(buf, 4 + i * ctypes.sizeof(row_t))
            if socket.ntohs(row.dwLocalPort & 0xFFFF) == port:
                return int(row.dwOwningPid)
    except Exception as e:
        _log(f"port_pid({port}) 查询异常: {e}")
    return None


def kill_pid_tree(pid: int):
    """强制清理残留孤儿进程树，零子进程窗体。"""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                creationflags=0x08000000  # CREATE_NO_WINDOW
            )
        else:
            os.kill(int(pid), 9)
    except Exception as e:
        _log(f"kill_pid_tree({pid}) 失败: {e}")


def _pid_image_path(pid: int):
    if ctypes is None or sys.platform != "win32":
        return None
    kernel32 = ctypes.windll.kernel32
    h = kernel32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = ctypes.c_uint32(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value
        return None
    finally:
        kernel32.CloseHandle(h)


def is_backend_responsive(timeout=0.6) -> bool:
    """确认 8770 端口上的后端是否可以正常响应 HTTP 请求。"""
    try:
        req = urllib.request.Request(APP_URL, headers={"User-Agent": "QuantFlow-Desktop"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status in (200, 302)
    except Exception:
        return False


def clear_stale_port(port: int):
    """端口若被假死的 python 残留进程占用则予以清理，若是正常工作的服务则保留。"""
    pid = port_pid(port)
    if pid is None:
        return
    # 如果已经能正常响应，说明已有服务在线
    if is_backend_responsive(timeout=0.5):
        _log(f"端口 {port} (pid {pid}) 响应正常，无需清理")
        return
    # 如果无响应但占着端口，查镜像是否为 python
    img = _pid_image_path(pid) or ""
    if "python" in img.lower():
        _log(f"端口 {port} 被僵死 Python 进程 (pid {pid}, {img}) 占用，执行清理")
        kill_pid_tree(pid)
        time.sleep(0.5)


def acquire_single_instance() -> bool:
    """单实例检查：若已有窗口则激活前置并返回 False，否则获得所有权返回 True。"""
    global _MUTEX_HANDLE
    if ctypes is None or sys.platform != "win32":
        return True

    kernel32 = ctypes.windll.kernel32
    user32 = ctypes.windll.user32
    ERROR_ALREADY_EXISTS = 183
    mutex_name = "Local\\QuantFlow_Desktop_SingleInstance_Mutex"

    _MUTEX_HANDLE = kernel32.CreateMutexW(None, True, mutex_name)
    if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        # 已有实例在运行，尝试将已有窗口激活到前台
        _log("检测到已有 QuantFlow 实例运行中，尝试激活前台窗口")
        hwnd = user32.FindWindowW(None, APP_TITLE)
        if hwnd:
            SW_RESTORE = 9
            user32.ShowWindow(hwnd, SW_RESTORE)
            user32.SetForegroundWindow(hwnd)
        return False
    return True


def _set_app_user_model_id():
    """Windows 任务栏图标分组绑定。"""
    if ctypes is None or sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(AUMID)
    except Exception as e:
        _log(f"SetCurrentProcessExplicitAppUserModelID 异常: {e}")


def set_window_icon(ico_path: Path, window_title: str):
    """异步将 .ico 应用到原生窗口（标题栏与任务栏）。"""
    if not ico_path.exists() or ctypes is None or sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    IMAGE_ICON, LR_LOADFROMFILE, LR_SHARED = 1, 0x00000010, 0x00008000
    WM_SETICON, ICON_BIG, ICON_SMALL = 0x0080, 1, 0

    hicon = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 0, 0,
                              LR_LOADFROMFILE | LR_SHARED)
    if not hicon:
        return

    def _apply():
        for _ in range(50):
            time.sleep(0.2)
            hwnd = user32.FindWindowW(None, window_title)
            if hwnd:
                user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon)
                user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon)
                _log(f"已应用桌面图标: {ico_path.name}")
                return
    threading.Thread(target=_apply, daemon=True).start()


# ----- 窗口几何记忆 -----

def _load_geom():
    try:
        d = json.loads(GEOM_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out = {}
    w, h = d.get("width"), d.get("height")
    if isinstance(w, (int, float)) and GEOM_MIN_W <= w <= 8000:
        out["width"] = int(w)
    if isinstance(h, (int, float)) and GEOM_MIN_H <= h <= 6000:
        out["height"] = int(h)
    for k in ("x", "y"):
        v = d.get(k)
        if isinstance(v, (int, float)) and -50 <= v <= 6000:
            out[k] = int(v)
    return out


def _save_geom(window):
    try:
        g = {}
        for k in ("width", "height", "x", "y"):
            try:
                v = getattr(window, k, None)
                if isinstance(v, (int, float)) and v == v:
                    g[k] = int(v)
            except Exception:
                pass
        if g:
            GEOM_FILE.write_text(json.dumps(g, indent=2), encoding="utf-8")
    except Exception as e:
        _log(f"保存窗口几何尺寸失败: {e}")


# ----- 后端生命周期托管 -----

def _run_flask_backend():
    import traceback
    try:
        from src.model_manager import init_model_table
        init_model_table()
    except Exception as e:
        _log(f"init_model_table 提示: {e}")

    try:
        from src.web_app import app
        # 强制只绑定 127.0.0.1，保障桌面端本地安全
        app.run(host="127.0.0.1", port=PORT, debug=False, use_reloader=False, threaded=True)
    except Exception:
        _log(f"Flask 后端线程异常:\n{traceback.format_exc()}")


def ensure_backend_started(timeout=10.0) -> bool:
    """确保 8770 后端就绪。若已存在则直接复用；若未起则后台拉起并轮询探活。"""
    if is_backend_responsive(timeout=0.4):
        _log("8770 端口已有正常运行的 QuantFlow 服务，直接挂载连接")
        return True

    clear_stale_port(PORT)

    global _BACKEND_THREAD
    _BACKEND_THREAD = threading.Thread(target=_run_flask_backend, daemon=True, name="quantflow-backend")
    _BACKEND_THREAD.start()

    deadline = time.time() + timeout
    while time.time() < deadline:
        if is_backend_responsive(timeout=0.3):
            _log("QuantFlow 后端服务就绪")
            return True
        time.sleep(0.2)

    _log("QuantFlow 后端启动超时")
    return False


def main():
    _set_app_user_model_id()
    _log(f"桌面端启动，进程 pid={os.getpid()}")

    # 单实例锁：若已有运行中的实例，激活前台窗口并立刻退出
    if not acquire_single_instance():
        sys.exit(0)

    # 显卡防崩溃：WebView2 走软件渲染，避免 GPU TDR 引发窗口闪退
    wv_args = os.environ.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "")
    if "--disable-gpu" not in wv_args:
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = \
            (wv_args + " --disable-gpu --disable-gpu-compositing").strip()

    # 确保后端服务就绪
    if not ensure_backend_started(timeout=10.0):
        if ctypes and sys.platform == "win32":
            ctypes.windll.user32.MessageBoxW(
                0,
                "QuantFlow 后端启动超时，请检查日志 D:\\ML_Projects\\quant-platform\\logs\\desktop_app.log",
                "QuantFlow 启动失败",
                0x10
            )
        sys.exit(1)

    import webview

    geom = {"width": 1440, "height": 920}
    geom.update(_load_geom())

    window = webview.create_window(
        title=APP_TITLE,
        url=APP_URL,
        text_select=True,
        **geom
    )

    set_window_icon(ICON_PATH, APP_TITLE)

    _log("启动原生桌面窗口...")
    try:
        webview.start()
        _log("webview.start() 正常返回")
    except Exception as e:
        import traceback
        _log(f"webview.start() 异常:\n{traceback.format_exc()}")

    # 窗口关闭后：保存几何信息
    _save_geom(window)
    _log("原生窗口关闭，进程退出")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        _log(f"main 未捕获异常:\n{traceback.format_exc()}")
        raise
