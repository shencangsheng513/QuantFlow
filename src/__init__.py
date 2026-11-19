import os
import sys

# Windows Python 3.8+ DLL search fix for PyTorch c10.dll / torch_cpu.dll
# NOTE: The returned handle MUST be kept alive in a variable, otherwise __del__ calls RemoveDllDirectory!
_DLL_HANDLE = None
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _torch_lib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(_torch_lib):
        try:
            _DLL_HANDLE = os.add_dll_directory(_torch_lib)
        except Exception:
            pass
