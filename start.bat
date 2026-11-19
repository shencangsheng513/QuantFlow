@echo off
cd /d D:\ML_Projects\quant-platform
echo Starting QuantFlow Dashboard...

REM 2026-09-10: 本机有公网 IP，本地启动一律只听 127.0.0.1，避免看板暴露到公网。
REM 容器部署由 web_app.py 自己决定（读 HOST 环境变量，默认 0.0.0.0），不走本文件。
set HOST=127.0.0.1
set PORT=8770

start http://localhost:8770
python src/web_app.py
