FROM python:3.11-slim

# torch 与部分科学计算包需要编译工具链
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY quant-platform/requirements.txt .
# 本项目依赖 torch，用 CPU 版减小镜像体积；pip 走腾讯源（与宿主机 pip.ini 一致）
RUN pip install --no-cache-dir -i https://mirrors.cloud.tencent.com/pypi/simple/ -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY quant-platform/ .
COPY shared/ ./shared/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8770

CMD ["python", "src/web_app.py"]
