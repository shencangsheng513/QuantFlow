"""回归测试包。

两类测试，分开是刻意的：
- test_static_guards：纯源码/配置扫描，零依赖，**任何环境都能跑**（含容器构建阶段）。
- test_api_auth：Flask test_client 运行时鉴权测试，需要依赖与 .env 齐全，否则自动 skip。

跑全部： python -m unittest discover -s tests -v
"""
