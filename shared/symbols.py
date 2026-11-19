"""A 股代码方言统一（唯一事实源）。

墨.ML 现网同时流通四种方言，历史上各管道自带一份转换（见 README 证据行号）：

| 方言          | 例子        | 使用者 |
|---------------|-------------|--------|
| canonical     | ``SH600519``| 库存层 stock_prices_akshare.stock_code、全部下游 |
| tencent       | ``sh600519``| shared/update_prices.py、dataflow 采集侧 |
| eastmoney     | ``1.600519``| quant-platform/data_fetcher.py、market-monitor/realtime_source.py |
| akshare 后缀  | ``600519.SH``| akshare 部分接口返回格式 |

规则：交易所归属**只由 6 位数字前缀判定**；输入自带前缀时与判定结果互相校验，
冲突一律抛 ``SymbolError``——宁可响，不许猜。票池纯 A 股（HK 段查库为 0 行），
故不含港股/交易日历；接入港股时扩展本模块并补守卫，不改调用方。

用法::

    from shared.symbols import normalize, to_tencent, to_eastmoney, to_akshare, to_plain
    to_tencent("600519")      # 'sh600519'
    to_eastmoney("sz000001")  # '0.000001'
"""

from __future__ import annotations

import re

__all__ = [
    "SymbolError",
    "normalize",
    "to_canonical",
    "to_tencent",
    "to_eastmoney",
    "to_akshare",
    "to_plain",
    "infer_exchange",
]


class SymbolError(ValueError):
    """代码无法唯一归属交易所，或前缀与号段冲突。"""


_PLAIN = re.compile(r"^(\d{6})$")
_PREFixed = re.compile(r"^(SH|SZ|BJ|sh|sz|bj)(\d{6})$")
_SUFFIXED = re.compile(r"^(\d{6})\.(SH|SZ|BJ|sh|sz|bj)$")
_SECID = re.compile(r"^([01])\.(\d{6})$")

# 号段 → 交易所（2024 后北交所新启用 920 段）
def infer_exchange(code6: str) -> str:
    if code6[0] == "6":
        return "SH"
    if code6[:3] in ("000", "001", "002", "003", "300", "301"):
        return "SZ"
    if code6[0] in ("4", "8") or code6[:3] == "920":
        return "BJ"
    raise SymbolError(f"未知号段: {code6}（拒绝猜测交易所）")


def _agree(exchange: str, market: str) -> None:
    if exchange != market.upper():
        raise SymbolError(f"前缀 {market} 与号段归属 {exchange} 冲突")


def normalize(symbol: str) -> tuple[str, str]:
    """任意方言 → (canonical 前缀, 6位数字)。"""
    if not isinstance(symbol, str):
        raise SymbolError(f"代码必须是字符串，收到 {type(symbol).__name__}")
    s = symbol.strip()
    m = _PLAIN.match(s)
    if m:
        code6 = m.group(1)
        return infer_exchange(code6), code6
    m = _PREFixed.match(s)
    if m:
        code6 = m.group(2)
        _agree(infer_exchange(code6), m.group(1))
        return m.group(1).upper(), code6
    m = _SUFFIXED.match(s)
    if m:
        code6, market = m.group(1), m.group(2)
        _agree(infer_exchange(code6), market)
        return market.upper(), code6
    m = _SECID.match(s)
    if m:
        market = "SH" if m.group(1) == "1" else "SZ_OR_BJ"
        code6 = m.group(2)
        exchange = infer_exchange(code6)
        if market == "SH" and exchange != "SH":
            raise SymbolError(f"secid 1.{code6} 前缀与市场号段 {exchange} 冲突")
        if market == "SZ_OR_BJ" and exchange == "SH":
            raise SymbolError(f"secid 0.{code6} 段内不许出现 SH 号段")
        return exchange, code6
    raise SymbolError(f"无法识别的代码方言: {symbol!r}")


def to_canonical(symbol: str) -> str:
    """→ ``SH600519``（库存层与全部下游的唯一形态）。"""
    exchange, code6 = normalize(symbol)
    return f"{exchange}{code6}"


def to_tencent(symbol: str) -> str:
    """→ ``sh600519``（腾讯 gtimg / akshare stock_zh_a_daily 用）。"""
    exchange, code6 = normalize(symbol)
    return f"{exchange.lower()}{code6}"


def to_eastmoney(symbol: str) -> str:
    """→ ``1.600519`` / ``0.000001``（东财 push2 secid；SZ 与 BJ 同为 0 段）。"""
    exchange, code6 = normalize(symbol)
    return f"{'1' if exchange == 'SH' else '0'}.{code6}"


def to_akshare(symbol: str) -> str:
    """→ ``600519.SH``（akshare 后缀风格接口用）。"""
    exchange, code6 = normalize(symbol)
    return f"{code6}.{exchange}"


def to_plain(symbol: str) -> str:
    """→ ``600519``。"""
    _, code6 = normalize(symbol)
    return code6
