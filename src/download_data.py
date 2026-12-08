from __future__ import annotations

import argparse
import json
import time
from datetime import date
from urllib.error import URLError
from urllib.request import Request, urlopen

import baostock as bs
import pandas as pd

from .common import ensure_parent, load_config


FIELDS = [
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "adjustflag",
    "turn",
    "tradestatus",
    "pctChg",
    "peTTM",
    "pbMRQ",
    "psTTM",
    "pcfNcfTTM",
    "isST",
]


def download(config_path: str = "config.yaml", force: bool = False) -> pd.DataFrame:
    config = load_config(config_path)
    data_cfg = config["data"]
    output = ensure_parent(data_cfg["raw_path"])
    if output.exists() and not force:
        print(f"原始数据已存在，直接读取：{output}")
        return pd.read_csv(output)

    end_date = data_cfg.get("end_date") or date.today().isoformat()
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock登录失败：{login.error_code} {login.error_msg}")

    try:
        query = bs.query_history_k_data_plus(
            data_cfg["stock_code"],
            ",".join(FIELDS),
            start_date=data_cfg["start_date"],
            end_date=end_date,
            frequency="d",
            adjustflag=str(data_cfg["adjust_flag"]),
        )
        if query.error_code != "0":
            raise RuntimeError(f"BaoStock查询失败：{query.error_code} {query.error_msg}")
        rows: list[list[str]] = []
        while query.error_code == "0" and query.next():
            rows.append(query.get_row_data())
        frame = pd.DataFrame(rows, columns=query.fields)
    finally:
        bs.logout()

    if frame.empty:
        raise RuntimeError("BaoStock未返回任何数据。")
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"已保存 {len(frame)} 行后复权日线数据：{output}")
    print(f"日期范围：{frame['date'].iloc[0]} 至 {frame['date'].iloc[-1]}")
    return frame


def download_eastmoney_fallback(config_path: str = "config.yaml", force: bool = False) -> pd.DataFrame:
    """BaoStock专用端口不可达时的HTTPS备用源；fqt=2表示后复权。"""
    config = load_config(config_path)
    data_cfg = config["data"]
    output = ensure_parent(data_cfg["raw_path"])
    if output.exists() and not force:
        return pd.read_csv(output)
    url = (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        "?secid=1.601857&klt=101&fqt=2&lmt=10000&end=20500101&iscca=1"
        "&ut=7eea3edcaed734bea9cbfc24409ed989"
        "&fields1=f1,f2,f3,f4,f5,f6,f7,f8"
        "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
    )
    request = Request(url)
    payload = None
    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            break
        except (URLError, OSError) as error:
            last_error = error
            if attempt < 5:
                time.sleep(attempt * 2)
    if payload is None:
        raise RuntimeError(f"东方财富备用接口连接失败：{last_error}")
    if payload.get("rc") != 0 or not payload.get("data", {}).get("klines"):
        raise RuntimeError("东方财富备用接口未返回有效K线数据。")
    columns = ["date", "open", "close", "high", "low", "volume", "amount", "amplitude", "pctChg", "change", "turn"]
    rows = [line.split(",") for line in payload["data"]["klines"]]
    frame = pd.DataFrame(rows, columns=columns)
    frame.insert(1, "code", data_cfg["stock_code"])
    frame["preclose"] = pd.to_numeric(frame["close"], errors="coerce").shift(1)
    frame["preclose"] = frame["preclose"].fillna(
        pd.to_numeric(frame["close"], errors="coerce") / (1 + pd.to_numeric(frame["pctChg"], errors="coerce") / 100)
    )
    frame["adjustflag"] = "1"
    frame["tradestatus"] = "1"
    frame["peTTM"] = ""
    frame["pbMRQ"] = ""
    frame["psTTM"] = ""
    frame["pcfNcfTTM"] = ""
    frame["isST"] = "0"
    frame["source"] = "eastmoney_https_hfq_fallback"
    frame = frame[[*FIELDS, "source"]]
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"已通过HTTPS备用源保存 {len(frame)} 行后复权日线数据：{output}")
    print(f"日期范围：{frame['date'].iloc[0]} 至 {frame['date'].iloc[-1]}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="下载中国石油后复权日线数据")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--source", choices=["baostock", "eastmoney"], default="baostock")
    args = parser.parse_args()
    if args.source == "baostock":
        download(args.config, args.force)
    else:
        download_eastmoney_fallback(args.config, args.force)


if __name__ == "__main__":
    main()

