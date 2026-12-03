"""Подготовка продаж по правилам первого домашнего задания."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


DATA_SHA256 = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"


REQUIRED_FIELDS = ["StockCode", "InvoiceDate", "InvoiceNo", "Quantity", "UnitPrice"]


def load_transactions(path="data/Online Retail.xlsx"):
    """Загрузить официальный XLSX и проверить версию исходного файла."""
    path = Path(path)
    if path.exists():
        workbook = path.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=60) as response:
            archive = response.read()
        with ZipFile(BytesIO(archive)) as zipped:
            workbook = zipped.read("Online Retail.xlsx")

    if sha256(workbook).hexdigest() != DATA_SHA256:
        raise ValueError(f"Контрольная сумма {path.name} отличается от версии UCI.")

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(workbook)

    rows = pd.read_excel(
        BytesIO(workbook), dtype={"StockCode": "string", "InvoiceNo": "string"}
    )
    rows["InvoiceDate"] = pd.to_datetime(rows["InvoiceDate"], errors="coerce")
    for column in ["Quantity", "UnitPrice"]:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    return rows


def transaction_flags(rows):
    """Вернуть маски для аудита. Причины исключения могут пересекаться."""
    return pd.DataFrame(
        {
            "missing_required": rows[REQUIRED_FIELDS].isna().any(axis=1),
            "cancellation": rows["InvoiceNo"]
            .str.upper()
            .str.startswith("C")
            .fillna(False),
            "nonpositive_qty": rows["Quantity"].le(0),
            "nonpositive_price": rows["UnitPrice"].le(0),
            "duplicate_copy": rows.duplicated(),
        },
        index=rows.index,
    )


def select_sales(rows, flags):
    excluded = flags.drop(columns="duplicate_copy").any(axis=1)
    return rows.loc[~excluded]


def daily_sales(rows, sales, stock_code):
    """Сохранить весь календарь и различать два вида дней без продаж SKU."""
    dates = rows["InvoiceDate"].dt.normalize()
    calendar = pd.date_range(dates.min(), dates.max(), freq="D", name="date")
    product = sales.loc[sales["StockCode"].eq(stock_code)]
    if product.empty:
        raise ValueError(f"Нет подходящих продаж для StockCode {stock_code!r}.")

    shop_days = sales["InvoiceDate"].dt.normalize()
    product_days = product["InvoiceDate"].dt.normalize()
    daily = pd.DataFrame(index=calendar)
    daily["shop_lines"] = shop_days.value_counts().reindex(calendar, fill_value=0)
    daily["units"] = (
        product.groupby(product_days)["Quantity"].sum().reindex(calendar, fill_value=0)
    )
    daily["shop_active"] = daily["shop_lines"].gt(0)
    daily["product_active"] = daily["units"].gt(0)
    daily["coverage_uncertain"] = ~daily["shop_active"]
    return daily


def aggregate_sales(daily, freq):
    """Суммировать объём и измерить фактическое покрытие каждого календарного периода."""
    if freq not in {"D", "W-SUN", "MS"}:
        raise ValueError(f"Неподдерживаемая частота: {freq!r}")
    aggregate = daily.resample(freq).agg(
        units=("units", "sum"),
        calendar_days=("units", "size"),
        shop_days=("shop_active", "sum"),
        product_days=("product_active", "sum"),
        uncertain_days=("coverage_uncertain", "sum"),
    )
    expected = {"D": 1, "W-SUN": 7, "MS": aggregate.index.days_in_month}[freq]
    aggregate["full_period"] = aggregate["calendar_days"].eq(expected)
    return aggregate
