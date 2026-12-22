import gc
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from sqlalchemy import create_engine, text

TZ_IST = ZoneInfo("Europe/Istanbul")

EPIAS_USERNAME = os.environ["EPIAS_USERNAME"]
EPIAS_PASSWORD = os.environ["EPIAS_PASSWORD"]
DB_URL = os.environ["DB_URL"]

BASE_URL = "https://seffaflik.epias.com.tr/electricity-service"
URL_MCP = f"{BASE_URL}/v1/markets/dam/data/mcp"
URL_SMP = f"{BASE_URL}/v1/markets/bpm/data/system-marginal-price"
URL_YAL = f"{BASE_URL}/v1/markets/bpm/data/order-summary-up"
URL_YAT = f"{BASE_URL}/v1/markets/bpm/data/order-summary-down"
URL_GIP_TRANSACTION_HISTORY = f"{BASE_URL}/v1/markets/idm/data/transaction-history"

engine = create_engine(DB_URL, pool_pre_ping=True)


def get_date_range() -> tuple[datetime, datetime]:
    now_ist = datetime.now(TZ_IST)
    default_start = (now_ist - timedelta(days=3)).strftime("%Y-%m-%d")
    default_end = (now_ist - timedelta(days=1)).strftime("%Y-%m-%d")

    raw_start = (os.getenv("START_DATE") or "").strip()
    raw_end = (os.getenv("END_DATE") or "").strip()

    start_str = raw_start or default_start
    end_str = raw_end or (raw_start or default_end)

    try:
        start_date = datetime.strptime(start_str, "%Y-%m-%d")
        end_date = datetime.strptime(end_str, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(
            f"Geçersiz tarih formatı (Beklenen YYYY-MM-DD): START_DATE='{start_str}', END_DATE='{end_str}'"
        ) from exc

    if start_date > end_date:
        raise ValueError(
            f"Başlangıç tarihi ({start_str}), bitiş tarihinden ({end_str}) büyük olamaz."
        )

    return start_date, end_date

def get_epias_tgt(username: str, password: str, retries: int = 3) -> str | None:
    url = "https://giris.epias.com.tr/cas/v1/tickets"
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "text/plain",
    }
    payload = {"username": username, "password": password}

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(url, headers=headers, data=payload, timeout=15)
            if response.status_code in (200, 201) and response.text.strip():
                return response.text.strip()
        except Exception as e:
            print(f"❌ TGT Bağlantı Hatası (Deneme {attempt}/{retries}): {e}")
        time.sleep(2 * attempt)
    return None


def fetch_epias_raw(url: str, tgt: str, date_str: str, retries: int = 3):
    headers = {
        "TGT": tgt,
        "Authorization": f"Bearer {tgt}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    body = {
        "startDate": f"{date_str}T00:00:00+03:00",
        "endDate": f"{date_str}T23:59:59+03:00",
    }
    for attempt in range(1, retries + 1):
        try:
            res = requests.post(url, headers=headers, json=body, timeout=45)
            if res.status_code == 200:
                res_json = res.json()
                if isinstance(res_json, dict):
                    return res_json.get("items", []) or res_json.get("body", {}).get("items", [])
                if isinstance(res_json, list):
                    return res_json
            elif res.status_code == 400:
                print(f"    ⚠️ HTTP 400 ({url.split('/')[-1]}) - {res.text[:150]}")
                return None
            else:
                print(f"    ⚠️ HTTP {res.status_code} ({url.split('/')[-1]}) [Deneme {attempt}/{retries}]")
        except Exception as e:
            print(f"    ❌ İstek Hatası ({url.split('/')[-1]}) [Deneme {attempt}/{retries}]: {e}")
        time.sleep(3 * attempt)
    return None


def run_mcp_smp_pipeline(tgt: str, start_date: datetime, end_date: datetime) -> None:
    print("🚀 PTF / SMF / YAL / YAT Veri Aktarımı Başlıyor...\n")
    current_date = start_date

    while current_date <= end_date:
        day_str = current_date.strftime("%Y-%m-%d")
        mcp_items = fetch_epias_raw(URL_MCP, tgt, day_str)
        smp_items = fetch_epias_raw(URL_SMP, tgt, day_str)
        yal_items = fetch_epias_raw(URL_YAL, tgt, day_str)
        yat_items = fetch_epias_raw(URL_YAT, tgt, day_str)

        if mcp_items:
            df_mcp = pd.DataFrame(mcp_items)
            price_col = "price" if "price" in df_mcp.columns else df_mcp.columns[1]
            df_merged = df_mcp[["date", price_col]].rename(columns={price_col: "ptf"})

            if smp_items:
                df_smp = pd.DataFrame(smp_items)
                smp_col = "systemMarginalPrice" if "systemMarginalPrice" in df_smp.columns else "price"
                df_smp = df_smp[["date", smp_col]].rename(columns={smp_col: "smf"})
                df_merged = pd.merge(df_merged, df_smp, on="date", how="left")
            else:
                df_merged["smf"] = 0.0

            if yal_items:
                df_yal = pd.DataFrame(yal_items)
                yal_col = next(
                    (c for c in ["netQuantity", "total", "quantity", "amount", "upCoding0"] if c in df_yal.columns),
                    df_yal.columns[-1],
                )
                df_yal["yal_amount"] = pd.to_numeric(df_yal[yal_col], errors="coerce").fillna(0.0)
                df_merged = pd.merge(df_merged, df_yal[["date", "yal_amount"]], on="date", how="left")
            else:
                df_merged["yal_amount"] = 0.0

            if yat_items:
                df_yat = pd.DataFrame(yat_items)
                yat_col = next(
                    (c for c in ["netQuantity", "total", "quantity", "amount", "downCoding0"] if c in df_yat.columns),
                    df_yat.columns[-1],
                )
                df_yat["yat_amount"] = pd.to_numeric(df_yat[yat_col], errors="coerce").fillna(0.0)
                df_merged = pd.merge(df_merged, df_yat[["date", "yat_amount"]], on="date", how="left")
            else:
                df_merged["yat_amount"] = 0.0

            df_merged = df_merged.fillna(0.0)
            df_merged["date"] = pd.to_datetime(df_merged["date"]).dt.tz_localize(None)

            delete_start = f"{day_str} 00:00:00"
            delete_end = f"{day_str} 23:59:59"

            try:
                with engine.begin() as conn:
                    conn.execute(
                        text("DELETE FROM mcp_smp_history WHERE date >= :start_dt AND date <= :end_dt"),
                        {"start_dt": delete_start, "end_dt": delete_end},
                    )
                df_merged.to_sql("mcp_smp_history", con=engine, if_exists="append", index=False, chunksize=500)
                print(f" 📥 {day_str} - PTF/SMF aktarıldı. ✅")
            except Exception as db_err:
                print(f" ❌ DB Hatası ({day_str}): {db_err}")

            del df_mcp, df_merged
        else:
            print(f" ⚠️ {day_str} için PTF verisi bulunamadı.")

        time.sleep(0.2)
        gc.collect()
        current_date += timedelta(days=1)

    print("🎉 PTF / SMF Aktarımı Tamamlandı!\n")


def fetch_gip_day_all_pages(tgt: str, date_str: str, retries: int = 3) -> list:
    headers = {
        "TGT": tgt,
        "Authorization": f"Bearer {tgt}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    all_items = []
    page_number = 1
    page_size = 1000

    while True:
        body = {
            "startDate": f"{date_str}T00:00:00+03:00",
            "endDate": f"{date_str}T23:59:59+03:00",
            "page": {"number": page_number, "size": page_size},
        }
        success = False
        for attempt in range(1, retries + 1):
            try:
                res = requests.post(URL_GIP_TRANSACTION_HISTORY, headers=headers, json=body, timeout=45)
                if res.status_code == 200:
                    res_json = res.json()
                    items = res_json.get("items", [])
                    if not items:
                        return all_items
                    all_items.extend(items)
                    success = True

                    total_records = res_json.get("page", {}).get("total", 0)
                    if len(items) < page_size or (total_records > 0 and len(all_items) >= total_records):
                        return all_items
                    page_number += 1
                    time.sleep(0.2)
                    break
                elif res.status_code == 400:
                    print(f"   ⚠️ GİP HTTP 400 (Sayfa {page_number}) - {res.text[:150]}")
                    return all_items
                else:
                    print(f"   ⚠️ GİP HTTP {res.status_code} (Sayfa {page_number}) [Deneme {attempt}/{retries}]")
            except Exception as e:
                print(f"   ❌ GİP İstek Hatası (Sayfa {page_number}) [Deneme {attempt}/{retries}]: {e}")
            time.sleep(3 * attempt)

        if not success:
            print(f"   ⚠️ GİP Sayfa {page_number} {retries} denemede alınamadı, döngü sonlandırıldı.")
            break

    return all_items


def run_gip_pipeline(tgt: str, start_date: datetime, end_date: datetime) -> None:
    print("🚀 GİP İşlem Akışı Aktarımı Başlıyor...\n")
    current_date = start_date

    while current_date <= end_date:
        day_str = current_date.strftime("%Y-%m-%d")
        print(f"⏳ {day_str} GİP İşlem Akışı çekiliyor...")

        trade_items = fetch_gip_day_all_pages(tgt, day_str)

        if trade_items:
            df_trade = pd.DataFrame(trade_items)

            if "contractName" in df_trade.columns:
                df_trade = df_trade.rename(columns={"contractName": "contract_name"})

            expected_cols = ["id", "date", "hour", "price", "quantity", "contract_name"]
            available_cols = [c for c in expected_cols if c in df_trade.columns]
            df_trade = df_trade[available_cols]

            if "date" in df_trade.columns:
                df_trade["date"] = pd.to_datetime(df_trade["date"]).dt.tz_localize(None)

            delete_start = f"{day_str} 00:00:00"
            delete_end = f"{day_str} 23:59:59"

            try:
                with engine.begin() as conn:
                    conn.execute(
                        text("DELETE FROM gip_trade_history WHERE date >= :start_dt AND date <= :end_dt"),
                        {"start_dt": delete_start, "end_dt": delete_end},
                    )

                df_trade.to_sql("gip_trade_history", con=engine, if_exists="append", index=False, chunksize=1000)

                total_volume = df_trade["quantity"].sum() if "quantity" in df_trade.columns else 0
                avg_price = df_trade["price"].mean() if "price" in df_trade.columns else 0

                print(
                    f" 📥 {day_str} - {len(df_trade)} işlem aktarıldı. "
                    f"(Ort. Fiyat: {avg_price:.2f} TL | Hacim: {total_volume:.2f} Lot) ✅\n"
                )
            except Exception as db_err:
                print(f" ❌ DB Aktarım Hatası ({day_str}): {db_err}\n")

            del df_trade
        else:
            print(f" ⚠️ {day_str} için GİP verisi bulunamadı.\n")

        time.sleep(0.2)
        gc.collect()
        current_date += timedelta(days=1)

    print("🎉 GİP İşlem Akışı Aktarımı Başarıyla Tamamlandı!")


def main() -> None:
    start_date, end_date = get_date_range()
    print(f"📅 Çalışma Aralığı: {start_date.strftime('%Y-%m-%d')} -> {end_date.strftime('%Y-%m-%d')}")

    tgt = get_epias_tgt(EPIAS_USERNAME, EPIAS_PASSWORD)
    if not tgt:
        raise RuntimeError("❌ EPİAŞ TGT anahtarı alınamadı, işlem durduruldu.")

    print("✅ EPİAŞ TGT Anahtarı Başarıyla Alındı.")
    run_mcp_smp_pipeline(tgt, start_date, end_date)
    run_gip_pipeline(tgt, start_date, end_date)


if __name__ == "__main__":
    main()
