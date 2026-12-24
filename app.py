import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text

TZ_IST = ZoneInfo("Europe/Istanbul")
BUCKET_LOT_SIZE = 100.0

TIME_ZONES = [
    (0, 3, "rgba(100, 116, 139, 0.11)", "00-03"),
    (3, 6, "rgba(255, 255, 255, 0.0)", "03-06"),
    (6, 9, "rgba(14, 165, 233, 0.12)", "06-09"),
    (9, 12, "rgba(100, 116, 139, 0.11)", "09-12"),
    (12, 15, "rgba(255, 255, 255, 0.0)", "12-15"),
    (15, 18, "rgba(14, 165, 233, 0.12)", "15-18"),
    (18, 21, "rgba(100, 116, 139, 0.11)", "18-21"),
    (21, 24, "rgba(255, 255, 255, 0.0)", "21-24"),
]

st.set_page_config(
    page_title="EPİAŞ GİP Terminali",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_db_url() -> str:
    if "DB_URL" in st.secrets:
        return st.secrets["DB_URL"]
    if "DB_URL" in os.environ:
        return os.environ["DB_URL"]
    raise RuntimeError("DB_URL bulunamadı. Streamlit Secrets veya ortam değişkenine ekleyin.")


@st.cache_resource
def get_engine():
    return create_engine(get_db_url(), pool_pre_ping=True)


def hour_to_zone_label(hour: int) -> str:
    for start_h, end_h, _, label in TIME_ZONES:
        if start_h <= hour < end_h:
            return label
    return "Diğer"


def parse_hour_value(val, fallback_dt: pd.Timestamp) -> int:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return int(fallback_dt.hour)
    if isinstance(val, (int, float)):
        hour = int(val)
        return hour if 0 <= hour <= 23 else int(fallback_dt.hour)
    s = str(val).strip()
    if not s:
        return int(fallback_dt.hour)
    if s.isdigit():
        hour = int(s)
        return hour if 0 <= hour <= 23 else int(fallback_dt.hour)
    m = re.match(r"^(\d{1,2})(?::\d{2})?", s)
    if m:
        hour = int(m.group(1))
        return hour if 0 <= hour <= 23 else int(fallback_dt.hour)
    return int(fallback_dt.hour)


def extract_contract_delivery_hour(contract_name: str, trades_df: pd.DataFrame) -> int:
    match = re.search(r"PH\d{6}(\d{2})$", contract_name.strip().upper())
    if match:
        hour = int(match.group(1))
        if 0 <= hour <= 23:
            return hour
    if "hour" in trades_df.columns and trades_df["hour"].notna().any():
        parsed = trades_df["hour"].apply(lambda v: parse_hour_value(v, trades_df["date"].iloc[0]))
        return int(parsed.mode().iloc[0])
    return int(trades_df["date"].dt.hour.mode().iloc[0])


@st.cache_data(ttl=300)
def load_contracts() -> pd.DataFrame:
    engine = get_engine()
    query = text(
        """
        SELECT
            contract_name,
            MAX(date) AS last_trade_at,
            COUNT(*) AS trade_count
        FROM gip_trade_history
        GROUP BY contract_name
        ORDER BY last_trade_at DESC
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    if not df.empty:
        df["last_trade_at"] = pd.to_datetime(df["last_trade_at"])
        df["trade_day"] = df["last_trade_at"].dt.date
    return df


@st.cache_data(ttl=300)
def load_gip_trades(contract_name: str) -> pd.DataFrame:
    engine = get_engine()
    query = text(
        """
        SELECT id, date, hour, price, quantity, contract_name
        FROM gip_trade_history
        WHERE contract_name = :contract_name
        ORDER BY date ASC, id ASC
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"contract_name": contract_name})
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    return df.dropna(subset=["price", "quantity"]).reset_index(drop=True)


@st.cache_data(ttl=300)
def load_hourly_ptf(day_str: str, contract_hour: int) -> tuple[float | None, str]:
    engine = get_engine()
    target_dt = f"{day_str} {contract_hour:02d}:00:00"
    query = text(
        """
        SELECT ptf
        FROM mcp_smp_history
        WHERE date = :target_dt
        ORDER BY date DESC
        LIMIT 1
        """
    )
    with engine.connect() as conn:
        row = conn.execute(query, {"target_dt": target_dt}).mappings().first()
    if row and row["ptf"] is not None:
        return float(row["ptf"]), target_dt

    start_dt = target_dt
    end_dt = (datetime.strptime(start_dt, "%Y-%m-%d %H:%M:%S") + pd.Timedelta(hours=1)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    fallback_query = text(
        """
        SELECT ptf
        FROM mcp_smp_history
        WHERE date >= :start_dt AND date < :end_dt
        ORDER BY date ASC
        LIMIT 1
        """
    )
    with engine.connect() as conn:
        row = conn.execute(fallback_query, {"start_dt": start_dt, "end_dt": end_dt}).mappings().first()
    if row and row["ptf"] is not None:
        return float(row["ptf"]), target_dt
    return None, target_dt


def build_volume_candles(trades_df: pd.DataFrame, lot_size: float = 100.0) -> pd.DataFrame:
    df = trades_df.copy()
    df["cum_qty"] = df["quantity"].cumsum()
    df["candle_id"] = (df["cum_qty"] / lot_size).apply(lambda x: int(x) + 1)

    rows = []
    for cid, grp in df.groupby("candle_id", sort=True):
        start_dt = grp["date"].iloc[0]
        end_dt = grp["date"].iloc[-1]
        raw_hour = grp["hour"].iloc[0] if "hour" in grp.columns else None
        hour_val = parse_hour_value(raw_hour, start_dt)
        rows.append(
            {
                "candle_id": cid,
                "start_dt": start_dt,
                "end_dt": end_dt,
                "hour": hour_val,
                "zone": hour_to_zone_label(hour_val),
                "open": float(grp["price"].iloc[0]),
                "high": float(grp["price"].max()),
                "low": float(grp["price"].min()),
                "close": float(grp["price"].iloc[-1]),
                "volume": float(grp["quantity"].sum()),
                "trades": len(grp),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("EPİAŞ GİP — Hacim Mumları & PTF Terminali")

    contracts_df = load_contracts()
    if contracts_df.empty:
        st.warning("`gip_trade_history` tablosunda kontrat bulunamadı.")
        return

    with st.sidebar:
        st.header("Kontrat Seçimi")
        available_days = sorted(contracts_df["trade_day"].unique(), reverse=True)
        selected_day = st.selectbox("İşlem Günü", options=available_days, index=0)

        day_contracts = contracts_df[contracts_df["trade_day"] == selected_day]["contract_name"].tolist()
        selected_contract = st.selectbox("Kontrat (Geçmiş Dahil)", options=day_contracts, index=0)

        lot_size = st.number_input("Mum Hacmi (Lot)", min_value=10, max_value=2000, value=100, step=10)

        looker_url = st.secrets.get("LOOKER_EMBED_URL", "")
        show_looker = st.toggle("Looker Studio Özet Sekmesini Göster", value=bool(looker_url))

    tab_chart, tab_data = st.tabs(["Grafik", "Veri & Rapor"])

    with tab_chart:
        trades_df = load_gip_trades(selected_contract)
        if trades_df.empty:
            st.info("Seçilen kontrat için işlem kaydı yok.")
            return

        candles_df = build_volume_candles(trades_df, float(lot_size))
        contract_hour = extract_contract_delivery_hour(selected_contract, trades_df)
        day_str = trades_df["date"].dt.strftime("%Y-%m-%d").mode().iloc[0]
        ptf_value, ptf_slot = load_hourly_ptf(day_str, contract_hour)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Kontrat", selected_contract)
        c2.metric("Toplam Hacim", f"{trades_df['quantity'].sum():,.0f} Lot")
        c3.metric("Mum Sayısı", f"{len(candles_df)}")
        c4.metric(f"PTF ({contract_hour:02d}:00)", f"{ptf_value:,.2f} TL/MWh" if ptf_value is not None else "Yok")

        hover_text = [
            f"Mum #{r.candle_id} | Saat Dilimi: {r.zone}<br>"
            f"Aralık: {r.start_dt:%H:%M:%S} → {r.end_dt:%H:%M:%S}<br>"
            f"Açılış: {r.open:.2f} | Yüksek: {r.high:.2f} | Düşük: {r.low:.2f} | Kapanış: {r.close:.2f}<br>"
            f"Hacim: {r.volume:.0f} Lot ({r.trades} işlem)"
            for r in candles_df.itertuples()
        ]

        fig = go.Figure()

        candles_df["prev_zone"] = candles_df["zone"].ne(candles_df["zone"].shift())
        candles_df["block_id"] = candles_df["prev_zone"].cumsum()
        zone_color_map = {label: color for _, _, color, label in TIME_ZONES}

        for _, block in candles_df.groupby("block_id", sort=True):
            zone_label = block["zone"].iloc[0]
            fig.add_vrect(
                x0=block["candle_id"].iloc[0] - 0.5,
                x1=block["candle_id"].iloc[-1] + 0.5,
                fillcolor=zone_color_map.get(zone_label, "rgba(100,116,139,0.08)"),
                line_width=0,
                layer="below",
                annotation_text=zone_label,
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="#475569",
            )

        fig.add_trace(
            go.Candlestick(
                x=candles_df["candle_id"],
                open=candles_df["open"],
                high=candles_df["high"],
                low=candles_df["low"],
                close=candles_df["close"],
                name=f"{selected_contract} ({int(lot_size)} Lot)",
                text=hover_text,
                hoverinfo="text",
                increasing_line_color="#15803d",
                increasing_fillcolor="rgba(34, 197, 94, 0.65)",
                decreasing_line_color="#b91c1c",
                decreasing_fillcolor="rgba(239, 68, 68, 0.65)",
            )
        )

        if ptf_value is not None:
            fig.add_hline(
                y=ptf_value,
                line_dash="dash",
                line_width=2.2,
                line_color="#d97706",
                annotation_text=f"PTF ({contract_hour:02d}:00): {ptf_value:,.2f}",
                annotation_position="top right",
                annotation_bgcolor="rgba(254, 243, 199, 0.92)",
                annotation_bordercolor="#d97706",
                annotation_font_color="#92400e",
            )

        updated_at = datetime.now(TZ_IST).strftime("%Y-%m-%d %H:%M TRT")
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            font=dict(color="#0f172a"),
            title=dict(
                text=f"{selected_contract} · PTF Referansı: {ptf_slot} · Güncelleme: {updated_at}",
                font=dict(color="#0f172a", size=16),
            ),
            xaxis=dict(
                title=f"Mum Sırası (Her Mum ≈ {int(lot_size)} Lot)",
                showgrid=True,
                gridcolor="rgba(15, 23, 42, 0.08)",
                linecolor="#cbd5e1",
                tickfont=dict(color="#334155"),
                rangeslider=dict(visible=False),
            ),
            yaxis=dict(
                title="Fiyat (TL/MWh)",
                showgrid=True,
                gridcolor="rgba(15, 23, 42, 0.08)",
                linecolor="#cbd5e1",
                tickfont=dict(color="#334155"),
                zeroline=False,
            ),
            hovermode="x unified",
            height=720,
            margin=dict(l=110, r=45, t=65, b=55),
        )

        if ptf_value is not None:
            y_min = float(candles_df["low"].min())
            y_max = float(candles_df["high"].max())
            pad = max((y_max - y_min) * 0.08, 50.0)
            fig.update_yaxes(range=[min(y_min, ptf_value) - pad, max(y_max, ptf_value) + pad])

            fig.add_annotation(
                x=0,
                xref="paper",
                y=ptf_value,
                yref="y",
                text=f"PTF {ptf_value:,.0f}",
                showarrow=False,
                xanchor="right",
                yanchor="middle",
                xshift=-8,
                bgcolor="rgba(254, 243, 199, 0.95)",
                bordercolor="#d97706",
                borderwidth=1,
                font=dict(color="#92400e", size=11),
            )

        st.plotly_chart(fig, use_container_width=True)

    with tab_data:
        st.subheader("Son İşlemler")
        st.dataframe(load_gip_trades(selected_contract).tail(200), use_container_width=True)
        if show_looker and looker_url:
            st.subheader("Looker Studio Özet")
            st.components.v1.iframe(looker_url, height=700, scrolling=True)


if __name__ == "__main__":
    main()

