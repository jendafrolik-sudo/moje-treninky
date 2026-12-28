import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="Můj trénink", layout="centered")


def check_password():
    if st.session_state.get("auth"):
        return True
    pwd = st.text_input("Heslo", type="password")
    if st.button("Přihlásit"):
        if pwd == st.secrets["APP_PASSWORD"]:
            st.session_state["auth"] = True
            st.rerun()
        else:
            st.error("Špatné heslo")
    return False


if not check_password():
    st.stop()

API_KEY = st.secrets["INTERVALS_API_KEY"]
ATHLETE_ID = st.secrets["INTERVALS_ATHLETE_ID"]
AUTH = ("API_KEY", API_KEY)


@st.cache_data(ttl=900)
def load_activities(days=60):
    url = f"https://intervals.icu/api/v1/athlete/{ATHLETE_ID}/activities"
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    r = requests.get(url, auth=AUTH, params={"oldest": start, "newest": end}, timeout=20)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["start_date_local"]).dt.tz_localize(None)
    return df.sort_values("date", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=900)
def load_wellness(days=60):
    url = f"https://intervals.icu/api/v1/athlete/{ATHLETE_ID}/wellness"
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    r = requests.get(url, auth=AUTH, params={"oldest": start, "newest": end}, timeout=20)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["id"])
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=3600)
def load_activity_streams(activity_id: str):
    url = f"https://intervals.icu/api/v1/activity/{activity_id}/streams"
    params = {"types": "time,distance,watts,heartrate,cadence,altitude,latlng"}
    r = requests.get(url, auth=AUTH, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    streams = {}
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "type" in item and "data" in item:
                streams[item["type"]] = item["data"]
    elif isinstance(data, dict):
        streams = data
    return streams


def best_rolling_mean(series: pd.Series, seconds: int):
    if series is None or len(series) < seconds:
        return None
    val = series.rolling(seconds, min_periods=seconds).mean().max()
    return None if pd.isna(val) else float(val)


st.title("Tréninkový přehled")
days = st.slider("Období (dní)", 14, 180, 60)

activities = load_activities(days)
wellness = load_wellness(days)

if activities.empty:
    st.info("Žádné aktivity v zvoleném období.")
    st.stop()

last = activities.iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Poslední TSS", f"{last.get('icu_training_load') or 0:.0f}")
c2.metric("Průměr W", f"{last.get('average_watts') or 0:.0f} W")
c3.metric("Průměr TF", f"{last.get('average_heartrate') or 0:.0f} bpm")

if not wellness.empty:
    pmc_cols = [c for c in ["ctl", "atl"] if c in wellness.columns]
    if pmc_cols:
        fig_pmc = px.line(wellness, x="date", y=pmc_cols, title="Forma (CTL) a únava (ATL)")
        st.plotly_chart(fig_pmc, use_container_width=True)

rides = activities[activities["type"].isin(["Ride", "VirtualRide"])].copy()
if not rides.empty:
    fig_tss = px.bar(
        rides.sort_values("date"),
        x="date",
        y="icu_training_load",
        title="Tréninková zátěž (TSS)",
        labels={"date": "Datum", "icu_training_load": "TSS"},
    )
    st.plotly_chart(fig_tss, use_container_width=True)

st.divider()
st.subheader("Detail vybrané jízdy")

options = {
    f"{row['date'].strftime('%d.%m.%Y %H:%M')} – {row.get('name') or row.get('type')}": row["id"]
    for _, row in activities.head(30).iterrows()
}
selected_label = st.selectbox("Vyber aktivitu", list(options.keys()))
selected_id = options[selected_label]

streams = load_activity_streams(selected_id)

latlng = streams.get("latlng")
if latlng and len(latlng) > 1:
    coords = [[pt[1], pt[0]] for pt in latlng if isinstance(pt, (list, tuple)) and len(pt) >= 2]
    if len(coords) > 1:
        path_df = pd.DataFrame({"path": [coords]})
        mid_lat = np.mean([c[1] for c in coords])
        mid_lon = np.mean([c[0] for c in coords])

        layer = pdk.Layer(
            "PathLayer",
            data=path_df,
            get_path="path",
            get_color=[255, 80, 0, 230],
            width_min_pixels=4,
        )
        view_state = pdk.ViewState(latitude=mid_lat, longitude=mid_lon, zoom=11)
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state))
else:
    st.caption("Tato aktivita neobsahuje GPS data (např. trenažer / ROUVY).")

time_s = streams.get("time")
if time_s:
    dist_km = np.array(streams.get("distance") or np.arange(len(time_s)), dtype=float) / 1000.0
    watts = pd.Series(streams.get("watts") or [np.nan] * len(time_s), dtype=float)
    hr = pd.Series(streams.get("heartrate") or [np.nan] * len(time_s), dtype=float)
    alt = pd.Series(streams.get("altitude") or [np.nan] * len(time_s), dtype=float)

    x_axis = dist_km if streams.get("distance") else np.array(time_s) / 60.0
    x_label = "Vzdálenost (km)" if streams.get("distance") else "Čas (min)"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
    )

    watts_smooth = watts.rolling(10, min_periods=1).mean()
    fig.add_trace(go.Scatter(x=x_axis, y=watts_smooth, name="Výkon 10s (W)", line=dict(width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_axis, y=hr, name="Tep (bpm)", line=dict(width=1.5)), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=x_axis, y=alt, name="Výška (m)", fill="tozeroy", line=dict(width=1.2)),
        row=2,
        col=1,
    )

    fig.update_layout(height=460, margin=dict(l=10, r=10, t=25, b=10), legend=dict(orientation="h"))
    fig.update_xaxes(title_text=x_label, row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    if watts.notna().sum() > 10:
        intervals = {"5s": 5, "1m": 60, "5m": 300, "20m": 1200}
        pc_rows = []
        for label, sec in intervals.items():
            val = best_rolling_mean(watts.ffill().fillna(0), sec)
            if val is not None:
                pc_rows.append({"Úsek": label, "Max W": round(val)})
        if pc_rows:
            st.caption("Nejlepší průměrné výkony v této jízdě")
            st.dataframe(pd.DataFrame(pc_rows), hide_index=True, use_container_width=True)
