import json
import re
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
AUTH = ("API_KEY", API_KEY)


def to_py_number(val, ndigits=None):
    if val is None:
        return None
    num = pd.to_numeric(val, errors="coerce")
    if pd.isna(num):
        return None
    f = float(num)
    if ndigits is not None:
        return round(f, ndigits)
    if f.is_integer():
        return int(f)
    return f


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


def call_gemini_review(activity_summary: dict, peaks: dict, wellness_latest: dict):
    if not GEMINI_API_KEY:
        raise ValueError("Chybí GEMINI_API_KEY v Streamlit Secrets.")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    )
    prompt = f"""Jsi zkušený cyklistický trenér. Zhodnoť následující jízdu v češtině (stručně, věcně, bez zbytečné omáčky) a navrhni jeden konkrétní další trénink.

Data jízdy:
{json.dumps(activity_summary, ensure_ascii=False, default=str)}

Nejlepší průměrné výkony (W):
{json.dumps(peaks, ensure_ascii=False, default=str)}

Aktuální forma (wellness):
{json.dumps(wellness_latest, ensure_ascii=False, default=str)}

Odpověz PŘESNĚ jako validní JSON objekt bez markdownu v tomto tvaru:
{{
  "hodnoceni": "Krátké zhodnocení jízdy (3-5 vět): intenzita, zatížení, jak to sedí do aktuální formy CTL/ATL.",
  "workout_name": "Krátký název dalšího tréninku (např. Z2 Vytrvalost 90m)",
  "workout_days_ahead": 1,
  "workout_description": "Popis tréninku v jednoduché syntaxi Intervals.icu (např. Warmup\\n- 15m 55%\\n\\nMain set\\n- 60m 68%\\n\\nCooldown\\n- 15m 50%)",
  "workout_note": "Krátké zdůvodnění, proč právě tento trénink."
}}"""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4},
    }
    r = requests.post(url, json=payload, timeout=40)
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    return json.loads(text)


def create_intervals_workout(name: str, days_ahead: int, description: str):
    url = f"https://intervals.icu/api/v1/athlete/{ATHLETE_ID}/events"
    target_date = (pd.Timestamp.now() + pd.Timedelta(days=int(days_ahead))).strftime("%Y-%m-%d")
    payload = {
        "category": "WORKOUT",
        "start_date_local": f"{target_date}T00:00:00",
        "type": "Ride",
        "name": name,
        "description": description,
    }
    r = requests.post(url, auth=AUTH, json=payload, timeout=20)
    r.raise_for_status()
    return r.json(), target_date


st.title("Tréninkový přehled")
days = st.slider("Období (dní)", 14, 180, 60)

activities = load_activities(days)
wellness = load_wellness(days)

if activities.empty:
    st.info("Žádné aktivity v zvoleném období.")
    st.stop()

rides = (
    activities[activities["type"].isin(["Ride", "VirtualRide"])].copy()
    if "type" in activities.columns
    else pd.DataFrame()
)

if not rides.empty and "average_watts" in rides.columns:
    rides_with_power = rides[pd.to_numeric(rides["average_watts"], errors="coerce").fillna(0) > 0]
else:
    rides_with_power = pd.DataFrame()

summary_act = rides_with_power.iloc[0] if not rides_with_power.empty else activities.iloc[0]

c1, c2, c3 = st.columns(3)
c1.metric("Poslední TSS", f"{to_py_number(summary_act.get('icu_training_load')) or 0:.0f}")
c2.metric("Průměr W", f"{to_py_number(summary_act.get('average_watts')) or 0:.0f} W")
c3.metric("Průměr TF", f"{to_py_number(summary_act.get('average_heartrate')) or 0:.0f} bpm")

if not wellness.empty:
    pmc_cols = [c for c in ["ctl", "atl"] if c in wellness.columns]
    if pmc_cols:
        fig_pmc = px.line(wellness, x="date", y=pmc_cols, title="Forma (CTL) a únava (ATL)")
        st.plotly_chart(fig_pmc, use_container_width=True)

if not rides.empty and "icu_training_load" in rides.columns:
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
selected_row = activities[activities["id"] == selected_id].iloc[0]

streams = load_activity_streams(selected_id)

# --- MAPA TRASY (Plotly + OpenStreetMap) ---
latlng = streams.get("latlng")
valid_pts = []
if isinstance(latlng, list):
    for pt in latlng:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2 and pt[0] is not None and pt[1] is not None:
            valid_pts.append((float(pt[0]), float(pt[1])))

if len(valid_pts) > 1:
    lats = [p[0] for p in valid_pts]
    lons = [p[1] for p in valid_pts]
    map_df = pd.DataFrame({"lat": lats, "lon": lons})

    fig_map = px.line_map(
        map_df,
        lat="lat",
        lon="lon",
        zoom=11,
        height=380,
        title="Trasa jízdy",
    )
    fig_map.update_traces(line=dict(color="#FF4B2B", width=4))
    fig_map.update_layout(
        map_style="open-street-map",
        margin=dict(l=0, r=0, t=35, b=0),
        map_center=dict(lat=float(np.mean(lats)), lon=float(np.mean(lons))),
    )
    st.plotly_chart(fig_map, use_container_width=True)
else:
    st.caption("Tato aktivita neobsahuje GPS data (např. trenažer / ROUVY).")

# --- GRAFY A NEJLEPŠÍ VÝKONY ---
peaks = {}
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
    fig.add_trace(
        go.Scatter(x=x_axis, y=watts_smooth, name="Výkon 10s (W)", line=dict(width=1.8)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x_axis, y=hr, name="Tep (bpm)", line=dict(width=1.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x_axis, y=alt, name="Výška (m)", fill="tozeroy", line=dict(width=1.2)),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=490,
        margin=dict(l=10, r=10, t=25, b=60),
        legend=dict(orientation="h", y=-0.22, x=0.0),
    )
    fig.update_xaxes(title_text=x_label, row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    if watts.notna().sum() > 10:
        intervals = {"5s": 5, "1m": 60, "3m": 180, "5m": 300, "20m": 1200}
        pc_rows = []
        for label, sec in intervals.items():
            val = best_rolling_mean(watts.ffill().fillna(0), sec)
            if val is not None:
                rounded = int(round(val))
                peaks[label] = rounded
                pc_rows.append({"Úsek": label, "Max W": rounded})
        if pc_rows:
            st.caption("Nejlepší průměrné výkony v této jízdě")
            st.dataframe(pd.DataFrame(pc_rows), hide_index=True, use_container_width=True)

# --- HODNOCENÍ AI GEMINI + PLÁNOVÁNÍ TRÉNINKU ---
st.divider()
st.subheader("Hodnocení AI Gemini a plánování tréninku")

if st.button("Vyhodnotit jízdu přes Gemini", type="primary"):
    w_latest = {}
    if not wellness.empty:
        wl = wellness.iloc[-1]
        w_latest = {
            "CTL": to_py_number(wl.get("ctl"), 1),
            "ATL": to_py_number(wl.get("atl"), 1),
        }

    act_summary = {
        "nazev": str(selected_row.get("name") or ""),
        "typ": str(selected_row.get("type") or ""),
        "vzdalenost_km": to_py_number((to_py_number(selected_row.get("distance")) or 0) / 1000.0, 1),
        "cas_min": to_py_number((to_py_number(selected_row.get("moving_time")) or 0) / 60.0, 1),
        "tss": to_py_number(selected_row.get("icu_training_load")),
        "prumer_w": to_py_number(selected_row.get("average_watts")),
        "np_w": to_py_number(selected_row.get("icu_weighted_avg_watts")),
        "prumer_tf": to_py_number(selected_row.get("average_heartrate")),
        "prevyseni_m": to_py_number(selected_row.get("total_elevation_gain")),
    }

    with st.spinner("Gemini analyzuje jízdu..."):
        try:
            review = call_gemini_review(act_summary, peaks, w_latest)
            st.session_state["gemini_review"] = review
            st.session_state["gemini_review_for"] = selected_id
        except Exception as e:
            st.error(f"Chyba při volání Gemini: {e}")

review = st.session_state.get("gemini_review")
if review and st.session_state.get("gemini_review_for") == selected_id:
    st.markdown(f"**Hodnocení:** {review.get('hodnoceni', '')}")
    st.info(
        f"**Doporučený trénink:** {review.get('workout_name', '')}\n\n"
        f"{review.get('workout_note', '')}"
    )

    with st.expander("Upravit trénink před odesláním do Intervals.icu", expanded=False):
        w_name = st.text_input("Název tréninku", value=review.get("workout_name", "Trénink"))
        w_days = st.number_input(
            "Za kolik dní naplánovat",
            min_value=0,
            max_value=14,
            value=int(to_py_number(review.get("workout_days_ahead")) or 1),
        )
        w_desc = st.text_area(
            "Struktura tréninku (syntaxe Intervals.icu)",
            value=review.get("workout_description", ""),
            height=140,
        )

    if st.button("Naplánovat trénink do Intervals.icu"):
        try:
            _, scheduled_date = create_intervals_workout(w_name, w_days, w_desc)
            st.success(f"Trénink **{w_name}** byl přidán do Intervals.icu na datum **{scheduled_date}**.")
        except Exception as e:
            st.error(f"Nepodařilo se zapsat trénink do Intervals.icu: {e}")
