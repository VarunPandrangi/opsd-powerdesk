import streamlit as st
import pandas as pd
import os
import yaml
import plotly.graph_objects as go
from depth_chart import render_depth_chart

# Page Config
st.set_page_config(page_title="OPSD PowerDesk Dashboard", layout="wide")

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()
OUTPUT_DIR = config['data']['output_dir']
COUNTRIES = config['countries']

@st.cache_data
def load_data(country_code):
    # 1. Try loading Online Simulation (Best for Live Country)
    sim_path = os.path.join(OUTPUT_DIR, f'{country_code}_online_simulation.csv')
    
    if os.path.exists(sim_path):
        df = pd.read_csv(sim_path, parse_dates=['timestamp'])
        df['source'] = 'simulation'
    else:
        # 2. Fallback to Anomalies File (Test Set)
        anom_path = os.path.join(OUTPUT_DIR, f'{country_code}_anomalies.csv')
        if os.path.exists(anom_path):
            df = pd.read_csv(anom_path, parse_dates=['timestamp'])
            df['source'] = 'test_set'
        else:
            return pd.DataFrame(), pd.DataFrame()

    # Set Index
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.set_index('timestamp').sort_index()
    
    # Load Updates Log
    update_path = os.path.join(OUTPUT_DIR, f'{country_code}_online_updates.csv')
    if os.path.exists(update_path):
        df_updates = pd.read_csv(update_path, parse_dates=['timestamp'])
        df_updates['timestamp'] = pd.to_datetime(df_updates['timestamp'], utc=True)
        df_updates = df_updates.set_index('timestamp').sort_index()
    else:
        df_updates = pd.DataFrame()

    return df, df_updates

st.markdown(
    """<style>
    .stApp {background:#121925; color:#eef3fa}
    [data-testid="stHeader"] {background:#121925}
    .block-container {max-width:1320px;padding-top:3rem}
    .grid-masthead {padding:clamp(14px,3vw,35px);border-bottom:3px solid #ffbd91;background:radial-gradient(ellipse at 80% 100%,#30456a,#192538 55%,#142031);}
    .grid-masthead h1 {font-size:clamp(2.65rem,5.5vw,5.1rem)!important;letter-spacing:-.065em;line-height:.95!important;margin:0;}
    .grid-masthead p {margin:.7rem 0 0;color:#cfdaed;}
    [data-testid="stMetric"] {border:1px solid #394758;border-top:3px solid #ffbd91;background:#1b293a;padding:.8rem 1rem;color:#f4f8ff}
    [data-testid="stMetricValue"] {color:#ffd2b5;font-variant-numeric:tabular-nums}
    </style>""", unsafe_allow_html=True)
st.markdown(
    '<header class="grid-masthead"><h1>OPSD PowerDesk</h1>'
    '<p>Replay day-ahead electricity forecasts and review the hours that departed from expectations.</p></header>',
    unsafe_allow_html=True,
)
country_control, time_control = st.columns([1, 3], gap="large")
with country_control:
    selected_country = st.selectbox("Power grid", COUNTRIES,
                                    format_func={"DE": "Germany", "ES": "Spain", "FR": "France"}.get)
df, df_updates = load_data(selected_country)

if df.empty:
    st.error(f"No data found for {selected_country}.")
    st.stop()

# Time Travel Slider
min_time = df.index.min()
max_time = df.index.max()

# Start with a visible 24-hour forecast wherever available.
default_time = max(min_time, max_time - pd.Timedelta(hours=24))

current_time = time_control.slider(
    "Replay time (UTC)",
    min_value=min_time.to_pydatetime(),
    max_value=max_time.to_pydatetime(),
    value=default_time.to_pydatetime(),
    step=pd.Timedelta(hours=1),
    format="MM-DD HH:mm"
)
# Ensure timezone awareness (UTC)
current_time = pd.Timestamp(current_time).tz_localize('UTC') if pd.Timestamp(current_time).tz is None else pd.Timestamp(current_time)

# --- Data Slicing ---
# History: Last 14 days
history_start = current_time - pd.Timedelta(days=14)
mask_history = (df.index >= history_start) & (df.index <= current_time)
df_history = df.loc[mask_history]

# Future: Next 24h (Forecast Cone)
# We take the rows immediately following current_time
# In our data structure, these rows contain the forecast made for that time
mask_future = (df.index > current_time) & (df.index <= current_time + pd.Timedelta(hours=24))
df_future = df.loc[mask_future]

# --- KPI Tiles ---
st.caption(current_time.strftime("%d %b %Y · %H:%M UTC"))

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

# 1. Rolling 7d MASE
# We calculate this on the fly for the *visible* history window (last 7 days of it)
history_7d = df_history[df_history.index > current_time - pd.Timedelta(days=7)]
mase_val = "N/A"
if len(history_7d) > 24:
    mae = (history_7d['y_true'] - history_7d['yhat']).abs().mean()
    # Naive seasonal error (approximate)
    naive_err = (history_7d['y_true'].diff(24)).abs().mean()
    if naive_err > 0:
        mase = mae / naive_err
        mase_val = f"{mase:.3f}"

kpi1.metric("7-day MASE", mase_val, help="Mean absolute error relative to a 24-hour seasonal baseline.")

# 2. 7d PI Coverage
cov_val = "N/A"
if len(history_7d) > 0:
    inside = (history_7d['y_true'] >= history_7d['lo']) & (history_7d['y_true'] <= history_7d['hi'])
    cov = inside.mean() * 100
    cov_val = f"{cov:.1f}%"

kpi2.metric("7-day interval coverage", cov_val, help="Share of readings within the nominal 80% prediction interval.")

# 3. Anomalies Today
history_24h = df_history[df_history.index > current_time - pd.Timedelta(hours=24)]
anom_count = 0
if len(history_24h) > 0:
    anom_count = history_24h['flag_z'].sum()
    
kpi3.metric("Anomalies (Last 24h)", int(anom_count), delta_color="inverse")

# 4. Last Update
last_update_str = "Offline"
last_reason = ""
if not df_updates.empty:
    # Find last update <= current_time
    past_updates = df_updates[df_updates.index <= current_time]
    if not past_updates.empty:
        last_upd = past_updates.iloc[-1]
        last_update_str = last_upd.name.strftime('%H:%M')
        last_reason = last_upd['reason']

kpi4.metric("Last forecast update", last_update_str, help=last_reason or None)

# --- Main Chart ---
tab1, tab3d, tab2, comparison = st.tabs(["Forecast Replay", "3D Load and Error", "Data View", "Day-ahead benchmark"])

with tab1:
    window, alert_column = st.columns([1.45, 1], gap="large")
    hours = window.radio("History window", (24, 72, 336), index=2,
                         format_func={24: "24 hours", 72: "3 days", 336: "14 days"}.get, horizontal=True)
    visible_history = df_history.loc[df_history.index > current_time - pd.Timedelta(hours=hours)]
    flagged = visible_history.loc[visible_history['flag_z'].eq(1), ['y_true', 'yhat']].copy()
    with alert_column.expander(f"Flagged hours in view ({len(flagged)})", expanded=True):
        if flagged.empty:
            st.caption("No residual alerts in this window.")
        else:
            flagged["Error"] = flagged['y_true'] - flagged['yhat']
            st.dataframe(
                flagged.rename(columns={'y_true': "Actual MW", 'yhat': "Forecast MW"})
                .sort_index(ascending=False).head(5).round(0),
            )
    fig = go.Figure()

    # Actuals
    fig.add_trace(go.Scatter(
        x=visible_history.index, y=visible_history['y_true'],
        mode='lines', name='Actual Load',
        line=dict(color='#ffbd91', width=2.4)
    ))

    # Forecast (History)
    fig.add_trace(go.Scatter(
        x=visible_history.index, y=visible_history['yhat'],
        mode='lines', name='Forecast (Past)',
        line=dict(color='#6bb8f2', width=1, dash='dot')
    ))

    # Anomalies
    anoms = visible_history[visible_history['flag_z'] == 1]
    if not anoms.empty:
        fig.add_trace(go.Scatter(
            x=anoms.index, y=anoms['y_true'],
            mode='markers', name='Anomaly',
            marker=dict(color='#ff9c73', size=8, symbol='x')
        ))

    # Forecast Cone (Future)
    if not df_future.empty:
        # Mean
        fig.add_trace(go.Scatter(
            x=df_future.index, y=df_future['yhat'],
            mode='lines', name='Forecast (Next 24h)',
            line=dict(color='#6bb8f2', width=2)
        ))
        # PI
        fig.add_trace(go.Scatter(
            x=df_future.index.tolist() + df_future.index[::-1].tolist(),
            y=df_future['hi'].tolist() + df_future['lo'][::-1].tolist(),
            fill='toself', fillcolor='rgba(107,184,242,0.19)',
            line=dict(color='rgba(255,255,255,0)'),
            name='80% PI', showlegend=True
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1b293a", plot_bgcolor="#1b293a",
        font={"color": "#e6effa"},
        legend={"orientation": "h", "y": 1.09},
        margin={"l": 18, "r": 18, "t": 48, "b": 35},
        xaxis_title="Time (UTC)",
        yaxis_title="Load (MW)",
        height=385,
        hovermode="x unified"
    )
    fig.update_xaxes(gridcolor="#394a62")
    fig.update_yaxes(gridcolor="#394a62")
    st.plotly_chart(fig, config={"displayModeBar": False})

    # --- Anomaly Tape ---
    st.subheader("Anomaly Tape (Last 14 Days)")
    
    tape_fig = go.Figure()
    
    # Background
    tape_fig.add_trace(go.Scatter(
        x=visible_history.index, y=[1]*len(visible_history),
        mode='lines', line=dict(color='#394a62', width=15),
        hoverinfo='skip', showlegend=False
    ))
    
    # Anomalies (Z-score or CUSUM)
    # Check if flag_cusum exists
    if 'flag_cusum' in visible_history.columns:
        tape_anoms = visible_history[(visible_history['flag_z'] == 1) | (visible_history['flag_cusum'] == 1)]
    else:
        tape_anoms = visible_history[visible_history['flag_z'] == 1]
        
    if not tape_anoms.empty:
        tape_fig.add_trace(go.Scatter(
            x=tape_anoms.index, y=[1]*len(tape_anoms),
            mode='markers',
            marker=dict(color='#ff9c73', size=10, symbol='square'),
            name='Anomaly',
            text=tape_anoms.index.strftime('%Y-%m-%d %H:%M'),
            hovertemplate='Anomaly: %{text}<extra></extra>'
        ))
        
    tape_fig.update_layout(
        height=125,
        yaxis=dict(visible=False, range=[0.9, 1.1]),
        xaxis=dict(visible=True, title="Time"),
        margin=dict(l=10, r=10, t=10, b=30),
        showlegend=False,
        plot_bgcolor="#1b293a", paper_bgcolor="#1b293a", font={"color": "#e6effa"}
    )
    st.plotly_chart(tape_fig, config={"displayModeBar": False})

with tab3d:
    trajectory = df_history[["y_true", "yhat"]].dropna().tail(96)
    if trajectory.empty:
        st.info("No paired load and forecast readings are available for this replay window.")
    else:
        errors = trajectory["y_true"] - trajectory["yhat"]
        hours = (trajectory.index - trajectory.index[0]).total_seconds() / 3600
        render_depth_chart(
            [
                (hours, trajectory["y_true"], errors, "#ffbd91"),
                (hours, trajectory["yhat"], errors * 0, "#9bc5ff"),
            ],
            title="Actual load in copper · Forecast in blue",
            vertical="Load (MW)",
            depth="Error (MW)",
        )
        st.caption("Last 96 paired observations. Error is actual load minus forecast. The blue trajectory marks zero error.")

with tab2:
    st.dataframe(df_history.sort_index(ascending=False))

with comparison:
    st.subheader(f"{selected_country} · Does the model beat last week?")
    st.caption("Separate test period · UTC · Choose a date below. The replay slider does not affect this tab.")
    path = os.path.join(OUTPUT_DIR, f"{selected_country}_day_ahead.csv")
    if not os.path.isfile(path):
        st.info("Run python -m src.day_ahead to build this grid's comparison.")
    else:
        data = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        weekly_error = (data.actual - data.last_week).abs().mean()
        model_error = (data.actual - data.prediction).abs().mean()
        inside = data.actual.between(data.lower, data.upper).mean()
        baseline_col, model_col, coverage_col = st.columns(3)
        baseline_col.metric("Last week MAE", f"{weekly_error:,.0f} MW")
        model_col.metric("Boosted model MAE", f"{model_error:,.0f} MW")
        coverage_col.metric("Inside the 90% band", f"{inside:.1%}")
        st.caption(f"Based on {len(data):,} paired hours. Bands use earlier errors by hour. Actual coverage can fall below 90%.")
        days = sorted(set(data.index.date), reverse=True)
        day = st.selectbox("Forecast day (UTC)", days)
        sample = data.loc[data.index.date == day].reindex(pd.date_range(str(day), periods=24, freq="h", tz="UTC"))
        chart = go.Figure()
        chart.add_scatter(x=sample.index, y=sample.upper, line_width=0, showlegend=False, hoverinfo="skip")
        chart.add_scatter(x=sample.index, y=sample.lower, line_width=0, name="90% band",
                          fill="tonexty", fillcolor="rgba(85,145,207,.19)", hoverinfo="skip")
        for field, label, color, style in [
            ("last_week", "Last week", "#8b8f9f", "dot"),
            ("prediction", "Boosted model", "#518dd2", "solid"),
            ("actual", "Observed", "#db8649", "solid"),
        ]:
            chart.add_scatter(x=sample.index, y=sample[field], name=label,
                              line=dict(color=color, dash=style, width=2.5), mode="lines")
        chart.update_xaxes(tickformat="%H:%M")
        chart.update_layout(height=350, hovermode="x unified", yaxis_title="Demand (MW)",
                            margin=dict(t=12, b=25), legend=dict(orientation="h"))
        st.plotly_chart(chart, use_container_width=True)
        st.download_button("Export benchmark CSV", data.to_csv(), f"{selected_country}-day-ahead.csv", "text/csv")
