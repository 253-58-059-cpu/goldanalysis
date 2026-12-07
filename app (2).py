
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
import os
import warnings

warnings.filterwarnings("ignore")

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Gold Analytics Pro",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0b1120 0%, #111827 100%);
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -1px;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 25px;
}

.kpi-card {
    background: linear-gradient(145deg, #1e293b, #172033);
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 16px;
    min-height: 125px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.15);
}

.kpi-label {
    color: #94a3b8;
    font-size: 13px;
}

.kpi-value {
    color: #f8fafc;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.kpi-sub {
    color: #38bdf8;
    font-size: 12px;
    margin-top: 5px;
}

.section-title {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 12px;
}

div[data-testid="stPlotlyChart"] {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 8px;
}

.stButton button {
    border-radius: 9px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# COLOR PALETTE
# =========================================================

GOLD = "#F5C542"
BLUE = "#38BDF8"
GREEN = "#22C55E"
RED = "#F87171"
PURPLE = "#A78BFA"
CYAN = "#22D3EE"

PALETTE = [
    GOLD, BLUE, GREEN, RED, PURPLE, CYAN,
    "#FB923C", "#F472B6"
]


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_data():
    path = os.path.join(
        os.path.dirname(__file__),
        "goldprice_cleaned.csv"
    )

    data = pd.read_csv(path)

    data.columns = data.columns.str.lower().str.strip()

    date_cols = [
        c for c in data.columns
        if any(x in c for x in ["date", "time", "timestamp"])
    ]

    date_col = date_cols[0] if date_cols else None

    if date_col:
        data[date_col] = pd.to_datetime(
            data[date_col], errors="coerce"
        )
        data = data.dropna(subset=[date_col])
        data = data.sort_values(date_col).reset_index(drop=True)

    for col in [
        "price", "open", "high", "low", "close", "volume"
    ]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

    numeric = data.select_dtypes(include=np.number).columns

    data[numeric] = data[numeric].replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=[c for c in ["close"] if c in data.columns]
    ).reset_index(drop=True)

    # Feature engineering
    if "close" in data.columns and "open" in data.columns:
        data["daily_change"] = data["close"] - data["open"]
        data["daily_return"] = data["close"].pct_change() * 100

        data["price_direction"] = np.where(
            data["daily_change"] >= 0,
            "Bullish", "Bearish"
        )

    if "high" in data.columns and "low" in data.columns:
        data["volatility"] = data["high"] - data["low"]

        data["volatility_pct"] = (
            data["volatility"] /
            data["close"].replace(0, np.nan)
        ) * 100

    data["MA_7"] = data["close"].rolling(7).mean()
    data["MA_30"] = data["close"].rolling(30).mean()

    data["observation"] = np.arange(1, len(data) + 1)

    if "volume" in data.columns:
        ranks = data["volume"].rank(method="first")

        try:
            data["volume_category"] = pd.qcut(
                ranks, 4,
                labels=["Low", "Medium", "High", "Very High"]
            )
        except ValueError:
            data["volume_category"] = "Normal"

    if "volatility" in data.columns:
        try:
            data["volatility_category"] = pd.qcut(
                data["volatility"].rank(method="first"),
                3,
                labels=["Low", "Medium", "High"]
            )
        except ValueError:
            data["volatility_category"] = "Normal"

    return data, date_col


try:
    df, DATE_COL = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

if df.empty:
    st.warning("No valid data available.")
    st.stop()

if "close" not in df.columns:
    st.error("The dataset must contain a close column.")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("# 🥇 GOLD ANALYTICS")
st.sidebar.caption("Professional Market Intelligence")

st.sidebar.divider()

theme = st.sidebar.selectbox(
    "Dashboard Theme",
    ["Dark", "Light"]
)

if theme == "Light":
    template = "plotly_white"
    st.markdown("""
    <style>
    .stApp {
        background: #f1f5f9;
    }
    .main-title, .section-title {
        color: #0f172a;
    }
    .kpi-card {
        background: white;
        border-color: #e2e8f0;
    }
    .kpi-value {
        color: #0f172a;
    }
    div[data-testid="stPlotlyChart"] {
        background: white;
        border-color: #e2e8f0;
    }
    </style>
    """, unsafe_allow_html=True)
else:
    template = "plotly_dark"


# =========================================================
# DATE / OBSERVATION FILTER
# =========================================================

st.sidebar.markdown("### 📅 Data Filters")

if DATE_COL:
    min_date = df[DATE_COL].min().date()
    max_date = df[DATE_COL].max().date()

    preset = st.sidebar.selectbox(
        "Date Range",
        ["All Data", "Today", "7 Days", "30 Days",
         "90 Days", "Custom"]
    )

    if preset == "Today":
        start_date = max_date
        end_date = max_date

    elif preset == "7 Days":
        start_date = max(
            min_date, max_date - pd.Timedelta(days=6)
        )
        end_date = max_date

    elif preset == "30 Days":
        start_date = max(
            min_date, max_date - pd.Timedelta(days=29)
        )
        end_date = max_date

    elif preset == "90 Days":
        start_date = max(
            min_date, max_date - pd.Timedelta(days=89)
        )
        end_date = max_date

    elif preset == "Custom":
        dates = st.sidebar.date_input(
            "Select date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

        if isinstance(dates, (tuple, list)) and len(dates) == 2:
            start_date, end_date = dates
        else:
            start_date, end_date = min_date, max_date

    else:
        start_date, end_date = min_date, max_date

    filtered = df[
        (df[DATE_COL].dt.date >= start_date) &
        (df[DATE_COL].dt.date <= end_date)
    ].copy()

else:
    st.sidebar.info(
        "No genuine date column found. "
        "Using observation range instead."
    )

    if len(df) > 1:
        obs_range = st.sidebar.slider(
            "Observation Range",
            1, len(df),
            (1, len(df))
        )

        filtered = df[
            df["observation"].between(
                obs_range[0], obs_range[1]
            )
        ].copy()
    else:
        filtered = df.copy()

if filtered.empty:
    st.warning("No records found for the selected filter.")
    st.stop()


# =========================================================
# ADD CHART FILTERS
# =========================================================

st.sidebar.markdown("### 📊 Chart Settings")

metric_options = [
    c for c in ["price", "close", "open", "high", "low"]
    if c in filtered.columns
]

metric = st.sidebar.selectbox(
    "Primary Price Metric",
    metric_options
)

chart_limit = st.sidebar.slider(
    "Maximum Chart Observations",
    50,
    max(50, len(filtered)),
    min(500, max(50, len(filtered)))
)

# Preserve the complete filtered dataset for KPIs.
# Use a sampled copy for large charts.
chart_df = filtered.copy()

if len(chart_df) > chart_limit:
    chart_df = chart_df.iloc[
        np.linspace(
            0, len(chart_df) - 1,
            chart_limit, dtype=int
        )
    ].copy()

x_col = DATE_COL if DATE_COL else "observation"


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def new_fig(fig):
    fig.update_layout(
        template=template,
        font=dict(family="Inter", size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=35, r=25, t=55, b=35),
        hoverlabel=dict(
            bgcolor="#1e293b",
            font_size=12
        ),
        transition_duration=500
    )

    return fig


def show_chart(title, fig, key):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )

    fig = new_fig(fig)

    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key,
        config={
            "responsive": True,
            "displaylogo": False,
            "toImageButtonOptions": {
                "format": "png",
                "filename": key,
                "scale": 2
            }
        }
    )

    # Individual PNG export
    try:
        png = fig.to_image(format="png", scale=2)

        st.download_button(
            "⬇ Download PNG",
            data=png,
            file_name=f"{key}.png",
            mime="image/png",
            key=f"png_{key}"
        )
    except Exception:
        st.caption("Use the camera icon in the chart toolbar to export PNG.")


def price_frame(data):
    cols = [
        c for c in ["open", "high", "low", "close"]
        if c in data.columns
    ]
    return data[cols].mean().to_dict()


def make_pdf(data):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    pdf.setTitle("Gold Price Analytics Report")

    y = height - 60

    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(45, y, "GOLD PRICE ANALYTICS REPORT")

    y -= 40

    pdf.setFont("Helvetica", 11)

    metrics = [
        ("Total Observations", len(data)),
        ("Average Close", data["close"].mean()),
        ("Maximum Close", data["close"].max()),
        ("Minimum Close", data["close"].min()),
        ("Latest Close", data["close"].iloc[-1]),
    ]

    if "daily_return" in data:
        metrics.append(
            ("Average Return (%)", data["daily_return"].mean())
        )

    for label, value in metrics:
        pdf.drawString(50, y, f"{label}: {value:,.4f}" if isinstance(
            value, (float, np.floating)
        ) else f"{label}: {value}")

        y -= 25

    y -= 20

    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Statistical Summary")

    y -= 25

    pdf.setFont("Helvetica", 9)

    summary = data[
        data.select_dtypes(include=np.number).columns
    ].describe()

    for line in summary.round(3).to_string().split("\n"):
        if y < 50:
            pdf.showPage()
            y = height - 50
            pdf.setFont("Helvetica", 9)

        pdf.drawString(40, y, line[:115])
        y -= 14

    pdf.save()

    buffer.seek(0)
    return buffer.getvalue()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🥇 Gold Price Analytics</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Advanced market intelligence • Interactive analytics • '
    'Statistical insights'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    f"Showing {len(filtered):,} records | "
    f"{len(df):,} total observations"
)


# =========================================================
# KPI CARDS
# =========================================================

latest = filtered["close"].iloc[-1]
average = filtered["close"].mean()
highest = filtered["close"].max()
lowest = filtered["close"].min()

first_close = filtered["close"].iloc[0]

change = latest - first_close
change_pct = (
    (change / first_close) * 100
    if first_close != 0 else 0
)

kpi_values = [
    ("LATEST GOLD PRICE", latest, "Current selected-period close"),
    ("AVERAGE PRICE", average, "Average closing price"),
    ("HIGHEST PRICE", highest, "Maximum closing price"),
    ("LOWEST PRICE", lowest, "Minimum closing price"),
]

cols = st.columns(4)

for col, (label, value, sub) in zip(cols, kpi_values):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value:,.2f}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Price Change",
        f"{change:,.2f}",
        f"{change_pct:.2f}%"
    )

with c2:
    st.metric(
        "Total Records",
        f"{len(filtered):,}"
    )

with c3:
    if "volume" in filtered:
        st.metric(
            "Average Volume",
            f"{filtered['volume'].mean():,.2f}"
        )
    else:
        st.metric("Average Volume", "Not available")


# =========================================================
# DOWNLOAD OPTIONS
# =========================================================

st.markdown("### 📥 Export Dashboard Data")

d1, d2 = st.columns(2)

with d1:
    st.download_button(
        "Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="goldprice_filtered.csv",
        mime="text/csv"
    )

with d2:
    st.download_button(
        "Download PDF Report",
        data=make_pdf(filtered),
        file_name="goldprice_analytics_report.pdf",
        mime="application/pdf"
    )


# =========================================================
# TABS
# =========================================================

tabs = st.tabs([
    "📊 Overview",
    "📈 Price Analysis",
    "📉 Statistical Analysis",
    "🔍 Advanced Analytics",
    "📋 Data Explorer"
])


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    left, right = st.columns(2)

    # 1. AREA CHART
    fig = px.area(
        chart_df,
        x=x_col,
        y=metric,
        title="Gold Price Area Trend",
        color_discrete_sequence=[GOLD]
    )

    with left:
        show_chart("1. Area Chart", fig, "area_chart")

    # 2. LINE CHART
    fig = px.line(
        chart_df,
        x=x_col,
        y="close",
        title="Closing Price Trend",
        color_discrete_sequence=[BLUE]
    )

    fig.update_traces(line_width=2.5)

    with right:
        show_chart("2. Line Chart", fig, "line_chart")

    left, right = st.columns(2)

    # 3. BAR CHART
    bar_data = filtered.copy()

    if DATE_COL:
        bar_data["period"] = bar_data[DATE_COL].dt.to_period("M").astype(str)
    else:
        bar_data["period"] = pd.cut(
            bar_data["observation"],
            bins=min(12, len(bar_data)),
            labels=False
        )

    bar_data = bar_data.groupby(
        "period", observed=True
    )["close"].mean().reset_index()

    fig = px.bar(
        bar_data,
        x="period",
        y="close",
        color="close",
        color_continuous_scale="Sunset",
        title="Average Gold Price by Period"
    )

    with left:
        show_chart("3. Bar Chart", fig, "bar_chart")

    # 4. HORIZONTAL BAR CHART
    avg_prices = price_frame(filtered)

    horizontal = pd.DataFrame(
        list(avg_prices.items()),
        columns=["Metric", "Average"]
    )

    fig = px.bar(
        horizontal,
        x="Average",
        y="Metric",
        orientation="h",
        color="Average",
        color_continuous_scale="Viridis"
    )

    with right:
        show_chart(
            "4. Horizontal Bar Chart",
            fig,
            "horizontal_bar"
        )

    left, right = st.columns(2)

    # 5. PIE CHART
    if "price_direction" in filtered:
        pie_data = filtered["price_direction"].value_counts().reset_index()
        pie_data.columns = ["Direction", "Count"]

        fig = px.pie(
            pie_data,
            names="Direction",
            values="Count",
            hole=0,
            color_discrete_sequence=[GREEN, RED]
        )

        with left:
            show_chart("5. Pie Chart", fig, "pie_chart")

        # 6. DONUT CHART
        if "volume_category" in filtered:
            donut_data = filtered["volume_category"].value_counts().reset_index()
            donut_data.columns = ["Volume", "Count"]

            fig = px.pie(
                donut_data,
                names="Volume",
                values="Count",
                hole=0.65,
                color_discrete_sequence=PALETTE
            )

            with right:
                show_chart("6. Donut Chart", fig, "donut_chart")

    # 7. STACKED BAR
    if "volatility_category" in filtered and "price_direction" in filtered:
        stacked = pd.crosstab(
            filtered["volatility_category"],
            filtered["price_direction"]
        ).reset_index()

        fig = px.bar(
            stacked,
            x="volatility_category",
            y=["Bullish", "Bearish"],
            barmode="stack",
            color_discrete_sequence=[GREEN, RED]
        )

        show_chart(
            "7. Stacked Bar Chart",
            fig,
            "stacked_bar"
        )


# =========================================================
# TAB 2: PRICE ANALYSIS
# =========================================================

with tabs[1]:

    left, right = st.columns(2)

    # 8. STACKED AREA
    area_data = chart_df.copy()

    if "high" in area_data and "low" in area_data:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=area_data[x_col],
            y=area_data["high"],
            mode="lines",
            name="High",
            line=dict(color=GREEN),
            stackgroup="one"
        ))

        fig.add_trace(go.Scatter(
            x=area_data[x_col],
            y=area_data["low"],
            mode="lines",
            name="Low",
            line=dict(color=BLUE),
            stackgroup="two"
        ))

        # Use a normalized high-low spread to show
        # the relative contribution of both price series.
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=area_data[x_col],
            y=area_data["low"],
            mode="lines",
            name="Low Price",
            stackgroup="price"
        ))

        fig.add_trace(go.Scatter(
            x=area_data[x_col],
            y=area_data["high"] - area_data["low"],
            mode="lines",
            name="High-Low Spread",
            stackgroup="price"
        ))

        with left:
            show_chart(
                "8. Stacked Area Chart (Low + Spread)",
                fig,
                "stacked_area"
            )

    # 9. MULTI-LINE
    multi_cols = [
        c for c in ["open", "high", "low", "close"]
        if c in chart_df
    ]

    fig = go.Figure()

    for col in multi_cols:
        fig.add_trace(go.Scatter(
            x=chart_df[x_col],
            y=chart_df[col],
            mode="lines",
            name=col.title()
        ))

    with right:
        show_chart(
            "9. Multi-Line OHLC Chart",
            fig,
            "multi_line"
        )

    left, right = st.columns(2)

    # 10. RADAR
    radar_values = price_frame(filtered)

    radar_labels = list(radar_values.keys())

    if radar_labels:
        max_value = max(
            abs(v) for v in radar_values.values()
        ) or 1

        normalized = [
            abs(v) / max_value * 100
            for v in radar_values.values()
        ]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=normalized + [normalized[0]],
            theta=radar_labels + [radar_labels[0]],
            fill="toself",
            name="Normalized Average Prices",
            line_color=GOLD
        ))

        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, 100]))
        )

        with left:
            show_chart("10. Radar Chart", fig, "radar_chart")

    # 11. SCATTER
    if "volume" in chart_df and "daily_return" in chart_df:
        fig = px.scatter(
            chart_df,
            x="volume",
            y="daily_return",
            color="price_direction",
            hover_data=["close"],
            color_discrete_map={
                "Bullish": GREEN,
                "Bearish": RED
            },
            title="Volume vs Daily Return"
        )

        with right:
            show_chart("11. Scatter Plot", fig, "scatter_plot")

    left, right = st.columns(2)

    # 12. BUBBLE
    if "volume" in chart_df and "volatility" in chart_df:
        fig = px.scatter(
            chart_df,
            x="close",
            y="volatility",
            size="volume",
            color="daily_return" if "daily_return" in chart_df else "close",
            color_continuous_scale="Turbo",
            hover_data=["volume"],
            title="Price, Volatility and Volume"
        )

        with left:
            show_chart("12. Bubble Chart", fig, "bubble_chart")

    # 13. HEATMAP
    corr = filtered.select_dtypes(
        include=np.number
    ).corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto"
    )

    with right:
        show_chart("13. Correlation Heatmap", fig, "heatmap")


# =========================================================
# TAB 3: STATISTICAL ANALYSIS
# =========================================================

with tabs[2]:

    left, right = st.columns(2)

    # 14. FUNNEL
    if "daily_return" in filtered:
        abs_returns = filtered["daily_return"].dropna().abs()

        funnel_data = pd.DataFrame({
            "Return Range": [
                "0–0.5%",
                "0.5–1%",
                "1–2%",
                "Above 2%"
            ],
            "Observations": [
                ((abs_returns <= 0.5)).sum(),
                ((abs_returns > 0.5) & (abs_returns <= 1)).sum(),
                ((abs_returns > 1) & (abs_returns <= 2)).sum(),
                (abs_returns > 2).sum()
            ]
        })

        fig = px.funnel(
            funnel_data,
            x="Observations",
            y="Return Range",
            color="Return Range",
            color_discrete_sequence=PALETTE
        )

        with left:
            show_chart("14. Funnel Chart", fig, "funnel_chart")

    # 15. TREEMAP
    if "price_direction" in filtered:
        tree_data = filtered.copy()

        if "volatility_category" not in tree_data:
            tree_data["volatility_category"] = "All"

        tree_data = tree_data.groupby(
            ["price_direction", "volatility_category"],
            observed=True
        ).size().reset_index(name="Count")

        fig = px.treemap(
            tree_data,
            path=["price_direction", "volatility_category"],
            values="Count",
            color="Count",
            color_continuous_scale="Viridis"
        )

        with right:
            show_chart("15. Treemap", fig, "treemap")

    left, right = st.columns(2)

    # 16. GAUGE
    gauge_min = filtered["close"].min()
    gauge_max = filtered["close"].max()

    if gauge_min == gauge_max:
        gauge_max = gauge_min + 1

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=latest,
        delta={"reference": average},
        title={"text": "Latest Price vs Period Average"},
        gauge={
            "axis": {"range": [gauge_min, gauge_max]},
            "bar": {"color": GOLD},
            "steps": [
                {
                    "range": [
                        gauge_min,
                        gauge_min + (gauge_max-gauge_min)*0.5
                    ],
                    "color": "#334155"
                },
                {
                    "range": [
                        gauge_min + (gauge_max-gauge_min)*0.5,
                        gauge_max
                    ],
                    "color": "#475569"
                }
            ]
        }
    ))

    with left:
        show_chart("16. Gauge Chart", fig, "gauge_chart")

    # 17. WATERFALL
    if "daily_change" in filtered:
        waterfall_data = filtered["daily_change"].dropna()

        if len(waterfall_data) > 0:
            # Aggregate changes into at most 15 sequential groups.
            grouped = np.array_split(
                waterfall_data.to_numpy(),
                min(15, len(waterfall_data))
            )

            changes = [float(g.sum()) for g in grouped]

            fig = go.Figure(go.Waterfall(
                x=[f"Period {i+1}" for i in range(len(changes))],
                y=changes,
                measure=["relative"] * len(changes),
                increasing={"marker": {"color": GREEN}},
                decreasing={"marker": {"color": RED}}
            ))

            with right:
                show_chart(
                    "17. Waterfall Chart",
                    fig,
                    "waterfall_chart"
                )

    left, right = st.columns(2)

    # 18. HISTOGRAM
    if "daily_return" in filtered:
        fig = px.histogram(
            filtered.dropna(subset=["daily_return"]),
            x="daily_return",
            nbins=40,
            marginal="box",
            color_discrete_sequence=[PURPLE]
        )

        with left:
            show_chart("18. Return Histogram", fig, "histogram")

    # 19. BOX PLOT
    if "daily_return" in filtered and "price_direction" in filtered:
        fig = px.box(
            filtered,
            x="price_direction",
            y="daily_return",
            color="price_direction",
            color_discrete_map={
                "Bullish": GREEN,
                "Bearish": RED
            },
            points="outliers"
        )

        with right:
            show_chart("19. Box Plot", fig, "box_plot")


# =========================================================
# TAB 4: ADVANCED ANALYTICS
# =========================================================

with tabs[3]:

    left, right = st.columns(2)

    # 20. COMBO CHART
    combo = chart_df.copy()

    if "volume" in combo:
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        fig.add_trace(
            go.Bar(
                x=combo[x_col],
                y=combo["volume"],
                name="Volume",
                marker_color=BLUE,
                opacity=0.45
            ),
            secondary_y=True
        )

        fig.add_trace(
            go.Scatter(
                x=combo[x_col],
                y=combo["close"],
                name="Close Price",
                line=dict(color=GOLD, width=3)
            ),
            secondary_y=False
        )

        fig.update_yaxes(title_text="Close Price", secondary_y=False)
        fig.update_yaxes(title_text="Volume", secondary_y=True)

        with left:
            show_chart(
                "20. Combo Chart (Bar + Line)",
                fig,
                "combo_chart"
            )

    # 21. POLAR AREA
    if "volatility" in filtered:
        vol_bins = pd.cut(
            filtered["volatility"].dropna(),
            bins=8
        )

        polar_data = vol_bins.value_counts().sort_index()

        fig = go.Figure(go.Barpolar(
            r=polar_data.values,
            theta=[str(x) for x in polar_data.index],
            marker_color=PALETTE,
            opacity=0.85
        ))

        with right:
            show_chart(
                "21. Polar Area Chart",
                fig,
                "polar_area"
            )

    # 22. SANKEY
    if (
        "volume_category" in filtered and
        "price_direction" in filtered and
        "volatility_category" in filtered
    ):
        sankey_data = filtered.groupby(
            [
                "volume_category",
                "price_direction",
                "volatility_category"
            ],
            observed=True
        ).size().reset_index(name="Count")

        labels = (
            filtered["volume_category"].astype(str).unique().tolist()
            + ["Bullish", "Bearish"]
            + filtered["volatility_category"].astype(str).unique().tolist()
        )

        labels = list(dict.fromkeys(labels))

        source, target, values = [], [], []

        for _, row in sankey_data.iterrows():
            source.append(labels.index(str(row["volume_category"])))
            target.append(labels.index(str(row["price_direction"])))
            values.append(int(row["Count"]))

            source.append(labels.index(str(row["price_direction"])))
            target.append(labels.index(str(row["volatility_category"])))
            values.append(int(row["Count"]))

        fig = go.Figure(go.Sankey(
            node=dict(
                pad=20,
                thickness=20,
                label=labels,
                color=PALETTE[:len(labels)]
            ),
            link=dict(
                source=source,
                target=target,
                value=values
            )
        ))

        show_chart(
            "22. Sankey Diagram",
            fig,
            "sankey_diagram"
        )

    # 23. CALENDAR ACTIVITY
    if DATE_COL:
        calendar_data = filtered.copy()

        calendar_data["date_only"] = (
            calendar_data[DATE_COL].dt.date
        )

        calendar_data = calendar_data.groupby(
            "date_only"
        ).size().reset_index(name="activity")

        calendar_data["date_only"] = pd.to_datetime(
            calendar_data["date_only"]
        )

        calendar_data["weekday"] = (
            calendar_data["date_only"].dt.day_name()
        )

        calendar_data["week"] = (
            calendar_data["date_only"].dt.isocalendar().week.astype(int)
        )

        fig = px.density_heatmap(
            calendar_data,
            x="week",
            y="weekday",
            z="activity",
            histfunc="sum",
            color_continuous_scale="Viridis",
            category_orders={
                "weekday": [
                    "Monday", "Tuesday", "Wednesday",
                    "Thursday", "Friday", "Saturday", "Sunday"
                ]
            }
        )

        show_chart(
            "23. Calendar Activity Chart",
            fig,
            "calendar_chart"
        )
    else:
        st.info(
            "Calendar Activity Chart requires a genuine date column."
        )

    # 24. PROGRESS RING
    if "price_direction" in filtered:
        positive = (
            filtered["price_direction"] == "Bullish"
        ).sum()

        progress = positive / len(filtered) * 100

        fig = go.Figure(go.Pie(
            values=[progress, 100-progress],
            labels=["Bullish", "Other"],
            hole=0.78,
            marker_colors=[GREEN, "#334155"],
            textinfo="none"
        ))

        fig.add_annotation(
            text=f"{progress:.1f}%",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=28, color=GOLD)
        )

        show_chart(
            "24. Progress Ring — Bullish Observations",
            fig,
            "progress_ring"
        )

    # 25. KPI SPARKLINES
    st.markdown(
        '<div class="section-title">25. KPI Sparklines</div>',
        unsafe_allow_html=True
    )

    spark_metrics = [
        ("Close Price", "close", GOLD),
        ("Volume", "volume", BLUE),
        ("Volatility", "volatility", PURPLE),
        ("Daily Return", "daily_return", GREEN)
    ]

    spark_cols = st.columns(4)

    for i, (name, col, color) in enumerate(spark_metrics):
        if col in filtered:
            series = filtered[col].dropna()

            if len(series) > 0:
                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    y=series.tail(100),
                    mode="lines",
                    line=dict(color=color, width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(56,189,248,0.08)"
                ))

                fig.update_layout(
                    height=130,
                    showlegend=False,
                    margin=dict(l=5, r=5, t=5, b=5),
                    xaxis_visible=False,
                    yaxis_visible=False,
                    template=template
                )

                with spark_cols[i]:
                    st.markdown(f"**{name}**")
                    st.metric(
                        "Latest",
                        f"{series.iloc[-1]:,.2f}"
                    )
                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key=f"spark_{col}"
                    )


# =========================================================
# TAB 5: DATA EXPLORER
# =========================================================

with tabs[4]:

    st.markdown("### Dataset Explorer")

    st.write("Filtered dataset")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=450
    )

    st.markdown("### Statistical Summary")

    st.dataframe(
        filtered.describe(),
        use_container_width=True
    )

    st.markdown("### Correlation Matrix")

    st.dataframe(
        filtered.select_dtypes(
            include=np.number
        ).corr(),
        use_container_width=True
    )

    st.markdown("### Data Quality")

    quality = pd.DataFrame({
        "Column": filtered.columns,
        "Missing Values": filtered.isnull().sum().values,
        "Data Type": filtered.dtypes.astype(str).values
    })

    st.dataframe(
        quality,
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#94a3b8;padding:20px">
        <b>GOLD ANALYTICS PRO</b><br>
        Interactive Financial Analytics Dashboard<br>
        Powered by Streamlit & Plotly
    </div>
    """,
    unsafe_allow_html=True
)
