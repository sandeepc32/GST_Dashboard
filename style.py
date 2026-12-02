import streamlit as st


def load_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --app-bg: #0b1120;
            --panel: #111b2e;
            --panel-soft: #152238;
            --border: rgba(148, 163, 184, 0.16);
            --text: #e5edf8;
            --muted: #94a3b8;
            --accent: #3b82f6;
            --accent-soft: rgba(59, 130, 246, 0.12);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 12% 0%, rgba(37, 99, 235, .10), transparent 34%),
                var(--app-bg);
            color: var(--text);
        }

        .block-container {
            max-width: 1480px;
            padding-top: 1.55rem;
            padding-bottom: 3rem;
            padding-left: 2.3rem;
            padding-right: 2.3rem;
        }

        h1, h2, h3, h4 {
            color: #f8fafc !important;
            letter-spacing: -0.035em;
        }
        h1 { font-size: 2.05rem !important; font-weight: 800 !important; }
        h2 { font-size: 1.55rem !important; font-weight: 700 !important; }
        h3 { font-size: 1.15rem !important; font-weight: 650 !important; }
        p, li, label { color: #cbd5e1; }

        .hero-header {
            padding: 1.35rem 1.55rem;
            margin: .15rem 0 1.1rem 0;
            border: 1px solid rgba(96, 165, 250, .24);
            border-radius: 18px;
            background: linear-gradient(115deg, rgba(30, 64, 175, .23), rgba(17, 27, 46, .92) 58%, rgba(15, 23, 42, .96));
            box-shadow: 0 12px 34px rgba(0, 0, 0, .18);
        }
        .hero-eyebrow {
            color: #93c5fd;
            font-size: .72rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
            margin-bottom: .45rem;
        }
        .hero-title {
            color: #f8fafc;
            font-size: clamp(1.55rem, 3vw, 2.25rem);
            font-weight: 800;
            letter-spacing: -.045em;
            line-height: 1.15;
        }
        .hero-subtitle {
            color: #b6c5d9;
            font-size: .92rem;
            margin-top: .55rem;
            max-width: 850px;
            line-height: 1.55;
        }
        .hero-meta {
            color: #93a4ba;
            font-size: .76rem;
            margin-top: .7rem;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101a2c 0%, #0d1626 100%);
            border-right: 1px solid var(--border);
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #f8fafc !important;
        }

        /* Streamlit tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: .45rem;
            border-bottom: 1px solid var(--border);
        }
        .stTabs [data-baseweb="tab"] {
            height: 3rem;
            padding: 0 1.05rem;
            color: #9fb0c7;
            background: transparent;
            border-radius: 10px 10px 0 0;
            font-weight: 650;
        }
        .stTabs [aria-selected="true"] {
            color: #eff6ff !important;
            background: var(--accent-soft) !important;
            border-bottom: 2px solid #60a5fa !important;
        }

        /* KPI cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #152238, #111b2e);
            border: 1px solid var(--border);
            border-radius: 15px;
            padding: 1rem 1.05rem;
            min-height: 112px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, .14);
            transition: border-color .18s ease, transform .18s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: rgba(96, 165, 250, .55);
            transform: translateY(-2px);
        }
        div[data-testid="stMetricLabel"] {
            color: #9fb0c7 !important;
            font-size: .78rem !important;
            font-weight: 650 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-size: clamp(1.25rem, 2vw, 1.8rem) !important;
            font-weight: 750 !important;
        }
        div[data-testid="stMetricDelta"] { font-size: .78rem !important; }

        /* Charts and data tables */
        div[data-testid="stPlotlyChart"] {
            background: rgba(17, 27, 46, .72);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: .55rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, .14);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 13px;
            overflow: hidden;
        }

        /* Inputs, buttons and notices */
        div[data-testid="stAlert"] {
            border-radius: 13px;
            border: 1px solid var(--border);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            border: 1px solid rgba(96, 165, 250, .35);
            background: #1d4ed8;
            color: white;
            font-weight: 650;
            transition: background .18s ease, transform .18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: #2563eb;
            border-color: #60a5fa;
            transform: translateY(-1px);
        }
        details {
            border: 1px solid var(--border);
            border-radius: 13px;
            padding: .35rem .7rem;
            background: rgba(17, 27, 46, .45);
        }
        hr {
            border-color: var(--border);
            margin: 1.25rem 0;
        }
        footer { visibility: hidden; }

        @media (max-width: 800px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .hero-header { padding: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
