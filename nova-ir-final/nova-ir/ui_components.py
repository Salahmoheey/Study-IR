"""Design system for the Streamlit UI: CSS + small HTML components."""

import html
from typing import Optional

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Arabic:wght@400;500;600&display=swap');

:root{
  --nv-accent:#818CF8; --nv-accent2:#C084FC; --nv-accent3:#38BDF8;
  --nv-ok:#34D399; --nv-warn:#FBBF24; --nv-bad:#F87171;
  --nv-border:rgba(148,163,184,.20); --nv-soft:rgba(148,163,184,.10);
  --nv-card:rgba(148,163,184,.07); --nv-muted:rgba(148,163,184,.95);
}
html, body, .stApp, [class*="css"]{ font-family:'Inter','Noto Sans Arabic',system-ui,-apple-system,'Segoe UI',sans-serif; }
.stApp{
  background:
    radial-gradient(1100px 520px at 12% -8%, rgba(129,140,248,.16), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(192,132,252,.12), transparent 55%),
    var(--background-color, #0B1020);
}
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"]{ visibility:hidden; display:none; }
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.4rem; padding-bottom:4rem; max-width:1200px; }
h1,h2,h3{ letter-spacing:-.02em; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(129,140,248,.10), rgba(19,26,47,.92) 38%);
  border-right:1px solid var(--nv-border);
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a{ border-radius:10px; margin:1px 6px; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"]{
  background:linear-gradient(90deg, rgba(129,140,248,.28), rgba(192,132,252,.14));
  font-weight:600;
}
.nv-brand{ display:flex; align-items:center; gap:12px; padding:6px 6px 14px 6px; }
.nv-logo{ width:42px; height:42px; border-radius:13px; display:grid; place-items:center; font-size:22px;
  background:linear-gradient(135deg,#6366F1,#A855F7 60%,#38BDF8); box-shadow:0 8px 24px rgba(99,102,241,.45); }
.nv-brand b{ font-size:1.12rem; letter-spacing:-.01em; } .nv-brand span{ display:block; font-size:.74rem; color:var(--nv-muted); }

section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{ display:flex; flex-direction:column; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{ order:-1; padding-top:0; padding-bottom:0; }
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{ order:-2; height:2.2rem; }

/* ---------- hero / headers ---------- */
.nv-hero{
  position:relative; overflow:hidden; border-radius:22px; padding:30px 34px; margin-bottom:22px;
  border:1px solid var(--nv-border);
  background:linear-gradient(135deg, rgba(99,102,241,.30), rgba(168,85,247,.20) 52%, rgba(56,189,248,.16));
}
.nv-hero:after{ content:""; position:absolute; right:-70px; top:-70px; width:260px; height:260px; border-radius:50%;
  background:radial-gradient(circle, rgba(255,255,255,.16), transparent 66%); }
.nv-hero h1{ margin:0 0 6px 0; font-size:2.15rem; font-weight:800; line-height:1.15; }
.nv-hero p{ margin:0; max-width:760px; color:var(--nv-muted); font-size:1.02rem; line-height:1.55; }
.nv-chips{ margin-top:16px; display:flex; flex-wrap:wrap; gap:8px; }
.nv-page-head{ display:flex; align-items:center; gap:14px; margin:2px 0 18px 0; }
.nv-page-icon{ width:48px; height:48px; border-radius:15px; display:grid; place-items:center; font-size:24px; flex:none;
  background:linear-gradient(135deg, rgba(99,102,241,.35), rgba(168,85,247,.25)); border:1px solid var(--nv-border); }
.nv-page-head h2{ margin:0; font-size:1.55rem; font-weight:800; }
.nv-page-head p{ margin:2px 0 0 0; color:var(--nv-muted); font-size:.94rem; }

/* ---------- chips / badges ---------- */
.nv-chip{ display:inline-flex; align-items:center; gap:6px; padding:4px 11px; border-radius:999px; font-size:.78rem; font-weight:600;
  border:1px solid var(--nv-border); background:rgba(148,163,184,.12); }
.nv-chip.ok{ color:#6EE7B7; background:rgba(52,211,153,.12); border-color:rgba(52,211,153,.35); }
.nv-chip.warn{ color:#FCD34D; background:rgba(251,191,36,.12); border-color:rgba(251,191,36,.35); }
.nv-chip.bad{ color:#FCA5A5; background:rgba(248,113,113,.12); border-color:rgba(248,113,113,.35); }
.nv-chip.accent{ color:#C7D2FE; background:rgba(129,140,248,.18); border-color:rgba(129,140,248,.45); }

/* ---------- cards ---------- */
.nv-card{ border:1px solid var(--nv-border); background:var(--nv-card); border-radius:16px; padding:16px 18px; margin-bottom:12px; }
.nv-card:hover{ border-color:rgba(129,140,248,.45); }
.nv-kpi{ border:1px solid var(--nv-border); background:var(--nv-card); border-radius:16px; padding:16px 18px; height:100%; min-height:112px; }
.nv-kpi .l{ font-size:.76rem; text-transform:uppercase; letter-spacing:.07em; color:var(--nv-muted); font-weight:600; }
.nv-kpi .v{ font-size:1.9rem; font-weight:800; line-height:1.2; margin-top:4px;
  background:linear-gradient(90deg,#C7D2FE,#E9D5FF); -webkit-background-clip:text; background-clip:text; color:transparent; }
.nv-kpi .s{ font-size:.8rem; color:var(--nv-muted); margin-top:2px; }
.nv-kpi .d.up{ color:var(--nv-ok); } .nv-kpi .d.down{ color:var(--nv-bad); } .nv-kpi .d{ font-size:.8rem; font-weight:600; margin-top:2px; }

.nv-step{ display:flex; gap:14px; align-items:flex-start; min-height:132px; border:1px solid var(--nv-border); background:var(--nv-card);
  border-radius:16px; padding:14px 16px; height:100%; }
.nv-step .n{ flex:none; width:34px; height:34px; border-radius:11px; display:grid; place-items:center; font-weight:800;
  background:linear-gradient(135deg,#6366F1,#A855F7); color:white; }
.nv-step b{ display:block; font-size:.98rem; } .nv-step small{ color:var(--nv-muted); display:block; margin:2px 0 6px 0; line-height:1.35; }

/* ---------- search results ---------- */
.nv-result{ display:flex; gap:14px; border:1px solid var(--nv-border); background:var(--nv-card); border-radius:16px; padding:15px 18px; margin-bottom:10px; }
.nv-result:hover{ border-color:rgba(129,140,248,.5); background:rgba(129,140,248,.07); }
.nv-rank{ flex:none; width:36px; height:36px; border-radius:50%; display:grid; place-items:center; font-weight:800; font-size:.92rem;
  background:linear-gradient(135deg,#6366F1,#A855F7); color:#fff; }
.nv-result .t{ font-size:1.04rem; font-weight:700; margin-bottom:1px; }
.nv-result .t a{ color:inherit; text-decoration:none; } .nv-result .t a:hover{ color:var(--nv-accent); text-decoration:underline; }
.nv-result .u{ font-size:.78rem; color:var(--nv-accent3); word-break:break-all; margin-bottom:5px; }
.nv-result .sn{ font-size:.92rem; line-height:1.55; color:inherit; opacity:.88; }
.nv-score{ margin-left:auto; flex:none; text-align:right; }
.nv-score b{ font-size:1.05rem; } .nv-score span{ display:block; font-size:.7rem; color:var(--nv-muted); text-transform:uppercase; letter-spacing:.06em; }
mark{ background:rgba(251,191,36,.28)!important; color:inherit!important; padding:0 3px; border-radius:4px; font-weight:600; }

/* ---------- confidence meter ---------- */
.nv-route{ border-radius:16px; padding:14px 18px; margin:2px 0 12px 0; border:1px solid var(--nv-border); }
.nv-route.lec{ background:linear-gradient(90deg, rgba(52,211,153,.16), rgba(52,211,153,.05)); border-color:rgba(52,211,153,.4); }
.nv-route.web{ background:linear-gradient(90deg, rgba(251,191,36,.16), rgba(251,191,36,.05)); border-color:rgba(251,191,36,.4); }
.nv-route .h{ font-weight:700; font-size:.98rem; }
.nv-meter{ position:relative; height:9px; border-radius:99px; background:rgba(148,163,184,.22); margin:12px 0 4px 0; }
.nv-meter .f{ height:100%; border-radius:99px; background:linear-gradient(90deg,#38BDF8,#818CF8,#C084FC); }
.nv-meter .th{ position:absolute; top:-5px; width:3px; height:19px; background:#F8FAFC; border-radius:3px; box-shadow:0 0 0 2px rgba(15,23,42,.6); }
.nv-meter-l{ display:flex; justify-content:space-between; font-size:.72rem; color:var(--nv-muted); }

/* ---------- source card ---------- */
.nv-src{ border:1px solid var(--nv-border); border-left:4px solid var(--nv-accent); background:var(--nv-card); border-radius:12px; padding:12px 14px; margin-bottom:8px; }
.nv-src .h{ font-weight:700; font-size:.95rem; } .nv-src .m{ font-size:.76rem; color:var(--nv-muted); margin:2px 0 6px 0; }
.nv-src .b{ font-size:.9rem; line-height:1.5; opacity:.9; }

/* ---------- streamlit widgets ---------- */
.stButton>button, .stDownloadButton>button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"]{
  border-radius:12px; font-weight:600; transition:all .15s ease; }
[data-testid="stBaseButton-primary"]{ background:linear-gradient(135deg,#6366F1,#A855F7); border:0; color:white; box-shadow:0 6px 18px rgba(99,102,241,.35); }
[data-testid="stBaseButton-primary"]:hover{ filter:brightness(1.08); transform:translateY(-1px); }
.stTextInput input, .stTextArea textarea, .stNumberInput input, [data-baseweb="select"]>div{ border-radius:12px!important; }
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--nv-border); }
.stTabs [data-baseweb="tab"]{ border-radius:10px 10px 0 0; padding:8px 16px; font-weight:600; }
[data-testid="stExpander"]{ border:1px solid var(--nv-border); border-radius:14px; background:var(--nv-card); }
[data-testid="stChatMessage"]{ border:1px solid var(--nv-border); background:var(--nv-card); border-radius:18px; padding:14px 18px; }
[data-testid="stChatMessage"] p{ unicode-bidi:plaintext; }
[data-testid="stChatInput"]{ border-radius:16px; }
[data-testid="stMetric"]{ border:1px solid var(--nv-border); background:var(--nv-card); border-radius:14px; padding:12px 16px; }
[data-testid="stDataFrame"]{ border-radius:12px; overflow:hidden; }
.stProgress>div>div>div>div{ background:linear-gradient(90deg,#6366F1,#C084FC); }
code{ border-radius:6px; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text if text is not None else ""))


def chip(text: str, kind: str = "") -> str:
    return f"<span class='nv-chip {kind}'>{esc(text)}</span>"


def sidebar_brand() -> None:
    st.sidebar.markdown(
        "<div class='nv-brand'><div class='nv-logo'>⚡</div>"
        "<div><b>Nova IR</b><span>CS418 · Search engine lab</span></div></div>",
        unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: Optional[list] = None) -> None:
    chips_html = "".join(chips or [])
    st.markdown(f"<div class='nv-hero'><h1>{title}</h1><p>{subtitle}</p>"
                f"<div class='nv-chips'>{chips_html}</div></div>", unsafe_allow_html=True)


def page_header(icon: str, title: str, subtitle: str, step: str = "") -> None:
    step_html = chip(step, "accent") if step else ""
    st.markdown(f"<div class='nv-page-head'><div class='nv-page-icon'>{icon}</div>"
                f"<div><h2>{title} &nbsp;{step_html}</h2><p>{subtitle}</p></div></div>", unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", delta: Optional[str] = None, up: bool = True) -> None:
    d = f"<div class='d {'up' if up else 'down'}'>{esc(delta)}</div>" if delta else ""
    s = f"<div class='s'>{esc(sub)}</div>" if sub else ""
    st.markdown(f"<div class='nv-kpi'><div class='l'>{esc(label)}</div><div class='v'>{esc(value)}</div>{d}{s}</div>",
                unsafe_allow_html=True)


def result_card(r: dict, show_url: bool = True) -> None:
    """Step 8: rank, score, title, URL and snippet."""
    title = esc(r.get("title") or "(untitled)")
    url = r.get("url") or ""
    title_html = f"<a href='{esc(url)}' target='_blank'>{title}</a>" if url else title
    url_html = f"<div class='u'>{esc(url)}</div>" if (url and show_url) else ""
    meta = r.get("author") or ""
    meta_html = f"<div class='u' style='color:var(--nv-muted)'>{esc(meta)}</div>" if meta and not url else ""
    st.markdown(
        f"<div class='nv-result'><div class='nv-rank'>{r['rank']}</div>"
        f"<div style='flex:1;min-width:0'><div class='t'>{title_html}</div>{url_html}{meta_html}"
        f"<div class='sn'>{r.get('snippet', '')}</div></div>"
        f"<div class='nv-score'><b>{r['score']:.4f}</b><span>score</span></div></div>",
        unsafe_allow_html=True)


def meter(confidence: float, threshold: float) -> str:
    c, t = max(0.0, min(1.0, confidence)), max(0.0, min(1.0, threshold))
    return (f"<div class='nv-meter'><div class='f' style='width:{c*100:.1f}%'></div>"
            f"<div class='th' style='left:calc({t*100:.1f}% - 1px)'></div></div>"
            f"<div class='nv-meter-l'><span>confidence {c:.2f}</span><span>threshold {t:.2f}</span></div>")


def hbar(df, cat: str, val: str, fmt: str = ".4f", color: str = "#818CF8", row_h: int = 34):
    """Horizontal bars with the category name and the value written on the chart (no axes needed)."""
    import altair as alt
    lo, hi = float(df[val].min()), float(df[val].max())
    lo = max(0.0, lo - (hi - lo) * 0.6 - 1e-6)
    domain = [lo, hi + (hi - lo) * 0.9 + 1e-6]
    base = alt.Chart(df).encode(
        y=alt.Y(f"{cat}:N", sort="-x", axis=None),
        x=alt.X(f"{val}:Q", scale=alt.Scale(domain=domain), axis=None))
    bars = base.mark_bar(color=color, cornerRadiusEnd=6, size=row_h * 0.62)
    names = base.mark_text(align="left", dx=8, color="#E8ECF8", fontSize=12.5).encode(text=f"{cat}:N")
    values = base.mark_text(align="right", dx=-8, color="#0B1020", fontWeight="bold", fontSize=12).encode(
        text=alt.Text(f"{val}:Q", format=fmt))
    return (bars + names + values).properties(height=row_h * len(df)).configure_view(strokeWidth=0)
