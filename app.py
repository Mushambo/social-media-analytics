"""Social media performance dashboard and prediction app. Run with: streamlit run app.py"""
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as st_
import streamlit as st
import model_utils as mu

HERE = Path(__file__).parent
BLUE, LIGHT, ORANGE, INK, GREY = "#257de0", "#9dc8f7", "#f47230", "#191919", "#666666"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
st.set_page_config(page_title="Social media performance", page_icon="📊", layout="wide")


NEEDED = ["Post_ID", "Post_Date", "Platform", "Content_Type", "Campaign", "Reach", "Impressions", "Likes", "Comments",
          "Shares", "Video_Views", "Ad_Spend_KES", "Engagement_Rate_Pct"]


def find_source():
    """Use the dataset in the project; if it is not there, ask the visitor for it."""
    for p in [HERE / "data" / "06_social_media_analytics.csv", HERE / "06_social_media_analytics.csv"]:
        if p.exists():
            return p.read_bytes()
    st.title("Social media performance")
    up = st.file_uploader("Upload 06_social_media_analytics.csv to open the dashboard", type="csv")
    if up is None:
        st.stop()
    missing = [c for c in NEEDED if c not in pd.read_csv(io.BytesIO(up.getvalue()), nrows=5).columns]
    if missing:
        st.error("This file is missing these columns: " + ", ".join(missing))
        st.stop()
    return up.getvalue()


@st.cache_data
def get_data(raw):
    d = mu.load(io.BytesIO(raw))
    lo, hi = d.Engagement_Rate_Pct.quantile([.25, .75])
    d["Performance level"] = np.select([d.Engagement_Rate_Pct >= hi, d.Engagement_Rate_Pct < lo], ["High", "Low"], "Medium")
    d["Weekday"] = d.Post_Date.dt.day_name()
    d["Month"] = d.Post_Date.dt.to_period("M").dt.to_timestamp()
    return d.rename(columns={"Content_Type": "Content type"}), float(lo), float(hi)


@st.cache_data
def get_model():
    return json.loads((HERE / "model.json").read_text())


def num(x):
    return f"{x/1e6:,.2f}M" if abs(x) >= 1e6 else f"{x/1e3:,.1f}K" if abs(x) >= 1e4 else f"{x:,.0f}"


def style(fig, h=330, **k):
    fig.update_layout(height=h, margin=dict(l=10, r=25, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=13), showlegend=False, **k)
    fig.update_xaxes(gridcolor="#ececec", zeroline=False)
    fig.update_yaxes(gridcolor="#ececec", zeroline=False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def summarise(g):
    s = g.agg(Posts=("Post_ID", "size"), Reach=("Reach", "sum"), Engagements=("Engagements", "sum"), Spend=("Ad_Spend_KES", "sum"))
    s["Engagement rate %"] = s.Engagements / s.Reach * 100
    s["Cost per engagement"] = s.Spend / s.Engagements
    s["Cost per 1,000 reached"] = s.Spend / s.Reach * 1000
    return s


d, Q25, Q75 = get_data(find_source())
M = get_model()

# ---------- filters ----------
with st.sidebar:
    st.header("Filters")
    pf = st.multiselect("Platform", sorted(d.Platform.unique()), placeholder="All platforms")
    cf = st.multiselect("Campaign", sorted(d.Campaign.unique()), placeholder="All campaigns")
    tf = st.multiselect("Content type", sorted(d["Content type"].unique()), placeholder="All content types")
    lf = st.multiselect("Performance level", ["High", "Medium", "Low"], placeholder="All levels",
                        help=f"High: engagement rate of {Q75:.2f}% or more. Low: below {Q25:.2f}%.")
    d0, d1 = d.Post_Date.min().date(), d.Post_Date.max().date()
    dr = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    st.caption("Leave a filter empty to include everything. Filters apply to the first two tabs. "
               "Amounts are in Kenyan shillings (KES).")

f = d
for col, sel in [("Platform", pf), ("Campaign", cf), ("Content type", tf), ("Performance level", lf)]:
    if sel:
        f = f[f[col].isin(sel)]
if isinstance(dr, (tuple, list)) and len(dr) == 2:
    f = f[f.Post_Date.between(pd.Timestamp(dr[0]), pd.Timestamp(dr[1]))]

st.title("Social media performance")
span = "" if f.empty else f" · {f.Post_Date.min():%d %b %Y} to {f.Post_Date.max():%d %b %Y}"
st.caption(f"{len(f):,} of {len(d):,} posts selected{span}")
if len(d) != 10_000 or int(d.Reach.sum()) != 49_676_101:
    st.warning("This is not the original project dataset. The recommendations and forecast accuracy shown were worked out on the original data.")
t1, t2, t3, t4, t5, t6 = st.tabs(["What happened", "Why it happened", "What is likely", "What to do", "Score a post", "Guide"])

# ---------- what happened ----------
with t1:
    if f.empty:
        st.info("No posts match these filters. Remove one to see results.")
    else:
        k = st.columns(6)
        R, E, S = f.Reach.sum(), f.Engagements.sum(), f.Ad_Spend_KES.sum()
        for c, (a, b) in zip(k, [("Posts", f"{len(f):,}"), ("Reach", num(R)), ("Engagements", num(E)), ("Engagement rate", f"{E/R*100:.2f}%"),
                                 ("Ad spend (KES)", num(S)), ("Cost per engagement", f"KES {S/E:,.2f}")]):
            c.metric(a, b)
        a, b = st.columns(2)
        dim = a.selectbox("Compare by", ["Platform", "Campaign", "Content type", "Performance level", "Weekday"])
        met = b.selectbox("Measure", ["Reach", "Engagements", "Engagement rate %", "Cost per engagement", "Cost per 1,000 reached", "Posts"])
        g = summarise(f.groupby(dim))
        g = g.reindex([x for x in DAYS if x in g.index][::-1]) if dim == "Weekday" else g.sort_values(met)
        fm = (lambda x: f"{x:,.2f}") if met in ("Engagement rate %", "Cost per engagement") else num
        l, r = st.columns(2)
        with l:
            st.subheader(f"{met} by {dim.lower()}")
            fig = go.Figure(go.Bar(x=g[met], y=g.index, orientation="h", marker=dict(color=BLUE, cornerradius=4), text=[fm(x) for x in g[met]],
                                   textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>"))
            fig.update_xaxes(range=[0, g[met].max() * 1.18])
            show(style(fig, bargap=.4), "bar")
        with r:
            st.subheader(f"{met} by month")
            m = summarise(f.groupby("Month"))
            fig = go.Figure(go.Scatter(x=m.index, y=m[met], mode="lines+markers", line=dict(color=BLUE, width=2), marker=dict(size=7),
                                       hovertemplate="%{x|%b %Y}: %{y:,.2f}<extra></extra>"))
            fig.update_yaxes(range=[0, m[met].max() * 1.15])
            show(style(fig, hovermode="x"), "trend")
        with st.expander("See the figures as a table"):
            st.dataframe(g.iloc[::-1].style.format("{:,.2f}").format("{:,.0f}", subset=["Posts", "Reach", "Engagements", "Spend"]), width="stretch")
        st.subheader("Top posts by engagements")
        cols = ["Post_ID", "Post_Date", "Platform", "Content type", "Campaign", "Reach", "Engagements", "Engagement_Rate_Pct", "Ad_Spend_KES", "CPE", "Performance level"]
        top = f.nlargest(15, "Engagements")[cols].rename(columns={"Post_ID": "Post", "Post_Date": "Date", "Engagement_Rate_Pct": "Engagement rate %", "Ad_Spend_KES": "Spend (KES)"})
        st.dataframe(top, hide_index=True, width="stretch", column_config={"Date": st.column_config.DateColumn(format="D MMM YYYY"),
                     "Reach": st.column_config.NumberColumn(format="localized"), "Engagements": st.column_config.NumberColumn(format="localized"),
                     "Spend (KES)": st.column_config.NumberColumn(format="localized"), "CPE": st.column_config.NumberColumn("Cost per engagement", format="%.2f")})
        st.download_button("Download selected posts (CSV)", f.drop(columns=mu.LIVE_NUM + ["Month"]).to_csv(index=False), "selected_posts.csv", "text/csv")

# ---------- why ----------
with t2:
    if len(f) < 100:
        st.info("Select at least 100 posts to compare groups reliably.")
    else:
        if lf:
            st.warning("A performance-level filter is on. It selects posts by their result, so engagement-rate comparisons below are distorted.")
        dim2 = st.radio("Do these groups really differ?", ["Platform", "Content type", "Campaign", "Weekday"], horizontal=True)
        g = f.groupby(dim2).Engagement_Rate_Pct.agg(["mean", "sem", "size"])
        g = g[g["size"] >= 20]
        g = g.reindex([x for x in DAYS if x in g.index][::-1]) if dim2 == "Weekday" else g.sort_values("mean")
        l, r = st.columns([3, 2])
        with l:
            fig = go.Figure(go.Scatter(x=g["mean"], y=g.index, mode="markers", marker=dict(color=BLUE, size=12), customdata=g["size"],
                                       error_x=dict(type="data", array=1.96 * g["sem"], color=BLUE, thickness=2, width=0),
                                       hovertemplate="%{y}: %{x:.2f}% (%{customdata:,} posts)<extra></extra>"))
            fig.add_vline(x=f.Engagement_Rate_Pct.mean(), line=dict(color=GREY, dash="dash", width=1))
            fig.update_xaxes(title="Mean engagement rate (%), with 95% confidence interval")
            show(style(fig), "ci")
        with r:
            groups = [x.Engagement_Rate_Pct for _, x in f.groupby(dim2) if len(x) >= 20]
            if len(groups) < 2:
                st.info("Only one group is selected, so there is nothing to compare.")
            else:
                p = st_.kruskal(*groups).pvalue
                st.metric("Chance of gaps this large if the groups were equal", "under 0.1%" if p < .001 else f"{p*100:.0f}%" if p >= .1 else f"{p*100:.1f}%")
                if p < .01:
                    st.write("**Worth investigating.** Gaps this large would be unusual if the groups were equal. Trying many filters can still turn up a false lead, so confirm it with a test.")
                else:
                    st.write("**No reliable difference.** Overlapping bars mean the ranking could easily change next quarter. Do not move budget on this alone.")
                st.caption("Kruskal-Wallis test on engagement rate for the selected posts.")
        st.subheader("Does spending more buy more reach?")
        q = pd.qcut(f.Ad_Spend_KES.rank(method="first"), 5, labels=["Lowest fifth", "2nd", "3rd", "4th", "Highest fifth"])
        s = f.groupby(q, observed=True).agg(med=("Reach", "median"), sp=("Ad_Spend_KES", "sum"), r=("Reach", "sum"), avg=("Ad_Spend_KES", "mean"))
        s["cpm"] = s.sp / s.r * 1000
        l, r = st.columns(2)
        for box, col, t in [(l, "med", "Median reach per post"), (r, "cpm", "KES per 1,000 people reached")]:
            with box:
                st.markdown(f"**{t}, by ad spend**")
                fig = go.Figure(go.Bar(x=s.index.astype(str), y=s[col], marker=dict(color=BLUE, cornerradius=4), text=[f"{x:,.0f}" for x in s[col]], textposition="outside",
                                       cliponaxis=False, customdata=s.avg, hovertemplate="%{x}: %{text}<br>average spend KES %{customdata:,.0f}<extra></extra>"))
                fig.update_yaxes(range=[0, s[col].max() * 1.15])
                show(style(fig, 300, bargap=.4), "sp" + col)
        rho = st_.spearmanr(f.Ad_Spend_KES, f.Reach).statistic
        st.write(f"The correlation between spend and reach in this selection is **{rho:+.3f}**. Zero means no relationship; +1 means more spend always brings more reach.")

# ---------- likely ----------
with t3:
    st.write("Choose what you know. These forecasts use all posts, not the sidebar filters.")
    mode = st.radio("I want to forecast", ["A campaign of several posts", "One post, from its reach"], horizontal=True)
    if mode.startswith("A campaign"):
        l, r = st.columns([1, 2])
        with l:
            n = st.number_input("Number of posts", 1, 1000, 40)
            budget = st.number_input("Total ad budget (KES)", 0, 100_000_000, 600_000, step=10_000)
        p = mu.plan_campaign(d, n)
        with r:
            a, b, c = st.columns(3)
            a.metric("Expected reach", num(p["Reach"]["mean"]))
            b.metric("Expected engagements", num(p["Engagements"]["mean"]))
            c.metric("Cost per engagement", f"KES {budget/p['Engagements']['mean']:,.2f}")
            st.write(f"There is an 80% chance that engagements land between **{p['Engagements']['low']:,.0f}** and **{p['Engagements']['high']:,.0f}**, "
                     f"and reach between **{p['Reach']['low']:,.0f}** and **{p['Reach']['high']:,.0f}**.")
        st.info("Budget changes the cost figure but not the reach forecast, because past spend shows no link with reach. Platform, content type and campaign are not "
                "asked for, because none of them improved the forecast.")
        st.caption("Tested on every month of 2025: 10 of 12 actual totals fell inside the 80% range, with an average error of 6.1%.")
    else:
        l, r = st.columns([1, 2])
        with l:
            reach = st.number_input("People reached (actual or target)", 1, 1_000_000, 5000, step=100)
            spend = st.number_input("Ad spend (KES)", 0, 1_000_000, 15_000, step=500)
        e = mu.predict_from_reach(M, [reach]).iloc[0]
        with r:
            a, b, c = st.columns(3)
            a.metric("Typical engagements", f"{e.estimate:,.0f}")
            b.metric("80% range", f"{e.low:,.0f} to {e.high:,.0f}")
            c.metric("Cost per engagement", f"KES {spend/e.estimate:,.2f}")
            rr = np.geomspace(max(100, reach / 10), reach * 10, 60)
            z = mu.predict_from_reach(M, rr)
            fig = go.Figure([go.Scatter(x=rr, y=z.high, line=dict(width=0), hoverinfo="skip"), go.Scatter(x=rr, y=z.low, fill="tonexty", fillcolor="rgba(37,125,224,.15)", line=dict(width=0), hoverinfo="skip"),
                             go.Scatter(x=rr, y=z.estimate, line=dict(color=BLUE, width=2), hovertemplate="Reach %{x:,.0f}: %{y:,.0f} engagements<extra></extra>"),
                             go.Scatter(x=[reach], y=[e.estimate], mode="markers", marker=dict(color=ORANGE, size=13, line=dict(color="white", width=2)), hovertemplate="Your post: %{y:,.0f}<extra></extra>")])
            fig.update_xaxes(type="log", title="Reach (log scale)", tickformat=",", dtick=1)
            fig.update_yaxes(type="log", title="Engagements (log scale)", tickformat=",", dtick=1)
            show(style(fig, 300), "pred")
        if not M["reach_min"] <= reach <= M["reach_max"]:
            st.warning(f"This is outside the reach seen in the data ({M['reach_min']:,} to {M['reach_max']:,}), so treat the forecast with extra care.")
        st.caption("The model explains 70% of the variation in log engagements on posts it had not seen. The range is wide because engagement rate varies from post to post for reasons this data does not record.")

# ---------- do ----------
with t4:
    st.subheader("Recommended actions")
    st.markdown("""
1. **Test lower ad spend before the next budget round.** The dearest fifth of posts used 36% of the budget for 20% of the reach. Run half of new posts at about KES 15,000 and half at the usual level.
2. **Do not drop or favour a platform or format on current rankings.** LinkedIn, News and Always On lead on total engagements, but the gaps are within chance.
3. **Set reach as the working target.** Engagements rise one for one with reach.
4. **Record what is missing.** Add posting time, creative format, audience targeting, paid and organic reach, clicks and conversions.
5. **Judge campaigns on totals, not single posts.** Single posts swing widely for reasons the data does not record; totals are steadier.
""")
    st.caption("These actions come from the full dataset and do not change with the filters.")
    st.subheader("Plan the spend test")
    l, r = st.columns(2)
    lift = l.slider("Smallest change in typical reach worth detecting (%)", 5, 50, 15)
    need = int(np.ceil(2 * ((1.96 + .8416) * d.log_reach.std() / np.log(1 + lift / 100)) ** 2))
    r.metric("Posts needed in each group", f"{need:,}", help="80% power, 5% significance, two-sided")
    months = need * 2 / (len(d) / 24)
    st.write(f"At the current pace of about {len(d)/24:,.0f} posts a month, the test would take about **{months:,.1f} months** if every post took part.")

# ---------- score ----------
with t5:
    st.write("Enter a published post's results to see how it compares with 10,000 past posts.")
    c = st.columns(5)
    v = {n_: c[i].number_input(n_, lo_, 5_000_000, df_) for i, (n_, lo_, df_) in enumerate([("Reach", 1, 5000), ("Likes", 0, 520), ("Comments", 0, 30), ("Shares", 0, 25), ("Ad spend (KES)", 0, 12000)])}
    eng = v["Likes"] + v["Comments"] + v["Shares"]
    if eng == 0:
        st.info("Enter at least one like, comment or share.")
    else:
        er, cpe, cpm = eng / v["Reach"] * 100, v["Ad spend (KES)"] / eng, v["Ad spend (KES)"] / v["Reach"] * 1000
        lvl = "High" if er >= Q75 else "Low" if er < Q25 else "Medium"
        pct = lambda col, x, low=False: ((d[col] > x) if low else (d[col] < x)).mean() * 100
        rows = [("Engagement rate", f"{er:.2f}%", pct("Engagement_Rate_Pct", er)), ("Reach", f"{v['Reach']:,}", pct("Reach", v["Reach"])),
                ("Cost per engagement", f"KES {cpe:,.2f}", pct("CPE", cpe, True)), ("Cost per 1,000 reached", f"KES {cpm:,.0f}", pct("CPM_Reach", cpm, True))]
        st.metric("Performance level", lvl)
        fig = go.Figure(go.Bar(x=[x[2] for x in rows][::-1], y=[x[0] for x in rows][::-1], orientation="h", marker=dict(color=BLUE, cornerradius=4),
                               text=[f"{x[1]} · better than {x[2]:.0f}% of posts" for x in rows][::-1], textposition="outside", cliponaxis=False, hoverinfo="skip"))
        fig.update_xaxes(range=[0, 145], tickvals=[0, 25, 50, 75, 100], title="Share of past posts beaten (%)")
        show(style(fig, 280, bargap=.4), "score")
        if er > 100:
            st.warning("Engagements exceed reach. Check the numbers entered.")

# ---------- guide ----------
with t6:
    st.markdown(f"""
**How to use this app**
- *What happened* and *Why it happened* follow the filters on the left. *What is likely* forecasts new work. *Score a post* rates a finished one.

**Definitions**
- **Engagements**: likes + comments + shares.
- **Engagement rate**: engagements ÷ people reached. Group figures divide totals by totals.
- **Performance level**: High is an engagement rate of {Q75:.2f}% or more (top quarter), Low is below {Q25:.2f}% (bottom quarter).
- **80% range**: about 8 in 10 results are expected to land inside it.

**Limits**
- The data has no posting times, creative details, audiences, clicks or sales.
- Its statistical pattern is consistent with simulated data. Confirm findings on live results before large budget changes.
- Links between spend and results are associations, not proof of cause.
""")
