import altair as alt
import pandas as pd
import streamlit as st

import lab

st.set_page_config(page_title="whatif-lab", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:2rem;max-width:1200px}h1{letter-spacing:-.03em}</style>",
    unsafe_allow_html=True,
)

st.title("whatif-lab")
st.caption("Upload a table, pick the column you care about, and poke the model to see what moves it.")

with st.sidebar:
    up = st.file_uploader("CSV file", type="csv")

if up:
    df, name = pd.read_csv(up), up.name
else:
    df, name = lab.demo_frame(), "diabetes demo"
    st.markdown("Showing scikit-learn's diabetes data: ten body and blood measurements, and a score for disease progression a year later. Upload a CSV to use your own.")

target = st.sidebar.selectbox("Column to predict", df.columns, index=len(df.columns) - 1)


@st.cache_resource(show_spinner="Fitting a random forest…")
def get_model(key, target_col, frame):
    return lab.fit(frame, target_col)


m = get_model((name, len(df), tuple(df.columns)), target, df)
X, imp = m["X"], m["importance"]

kind = "classification" if m["clf"] else "regression"
cols = st.columns(len(m["scores"]) + 1)
cols[0].metric("Task", kind)
for c, (k, v) in zip(cols[1:], m["scores"].items()):
    c.metric(f"{k} (held-out 25%)", f"{v:.1%}" if m["clf"] else f"{v:.2f}")

left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader("What matters most")
    top = imp.head(10).reset_index()
    top.columns = ["feature", "importance"]
    bars = alt.Chart(top).mark_bar(color="#ff6b4a", height=16).encode(
        y=alt.Y("feature:N", sort=None, title=None),
        x=alt.X("importance:Q", title="drop in score when shuffled"),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
    ).properties(height=300)
    st.altair_chart(bars, width="stretch")
    st.caption("Permutation importance on the held-out rows. A feature that matters is one the model gets worse without.")

with right:
    st.subheader("Change the inputs")
    base = lab.baseline_row(X)
    row = base.copy()
    drivers = list(imp.head(6).index)
    grid = st.columns(2)
    for i, c in enumerate(drivers):
        with grid[i % 2]:
            if c in m["num"]:
                lo, hi = float(X[c].quantile(0.02)), float(X[c].quantile(0.98))
                step = (hi - lo) / 100 or 0.01
                row[c] = st.slider(c, lo, hi, float(base[c].iloc[0]), step=step, key=f"s_{c}")
            else:
                opts = sorted(X[c].dropna().astype(str).unique())
                row[c] = st.selectbox(c, opts, index=opts.index(str(base[c].iloc[0])), key=f"s_{c}")
    st.caption("Everything else stays at its typical value (median, or most common category).")

    p_now, p_base = lab.predict_row(m, row), lab.predict_row(m, base)
    if m["clf"]:
        out = p_now.sort_values(ascending=False)
        st.metric("Most likely", str(out.index[0]), f"{out.iloc[0]:.0%} chance")
        st.bar_chart(out, horizontal=True, height=min(60 + 28 * len(out), 260))
    else:
        st.metric("Predicted value", f"{p_now:,.1f}", f"{p_now - p_base:+,.1f} vs typical row")

st.subheader("Sweep one feature")
numeric_drivers = [c for c in imp.index if c in m["num"]][:8]
if numeric_drivers:
    pick = st.selectbox("Feature", numeric_drivers)
    curve, ylabel = lab.sweep(m, row, pick)
    line = alt.Chart(curve).mark_line(color="#ff6b4a", strokeWidth=3).encode(
        x=alt.X(f"{pick}:Q", scale=alt.Scale(zero=False)),
        y=alt.Y("prediction:Q", title=ylabel, scale=alt.Scale(zero=False)),
    ).properties(height=260)
    st.altair_chart(line, width="stretch")
    st.caption("Other inputs held at the values set above. This shows what the model learned, which is not the same as cause and effect.")
