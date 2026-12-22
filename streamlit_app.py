"""Retention Copilot - free interactive demo (Streamlit Community Cloud).

Same engine as the FastAPI app in this repo's parent project: the churn model, the
plain-language reasons, the Arabic assistant, the win-back agents and the Word report.
This build drops the accounts/database layer so it runs on a free host with no disk.
"""
import io, json, os
import joblib
import pandas as pd
import streamlit as st

from src import scoring, assistant, agents, report, generic
from src.churn_prep import load_raw, RENAME, engineer, FEATURES, TARGET

MODEL_PATH = "results/churn_model.joblib"

st.set_page_config(page_title="Retention Copilot", page_icon="🎯", layout="wide")


@st.cache_resource
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs("results", exist_ok=True)
        from sklearn.ensemble import HistGradientBoostingClassifier
        df = engineer(load_raw("data/sample_customers.csv"))
        m = HistGradientBoostingClassifier(random_state=42).fit(df[FEATURES], df[TARGET].astype(int))
        joblib.dump(m, MODEL_PATH)
    return True


def rows_from_scored(sc, generic_mode=False):
    out = []
    for r in sc.itertuples():
        out.append({
            "id": int(getattr(r, "cust", 0)) if generic_mode else int(r.Index) + 1,
            "risk": float(r.risk), "band": str(r.risk_band),
            "reasons": list(r.reasons), "actions": list(r.actions),
            "complaints": int(getattr(r, "complaints", 0)) if not generic_mode else 0,
            "months": int(getattr(r, "subscription_length", getattr(r, "months", 0)) or 0),
            "value": float(getattr(r, "customer_value", getattr(r, "value", 0)) or 0),
        })
    return out


def finish(sc, name, generic_mode=False, model_note=None):
    rows = rows_from_scored(sc, generic_mode)
    s = scoring.summary(sc) if not generic_mode else None
    if s is None:
        band = sc["risk_band"].value_counts().to_dict()
        from collections import Counter
        c = Counter(x for rs in sc["reasons"] for x in rs)
        s = {"total": int(len(sc)), "high": int(band.get("High", 0)), "medium": int(band.get("Medium", 0)),
             "low": int(band.get("Low", 0)), "avg_risk": round(float(sc["risk"].mean()), 4),
             "top_reasons": c.most_common(5)}
    s["revenue_at_risk"] = round(sum(r["value"] for r in rows if r["band"] == "High"), 0)
    st.session_state["rows"] = rows
    st.session_state["summary"] = s
    st.session_state["name"] = name
    st.session_state["model_note"] = model_note


ensure_model()

st.title("Retention Copilot")
st.caption("Which customers are about to leave, why, and what should we do? "
           "Free demo: the model trains on the public 3,150-customer sample at start-up; "
           "uploads and results live only in your browser session.")

with st.sidebar:
    st.image("assets/logo.png", width=64)
    st.subheader("1. Pick your customers")
    if st.button("Use the sample: 3,150 real telecom customers", use_container_width=True):
        with st.spinner("Scoring the sample..."):
            sc = scoring.score_dataframe(load_raw("data/sample_customers.csv").reset_index(drop=True))
            finish(sc, "Sample: 3,150 real telecom customers")
        st.success("Sample scored.")

    up = st.file_uploader("or upload a churn CSV", type="csv")
    if up is not None:
        try:
            df = pd.read_csv(io.BytesIO(up.getvalue()))
            df.columns = [str(c).strip() for c in df.columns]
            if set(RENAME) <= set(df.columns):
                with st.spinner("Scoring your file..."):
                    sc = scoring.score_dataframe(df.rename(columns=RENAME).reset_index(drop=True))
                    finish(sc, up.name)
                st.success("Scored.")
            else:
                st.info("Tell us which column says who left, then train on your file.")
                target = st.selectbox("Who left? (required)", ["Choose..."] + list(df.columns))
                cid = st.selectbox("Customer ID (optional)", ["None"] + list(df.columns))
                tenure = st.selectbox("Months as customer (optional)", ["None"] + list(df.columns))
                value = st.selectbox("Customer value or monthly charge (optional)", ["None"] + list(df.columns))
                if target != "Choose..." and st.button("Train on my file and analyze"):
                    try:
                        with st.spinner("Training on your file..."):
                            sc, met = generic.train_and_score(
                                df, target, None if cid == "None" else cid,
                                None if tenure == "None" else tenure,
                                None if value == "None" else value)
                            note = (f"Model trained on your file. On {met['heldout_rows']:,} customers it did not "
                                    f"train on: {met['accuracy']*100:.1f}% accuracy (majority baseline "
                                    f"{met['baseline_accuracy']*100:.1f}%), AUC {met['auc']}. Risk scores come from "
                                    f"cross-validation, so each customer was scored by a model that never saw them. "
                                    f"Biggest inputs: {', '.join(met['top_features'])}.")
                            finish(sc, up.name, True, note)
                        st.success("Done.")
                    except generic.DataError as e:
                        st.error(str(e))
        except Exception as e:
            st.error(f"Could not read that file: {e}")

    st.divider()
    st.caption("The full product (sign-in, saved run history, PyTorch models) is the FastAPI app in the "
               "retention-copilot repo.")

if "rows" not in st.session_state:
    st.info("Pick the sample on the left to see the whole product, or upload your own churn CSV.")
    st.stop()

rows = st.session_state["rows"]
s = st.session_state["summary"]

st.subheader(st.session_state.get("name", ""))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers analyzed", f"{s['total']:,}")
c2.metric("At high risk", f"{s['high']:,}", f"{s['high']/max(s['total'],1)*100:.0f}% of the base", delta_color="inverse")
c3.metric("At medium risk", f"{s['medium']:,}")
c4.metric("Account value at risk", f"{s['revenue_at_risk']:,.0f}", help="Sum of customer value for the high-risk band (sample units)")
if st.session_state.get("model_note"):
    st.caption(st.session_state["model_note"])

tab1, tab2, tab3, tab4 = st.tabs(["Who is at risk", "Ask in Arabic", "Win-back agents", "Analytics"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.markdown("**How risky is your customer base?**")
        hist = [sum(1 for r in rows if min(int(r["risk"] * 10), 9) == b) for b in range(10)]
        st.bar_chart(pd.DataFrame({"customers": hist}, index=[f"{i*10}%" for i in range(10)]))
        st.caption("Each bar is a risk range from 0% to 100%.")
    with right:
        st.markdown("**New customers leave more**")
        ten = []
        for lo, hi, lab in [(0, 6, "0-6 months"), (7, 18, "7-18 months"), (19, 30, "19-30 months"), (31, 999, "31+ months")]:
            g = [r["risk"] for r in rows if lo <= r["months"] <= hi]
            ten.append({"tenure": lab, "avg risk": round(sum(g) / len(g), 3) if g else 0, "customers": len(g)})
        st.bar_chart(pd.DataFrame(ten).set_index("tenure")["avg risk"])

    st.markdown("**Why customers may leave**")
    st.dataframe(pd.DataFrame(s["top_reasons"], columns=["reason", "customers"]), hide_index=True, use_container_width=True)

    st.markdown("**Customers to contact first**")
    band = st.radio("Show", ["High", "Medium", "All"], horizontal=True, label_visibility="collapsed")
    pick = [r for r in sorted(rows, key=lambda r: -r["risk"]) if band == "All" or r["band"] == band][:50]
    st.dataframe(pd.DataFrame([{
        "customer": f"#{r['id']}", "risk": f"{r['risk']:.0%} {r['band']}",
        "why": "; ".join(r["reasons"]), "what to do": " ".join(r["actions"])} for r in pick]),
        hide_index=True, use_container_width=True)

with tab2:
    st.markdown("**Ask about your own numbers.** Fixed rules plus the computed values; no language model invents answers.")
    if "chat" not in st.session_state:
        st.session_state["chat"] = [("assistant", "مرحباً! اسألني عن عملائك بعد رفع الملف.")]
    for who, text in st.session_state["chat"]:
        st.chat_message("user" if who == "user" else "assistant").write(text)
    q = st.chat_input("اكتب سؤالك...")
    if q:
        st.session_state["chat"].append(("user", q))
        st.session_state["chat"].append(("assistant", assistant.answer(q, rows)))
        st.rerun()

with tab3:
    st.markdown("**A team of small agents turns your at-risk customers into a ready campaign.** "
                "Segmenter (KMeans) groups customers, the Strategist picks the action, the Copywriter drafts an "
                "Arabic message, the Critic checks it, the Planner assembles the plan.")
    if st.button("Build my campaign"):
        with st.spinner("Agents working..."):
            camp = agents.run(rows)
        st.session_state["camp"] = camp
    camp = st.session_state.get("camp")
    if camp:
        st.caption(f"Built in {camp['seconds']}s")
        for c in camp["campaigns"]:
            with st.container(border=True):
                st.markdown(f"**Segment {c['segment']}: {c['customers']} customers, {c['avg_risk']*100:.0f}% avg risk**")
                st.write(f"Main reasons: {', '.join(c['reasons'])}")
                st.write(f"Action: {c['action']}")
                st.write(f"Value at risk: {c['value_at_risk']:,.0f}")
                st.markdown(f"<div dir='rtl' style='background:#f4fcfc;padding:12px;border-radius:10px'>{c['message']}</div>",
                            unsafe_allow_html=True)
                st.caption("Message written by: " + ("safe template (the LLM draft did not pass the Critic)"
                                                     if c["message_source"] != "llm" else "open LLM, checked by the Critic"))
        with st.expander("What the agents did"):
            for t in camp["trace"]:
                st.write(f"**{t['agent']}**: {t['step']}")

with tab4:
    left, right = st.columns(2)
    with left:
        st.markdown("**Complaints and risk**")
        g = []
        for lab, fn in [("No complaint", lambda r: r["complaints"] == 0), ("Filed a complaint", lambda r: r["complaints"] > 0)]:
            sub = [r["risk"] for r in rows if fn(r)]
            g.append({"group": lab, "avg risk": round(sum(sub) / len(sub), 3) if sub else 0, "customers": len(sub)})
        st.bar_chart(pd.DataFrame(g).set_index("group")["avg risk"])
    with right:
        st.markdown("**Account value at risk by level**")
        st.bar_chart(pd.DataFrame([{"band": b, "value": round(sum(r["value"] for r in rows if r["band"] == b))}
                                   for b in ("High", "Medium", "Low")]).set_index("band"))
    st.markdown("**How good are the AI models? (tested on data they never saw)**")
    st.dataframe(pd.DataFrame([
        {"model": "Gradient boosting", "task": "Who will leave", "result": "96.3% accuracy, AUC 0.992 (held-out)"},
        {"model": "Neural network (PyTorch MLP)", "task": "Who will leave", "result": "97.0% accuracy, AUC 0.987 on 630 unseen customers"},
        {"model": "CAMeLBERT-MSA", "task": "Arabic comment sentiment", "result": "73.7% on 1,000 unseen reviews (82.7% when it picks a side)"},
        {"model": "ResNet18 on EuroSAT", "task": "Satellite tile type", "result": "94.0% on 2,161 unseen tiles"},
    ]), hide_index=True, use_container_width=True)
    st.caption("The two PyTorch models are not installed in this free demo build; the numbers above are the "
               "measured results from the full build in the retention-copilot repo.")

buf = io.BytesIO()
report.build("/tmp/report.docx", s, sorted(rows, key=lambda r: -r["risk"])[:15])
with open("/tmp/report.docx", "rb") as f:
    buf.write(f.read())
st.download_button("Download the Word report (.docx)", buf.getvalue(),
                   file_name="retention-report.docx",
                   mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
