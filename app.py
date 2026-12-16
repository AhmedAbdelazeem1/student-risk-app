import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Student Risk Early Warning", layout="wide")


@st.cache_resource
def load():
    cls = joblib.load("model_cls.joblib")
    reg = joblib.load("model_reg.joblib")
    results = json.load(open("results.json"))
    df = pd.read_csv("student-por.csv", sep=";")
    df["alcohol"] = df["Dalc"] + df["Walc"]
    df["parent_edu"] = df["Medu"] + df["Fedu"]
    return cls, reg, results, df


cls, reg, results, df = load()
FEATURES = [c for c in df.columns if c not in ("G1", "G2", "G3")]
ORDER = ["At risk", "Average", "Good"]


def predict(row):
    proba = dict(zip(cls.classes_, cls.predict_proba(row)[0]))
    return {k: float(proba.get(k, 0)) for k in ORDER}, float(reg.predict(row)[0])


st.title("Student Early-Warning System")
st.caption("Predictions support teachers' decisions. They are not a judgement about any student.")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Predict & What-if", "Batch CSV", "Assistant"])

# ---------- Overview ----------
with tab1:
    c = st.columns(4)
    c[0].metric("Students", len(df))
    c[1].metric("Average G3", round(df["G3"].mean(), 1))
    c[2].metric("Pass rate (G3>=10)", f"{(df['G3'] >= 10).mean():.0%}")
    c[3].metric("At risk (G3<10)", f"{(df['G3'] < 10).mean():.0%}")
    st.subheader("Classification results")
    st.dataframe(pd.DataFrame(results["classification"]).T)
    st.subheader("Regression results")
    st.dataframe(pd.DataFrame(results["regression"]).T)
    st.subheader("Student groups (K-Means)")
    st.dataframe(pd.DataFrame(results["cluster_means"]).T)
    st.subheader("Top features")
    st.bar_chart(pd.Series(results["top_features"]))

# ---------- Predict & What-if ----------
with tab2:
    st.write("Choose a student type (taken from the real data), then move the sliders.")

    examples = {
        "At-risk student": df.index[df["G3"] < 10],
        "Average student": df.index[(df["G3"] >= 10) & (df["G3"] <= 13)],
        "Good student": df.index[df["G3"] >= 14],
    }
    choice = st.radio("Student type", list(examples.keys()) + ["Custom"], horizontal=True)

    if choice == "Custom":
        idx = int(st.number_input("Student row", 0, len(df) - 1, 0))
    else:
        options = [int(i) for i in examples[choice][:20]]
        idx = st.selectbox("Example student (row)", options)

    base = df.iloc[[idx]][FEATURES].copy()
    st.caption(f"Row {idx}: actual final grade G3 = {int(df.loc[idx, 'G3'])} "
               "(shown for reference only, the model never sees it).")

    k = f"{choice}-{idx}"
    col1, col2, col3 = st.columns(3)
    studytime = col1.slider("Study time (1-4)", 1, 4, int(base["studytime"].iloc[0]), key="st" + k)
    failures = col2.slider("Past failures (0-3)", 0, 3, int(base["failures"].iloc[0]), key="fa" + k)
    absences = col3.slider("Absences", 0, 40, int(min(base["absences"].iloc[0], 40)), key="ab" + k)
    goout = col1.slider("Going out (1-5)", 1, 5, int(base["goout"].iloc[0]), key="go" + k)
    walc = col2.slider("Weekend alcohol (1-5)", 1, 5, int(base["Walc"].iloc[0]), key="wa" + k)
    dalc = col3.slider("Weekday alcohol (1-5)", 1, 5, int(base["Dalc"].iloc[0]), key="da" + k)

    mod = base.copy()
    mod["studytime"], mod["failures"], mod["absences"] = studytime, failures, absences
    mod["goout"], mod["Walc"], mod["Dalc"] = goout, walc, dalc
    mod["alcohol"] = mod["Dalc"] + mod["Walc"]

    p0, g0 = predict(base)
    p1, g1 = predict(mod)

    a, b = st.columns(2)
    a.metric("Original predicted grade", f"{g0:.1f}")
    b.metric("Modified predicted grade", f"{g1:.1f}", f"{g1 - g0:+.1f}")

    table = pd.DataFrame({"Original": [p0[x] for x in ORDER],
                          "Modified": [p1[x] for x in ORDER]}, index=ORDER)
    table["Change"] = table["Modified"] - table["Original"]
    st.dataframe(table.style.format("{:.3f}"))

    fig = go.Figure()
    fig.add_bar(name="Original", x=ORDER, y=[p0[x] for x in ORDER])
    fig.add_bar(name="Modified", x=ORDER, y=[p1[x] for x in ORDER])
    fig.update_layout(barmode="group", yaxis_title="Probability",
                      title="Risk probability: original vs modified")
    st.plotly_chart(fig, width="stretch")
    st.info("This shows how the model's prediction changes. It does not prove that changing "
            "these habits would cause the grade to change.")

# ---------- Batch ----------
with tab3:
    up = st.file_uploader("Upload a CSV (same columns as student-por.csv, semicolon or comma)", type="csv")
    if up:
        try:
            raw = pd.read_csv(up, sep=None, engine="python")
            needed = ["Dalc", "Walc", "Medu", "Fedu"]
            lacking = [c for c in needed if c not in raw.columns]
            if lacking:
                st.error(f"Missing columns: {lacking}")
            else:
                raw["alcohol"] = raw["Dalc"] + raw["Walc"]
                raw["parent_edu"] = raw["Medu"] + raw["Fedu"]
                missing = [c for c in FEATURES if c not in raw.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                else:
                    X = raw[FEATURES]
                    out = raw.copy()
                    out["predicted_risk"] = cls.predict(X)
                    out["predicted_grade"] = reg.predict(X).round(1)
                    st.dataframe(out)
                    st.download_button("Download results", out.to_csv(index=False), "predictions.csv")
        except Exception as e:
            st.error(f"Could not process the file: {e}")

# ---------- Assistant ----------
with tab4:
    st.write("Ask about the results. Answers come only from the saved results.")
    q = st.text_input("Your question")
    if q:
        try:
            from google import genai
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            prompt = ("You are a data mining assistant. Answer ONLY from the DATA below. "
                      "If the answer is not in the data, say you do not know. Quote the numbers.\n\n"
                      f"DATA:\n{json.dumps(results, indent=2)}\n\nQUESTION: {q}")
            r = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            st.write(r.text)
        except Exception as e:
            st.error(f"Assistant unavailable: {e}")