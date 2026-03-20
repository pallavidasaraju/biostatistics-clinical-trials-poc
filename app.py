"""
Clinical Trial Biostatistics POC — Streamlit Dashboard

Demonstrates the statistical capabilities of a Biostatistician I:
sample size calculation, treatment randomization, Kaplan-Meier survival analysis,
and Statistical Analysis Plan (SAP) summary execution.

Built by Pallavi Dasaraju as a proof of concept for the Biostatistician I role at Fortrea.
"""
import math
import streamlit as st
import pandas as pd
import altair as alt
from sample_data import (
    calculate_sample_size,
    generate_randomization_schedule,
    generate_survival_data,
    kaplan_meier_estimate,
    generate_efficacy_data,
    compute_sap_summary,
)

st.set_page_config(
    page_title="Clinical Trial Biostatistics — SAP Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Clinical Trial Biostatistics Dashboard")
st.caption(
    "Proof-of-concept demonstrating sample size calculation, randomization, "
    "Kaplan-Meier survival analysis, and SAP execution — aligned with Fortrea Biostatistician I responsibilities."
)

# --- Sidebar ---
st.sidebar.header("Trial Parameters")
alpha = st.sidebar.selectbox("Significance level (α)", [0.05, 0.01, 0.10], index=0)
power = st.sidebar.selectbox("Statistical power (1-β)", [0.80, 0.90, 0.95], index=0)
effect_size = st.sidebar.slider("Effect size (Cohen's d)", 0.2, 1.0, 0.5, 0.1)

# --- Compute sample size ---
ss = calculate_sample_size(alpha=alpha, power=power, effect_size=effect_size)
total_n = ss["total_n"]

st.sidebar.metric("Calculated n per arm", ss["n_per_arm"])
st.sidebar.metric("Total sample size", ss["total_n"])

# --- Generate datasets ---
rand_df = generate_randomization_schedule(total_n)
surv_df = generate_survival_data(total_n)
km_df = kaplan_meier_estimate(surv_df)
eff_df = generate_efficacy_data(total_n)
sap = compute_sap_summary(eff_df)

# --- Tab layout ---
tab1, tab2, tab3, tab4 = st.tabs(
    ["🧮 Sample Size", "🎲 Randomization", "📈 Survival Analysis", "📋 SAP Results"]
)

with tab1:
    st.subheader("Sample Size Determination")
    st.markdown(
        f"""
        Using the standard z-test approximation for a two-arm superiority trial:
        - **Significance level (α):** {alpha} (two-sided)
        - **Statistical power:** {int(power * 100)}%
        - **Effect size (Cohen's d):** {effect_size}
        - **Required per arm:** **{ss['n_per_arm']}**
        - **Total (1:1 allocation):** **{ss['total_n']}**
        """
    )

    # Power curve
    power_data = []
    for d in [round(x * 0.05 + 0.1, 2) for x in range(18)]:
        for pw in [0.80, 0.90, 0.95]:
            n = calculate_sample_size(alpha=alpha, power=pw, effect_size=d)["n_per_arm"]
            power_data.append({"effect_size": d, "power": f"{int(pw*100)}%", "n_per_arm": n})

    power_df = pd.DataFrame(power_data)
    chart = (
        alt.Chart(power_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("effect_size:Q", title="Effect Size (Cohen's d)"),
            y=alt.Y("n_per_arm:Q", title="Sample Size per Arm"),
            color="power:N",
            tooltip=["effect_size", "power", "n_per_arm"],
        )
        .properties(height=300, title="Sample Size vs Effect Size by Power Level")
    )
    st.altair_chart(chart, use_container_width=True)

with tab2:
    st.subheader("Blocked Randomization Schedule")
    arm_counts = rand_df["arm"].value_counts().reset_index()
    arm_counts.columns = ["arm", "count"]

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Treatment A", int(arm_counts[arm_counts["arm"] == "Treatment A"]["count"].values[0]))
        st.metric("Placebo", int(arm_counts[arm_counts["arm"] == "Placebo"]["count"].values[0]))
    with c2:
        pie = (
            alt.Chart(arm_counts)
            .mark_arc(innerRadius=50)
            .encode(
                theta="count:Q",
                color=alt.Color(
                    "arm:N",
                    scale=alt.Scale(domain=["Treatment A", "Placebo"], range=["#4299e1", "#ed8936"]),
                ),
                tooltip=["arm", "count"],
            )
            .properties(height=200, title="Randomization Balance")
        )
        st.altair_chart(pie, use_container_width=True)

    st.subheader("Randomization List (first 20 subjects)")
    st.dataframe(rand_df.head(20), use_container_width=True)

    csv = rand_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Export Randomization Schedule (CSV)", csv, "randomization_schedule.csv", "text/csv")

with tab3:
    st.subheader("Kaplan-Meier Survival Analysis")
    st.caption("Time-to-event analysis comparing Treatment A vs Placebo arm. Treatment arm has higher median survival.")

    # KM curves
    km_chart = (
        alt.Chart(km_df)
        .mark_line(interpolate="step-after")
        .encode(
            x=alt.X("time_months:Q", title="Time (months)"),
            y=alt.Y("survival_prob:Q", title="Survival Probability", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["Treatment A", "Placebo"], range=["#4299e1", "#ed8936"]),
            ),
            tooltip=["arm", "time_months", "survival_prob"],
        )
        .properties(height=320, title="Kaplan-Meier Survival Curves")
    )

    censor_points = km_df[km_df["event"] == 0]
    censor_chart = (
        alt.Chart(censor_points)
        .mark_tick(size=8, thickness=2)
        .encode(
            x="time_months:Q",
            y="survival_prob:Q",
            color="arm:N",
        )
    )

    st.altair_chart(km_chart + censor_chart, use_container_width=True)

    # Median survival
    col1, col2 = st.columns(2)
    for col, arm in zip([col1, col2], ["Treatment A", "Placebo"]):
        arm_km = km_df[km_df["arm"] == arm]
        below_50 = arm_km[arm_km["survival_prob"] <= 0.5]
        median = round(below_50["time_months"].min(), 1) if not below_50.empty else "Not reached"
        col.metric(f"Median Survival — {arm}", f"{median} months" if isinstance(median, float) else median)

with tab4:
    st.subheader("Statistical Analysis Plan (SAP) — Primary Endpoint Summary")
    st.caption("Primary endpoint: Change from baseline in HbA1c (%) at Week 12. Analysis set: ITT.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Treatment Difference", f"{sap['treatment_difference']}%")
    c2.metric("p-value (approx.)", sap["p_value_approx"])
    c3.metric("Statistically Significant", "Yes ✅" if sap["significant"] else "No ❌")

    # Summary table
    trt_data = sap.get("Treatment A", {})
    plc_data = sap.get("Placebo", {})
    summary_table = pd.DataFrame([
        {"Statistic": "N", "Treatment A": trt_data.get("n", ""), "Placebo": plc_data.get("n", "")},
        {"Statistic": "Mean Change (SE)", "Treatment A": f"{trt_data.get('mean_change', '')} ({trt_data.get('sd', '')})", "Placebo": f"{plc_data.get('mean_change', '')} ({plc_data.get('sd', '')})"},
        {"Statistic": "Min / Max", "Treatment A": f"{trt_data.get('min', '')} / {trt_data.get('max', '')}", "Placebo": f"{plc_data.get('min', '')} / {plc_data.get('max', '')}"},
        {"Statistic": "Treatment Difference", "Treatment A": sap["treatment_difference"], "Placebo": "—"},
        {"Statistic": "p-value", "Treatment A": sap["p_value_approx"], "Placebo": "—"},
    ])
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

    # Distribution plot
    dist = (
        alt.Chart(eff_df)
        .mark_boxplot(extent="min-max")
        .encode(
            x="arm:N",
            y=alt.Y("change_from_baseline:Q", title="Change from Baseline (HbA1c %)"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["Treatment A", "Placebo"], range=["#4299e1", "#ed8936"]),
            ),
        )
        .properties(height=300, title="Distribution of Primary Endpoint Change from Baseline")
    )
    st.altair_chart(dist, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Built by Pallavi Dasaraju as a proof of concept for the Biostatistician I role at Fortrea Clinical Research Unit Ltd.")
