"""
Pytest unit tests for the clinical trial biostatistics logic.
"""
import pandas as pd
import pytest
from sample_data import (
    calculate_sample_size,
    generate_randomization_schedule,
    generate_survival_data,
    kaplan_meier_estimate,
    generate_efficacy_data,
    compute_sap_summary,
)


def test_sample_size_returns_dict():
    result = calculate_sample_size()
    assert isinstance(result, dict)
    assert "n_per_arm" in result
    assert "total_n" in result


def test_sample_size_positive():
    result = calculate_sample_size(alpha=0.05, power=0.80, effect_size=0.5)
    assert result["n_per_arm"] > 0
    assert result["total_n"] == result["n_per_arm"] * 2


def test_sample_size_increases_with_lower_effect():
    n_small = calculate_sample_size(effect_size=0.5)["n_per_arm"]
    n_large = calculate_sample_size(effect_size=0.2)["n_per_arm"]
    assert n_large > n_small


def test_sample_size_increases_with_higher_power():
    n_80 = calculate_sample_size(power=0.80)["n_per_arm"]
    n_90 = calculate_sample_size(power=0.90)["n_per_arm"]
    assert n_90 >= n_80


def test_randomization_schedule_shape():
    df = generate_randomization_schedule(total_n=60)
    assert len(df) == 60
    assert "subject_id" in df.columns
    assert "arm" in df.columns


def test_randomization_balance():
    """1:1 randomization should produce roughly equal arm sizes."""
    df = generate_randomization_schedule(total_n=100)
    arm_counts = df["arm"].value_counts()
    assert abs(arm_counts.iloc[0] - arm_counts.iloc[1]) <= 10


def test_randomization_arms_valid():
    df = generate_randomization_schedule(total_n=40)
    valid_arms = {"Treatment A", "Placebo"}
    assert set(df["arm"].unique()).issubset(valid_arms)


def test_survival_data_shape():
    df = generate_survival_data(total_n=60)
    assert len(df) == 60
    assert "arm" in df.columns
    assert "time_months" in df.columns
    assert "event" in df.columns


def test_survival_event_binary():
    df = generate_survival_data(total_n=40)
    assert set(df["event"].unique()).issubset({0, 1})


def test_survival_time_positive():
    df = generate_survival_data(total_n=40)
    assert (df["time_months"] > 0).all()


def test_kaplan_meier_returns_dataframe():
    surv_df = generate_survival_data(total_n=40)
    km_df = kaplan_meier_estimate(surv_df)
    assert isinstance(km_df, pd.DataFrame)
    assert "survival_prob" in km_df.columns
    assert "arm" in km_df.columns


def test_kaplan_meier_survival_prob_range():
    surv_df = generate_survival_data(total_n=60)
    km_df = kaplan_meier_estimate(surv_df)
    assert (km_df["survival_prob"] >= 0).all()
    assert (km_df["survival_prob"] <= 1).all()


def test_efficacy_data_arms():
    df = generate_efficacy_data(total_n=60)
    assert set(df["arm"].unique()) == {"Treatment A", "Placebo"}


def test_sap_summary_structure():
    df = generate_efficacy_data(total_n=60)
    sap = compute_sap_summary(df)
    assert "Treatment A" in sap
    assert "Placebo" in sap
    assert "p_value_approx" in sap
    assert "treatment_difference" in sap
    assert "significant" in sap


def test_sap_p_value_range():
    df = generate_efficacy_data(total_n=60)
    sap = compute_sap_summary(df)
    assert 0 <= sap["p_value_approx"] <= 1


def test_sap_treatment_difference_direction():
    """Treatment A should show greater reduction than Placebo (negative change from baseline)."""
    df = generate_efficacy_data(total_n=200)
    sap = compute_sap_summary(df)
    # Treatment arm mean change should be more negative
    assert sap["Treatment A"]["mean_change"] < sap["Placebo"]["mean_change"]
