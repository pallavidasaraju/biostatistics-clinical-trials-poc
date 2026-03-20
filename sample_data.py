"""
Synthetic clinical trial data generator and biostatistics analysis logic.

Simulates the statistical responsibilities of a Biostatistician I:
- Sample size determination
- Treatment randomization
- Survival analysis (Kaplan-Meier)
- Statistical Analysis Plan (SAP) summary execution
- Adverse event analysis
"""
from __future__ import annotations

import random
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


ARMS = ["Treatment A", "Placebo"]
ADVERSE_EVENTS = ["Headache", "Nausea", "Fatigue", "Dizziness", "Rash", "None"]
TRIAL_PHASES = ["Phase I", "Phase II", "Phase III"]


def calculate_sample_size(
    alpha: float = 0.05,
    power: float = 0.80,
    effect_size: float = 0.5,
    ratio: float = 1.0,
) -> dict:
    """
    Calculate sample size per arm using z-test approximation.
    Standard formula for two-proportion z-test / continuous endpoint.
    """
    z_alpha = 1.96  # two-sided alpha = 0.05
    z_beta = 0.842   # power = 0.80

    if power == 0.90:
        z_beta = 1.282
    elif power == 0.95:
        z_beta = 1.645

    # n per arm for continuous endpoint
    n_per_arm = math.ceil((z_alpha + z_beta) ** 2 / effect_size ** 2)
    total_n = n_per_arm * 2

    return {
        "n_per_arm": n_per_arm,
        "total_n": total_n,
        "alpha": alpha,
        "power": power,
        "effect_size": effect_size,
    }


def generate_randomization_schedule(total_n: int, ratio: str = "1:1", seed: int = 42) -> pd.DataFrame:
    """Generate a blocked randomization schedule."""
    random.seed(seed)
    n_arms = len(ARMS)
    block_size = 4

    assignments = []
    block = ARMS * (block_size // n_arms)
    block_count = 0

    for i in range(1, total_n + 1):
        if len(assignments) % block_size == 0:
            block_count += 1
            random.shuffle(block)

        arm = block[i % block_size]
        assignments.append({
            "subject_id": f"SUB-{i:04d}",
            "randomization_number": i,
            "block": block_count,
            "arm": arm,
            "stratification": random.choice(["Male", "Female"]),
        })

    return pd.DataFrame(assignments)


def generate_survival_data(total_n: int, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic time-to-event data for Kaplan-Meier analysis.
    Treatment arm has a higher median survival time.
    """
    random.seed(seed)
    records = []

    rand_df = generate_randomization_schedule(total_n, seed=seed)

    for _, row in rand_df.iterrows():
        if row["arm"] == "Treatment A":
            # Treatment: median survival ~18 months
            time = random.expovariate(1 / 18)
        else:
            # Placebo: median survival ~12 months
            time = random.expovariate(1 / 12)

        time = min(round(time, 1), 36)  # max follow-up 36 months
        event = random.random() < 0.70  # 70% event rate (not censored)

        records.append({
            "subject_id": row["subject_id"],
            "arm": row["arm"],
            "time_months": time,
            "event": 1 if event else 0,  # 1=event occurred, 0=censored
        })

    return pd.DataFrame(records)


def kaplan_meier_estimate(survival_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Kaplan-Meier survival estimates per arm.
    Returns a DataFrame with time, n_at_risk, n_events, survival_prob per arm.
    """
    results = []

    for arm, group in survival_df.groupby("arm"):
        group = group.sort_values("time_months").reset_index(drop=True)
        n = len(group)
        s = 1.0
        n_at_risk = n

        for _, row in group.iterrows():
            if row["event"] == 1:
                s *= (1 - 1 / n_at_risk)
            results.append({
                "arm": arm,
                "time_months": row["time_months"],
                "event": row["event"],
                "n_at_risk": n_at_risk,
                "survival_prob": round(s, 4),
            })
            n_at_risk -= 1

    return pd.DataFrame(results)


def generate_efficacy_data(total_n: int, seed: int = 42) -> pd.DataFrame:
    """
    Generate primary endpoint efficacy data (e.g., change from baseline in HbA1c).
    Treatment arm shows ~0.8% greater reduction than placebo.
    """
    random.seed(seed)
    rand_df = generate_randomization_schedule(total_n, seed=seed)
    records = []

    for _, row in rand_df.iterrows():
        baseline = round(random.gauss(8.2, 0.9), 2)  # mean HbA1c 8.2%

        if row["arm"] == "Treatment A":
            change = round(random.gauss(-1.5, 0.6), 2)  # treatment effect
        else:
            change = round(random.gauss(-0.7, 0.5), 2)  # placebo

        records.append({
            "subject_id": row["subject_id"],
            "arm": row["arm"],
            "baseline_hba1c": baseline,
            "change_from_baseline": change,
            "week12_hba1c": round(baseline + change, 2),
        })

    return pd.DataFrame(records)


def compute_sap_summary(efficacy_df: pd.DataFrame) -> dict:
    """
    Execute Statistical Analysis Plan summary statistics.
    Returns means, SDs, p-value approximation per arm.
    """
    summary = {}
    for arm, group in efficacy_df.groupby("arm"):
        summary[arm] = {
            "n": len(group),
            "mean_change": round(group["change_from_baseline"].mean(), 3),
            "sd": round(group["change_from_baseline"].std(), 3),
            "min": round(group["change_from_baseline"].min(), 3),
            "max": round(group["change_from_baseline"].max(), 3),
        }

    # Approximate t-test p-value
    trt = efficacy_df[efficacy_df["arm"] == "Treatment A"]["change_from_baseline"]
    plc = efficacy_df[efficacy_df["arm"] == "Placebo"]["change_from_baseline"]
    diff = trt.mean() - plc.mean()
    pooled_se = math.sqrt(trt.var() / len(trt) + plc.var() / len(plc))
    t_stat = diff / pooled_se if pooled_se > 0 else 0

    summary["treatment_difference"] = round(diff, 3)
    summary["p_value_approx"] = round(min(2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2)))), 1.0), 4)
    summary["significant"] = summary["p_value_approx"] < 0.05

    return summary
