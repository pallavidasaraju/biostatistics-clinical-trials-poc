# Clinical Trial Biostatistics POC

A Python/Streamlit proof-of-concept demonstrating key biostatistics capabilities for clinical trials — including sample size calculation, treatment randomization, Kaplan-Meier survival analysis, and Statistical Analysis Plan (SAP) execution.

## What It Does

- **Sample size calculation** — z-test approximation for two-arm superiority trials with configurable α, power, and effect size
- **Power curves** — visualises the relationship between effect size, power level, and required sample size
- **Blocked randomization** — generates 1:1 blocked randomization schedules with stratification
- **Kaplan-Meier survival analysis** — time-to-event analysis comparing Treatment vs Placebo arms with censoring
- **SAP execution** — primary endpoint summary statistics (mean change, SD, treatment difference, p-value)
- **Distribution visualisation** — boxplot comparison of endpoint response by treatment arm

## Architecture

```
biostatistics-clinical-trials-poc/
├── app.py              # Streamlit dashboard (main entry point)
├── sample_data.py      # Statistical data generators and analysis logic
├── tests/
│   └── test_biostatistics.py  # Pytest unit tests
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Relevance to the Role

This POC demonstrates:
- **Statistical study design** — sample size determination and power calculations aligned with SAP requirements
- **Randomization methodology** — blocked randomization schedule generation for clinical trials
- **Survival analysis** — Kaplan-Meier estimation with censoring, directly applicable to time-to-event endpoints
- **SAP execution** — primary endpoint statistical summary consistent with clinical study report standards
- **Drug development context** — pharma clinical trial methodology, treatment vs placebo comparisons

Built by Pallavi Dasaraju as a proof of concept for the Biostatistician I role at Fortrea Clinical Research Unit Ltd.
