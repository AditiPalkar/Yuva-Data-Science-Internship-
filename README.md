# Logistics Data Collection and Cleaning

**Yuva Data Science Internship, Week 1 Assignment**

A Python workflow that collects, profiles and cleans a logistics shipment dataset,
then validates that the cleaned data is analysis-ready.

## Objective
Design a data collection workflow for the logistics domain, clean the data
(missing values, duplicates, inconsistent formats, impossible values) and document
the methodology, code, challenges and reasoning.

## Project files
| File | Purpose |
|---|---|
| `01_generate_raw_data.py` | Builds a raw shipment export with realistic data-quality problems, plus a hidden ground truth for checking |
| `02_collect_and_preview.py` | Loads data as text, writes a provenance record, profiles every column |
| `03_cleaning_pipeline.py` | Ten-step cleaning module that logs every change |
| `04_validate_and_plot.py` | Ten quality checks, accuracy against ground truth, charts |
| `Logistics_Data_Cleaning_Report.docx` | Full report: methodology, code, challenges, rationale |

## Public datasets referenced
DataCo Smart Supply Chain, Olist Brazilian E-Commerce, NYC TLC Trip Records,
Amazon Last Mile Routing Challenge, BTS Airline On-Time Performance.
The pipeline was run on a simulated export with the same kind of columns, so that
cleaning accuracy could be measured against known true values.

## How to run
```
pip install pandas numpy matplotlib
python 01_generate_raw_data.py
python 02_collect_and_preview.py
python 03_cleaning_pipeline.py
python 04_validate_and_plot.py
```
On Windows, if you see a `UnicodeEncodeError`, add `-X utf8`, for example
`python -X utf8 03_cleaning_pipeline.py`.

## Cleaning steps
1. Standardise column names
2. Convert placeholders ("N/A", "?", "-") to true missing values
3. Normalise categories (carriers, cities, status)
4. Parse mixed date formats
5. Convert units (kg/lb/g, km/miles, currency text)
6. Remove duplicates
7. Validate business logic (for example delivery before shipping)
8. Range checks and outlier flags
9. Handle missing values (recover, impute with flags, or leave empty)
10. Enforce final types

## Results
- 5,200 raw rows cleaned to 5,000 unique shipments
- All 10 automated quality checks passed
- Carrier, city, status, weight and cost values matched the ground truth for all original values

## Outputs
`logistics_clean.csv`, `cleaning_log.csv`, `quality_gates.csv`,
`accuracy_vs_truth.csv`, `fig1_missing.png`, `fig2_weight.png`, `fig3_kpi.png`
