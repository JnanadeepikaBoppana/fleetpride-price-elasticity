# FleetPride: How Price-Sensitive Are Heavy-Duty Truck Parts Customers?
### Price elasticity & demand forecasting · Python (pandas, linearmodels, scikit-learn)

**MIS 6390 Analytics Practicum, UT Dallas, Spring 2026.** Industry capstone sponsored by FleetPride, one of the largest U.S. distributors of heavy-duty truck parts.
**My role:** I led our 8-person team through the capstone. This repo is my **post-course revision** of the modeling, rebuilt to fix data leakage in our original submission (details below).

---

## The business question
FleetPride sets prices mostly by account-manager judgment. The question was: **if we change the price of a part, how much volume do we lose or gain, and can we forecast next quarter's revenue?**

**Data:** 4,971 transactions (after cleaning), 10 parts, 8 national fleet customers, 50 customer-part pairs, Jan 2023 – Sep 2025, plus five FRED macro series. *The data is confidential and not included* (see [`data/README.md`](data/README.md)).

## Findings

**1. Prices barely move, so for most parts the data can't measure price sensitivity.**
Within each customer-part pair, the typical price varies by only ~7% over 33 months. Comparing each pair only with itself over time (fixed effects), the overall demand elasticity is indistinguishable from zero (OLS −0.02, 95% CI −0.53 to +0.49). For 9 of 10 parts, the confidence intervals span both "very price-sensitive" and "not sensitive at all."

**2. One part is clearly price-sensitive: PART_012C.**
It's the part with the most price movement, and it shows elastic demand in both models: OLS −0.76 (CI −1.25 to −0.28) and 2SLS −1.87 (CI −3.69 to −0.05, strong instrument, F = 412). Raising its price would likely lose more volume than it gains in price.

![Elasticity by part](figures/elasticity_by_part.png)

**3. Monthly revenue is forecastable in total, and simple beats fancy.**
Forecasting each month from information available beforehand (Jan–Sep 2025, rolling origin):

| Method | Error per customer-part-month (WAPE) | Error on total monthly revenue |
|---|---|---|
| Gradient boosting (lags, price, seasonality, macro) | 32.6% | 4.1% |
| **Average of the last 6 months** | **32.8%** | **4.9%** |
| Same month last year | 45.7% | 9.8% |

The model adds essentially nothing over a 6-month average, so the average is the better tool: transparent, with no retraining. Total monthly revenue lands within about 4–5%, which is accurate enough for Q4 budgeting and inventory.

![Forecast vs baselines](figures/forecast_vs_baselines.png)

## Recommendations
1. **Hold PART_012C's price.** It's the only part with confirmed price sensitivity, and its demand looks elastic.
2. **Treat the other nine parts as "unknown," not "safe to raise."** The data can't support confident increases.
3. **Run small price tests** (e.g. ±5% on a few accounts per part for one quarter). Measuring price sensitivity needs price variation, and right now there isn't any.
4. **Plan with a 6-month moving average** until there's more history.

## What changed from the original submission
Our team's paper reported a **6.9% MAPE and R² of 0.99** for an ensemble forecast, and "revenue elasticities" for each part. Rebuilding it, I found two problems:

- **Leakage in the forecast.** The models predicted `actual_sales` using `quantity` (and `retail_sales`) as inputs, but `actual_sales = unit_price × quantity` exactly. Quantity alone explains 73% of the variation. With those inputs removed, which a real Q4 forecast has to do, transaction-level error is 127%, worse than guessing each customer-part's median past sale (71%). The notebook reproduces both numbers side by side.
- **The elasticity regressions also controlled for quantity**, so the price coefficient couldn't measure how quantity responds to price. The revision puts **quantity as the outcome**, uses customer×part fixed effects, clusters standard errors by customer-part, and reports confidence intervals for every part.

The conclusions are weaker but defensible, and the takeaway that prices need to vary before elasticity can be measured is more useful to FleetPride than precise-looking numbers.

## Methods
- **Cleaning (9 steps):** removed returns, empty rows and accounting adjustments (5,082 → 4,971 rows); forward-filled customer spend so no future values leak backward; treated competitor price = 0 as "missing" rather than $0.
- **Elasticity:** log-log demand model, `log(quantity) ~ log(price)` plus time trend, month-of-year, competitor flag and customer spend, with customer×part fixed effects. OLS and 2SLS, with unit cost as the price instrument. Pooled and per part.
- **Forecast:** monthly revenue per customer-part with lagged sales, lagged price, seasonality and lagged macro data. Gradient boosting compared to four naive baselines, scored with WAPE on a rolling origin (retrained before each month).

## Run it
```bash
pip install -r requirements.txt
# place PROJ_PELAST_TRAIN_v2.csv in data/
jupyter notebook fleetpride_price_elasticity_revised.ipynb
```

## Limitations
- Small panel (50 customer-part pairs) with little price variation, so per-part estimates are noisy.
- The unit-cost instrument is weak in the pooled fixed-effects model (F ≈ 10), so pooled results lean on OLS, which can't fully rule out reverse causality.
- Q4 2025 actuals weren't available for a true out-of-time test.

*Team: Chaitanya Nimmagadda, Jnana Deepika Boppana, Devyani Bandopant Nikhade, Kavya Siruvuru, Sachin Bhavuray Khyadi, Shreya Salvi, Sampath Sai Srinivas Earli, Saniya Shaikh. The revision in this repo is my own work.*
