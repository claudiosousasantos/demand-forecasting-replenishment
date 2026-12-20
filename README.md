# Demand Forecasting and Replenishment

A Python script that forecasts daily product demand, tests four forecasting methods against data it hasn't seen, and turns the best forecast into a replenishment plan: safety stock, a reorder point, and an order quantity.

## How it works
1. **Create a sample sales log:** 20 weeks of daily sales with a weekly pattern (weekends are slow), a slow upward trend, a promotion week, random noise, one data-entry typo (a value 10 times too big), and two closed days with no rows
2. **Build a regular daily series** with `asfreq("D")`, so closed days show up as missing instead of being absent
3. **Clean the typo:** a day is an outlier if it's more than 3 times the rolling 28-day median, and outliers are set to missing. The promotion week isn't flagged, because it's only about 1.45 times normal
4. **Split by time:** train on everything except the last 28 days, then test on those 28 days
5. **Four forecasting methods:**
   - *Naive:* repeat the last value
   - *Moving average:* the average of the last 28 days
   - *Seasonal naive:* the same weekday from last week
   - *Weekday profile x level:* the recent average level, scaled by each weekday's typical share of sales
6. **Measure accuracy:** MAE (average error in units), WAPE (total absolute error divided by total actual sales), and bias (total error divided by total actual sales, where negative means under-forecasting)
7. **Refit the best method on all the data** and forecast the next 14 days
8. **Replenishment plan:** safety stock for a 95% service level, a reorder point, and an order-up-to level for a 7-day lead time and a 7-day review period, compared with the inventory position (on hand plus on order)

## Example results (sample data)

138 log rows became a 140-day series with 2 missing days. One outlier was removed: 2023-11-29, with 1,120 units against a typical 117.5.

| Method | MAE | WAPE | Bias |
|--------|-----|------|------|
| Weekday profile x level | 5.0 | 3.9% | -2.6% |
| Seasonal naive | 7.7 | 6.1% | -0.5% |
| Moving average (28 days) | 30.3 | 24.0% | -3.1% |
| Naive (last value) | 61.2 | 48.4% | -47.8% |

The naive method's large bias happens because the last training day is a Sunday, the slowest day, so it forecasts Sunday's level for every day.

- **Best method:** weekday profile. Its daily error standard deviation is 5.8 units, and its average error is -3.2 units
- **Next 14 days:** 886 units in each of the two weeks
- **Replenishment plan:**

| Item | Value |
|------|-------|
| Service level 95% | z = 1.645 |
| Demand during lead time (7 days) | 886 |
| Safety stock | 25 |
| Reorder point | 911 |
| Inventory position (640 on hand + 250 on order) | 890 |
| Days of cover | 7.0 |
| Decision | **Order now:** about 917 units (order-up-to level 1,807) |

## How to run
```bash
python demand_forecasting.py
```
The script generates its own data, so no input files are needed.

## What I learned
- Making a time series regular with `asfreq("D")`, so missing days are visible
- Detecting outliers with a rolling median, which isn't thrown off by the outlier itself
- Why time series are split by time and never shuffled
- Comparing a method against simple baselines before trusting it
- What MAE, WAPE, and bias each tell you, and why bias matters separately
- Building a weekday seasonality index (each weekday's average divided by the overall average)
- Turning a service level into safety stock and a reorder point with a z-score (`statistics.NormalDist`)
- The difference between stock on hand and inventory position

## Limitations
- **Simulated data for learning.** The weekday profile does well partly because the data was generated with exactly that kind of weekly pattern. On real data the ranking could differ.
- The ranking comes from one 28-day test window, which is a small sample.
- The forecast has no trend term. The profile uses the last 28 days' average, so it under-forecasts while demand rises (bias of -2.6% in the backtest), and the two forecast weeks are identical.
- Safety stock uses the standard deviation of one backtest's daily errors and doesn't include the method's bias.
- Promotions aren't modeled. The promotion week stays in the data and only doesn't affect the forecast because it falls outside the windows used.
- The outlier rule catches values far above the median but not unusually low days.
- Stock on hand, stock on order, lead time, and service level are made-up inputs.

## Dependencies
Requires NumPy and pandas:
```bash
pip install numpy pandas
```
