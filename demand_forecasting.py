import numpy as np
import pandas as pd
from statistics import NormalDist

# ---------- 1. Create the sales log ----------
rs = np.random.RandomState(7)
dates = pd.date_range("2023-10-30", periods=140, freq="D")      # 20 full weeks, Monday to Sunday
t = np.arange(140)

weekday_mult = np.array([1.10, 1.15, 1.10, 1.05, 1.20, 0.70, 0.50])   # Mon ... Sun
level = 100 + 0.25 * t                                                # slow upward trend
promo = np.where((t >= 40) & (t <= 46), 1.45, 1.0)                   # a promotion week
noise = rs.normal(0, 8, size=140)

qty = np.round(level * weekday_mult[dates.dayofweek] * promo + noise).clip(min=0).astype(int)
sales = pd.DataFrame({"date": dates, "qty": qty})

sales.loc[30, "qty"] = sales.loc[30, "qty"] * 10                      # data-entry typo
closed = pd.to_datetime(["2023-12-25", "2024-01-01"])
sales = sales[~sales["date"].isin(closed)]                            # closed days: no rows at all

# ---------- 2. Regular daily time series ----------
s = sales.set_index("date")["qty"].asfreq("D")
print(f"Log rows: {len(sales)} | days in series: {len(s)} | missing days: {s.isnull().sum()}")

# ---------- 3. Clean the typo ----------
rolling_median = s.rolling(28, min_periods=7, center=True).median()
outlier = s > 3 * rolling_median
print("\nOUTLIERS REMOVED")
print(pd.DataFrame({"qty": s[outlier], "typical": rolling_median[outlier]}))

clean = s.where(~outlier)

# ---------- 4. Time-based train/test split ----------
TEST_DAYS = 28
train = clean.iloc[:-TEST_DAYS]
actual = s.iloc[-TEST_DAYS:]


# ---------- 5. Forecasting methods ----------
def forecast_naive(train, idx):
    return pd.Series(train.dropna().iloc[-1], index=idx)


def forecast_moving_average(train, idx, window=28):
    return pd.Series(train.tail(window).mean(), index=idx)


def forecast_seasonal_naive(train, idx):
    last_week = train.tail(7)
    by_weekday = dict(zip(last_week.index.dayofweek, last_week.values))
    return pd.Series([by_weekday[d] for d in idx.dayofweek], index=idx)


def forecast_profile(train, idx):
    recent = train.tail(56)
    weekday_index = recent.groupby(recent.index.dayofweek).mean() / recent.mean()
    base = train.tail(28).mean()
    return pd.Series(base * weekday_index.loc[idx.dayofweek].values, index=idx)


methods = {
    "Naive (last value)": forecast_naive,
    "Moving average (28d)": forecast_moving_average,
    "Seasonal naive": forecast_seasonal_naive,
    "Weekday profile x level": forecast_profile,
}


# ---------- 6. Accuracy ----------
def accuracy(actual, forecast):
    error = forecast - actual
    return {
        "MAE": error.abs().mean(),
        "WAPE %": error.abs().sum() / actual.sum() * 100,
        "Bias %": error.sum() / actual.sum() * 100,
    }


rows = []
forecasts = {}
for name, fn in methods.items():
    f = fn(train, actual.index)
    forecasts[name] = f
    result = accuracy(actual, f)
    result["method"] = name
    rows.append(result)

results = pd.DataFrame(rows).set_index("method").round(1)
print("\nBACKTEST: last 28 days")
print(results.sort_values("WAPE %"))

best_name = results["WAPE %"].idxmin()
errors = forecasts[best_name] - actual
sigma = errors.std()
print(f"\nBest method: {best_name} | error std: {sigma:.1f} units/day | average error: {errors.mean():.1f}")

# ---------- 7. Refit on all data and forecast ahead ----------
future_idx = pd.date_range(clean.index[-1] + pd.Timedelta(days=1), periods=14, freq="D")
future = forecast_profile(clean, future_idx)

print("\nNEXT 14 DAYS")
print(future.round(0).to_frame("forecast").assign(day=future.index.day_name()).to_string())
print("\nWeekly totals:")
print(future.resample("W").sum().round(0))

# ---------- 8. Planning numbers ----------
LEAD_TIME = 7
REVIEW_PERIOD = 7
SERVICE_LEVEL = 0.95

z = NormalDist().inv_cdf(SERVICE_LEVEL)
lead_time_demand = future.iloc[:LEAD_TIME].sum()
safety_stock = z * sigma * np.sqrt(LEAD_TIME)
reorder_point = lead_time_demand + safety_stock

on_hand = 640
on_order = 250
position = on_hand + on_order

order_up_to = future.iloc[:LEAD_TIME + REVIEW_PERIOD].sum() + z * sigma * np.sqrt(LEAD_TIME + REVIEW_PERIOD)
order_qty = max(order_up_to - position, 0)

print("\nREPLENISHMENT PLAN")
print(f"Service level {SERVICE_LEVEL:.0%} -> z = {z:.3f}")
print(f"Demand during lead time ({LEAD_TIME} days): {lead_time_demand:.0f}")
print(f"Safety stock:                       {safety_stock:.0f}")
print(f"Reorder point:                      {reorder_point:.0f}")
print(f"Inventory position (on hand + on order): {position}")
print(f"Days of cover: {position / future.iloc[:7].mean():.1f}")

if position <= reorder_point:
    print(f"-> ORDER NOW: about {order_qty:.0f} units (order-up-to level {order_up_to:.0f})")
else:
    print("-> No order needed yet")