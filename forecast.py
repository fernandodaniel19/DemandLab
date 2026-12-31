"""One-day-ahead cafeteria demand with a chronological holdout."""
import csv
import sys
from datetime import date, timedelta
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


def load(path):
    with open(path, encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    dates = [date.fromisoformat(row["date"]) for row in rows]
    y = np.array([int(row["orders"]) for row in rows])
    if len(y) < 56 or min(y) < 0:
        raise ValueError("Provide 56+ daily non-negative counts")
    if any(b - a != timedelta(days=1) for a, b in zip(dates, dates[1:])):
        raise ValueError("Dates must be consecutive and ascending")
    return dates[0], y


def features(start, y, i):
    weekday = (start + timedelta(days=i)).weekday()
    return [i, *np.eye(7)[weekday], y[i-7], np.mean(y[i-7:i])]


def evaluate(start, y):
    x = np.array([features(start, y, i) for i in range(7, len(y)+1)])
    model = Ridge(alpha=1).fit(x[:-29], y[7:-28])
    predicted = model.predict(x[-29:-1]).clip(min=0)
    baseline = y[-35:-7]
    model.fit(x[:-1], y[7:])
    tomorrow = max(0, round(model.predict(x[-1:])[0]))
    return predicted, baseline, tomorrow


if __name__ == "__main__":
    start, y = load(sys.argv[1] if len(sys.argv) > 1 else "orders.csv")
    predicted, baseline, tomorrow = evaluate(start, y)
    for name, values in [("Ridge", predicted), ("Weekly", baseline)]:
        print(f"{name} MAE: {mean_absolute_error(y[-28:], values):.2f}")
    print(f"{start + timedelta(days=len(y))}: {tomorrow} orders")
    with open("holdout.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "actual", "ridge", "weekly"])
        for i, estimate in enumerate(predicted):
            day = start + timedelta(days=len(y)-28+i)
            writer.writerow([day, y[i-28], round(estimate, 2), baseline[i]])
