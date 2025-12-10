from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib, os
import numpy as np

# 1) Load data
data = fetch_california_housing(as_frame=False)
X, y = data.data, data.target

# 2) Train-test split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# 3) Create model
model = RandomForestRegressor(
    n_estimators=200,         # เพิ่มจำนวน trees ให้แม่นขึ้น
    max_depth=None,          # ปล่อยให้ tree โตเต็มที่
    min_samples_leaf=1,
    n_jobs=-1,               # ใช้ CPU ทุกคอร์
    random_state=42
)

# 4) Train
model.fit(Xtr, ytr)

# 5) Evaluate
pred = model.predict(Xte)
mse = mean_squared_error(yte, pred)
rmse = np.sqrt(mse)
r2 = r2_score(yte, pred)

print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# 6) Save model + metadata
os.makedirs("model", exist_ok=True)
joblib.dump(
    {
        "model": model,
        "metrics": {"mse": mse, "rmse": rmse, "r2": r2},
        "feature_names": data.feature_names
    },
    "model/model.pkl"
)

print("บันทึกโมเดลเรียบร้อยที่ model/model.pkl")
