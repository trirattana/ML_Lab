# ตอนบนของไฟล์
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# โหลดโมเดลแบบยืดหยุ่น
def load_model(path="model/model.pkl"):
    m = joblib.load(path)
    # ถ้าเป็น dict ให้หาค่าใน dict ที่มี method predict
    if isinstance(m, dict):
        # คอร์ด: พยายามหา key ที่มี .predict()
        for k, v in m.items():
            if hasattr(v, "predict"):
                print(f"Loaded model: using dict['{k}'] as estimator")
                return v, m  # คืนทั้ง estimator และ dict เต็มเผื่อใช้ scaler/metadata
        # ถ้าไม่เจอ ให้คืน dict ทั้งหมด (จะทำให้ error ถ้าไม่มี predict)
        print("Loaded a dict but no .predict() found in values")
        return m, m
    else:
        # ปกติเป็น estimator ตรง ๆ
        print("Loaded estimator object:", type(m))
        return m, None

estimator, model_bundle = load_model("model/model.pkl")

# utility แปลง input เป็น numpy array shape (1, -1)
def parse_features_from_json(data, feature_order=None):
    # data expected: list/array of values or dict of named features
    if isinstance(data, dict):
        # ถ้าได้ dict ของชื่อ->value และมี feature_order ให้เรียงตาม order
        if feature_order:
            vals = [float(data.get(k, 0)) for k in feature_order]
        else:
            # ถ้าไม่มี order ให้ใช้ values() (ไม่แนะนำ แต่รองไว้)
            vals = [float(v) for v in data.values()]
    elif isinstance(data, (list, tuple)):
        vals = [float(x) for x in data]
    else:
        # ถ้าเป็น string ที่เป็น comma-separated
        vals = [float(x.strip()) for x in str(data).split(",")]
    X = np.array(vals, dtype=float).reshape(1, -1)
    return X

# ตัวอย่าง feature order ถ้าคุณต้องการบังคับให้แน่นอน (แก้ให้ตรงกับ UI ของคุณ)
FEATURE_ORDER = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]

@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        # ถ้า frontend ส่ง {features: [...] } หรือ ส่งเป็น object ของชื่อ feature
        if isinstance(payload, dict) and "features" in payload:
            data = payload["features"]
        else:
            data = payload

        X = parse_features_from_json(data, feature_order=FEATURE_ORDER)

        # หา estimator หาก estimator เป็น dict (กรณี load ไม่เจอ estimator ตรง ๆ)
        global estimator
        est = estimator
        if isinstance(est, dict):
            # พยายามหา object ที่มี predict
            found = None
            for v in est.values():
                if hasattr(v, "predict"):
                    found = v
                    break
            if found is None:
                return jsonify({"error": "No estimator with .predict found in loaded model bundle"}), 500
            est = found

        # predict แล้วแปลงเป็น float ปลอดภัยต่อ jsonify
        yhat = est.predict(X)
        # yhat อาจเป็น numpy array
        yhat_scalar = float(yhat[0]) if hasattr(yhat, "__len__") else float(yhat)
        return jsonify({"prediction": yhat_scalar}), 200

    except Exception as e:
        # log error ขึ้น server log
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ... ส่วนอื่นของ app (index route ฯลฯ)
