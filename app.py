# app.py
import pickle
import numpy as np
from flask import Flask, request, jsonify

# ---------- โหลดโมเดลตอนสตาร์ท ----------
with open("iris_model.pkl", "rb") as f:
    bundle = pickle.load(f)
model = bundle["model"]
target_names = bundle["target_names"]
feature_names = bundle["feature_names"]  # ใช้ตรวจความยาวอินพุต

app = Flask(__name__)

@app.get("/")
def health():
    return jsonify({
        "status": "ok",
        "message": "Iris Model API is running.",
        "expected_features": feature_names
    })

def _extract_features(payload: dict):
    """
    ดึงฟีเจอร์จาก JSON; รองรับ 2 รูปแบบ:
    1) ระบุเป็นคีย์: sepal_length, sepal_width, petal_length, petal_width
    2) ส่งเป็น list/array ภายใต้ key 'features' ความยาว 4
    """
    # แบบชื่อคีย์ชัดเจน
    keys = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    if all(k in payload for k in keys):
        return np.array([[float(payload[k]) for k in keys]], dtype=float)

    # แบบ array
    if "features" in payload and isinstance(payload["features"], (list, tuple)) and len(payload["features"]) == 4:
        return np.array([payload["features"]], dtype=float)

    return None

@app.post("/predict")
def predict():
    try:
        payload = request.get_json(force=True, silent=False) or {}
        x = _extract_features(payload)
        if x is None:
            return jsonify({
                "ok": False,
                "error": "Invalid input. Provide either keys "
                         "sepal_length, sepal_width, petal_length, petal_width "
                         "or 'features': [sl, sw, pl, pw].",
                "example": {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            }), 400

        pred_idx = int(model.predict(x)[0])
        probs = model.predict_proba(x)[0].tolist()

        result = {
            "ok": True,
            "prediction_index": pred_idx,
            "prediction_label": target_names[pred_idx],
            "probabilities": {name: float(p) for name, p in zip(target_names, probs)},
            "input": payload
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

if __name__ == "__main__":
    # รันในเครื่อง
    app.run(host="0.0.0.0", port=5000, debug=True)
