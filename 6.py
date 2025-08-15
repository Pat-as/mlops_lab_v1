# train_model.py
import pickle
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def main():
    # 1) โหลดข้อมูล
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = iris.target_names.tolist()
    feature_names = iris.feature_names

    # 2) แบ่งเทรน/เทสต์
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) โมเดลง่ายๆ แต่แม่น: Standardize + RandomForest
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"Test accuracy: {acc:.4f}")

    # 4) เซฟเป็น .pkl รวมเมทาดาต้า
    bundle = {
        "model": model,
        "target_names": target_names,
        "feature_names": feature_names,
    }
    with open("iris_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("Saved model to iris_model.pkl")

if __name__ == "__main__":
    main()
