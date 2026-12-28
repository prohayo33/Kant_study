import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


# 1. MLflow 연결 및 Experiment 설정
SEED = 42

mlflow.set_tracking_uri(
    "http://127.0.0.1:5000"
)

mlflow.set_experiment("iris_sklearn")


# 2. 데이터 준비
X, y = load_iris(return_X_y=True)

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=SEED,
    stratify=y_dev
)


# 3. 서로 다른 C 값으로 실험
results = []

for c in [0.1, 1.0]:

    with mlflow.start_run(
        run_name=f"logistic_C_{c}"
    ):

        # 4. 모델 구성
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c,
                max_iter=1000,
                random_state=SEED
            )
        )

        # 5. Parameter 기록
        mlflow.log_params({
				    "dataset": "iris",
				    "model": "LogisticRegression",
				    "preprocessing": "StandardScaler",
				    "C": c,
				    "max_iter": 1000,
				    "seed": SEED,
				    "train_size": len(X_train),
				    "validation_size": len(X_val),
				    "test_size": len(X_test),
				    "stratify": True
				})

        # 6. 모델 학습
        model.fit(X_train, y_train)

        # 7. Validation 평가
        pred = model.predict(X_val)

        accuracy = float(
            accuracy_score(y_val, pred)
        )

        f1 = float(
            f1_score(
                y_val,
                pred,
                average="macro"
            )
        )

        # 8. Metric 기록
        mlflow.log_metrics({
            "val_accuracy": accuracy,
            "val_f1_macro": f1
        })

        # 9. Artifact 기록
        mlflow.log_dict(
            classification_report(
                y_val,
                pred,
                output_dict=True
            ),
            "validation_report.json"
        )

        # 10. 학습된 모델 저장
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_train[:2]
        )

        results.append(
            (f1, info.model_uri)
        )

        print(
            f"C={c}, val_f1_macro={f1:.4f}"
        )


# 11. Validation F1 기준 모델 선택
best_f1, best_uri = max(
    results,
    key=lambda item: item[0]
)

# 12. 선택한 모델 등록
registered = mlflow.register_model(
    model_uri=best_uri,
    name="iris_classifier"
)

# 13. 등록된 모델 불러오기
model_uri = (
    f"models:/iris_classifier/{registered.version}"
)

loaded_model = mlflow.sklearn.load_model(
    model_uri
)

# 14. Test Dataset 최종 평가
test_pred = loaded_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_pred
)

test_f1 = f1_score(
    y_test,
    test_pred,
    average="macro"
)

print("선택 모델:", model_uri)
print(f"Validation Macro F1: {best_f1:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Macro F1: {test_f1:.4f}")
