import json
from pathlib import Path
from time import perf_counter

import joblib
import sklearn

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# 1. 실험 조건 및 결과 저장 경로 설정
SEED = 42
MAX_ITER = 1000

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


# 2. 데이터 준비
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)


# 3. 전처리 및 모델 학습
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=MAX_ITER,
        random_state=SEED
    )
)

model.fit(X_train, y_train)


# 4. 모델 성능 평가
pred = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "f1_macro": float(
        f1_score(y_test, pred, average="macro")
    )
}

print("평가 결과:", metrics)


# 5. 학습된 모델 저장
model_path = ARTIFACT_DIR / "iris_model.joblib"

joblib.dump(model, model_path)


# 6. 실험 정보 기록
record = {
    "dataset": "sklearn.datasets.load_iris",
    "model": "LogisticRegression",
    "parameters": {
        "random_state": SEED,
        "max_iter": MAX_ITER,
        "test_size": 0.2
    },
    "metrics": metrics,
    "sklearn_version": sklearn.__version__,
    "model_path": str(model_path)
}

experiment_path = ARTIFACT_DIR / "experiment.json"

experiment_path.write_text(
    json.dumps(record, ensure_ascii=False, indent=2),
    encoding="utf-8"
)


# 7. 저장된 모델 불러오기
loaded_model = joblib.load(model_path)


# 8. 모델 추론 및 추론 시간 확인
start = perf_counter()

prediction = loaded_model.predict(X_test[:1])

elapsed_ms = (perf_counter() - start) * 1000

print("예측 클래스:", int(prediction[0]))
print("추론 시간(ms):", round(elapsed_ms, 3))

print("저장된 파일:", model_path, experiment_path)