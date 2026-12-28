# MLOps 1장 · MLflow

## 시작 전
각 ZIP을 별도 폴더에 풀고 README.md가 있는 위치에서 PowerShell을 엽니다. Python 3.12 64비트와 설치용 인터넷을 권장합니다. GPU와 유료 키는 기본 과정에 필요 없습니다. 아래 명령은 가상환경 활성화 없이 동작합니다.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

reference는 제작 시 Linux Python 3.12에서 얻은 로컬 실행 예시입니다. 직접 실행한 결과는 outputs에 생성됩니다. 같은 파일명은 재실행 시 갱신됩니다. SOURCES.txt에서 출처와 이용 조건을 확인하세요.

## 1강 · 구매 여부 예측
data/online_shoppers_intention.csv의 한 행은 한 세션입니다. Revenue가 정답이고 나머지 17개가 입력입니다. 아래 첫 명령은 로지스틱 회귀로 전처리부터 저장·재로딩까지 실행합니다. outputs의 세 CSV에서 row_id 중복을 확인하세요. 원본 행 번호는 0부터 시작합니다.

```powershell
.\.venv\Scripts\python.exe train.py --basic
```

## 2강 · 실험 비교와 등록
```powershell
.\.venv\Scripts\python.exe train.py
```

같은 입력 17개가 모두 일치하는 행을 그룹으로 묶고 seed 42로 분리합니다. 학습 7,394건, 검증 2,460건, 테스트 2,476건입니다. 전처리는 학습 세트에만 적합합니다. LR, 깊이 5인 Tree, RF3~6의 검증 F1을 비교하고 1개 모델에 대해서만 최종 테스트를 합니다. 1강의 테스트 결과를 튜닝에 쓰지 마세요.

01_shoppers에서 6개 실험과 최종 Run을 찾고 confusion.json의 행은 실제값, 열은 예측값으로 읽습니다. Models에서 Shoppers 버전을 확인합니다. outputs/model.joblib을 3장의 동일 파일명으로 복사할 수 있습니다. 기본 제공본은 RF6입니다. 모델이 달라지면 요청의 기대 확률도 달라질 수 있습니다.

RF3은 트리 100개, RF4는 200개, RF5는 클래스 가중치 추가, RF6은 PageValues까지 포함합니다. RF5와 RF6의 차이를 비교하세요. PageValues 확보 시점을 확인하지 않은 실시간 구매 예측에 RF6을 사용하면 누수 위험이 있습니다. 이 예제는 세션 단위 분류입니다.

## MLflow 화면
실습을 실행한 폴더에서 아래 명령으로 UI를 켜고 http://127.0.0.1:5000 에 접속합니다. 다른 장의 UI가 켜져 있으면 Ctrl+C로 종료하세요.

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

실행 기록은 장별 mlflow.db에 누적됩니다. mlruns 폴더도 함께 유지하세요. 실습 후 폴더를 옮기면 로컬 아티팩트 경로가 달라질 수 있습니다. Lab.ipynb는 선택 사항입니다. 필요하면 같은 환경에 jupyterlab을 설치하고 해당 커널을 선택하세요.
