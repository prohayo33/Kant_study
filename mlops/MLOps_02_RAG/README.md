# MLOps 2장 · RAG

## 시작 전
각 ZIP을 별도 폴더에 풀고 README.md가 있는 위치에서 PowerShell을 엽니다. Python 3.12 64비트와 설치용 인터넷을 권장합니다. GPU와 유료 키는 기본 과정에 필요 없습니다. 아래 명령은 가상환경 활성화 없이 동작합니다.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

reference는 제작 시 Linux Python 3.12에서 얻은 로컬 실행 예시입니다. 직접 실행한 결과는 outputs에 생성됩니다. 같은 파일명은 재실행 시 갱신됩니다. SOURCES.txt에서 출처와 이용 조건을 확인하세요.

## 1강 · 추적 시작
```powershell
.\.venv\Scripts\python.exe evaluate.py --demo
```

02_klue의 Traces에서 ask → route → retrieve → extract 경로와 ask → route → lookup 경로를 비교하세요. D9000 등 없는 문서는 lookup에서 오류가 생기며 상위 단계가 NOT_FOUND로 처리합니다. 데모는 검색 3건, 제목 조회 20건, 예외 10건입니다. 질문 라우팅은 규칙 기반입니다.

## 2강 · 같은 100문항으로 비교
```powershell
.\.venv\Scripts\python.exe evaluate.py
```

data/train.parquet 17,554행과 validation.parquet 5,841행 중 검증 파일에서 중복 없는 문서 500개를 뽑았습니다. 전체 원본은 학습 실습 확장용입니다. questions.csv의 guid로 evaluation.csv의 정답 배열 및 document_id를 찾습니다. 검색 인덱스에는 documents.csv의 본문만 넣습니다. 100문항 모두 해당 문서에서 답변이 가능합니다. Tool 및 오류 질문은 별도로 만든 연습용입니다. 선택적으로 duckdb==1.2.2를 설치하고 python prepare.py로 CSV를 재생성할 수 있습니다.

V1·V2는 문자 2~3그램 TF-IDF 300자, K=1·3입니다. V3은 같은 300자에 LSA 96차원과 K=3을 사용합니다. V4·V5는 LSA 500자에 K=3·5입니다. 겹침은 60자이고 문서별 최고점 청크만 남깁니다. LSA는 로컬 통계 기반 임베딩입니다. 검색 인덱스 생성 시간은 ms에서 제외합니다.

outputs/comparison.csv에서 hit는 정답 문서 검색 비율, mrr은 역순위 평균입니다. exact는 정답 중 하나와 완전히 일치한 비율, token_f1은 공백 기준 최대 F1, contains는 정답 구절 포함률입니다. 추출 문장의 일부에 정답이 있어도 exact는 0일 수 있습니다. V2.csv에서 hit=1이고 contains=0인 행의 trace_id로 실패 원인을 확인하세요. reference의 ID는 제작 환경 기록입니다. 본인 UI에서는 outputs의 ID를 사용하세요.

## 선택 · 실제 LLM 호출
OPENAI_API_KEY와 OPENAI_MODEL 환경변수를 안전하게 설정한 뒤 아래 명령을 실행합니다. Chat Completions 호환 모델이 필요합니다. 질문과 검색 문서가 외부로 전송되고 최대 3회 과금될 수 있습니다. 기본 실행은 문장 추출이므로 LLM Span과 토큰 사용량은 이 옵션에서만 생성됩니다. 실제 외부 호출은 제작 테스트에서 제외했습니다.

```powershell
.\.venv\Scripts\python.exe evaluate.py --llm
```

## MLflow 화면
실습을 실행한 폴더에서 아래 명령으로 UI를 켜고 http://127.0.0.1:5000 에 접속합니다. 다른 장의 UI가 켜져 있으면 Ctrl+C로 종료하세요.

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

실행 기록은 장별 mlflow.db에 누적됩니다. mlruns 폴더도 함께 유지하세요. 실습 후 폴더를 옮기면 로컬 아티팩트 경로가 달라질 수 있습니다. Lab.ipynb는 선택 사항입니다. 필요하면 같은 환경에 jupyterlab을 설치하고 해당 커널을 선택하세요.
