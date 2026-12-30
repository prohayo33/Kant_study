# MLOps 3장 · FastAPI

## 시작 전
각 ZIP을 별도 폴더에 풀고 README.md가 있는 위치에서 PowerShell을 엽니다. Python 3.12 64비트와 설치용 인터넷을 권장합니다. GPU와 유료 키는 기본 과정에 필요 없습니다. 아래 명령은 가상환경 활성화 없이 동작합니다.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

reference는 제작 시 Linux Python 3.12에서 얻은 로컬 실행 예시입니다. 직접 실행한 결과는 outputs에 생성됩니다. 같은 파일명은 재실행 시 갱신됩니다. SOURCES.txt에서 출처와 이용 조건을 확인하세요.

## 공통 API 실습
1장의 RF6 모델과 2장의 V2 검색 설정 및 문서 500개가 들어 있습니다. 신뢰할 수 있는 joblib만 로드하세요. 기본 응답은 근거 문장 추출입니다. 포트 8000이 비어 있어야 합니다.

첫 번째 PowerShell에서 로컬 서버를 실행합니다.
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

두 번째 PowerShell에서 같은 폴더를 열어 아래 명령을 실행합니다.
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
.\.venv\Scripts\python.exe check.py http://127.0.0.1:8000
```

http://127.0.0.1:8000/docs 에서 POST /predict와 POST /agent를 확인하세요. data/requests.jsonl의 한 줄이 한 테스트입니다. path로 지정한 경로에 body만 전송합니다. status와 expect는 채점용입니다. 422는 잘못된 요청을 의도대로 거절한 경우 통과입니다. 예측은 클래스와 확률을 확인하고, Tool은 제목 일치, 일반 검색은 경로·응답·문서 ID 존재 여부를 검사합니다. 답변 의미 평가는 2장에서 수행합니다.

outputs/report.json에서 passed와 failed, outputs/results.jsonl에서 case와 request_id를 확인하세요. 서버 로그에서 같은 request_id를 찾습니다. 각 장의 reference는 로컬 HTTP 결과입니다. 컨테이너 및 GCP 실행 결과는 현장에서 별도로 확인해야 합니다.

## 3장 과제
구매 예측 30건, Agent 20건, 잘못된 요청 10건을 실행합니다. 입력에서 Revenue를 제외한 이유와 422 응답의 detail을 설명하고, 테스트 60건의 판정 결과를 제출하세요.
