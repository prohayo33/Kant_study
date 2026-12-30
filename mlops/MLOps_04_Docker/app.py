from fastapi import FastAPI,Request
from pydantic import BaseModel,ConfigDict,Field
import pandas as pd,joblib,time,uuid,json,os,hashlib
from pathlib import Path
from agent import Agent
app=FastAPI(title='MLOps Lab')
model=joblib.load('model.joblib')
version=hashlib.sha256(Path('model.joblib').read_bytes()).hexdigest()[:12]
bot=Agent()
@app.middleware('http')
async def log_request(request:Request,call_next):
    start=time.perf_counter()
    rid=uuid.uuid4().hex
    status=500
    try:
        response=await call_next(request)
        status=response.status_code
        response.headers['X-Request-ID']=rid
        return response
    finally:
        print(json.dumps(dict(request_id=rid,endpoint=request.url.path,status=status,
            model_version=version,latency_ms=round(1000*(time.perf_counter()-start),2))),flush=True)
class Payload(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False,str_strip_whitespace=True,strict=True)
class Visit(Payload):
    Administrative:int=Field(ge=0)
    Administrative_Duration:float=Field(ge=0)
    Informational:int=Field(ge=0)
    Informational_Duration:float=Field(ge=0)
    ProductRelated:int=Field(ge=0)
    ProductRelated_Duration:float=Field(ge=0)
    BounceRates:float=Field(ge=0,le=1)
    ExitRates:float=Field(ge=0,le=1)
    PageValues:float=Field(ge=0)
    SpecialDay:float=Field(ge=0,le=1)
    Month:str=Field(min_length=1,max_length=12)
    OperatingSystems:int=Field(ge=1)
    Browser:int=Field(ge=1)
    Region:int=Field(ge=1)
    TrafficType:int=Field(ge=1)
    VisitorType:str=Field(min_length=1,max_length=40)
    Weekend:bool
class Question(Payload):
    question:str=Field(min_length=1,max_length=500)
    top_k:int=Field(default=3,ge=1,le=5)
@app.get('/health')
def health():return dict(ok=True,model=version,docs=len(bot.docs))
@app.post('/predict')
def predict(x:Visit):
    p=float(model.predict_proba(pd.DataFrame([x.model_dump()]))[0,1])
    return dict(prediction=int(p>0.5),probability=p,model=version)
@app.post('/agent')
def answer(x:Question):
    return bot.ask(x.question,x.top_k,os.getenv('ENABLE_LLM')=='1')
