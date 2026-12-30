import os,sys,time,json,collections
os.environ['LAB_TRACE']='1'
import mlflow,pandas as pd
from pathlib import Path
from agent import Agent,read
mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('02_klue')
out=Path('outputs')
out.mkdir(exist_ok=True)
llm='--llm' in sys.argv
if llm:
    assert os.getenv('OPENAI_API_KEY') and os.getenv('OPENAI_MODEL'), 'API 키와 모델 환경변수가 필요합니다.'
def f1(a,b):
    a,b=collections.Counter(a.split()),collections.Counter(b.split())
    return 2*sum((a&b).values())/max(1,a.total()+b.total())
def evaluate(agent,row,k):
    t=time.perf_counter()
    pred=agent.ask(row['question'],k,llm)
    ms=(time.perf_counter()-t)*1000
    ids=pred['ids']
    answer=pred['answer'].strip()
    gold=json.loads(row['answers_json'])
    rank=ids.index(row['document_id'])+1 if row['document_id'] in ids else 0
    return dict(**row,trace_id=mlflow.get_last_active_trace_id(),prediction=answer,ids='|'.join(ids),
        hit=int(rank>0),mrr=1/rank if rank else 0,exact=int(answer in gold),
        token_f1=max(f1(answer,g) for g in gold),contains=int(any(g in answer for g in gold)),ms=ms,
        tokens=pred['usage'].get('total_tokens'))
questions=read('evaluation')
assert len(questions)==100
configs=[(300,False,1),(300,False,3),(300,True,3),(500,True,3),(500,True,5)]
if llm or '--demo' in sys.argv:
    configs=[configs[1]]
    questions=questions[:3]
summary=[]
cache=None
for i,(size,dense,k) in enumerate(configs,1):
    if cache!=(size,dense):
        agent=Agent(size,dense)
        cache=(size,dense)
    name=('LLM' if llm else 'demo' if '--demo' in sys.argv else f'V{i}')
    with mlflow.start_run(run_name=name):
        mlflow.log_params(dict(size=size,overlap=60,method='LSA96' if dense else 'TFIDF',k=k,n=len(questions),generator=os.getenv('OPENAI_MODEL') if llm else 'sentence'))
        rows=pd.DataFrame([evaluate(agent,r,k) for r in questions])
        result=rows[['hit','mrr','exact','token_f1','contains','ms']].mean().to_dict()
        if i==1:
            tests=[]
            for group in ['tool_questions','failure_cases']:
                for r in read(group):
                    p=agent.ask(r['question'])
                    tests.append(dict(**r,actual=p['answer'],ok=p['answer']==r['expected'] and p['route']=='tool',trace_id=mlflow.get_last_active_trace_id()))
            pd.DataFrame(tests).to_csv(out/'tools.csv',index=False,encoding='utf-8-sig')
            mlflow.log_artifact(str(out/'tools.csv'))
            result.update(tool_ok=sum(t['ok'] for t in tests[:20])/20,handled=sum(t['ok'] for t in tests[20:])/10)
        mlflow.log_metrics(result)
        path=out/(name+'.csv')
        rows.to_csv(path,index=False,encoding='utf-8-sig')
        mlflow.log_artifact(str(path))
        summary.append(dict(name=name,**result))
        print(name,result,flush=True)
pd.DataFrame(summary).to_csv(out/(name+'_summary.csv' if len(configs)==1 else 'comparison.csv'),index=False)
