import json,os,sys,time,httpx,statistics,math
from pathlib import Path
url=sys.argv[1].rstrip('/') if len(sys.argv)>1 else 'http://127.0.0.1:8000'
headers={}
if url.startswith('https://') and url.endswith('.run.app') and os.getenv('LAB_TOKEN'):
    headers['Authorization']='Bearer '+os.environ['LAB_TOKEN'].strip()
out=Path('outputs')
out.mkdir(exist_ok=True)
rows=[]
with httpx.Client(base_url=url,headers=headers,timeout=90,trust_env=url.startswith("https")) as client:
    health=client.get('/health')
    health.raise_for_status()
    print(health.json())
    for line in Path('data/requests.jsonl').read_text(encoding='utf-8').splitlines():
        c=json.loads(line)
        t=time.perf_counter()
        r=client.post(c['path'],json=c['body'])
        ms=(time.perf_counter()-t)*1000
        d=r.json()
        ok=r.status_code==c['status'] and bool(r.headers.get('x-request-id'))
        for key,v in c['expect'].items():
            ok &= math.isclose(d.get(key,-1),v,abs_tol=1e-8) if isinstance(v,float) else d.get(key)==v
        if c['kind'] in ('normal','edge') and c['path']=='/agent':
            ok &= bool(d.get('answer') and d.get('ids'))
        rows.append(dict(case=c['case'],kind=c['kind'],path=c['path'],expected=c['status'],actual=r.status_code,
            ok=ok,request_id=r.headers.get('x-request-id'),latency_ms=ms,response=d))
(out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
lat=sorted(r['latency_ms'] for r in rows)
report=dict(target=url,count=len(rows),passed=sum(r['ok'] for r in rows),http422=sum(r['actual']==422 for r in rows),
    mean_ms=statistics.mean(lat),p95_ms=lat[math.ceil(.95*len(lat))-1],failed=[r['case'] for r in rows if not r['ok']])
print(report)
(out/'report.json').write_text(json.dumps(report,indent=2))
sys.exit(int(bool(report['failed'])))
