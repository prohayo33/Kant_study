"""선택 실습. duckdb==1.2.2 필요. 원본 validation에서 재생성."""
import duckdb,random,csv,json
rng=random.Random(42)
rows=duckdb.sql("select * from 'data/validation.parquet'").fetchall()
rng.shuffle(rows)
docs={}
qa=[]
for title,body,category,source,guid,imp,typ,q,a in rows:
    if imp or body in docs or not all(t and t in body for t in a['text']):continue
    did='D%04d'%(len(docs)+1)
    docs[body]=(did,title,body,source,category)
    if len(qa)<100:qa.append((guid,q,did,json.dumps(list(dict.fromkeys(a['text'])),ensure_ascii=False)))
    if len(docs)==500:break
assert len(docs)==500 and len(qa)==100
def save(name,header,rows):
    with open('data/'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
items=list(docs.values())
rng.shuffle(items)
save('documents','document_id title context source category',items)
save('questions','guid question',[r[:2] for r in qa])
save('evaluation','guid question document_id answers_json',qa)
save('tool_questions','question expected',[(f'{d}의 제목은?',t) for d,t,*_ in items[:20]])
save('failure_cases','question expected',[(f'D{9000+i}의 제목은?','NOT_FOUND') for i in range(10)])
