"""1강은 python train.py --basic, 2강은 python train.py"""
import sys, json, joblib, hashlib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from contextlib import nullcontext

src=Path('data/online_shoppers_intention.csv')
df=pd.read_csv(src)
y=df.pop('Revenue').astype(int)
assert len(y)==12330 and y.sum()==1908
# 동일 세션 특성의 중복 행이 다른 세트로 넘어가지 않도록 그룹 분할
from sklearn.model_selection import GroupShuffleSplit
groups=pd.util.hash_pandas_object(df,index=False)
def split(ids,frac):
    i,j=next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=42).split(ids,groups=groups.loc[ids]))
    return ids[i],ids[j]
dev,test=split(df.index,.2)
train,val=split(dev,.25)
out=Path('outputs')
out.mkdir(exist_ok=True)
for name,ids in [('train',train),('valid',val),('test',test)]:
    df.loc[ids].assign(Revenue=y.loc[ids]).to_csv(out/(name+'.csv'),index_label='row_id')
tracking='--basic' not in sys.argv
if tracking:
    import mlflow
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    mlflow.set_experiment('01_shoppers')
def score(model,ids):
    truth=y.loc[ids]
    p=model.predict(df.loc[ids])
    return dict(accuracy=accuracy_score(truth,p),precision=precision_score(truth,p,zero_division=0),
        recall=recall_score(truth,p),f1=f1_score(truth,p),auc=roc_auc_score(truth,model.predict_proba(df.loc[ids])[:,1]),
        confusion=confusion_matrix(truth,p).tolist())
cat=['Month','VisitorType','OperatingSystems','Browser','Region','TrafficType']
configs=[('LR',LogisticRegression(max_iter=500)),('Tree',DecisionTreeClassifier(max_depth=5,random_state=42))]
for n,b in [(100,None),(200,None),(200,'balanced'),(200,'balanced')]:
    configs.append(('RF'+str(len(configs)+1),RandomForestClassifier(n_estimators=n,class_weight=b,random_state=42)))
rows=[]
best=-1
for name,clf in (configs if tracking else configs[:1]):
    cols=[c for c in df if name=='RF6' or c!='PageValues']
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),
                           ('num',StandardScaler(),[c for c in cols if c not in cat])])
    with mlflow.start_run(run_name=name) if tracking else nullcontext():
        model=make_pipeline(pre,clf).fit(df.loc[train],y.loc[train])
        m=score(model,val)
        cm=m.pop('confusion')
        rows.append(dict(name=name,**m))
        if tracking:
            mlflow.log_params(dict(**clf.get_params(),page_values='PageValues' in cols,split_seed=42))
            mlflow.set_tags({'dataset_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'model':name})
            mlflow.log_metrics(m)
            mlflow.log_dict({'matrix':cm,'order':[0,1]},'confusion.json')
        if m['f1']>best:
            best,winner,selected=m['f1'],model,name
pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
report=dict(selected=selected,valid_f1=best,test=score(winner,test),sizes=list(map(len,[train,val,test])))
print(report)
(out/'report.json').write_text(json.dumps(report,indent=2))
joblib.dump(winner,out/'model.joblib',compress=3)
assert (joblib.load(out/'model.joblib').predict(df.loc[test])==winner.predict(df.loc[test])).all()
if tracking:
    with mlflow.start_run(run_name='selected_'+selected):
        mlflow.log_artifact(str(out/'comparison.csv'))
        mlflow.log_artifact(str(out/'report.json'))
        mlflow.log_metrics({'test_'+k:v for k,v in report['test'].items() if k!='confusion'})
        mlflow.sklearn.log_model(winner,name='purchase',registered_model_name='Shoppers',
            pip_requirements=['scikit-learn==1.8.0','pandas==2.2.3','numpy==2.3.5','scipy==1.17.0','joblib==1.5.3'])
