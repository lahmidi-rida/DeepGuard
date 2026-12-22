"""Chronological comparison with validation-only threshold selection."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from engine import History

ROOT = Path(__file__).resolve().parent
FEATURES = ["Log amount","Amount / prior mean","Prior count · 10m","Unseen device",
            "Seconds since prior (cap 600)","Secondary device"]


def sample(path):
    history = History()
    rows, features, labels = [], [], []
    with open(path,encoding="utf-8-sig",newline="") as f:
        reader = csv.reader(f)
        if next(reader,None)!=["time","account","amount","device","label"]:
            raise ValueError("Expected time,account,amount,device,label")
        for t,user,amount,device,label in reader:
            t,amount,device = int(t),float(amount),int(device)
            if t<0 or not user.strip() or device<0 or label not in ("0","1"):
                raise ValueError("Invalid transaction")
            features.append(history.extract(t,user,amount,device))
            labels.append(int(label))
            rows.append([t,user,amount])
    return np.array(features),np.array(labels),rows,FEATURES


def creditcard(path=None):
    """Accept a local ULB-format CSV or fetch OpenML 1597 on explicit request."""
    import pandas as pd
    if path:
        frame = pd.read_csv(path)
    else:
        from sklearn.datasets import fetch_openml
        frame = fetch_openml(data_id=1597,as_frame=True).frame
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    names = ["v"+str(i) for i in range(1,29)]+["amount"]
    frame = frame[["time",*names,"class"]].astype(float).sort_values("time",kind="stable")
    if (not np.isfinite(frame.to_numpy()).all() or not frame["class"].isin([0,1]).all()
            or (frame["amount"]<0).any()):
        raise ValueError("Invalid credit card data")
    rows = [[float(t),"—",float(a)] for t,a in zip(frame.time,frame.amount)]
    return frame[names].to_numpy(),frame["class"].to_numpy(dtype=int),rows,names


def models(extra=False):
    choices = {
        "Random forest":RandomForestClassifier(n_estimators=100,min_samples_leaf=4,random_state=8),
        "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=600)),
        "Gradient boosting":HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,
            l2_regularization=1,early_stopping=False,random_state=8),
        "Neural network":make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(24,12),
            max_iter=300,random_state=8))}
    if extra:
        from xgboost import XGBClassifier
        choices["XGBoost"] = XGBClassifier(n_estimators=120,max_depth=4,random_state=8,n_jobs=2)
    return choices


def split(y):
    a,b = int(len(y)*.6),int(len(y)*.8)
    if any(set(part)!={0,1} for part in (y[:a],y[a:b],y[b:])):
        raise ValueError("Both labels required in each chronological split")
    return a,b


def choose(y,scores):
    def cost(i):
        flags = scores >= i/100
        return int(8*np.sum((y==1)&~flags)+np.sum((y==0)&flags))
    best = min(range(1,100),key=cost)
    return best,cost(best)


def metrics(y,p,cut):
    tn,fp,fn,tp = map(int,confusion_matrix(y,p>=cut/100,labels=[0,1]).ravel())
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
                f1=2*tp/max(2*tp+fp+fn,1),cost=8*fn+fp,
                ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)))


def explain(model,background,x):
    """Exact interventional Shapley values for the finite reference sample."""
    d = len(x)
    if d>8:
        raise ValueError("Exact enumeration is limited to eight features")
    ids = np.arange(2**d)
    masks = (ids[:,None] & (1<<np.arange(d)))!=0
    mixed = np.where(masks[:,None,:],x,background)
    v = model.predict_proba(mixed.reshape(-1,d))[:,1].reshape(len(ids),-1).mean(axis=1)
    phi = []
    for j in range(d):
        before = ids[~masks[:,j]]
        weights = [1/(d*math.comb(d-1,int(s).bit_count())) for s in before]
        phi.append(float(np.dot(weights,v[before+(1<<j)]-v[before])))
    return dict(base=float(v[0]),effects=phi,features=x.tolist())


def evaluate(dataset,source,extra=False):
    X,y,rows,names = dataset
    a,b = split(y)
    background = X[np.random.default_rng(8).choice(a,min(32,a),replace=False)]
    result = dict(source=source,names=names,split=[a,b-a,len(y)-b],
                  rows=[[*r,int(label)] for r,label in zip(rows[b:],y[b:])],models=[])
    with threadpool_limits(limits=2):
        for title,model in models(extra).items():
            start = perf_counter()
            model.fit(X[:a],y[:a])
            elapsed = perf_counter()-start
            validation = model.predict_proba(X[a:b])[:,1]
            cut,loss = choose(y[a:b],validation)
            scores = model.predict_proba(X[b:])[:,1]
            effects = {}
            if len(names)<=8:
                for i in np.argsort(-scores,kind="stable")[:12]:
                    effects[str(i)] = explain(model,background,X[b+i])
            result["models"].append(dict(name=title,cut=cut,validationCost=loss,
                seconds=round(elapsed,4),scores=scores.tolist(),effects=effects,
                **metrics(y[b:],scores,cut)))
    result["default"] = min(range(len(result["models"])),key=lambda i:result["models"][i]["validationCost"])
    return result


def write_report(result,directory):
    directory.mkdir(exist_ok=True,parents=True)
    if result["source"] == "Synthetic sample":
        result = dict(result, shift=json.loads((ROOT/"shift.json").read_text()))
    template = (ROOT/"studio.html").read_text(encoding="utf8")
    data = json.dumps(result,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    report = template.replace("/*APP*/",(ROOT/"studio.js").read_text(encoding="utf8")).replace("/*DATA*/",data)
    (directory/"index.html").write_text(report,encoding="utf8")
    summary = {k:v for k,v in result.items() if k not in ("models","rows","shift")}
    summary["models"] = [{k:v for k,v in m.items() if k not in ("scores","effects")} for m in result["models"]]
    (directory/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf8")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--events",type=Path)
    group.add_argument("--creditcard",type=Path)
    group.add_argument("--openml",action="store_true")
    cli.add_argument("--xgboost",action="store_true")
    args = cli.parse_args()
    if args.openml or args.creditcard:
        dataset = creditcard(args.creditcard)
        source = "OpenML 1597" if args.openml else "Local ULB-format CSV"
    else:
        dataset = sample(args.events or ROOT/"sample.csv")
        source = "Local event CSV" if args.events else "Synthetic sample"
    directory = ROOT/("sample-report" if source=="Synthetic sample" else "private-report")
    write_report(evaluate(dataset,source,args.xgboost),directory)
    print(directory/"index.html")
