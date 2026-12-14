import re, json, warnings, joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
warnings.filterwarnings("ignore")
SEED = 42
OUT = "."

train_raw = pd.read_csv("data/iraq_dust_train.csv")
test_raw  = pd.read_csv("data/iraq_dust_test.csv")

# ---------- cleaning ----------
GOV_MAP = {"baghdad":"Baghdad","بغداد":"Baghdad","basra":"Basra","البصرة":"Basra",
           "anbar":"Anbar","الأنبار":"Anbar","nineveh":"Nineveh","نينوى":"Nineveh",
           "dhi qar":"Dhi Qar","dhi_qar":"Dhi Qar","ذي قار":"Dhi Qar"}
VALID = {"Temperature_C":(-10,60),"Humidity_Pct":(0,100),"Wind_Speed_kmh":(0,200),
         "Pressure_hPa":(900,1100),"NDVI_Index":(0,1),"PM10_ug_m3":(0,5000)}
NUM = list(VALID)

def clean_df(df, is_train):
    df = df.copy()
    df["Governorate"] = (df["Governorate"].astype(str).str.strip().str.lower()
                         .str.replace(r"\s+"," ",regex=True).map(GOV_MAP))
    assert df["Governorate"].notna().all(), "unmapped governorate"
    n_bad = {}
    for c,(lo,hi) in VALID.items():
        bad = df[c].notna() & ((df[c]<lo)|(df[c]>hi))
        n_bad[c] = int(bad.sum()); df.loc[bad,c] = np.nan
    if is_train: df = df.drop_duplicates().reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Month"] = df["Date"].dt.month
    return df, n_bad

report = {"train_rows_raw":len(train_raw),"train_dups":int(train_raw.duplicated().sum()),
          "train_nans_raw":int(train_raw[NUM].isna().sum().sum()),
          "gov_variants_raw":int(train_raw.Governorate.nunique())}
train, bad_tr = clean_df(train_raw, True)
test,  bad_te = clean_df(test_raw, False)
report.update(outliers_train=bad_tr, outliers_test=bad_te, train_rows_clean=len(train),
              train_nans_after=int(train[NUM].isna().sum().sum()), gov_clean=int(train.Governorate.nunique()),
              class_balance=train.Dust_Storm.value_counts().to_dict())
print(json.dumps(report, indent=1, default=str))

# ---------- feature engineering ----------
class FE(BaseEstimator, TransformerMixin):
    def __init__(self, use=True): self.use=use
    def fit(self,X,y=None): return self
    def transform(self,X):
        X = X.copy()
        if self.use:
            X["Wind_x_BareLand"] = X["Wind_Speed_kmh"]*(1-X["NDVI_Index"])
            X["Dryness"] = X["Temperature_C"]-X["Humidity_Pct"]
        return X

def make_pre(use_fe):
    nums = NUM + (["Wind_x_BareLand","Dryness"] if use_fe else [])
    ct = ColumnTransformer([
        ("num", Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]), nums),
        ("cat", Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
                          ("oh",OneHotEncoder(handle_unknown="ignore"))]), ["Governorate"])])
    return ct

FEATS = ["Governorate"]+NUM
X = train[FEATS]; y = train["Dust_Storm"]; Xte = test[FEATS]
models = {
 "LogReg": LogisticRegression(max_iter=2000, random_state=SEED),
 "KNN": KNeighborsClassifier(n_neighbors=15),
 "RandomForest": RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1),
 "GradBoost(HistGB)": HistGradientBoostingClassifier(random_state=SEED),
}
def pipe(m, use_fe): return Pipeline([("fe",FE(use_fe)),("pre",make_pre(use_fe)),("clf",m)])

Xtr,Xva,ytr,yva = train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
skf = StratifiedKFold(5,shuffle=True,random_state=SEED)
rows=[]
for name,m in models.items():
    for fe in (False,True):
        p = pipe(m,fe).fit(Xtr,ytr); pr=p.predict(Xva); pb=p.predict_proba(Xva)[:,1]
        cv = cross_validate(pipe(m,fe),X,y,cv=skf,scoring=["accuracy","f1"])
        rows.append(dict(Model=name,FeatEng=fe,Val_Acc=accuracy_score(yva,pr),Val_Prec=precision_score(yva,pr),
            Val_Rec=recall_score(yva,pr),Val_F1=f1_score(yva,pr),Val_AUC=roc_auc_score(yva,pb),
            CV_Acc=cv["test_accuracy"].mean(),CV_F1=cv["test_f1"].mean(),CV_F1_std=cv["test_f1"].std()))
res = pd.DataFrame(rows).round(4); print(res.to_string())
res.to_csv(f"{OUT}/model_comparison.csv",index=False)

# ---------- tuning ----------
space = {
 "RandomForest":{"clf__max_depth":[3,5,8,None],"clf__min_samples_leaf":[1,2,5,10],"clf__max_features":["sqrt",0.5,1.0]},
 "LogReg":{"clf__C":np.logspace(-2,2,20)},
 "GradBoost(HistGB)":{"clf__learning_rate":[.02,.05,.1],"clf__max_depth":[2,3,4],"clf__max_leaf_nodes":[4,8,15],"clf__l2_regularization":[0,1,5]},
}
best_fe = res.groupby("FeatEng").CV_F1.mean().idxmax()
print("FeatEng better on avg:", best_fe)
tuned={}
for name in ["LogReg","RandomForest","GradBoost(HistGB)"]:
    rs = RandomizedSearchCV(pipe(models[name],best_fe),space[name],n_iter=15,scoring="f1",cv=skf,random_state=SEED,n_jobs=-1)
    rs.fit(X,y); tuned[name]=rs; print(name, round(rs.best_score_,4), rs.best_params_)
best_name = max(tuned,key=lambda k:tuned[k].best_score_)
print("BEST:",best_name)

# ---------- final model ----------
from sklearn.inspection import permutation_importance
final = tuned[best_name].best_estimator_.fit(X,y)           # refit on ALL cleaned training data
# honest holdout estimate of the tuned model
hold = tuned[best_name].best_estimator_.__class__  # (same pipeline, refit on 80%)
from sklearn.base import clone
p80 = clone(tuned[best_name].best_estimator_).fit(Xtr,ytr); pv=p80.predict(Xva)
final_metrics = dict(model=best_name, holdout_acc=accuracy_score(yva,pv), holdout_f1=f1_score(yva,pv),
                     cv_f1=tuned[best_name].best_score_, confusion=confusion_matrix(yva,pv).tolist())
print(final_metrics)

# overfitting check & importance
print("train acc", accuracy_score(ytr,p80.predict(Xtr)))
pi = permutation_importance(p80,Xva,yva,scoring="f1",n_repeats=20,random_state=SEED)
imp = pd.Series(pi.importances_mean,index=FEATS).sort_values(ascending=False); print(imp.round(4))
# sensitivity: drop PM10
nopm = [c for c in FEATS if c!="PM10_ug_m3"]
def pipe2(m): 
    nums=[c for c in NUM if c!="PM10_ug_m3"]
    ct=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]),nums),
        ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),["Governorate"])])
    return Pipeline([("pre",ct),("clf",m)])
cv_nopm = cross_validate(pipe2(RandomForestClassifier(n_estimators=400,random_state=SEED,n_jobs=-1)),X[nopm],y,cv=skf,scoring=["accuracy","f1"])
print("No-PM10 RF CV F1", cv_nopm["test_f1"].mean(), "acc", cv_nopm["test_accuracy"].mean())
final_metrics["cv_f1_without_pm10"]=cv_nopm["test_f1"].mean()
final_metrics["importance"]=imp.round(4).to_dict()

# submission
pred = final.predict(Xte)
sub = pd.DataFrame({"Record_ID":test["Record_ID"],"Dust_Storm":pred.astype(int)})
sub.to_csv(f"{OUT}/submission_track1.csv",index=False)
chk = pd.read_csv(f"{OUT}/submission_track1.csv")
assert list(chk.columns)==["Record_ID","Dust_Storm"] and len(chk)==len(test_raw)
assert chk.Record_ID.tolist()==test_raw.Record_ID.tolist() and chk.Dust_Storm.isin([0,1]).all() and chk.notna().all().all()
print("submission OK", chk.shape, chk.Dust_Storm.value_counts().to_dict())
# portable model for the app: same preprocessing + tuned params, no custom classes
_p = {k.replace("clf__",""):v for k,v in tuned[best_name].best_params_.items()}
portable = Pipeline([("pre",make_pre(False)),("clf",clone(models[best_name]).set_params(**_p))]).fit(X,y)
assert (portable.predict(Xte)==pred).all()
joblib.dump(portable,f"{OUT}/dust_model.joblib")
json.dump({"report":report,"final":final_metrics},open(f"{OUT}/metrics.json","w"),indent=1,default=str)

# plots
fig,ax=plt.subplots(2,3,figsize=(14,7))
for a,c in zip(ax.ravel(),NUM):
    for k,col in ((0,"#4c9be8"),(1,"#e8884c")):
        a.hist(train.loc[train.Dust_Storm==k,c].dropna(),bins=25,alpha=.6,color=col,label=f"Dust={k}")
    a.set_title(c); a.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/eda_distributions.png",dpi=110); plt.close()
fig,a=plt.subplots(figsize=(5,4)); im=a.imshow(train[NUM+["Dust_Storm"]].corr(),cmap="coolwarm",vmin=-1,vmax=1)
a.set_xticks(range(7));a.set_yticks(range(7));a.set_xticklabels(NUM+["Dust_Storm"],rotation=70,ha="right");a.set_yticklabels(NUM+["Dust_Storm"])
plt.colorbar(im);plt.tight_layout();plt.savefig(f"{OUT}/eda_correlation.png",dpi=110);plt.close()
fig,a=plt.subplots(figsize=(6,3.5)); imp.sort_values().plot.barh(ax=a,color="#e8884c"); a.set_title("Permutation importance (F1 drop)")
plt.tight_layout();plt.savefig(f"{OUT}/feature_importance.png",dpi=110);plt.close()
print(train.groupby("Governorate").Dust_Storm.mean().round(2).to_dict())
