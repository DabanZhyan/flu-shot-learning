"""Run the final five-fold comparison and generate two probabilities per test respondent."""


from pathlib import Path
from io import BytesIO
import re, hashlib, json, shutil, time
import numpy as np
import pandas as pd
import sklearn.base
import sklearn, catboost, lightgbm, xgboost
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'raw'
uploaded = {p.name:p.read_bytes() for p in DATA.glob('*.csv')}
inputs = {re.sub(r' [(][0-9]+[)](?=\.(csv|zip)$)', '', Path(k).name): v for k,v in uploaded.items()}
def read(name):
    if name not in inputs:
        raise ValueError('Missing file in data/raw/ - ' + name)
    return pd.read_csv(BytesIO(inputs[name]), index_col='respondent_id')

X = read('training_set_features.csv')
y = read('training_set_labels.csv')
test = read('test_set_features.csv')
template = read('submission_format.csv')
targets = ['h1n1_vaccine','seasonal_vaccine']
assert all(d.index.is_unique for d in [X,y,test,template])
assert X.shape == (26707,35) and X.index.equals(y.index)
assert X.columns.equals(test.columns) and y.isin([0,1]).all().all()
assert list(y) == list(template) == targets
assert len(template)==26708 and set(test.index)==set(template.index)
assert X.index.intersection(test.index).empty
test = test.loc[template.index]
versions = {m.__name__:m.__version__ for m in [np,pd,sklearn,catboost,lightgbm,xgboost]}
work = ROOT / 'output'
work.mkdir(exist_ok=True)
digest = hashlib.sha256(inputs['training_set_features.csv'] + inputs['training_set_labels.csv'] + inputs['test_set_features.csv'] + inputs['submission_format.csv'] + Path(__file__).read_bytes() + str(versions).encode()).hexdigest()[:12]
cache = work / ('flu_v1_' + digest)
cache.mkdir(exist_ok=True)
out = work / 'flu_validation'
out.mkdir(exist_ok=True)
(out/'versions.json').write_text(json.dumps(versions,indent=2))
print(versions, X.shape, test.shape)

def prepare(raw, engineered=False):
    data = raw.copy()
    text = list(raw.select_dtypes(exclude='number'))
    for c in text:
        data[c] = raw[c].astype('string').fillna('Missing').astype(str)
    for c in raw.select_dtypes(include='number'):
        data[c + '_missing'] = raw[c].isna().astype(int)

    if engineered:
        def pair(a, b):
            left = raw[a].astype('string').fillna('Missing')
            right = raw[b].astype('string').fillna('Missing')
            return (left + ' | ' + right).astype(str)

        data['doctor_pair'] = pair('doctor_recc_h1n1', 'doctor_recc_seasonal')
        for flu in ['h1n1', 'seas']:
            data[flu + '_risk_effectiveness'] = pair(
                f'opinion_{flu}_risk', f'opinion_{flu}_vacc_effective')
        data['risk_pair'] = pair('opinion_h1n1_risk', 'opinion_seas_risk')
        data['effectiveness_pair'] = pair('opinion_h1n1_vacc_effective', 'opinion_seas_vacc_effective')
        data['insurance_age'] = pair('health_insurance', 'age_group')
        behavior = raw.filter(regex='^behavioral_')
        data['behavior_yes'] = behavior.sum(axis=1, min_count=1)
        data['behavior_answered'] = behavior.count(axis=1)
        data['missing_count'] = raw.isna().sum(axis=1)
        data['household_size_proxy'] = 1 + raw['household_adults'] + raw['household_children']
    return data


groups = y.iloc[:,0].astype(str) + '_' + y.iloc[:,1].astype(str)
folds = list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,groups))
views = {'raw': (X,test), 'base': (prepare(X),prepare(test)),
         'plus': (prepare(X,True),prepare(test,True))}
for train_view, test_view in views.values():
    assert train_view.columns.equals(test_view.columns)
assert views['plus'][0].shape[1] == 68

def auc_folds(p):
    return np.array([roc_auc_score(y.iloc[v],p[v],average=None) for _,v in folds])

def validate(p, n):
    assert p.shape == (n,2) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p

oof = {}
from threadpoolctl import threadpool_limits
threads = 4
def fit_predict(key, train, valid=None):
    view = 'raw' if key in ['RF','LR'] else 'base' if key=='T5' else 'plus'
    data, unseen = views[view]
    a = data.iloc[train]
    b = unseen if valid is None else data.iloc[valid]
    labels = y.iloc[train]
    cats = list(a.select_dtypes(exclude='number'))
    nums = list(a.select_dtypes(include='number'))
    if key=='T5' or key.startswith('Plus'):
        seed = 42 if key=='T5' else int(key[4:])
        model = CatBoostClassifier(iterations=700,depth=6,learning_rate=.05,l2_leaf_reg=10,
            loss_function='Logloss',eval_metric='AUC',random_seed=seed,
            verbose=False,allow_writing_files=False,thread_count=threads,cat_features=cats)
    else:
        text = make_pipeline(SimpleImputer(strategy='constant',fill_value='Missing'),
                             OneHotEncoder(handle_unknown='ignore',sparse_output=False))
        numeric = 'passthrough'
        if key=='LR':
            numeric = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
            model = LogisticRegression(max_iter=2000)
        elif key=='RF':
            numeric = make_pipeline(StandardScaler(),KNNImputer(n_neighbors=5,add_indicator=True))
            model = RandomForestClassifier(n_estimators=200,min_samples_leaf=5,random_state=42,n_jobs=threads)
        elif key=='LightGBM':
            model = LGBMClassifier(n_estimators=400,learning_rate=.035,num_leaves=20,
                    min_child_samples=60,reg_lambda=8,colsample_bytree=.85,
                    random_state=42,n_jobs=threads,verbosity=-1)
        elif key=='XGBoost':
            model = XGBClassifier(n_estimators=450,learning_rate=.035,max_depth=4,
                    min_child_weight=8,subsample=.85,colsample_bytree=.85,reg_lambda=8,
                    tree_method='hist',eval_metric='logloss',random_state=42,n_jobs=threads)
        else:
            raise ValueError(key)
        prep = ColumnTransformer([('numbers',numeric,nums),('text',text,cats)])
        with sklearn.config_context(working_memory=256), threadpool_limits(limits=2,user_api='blas'):
            a, b = prep.fit_transform(a), prep.transform(b)
        if key=='LightGBM':
            a,b = pd.DataFrame(a),pd.DataFrame(b)
    result=[]
    for target in targets:
        import copy
        fitted = copy.deepcopy(model).fit(a, labels[target].to_numpy())
        result.append(fitted.predict_proba(b)[:,1])
    return validate(np.column_stack(result),len(b))

def cached(key, tag, train, valid=None):
    path = cache / f'{key}_{tag}.npy'
    if not path.exists():
        start=time.time()
        p=fit_predict(key,train,valid)
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,p)
        tmp.replace(path)
        print(key,tag,round(time.time()-start,1),'sec',flush=True)
    return validate(np.load(path),len(test) if valid is None else len(valid))

for key in ['T5','Plus42','LR','RF','LightGBM','XGBoost','Plus123','Plus2026']:
    if key in oof:
        continue
    p=np.full(y.shape,np.nan)
    for i,(train,valid) in enumerate(folds,1):
        p[valid]=cached(key,i,train,valid)
    oof[key]=validate(p,len(y))
    print(key,'mean AUC',auc_folds(p).mean().round(6),flush=True)

seeds = {'Plus42':1/3,'Plus123':1/3,'Plus2026':1/3}
def seed_mix(weight, **other):
    return {**{k:v*weight for k,v in seeds.items()},**other}
recipes = {key:{key:1.0} for key in oof}
recipes.update({
    'E4':{'T5':.8,'RF':.1,'LR':.1},
    'E4+':{'Plus42':.8,'RF':.1,'LR':.1},
    'SeedMean':seeds,
    'SeedE4':seed_mix(.8,RF=.1,LR=.1),
    'Seed+LGB':seed_mix(.8,LightGBM=.2),
    'Seed+XGB':seed_mix(.8,XGBoost=.2),
    'ThreeBoost':seed_mix(.7,LightGBM=.15,XGBoost=.15),
    'FiveModels':seed_mix(.6,LightGBM=.15,XGBoost=.15,RF=.05,LR=.05),
    'OriginalMix':{'T5':.7,'LightGBM':.15,'XGBoost':.15}
})
def blend(data, recipe):
    assert np.isclose(sum(recipe.values()),1)
    return sum(w*data[k] for k,w in recipe.items())
scores={name:auc_folds(blend(oof,w)) for name,w in recipes.items()}
chosen=[max(recipes,key=lambda name:scores[name][:,j].mean()) for j in range(2)]
def combine(data):
    return np.column_stack([blend(data,recipes[name])[:,j] for j,name in enumerate(chosen)])
picked=combine(oof)
scores['Target-specific']=auc_folds(picked)
rows=[]
for name, values in scores.items():
    for i,(h,s) in enumerate(values,1):
        rows.append([name,i,h,s,(h+s)/2])
results=pd.DataFrame(rows,columns=['Recipe','Fold','H1N1','Seasonal','Mean_AUC'])
summary=results.groupby('Recipe').agg(H1N1=('H1N1','mean'),Seasonal=('Seasonal','mean'),
    Mean_AUC=('Mean_AUC','mean'),SD=('Mean_AUC','std')).sort_values('Mean_AUC',ascending=False)
summary['vs_E4']=summary.Mean_AUC-summary.loc['E4','Mean_AUC']
print(summary.round(6).to_string())
weights=pd.DataFrame([recipes[k] for k in chosen],index=targets).fillna(0)
print('Selected recipes:', dict(zip(targets,chosen)))
print(weights.round(4).to_string())
print('Gains vs E4 by fold:',(scores['Target-specific']-scores['E4']).mean(axis=1).round(6))
metrics=[]
for name,p in [('E4',blend(oof,recipes['E4'])),('Target-specific',picked)]:
    for j,target in enumerate(targets):
        actual=y[target]
        label=p[:,j]>=.5
        metrics.append([name,target,accuracy_score(actual,label),precision_score(actual,label,zero_division=0),
                        recall_score(actual,label,zero_division=0),f1_score(actual,label,zero_division=0)])
report=pd.DataFrame(metrics,columns=['Model','Target','Accuracy','Precision','Recall','F1'])
print(report.round(5).to_string(index=False))
report.to_csv(out/'classification.csv',index=False)
summary.to_csv(out/'summary.csv')
results.to_csv(out/'folds.csv',index=False)
weights.to_csv(out/'selected_weights.csv')
pd.DataFrame(recipes).T.fillna(0).to_csv(out/'recipes.csv')
for name,p in dict(oof,selected=picked).items():
    pd.DataFrame(p,index=y.index,columns=targets).to_csv(out/f'{name}_oof.csv')
archive=shutil.make_archive(str(out),'zip',out)
print('Validation archive:',archive)

needed=set().union(*(recipes[k] for k in chosen))
final={key:cached(key,'full',np.arange(len(X))) for key in sorted(needed)}
values=validate(combine(final),len(template))
submission=pd.DataFrame(values,index=template.index,columns=targets)
path=work/'flu_shot_target_blend.csv'
submission.to_csv(path,index_label='respondent_id')
check=pd.read_csv(path,index_col='respondent_id')
assert check.index.equals(template.index) and check.columns.equals(template.columns)
assert check.shape==(26708,2) and (check.nunique()>1).all()
assert np.allclose(check.to_numpy(),values)
print('Submission verified:',path)
print(check.head())
