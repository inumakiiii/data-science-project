"""Proposal-based experiment. All inputs/outputs are relative to the project root."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, importlib.metadata, json, os, platform, shutil, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED=42
WORKERS=4
REDUCED=['lead_time','no_of_adults','no_of_children','no_of_weekend_nights',
 'no_of_week_nights','repeated_guest','no_of_previous_cancellations',
 'no_of_previous_bookings_not_canceled','arrival_month']
CATEGORICAL=['type_of_meal_plan','room_type_reserved','market_segment_type',
             'arrival_month','arrival_weekday','season']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'figure.dpi':130,'savefig.bbox':'tight'})
COLORS=['#677685','#4C78A8','#D08B32','#17365D']

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jsave(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
def event(run,stage,**details):
    record={'at_utc':datetime.now(timezone.utc).isoformat(),'stage':stage,**details}
    with (run/'events.jsonl').open('a') as f:f.write(json.dumps(record,default=str)+'\n')
    print(stage,details,flush=True)

def begin(root):
    root=Path(root).resolve();run=root/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_full_seed42')
    run.mkdir(parents=True,exist_ok=False);(run/'figures').mkdir();(run/'models').mkdir();(run/'source_snapshot').mkdir()
    for p in [root/'src/project.py',root/'build_features.mjs',root/'protocol.md',root/'requirements.lock.txt']:
        if p.exists():shutil.copy2(p,run/'source_snapshot'/p.name)
    manifest={'run_id':run.name,'python':platform.python_version(),'executable':os.sys.executable,
      'platform':platform.platform(),'seed':SEED,'workers':WORKERS,'sources':json.loads((root/'data/source_manifest.json').read_text()),
      'code_sha256':sha(root/'src/project.py'),'protocol_sha256':sha(root/'protocol.md'),
      'feature_workbook_sha256':sha(root/'outputs/01_source_calculations.xlsx'),
      'environment_change':'Python 3.14.6 in local Anaconda base; proposal specified 3.11',
      'status':'running','started_utc':datetime.now(timezone.utc).isoformat()}
    jsave(run/'run_manifest.json',manifest);(root/'outputs/latest_run.txt').write_text(run.name)
    event(run,'RUN_STARTED',run_id=run.name)
    return run

def load_excel(root,run):
    """Read Excel cached formula results; independently reconcile before training."""
    import openpyxl
    root=Path(root);source=pd.read_csv(root/'data/raw/A.csv')
    wb=openpyxl.load_workbook(root/'outputs/01_source_calculations.xlsx',read_only=True,data_only=True)
    values=wb['Bookings_A'].values;headers=next(values);df=pd.DataFrame(values,columns=headers);wb.close()
    assert source.Booking_ID.tolist()==df.Booking_ID.tolist()
    for c in source.columns:
        assert source[c].astype(str).tolist()==df[c].astype(str).tolist(),f'Raw source changed: {c}'
    assert df.shape==(36275,26)
    assert np.array_equal(df.total_nights,source.no_of_weekend_nights+source.no_of_week_nights)
    assert np.array_equal(df.total_guests,source.no_of_adults+source.no_of_children)
    assert np.allclose(df.price_per_guest,source.avg_price_per_room/np.maximum(df.total_guests,1),rtol=1e-12)
    assert np.array_equal(df.is_family,(source.no_of_children>0).astype(int))
    dates=pd.to_datetime(dict(year=source.arrival_year,month=source.arrival_month,day=source.arrival_date),errors='coerce')
    assert np.array_equal(df.arrival_weekday,dates.dt.dayofweek.add(1).fillna(0).astype(int))
    assert np.array_equal(df.canceled_y,source.booking_status.eq('Canceled').astype(int))
    expected_season=source.arrival_month.map({12:'Dec-Feb',1:'Dec-Feb',2:'Dec-Feb',3:'Mar-May',4:'Mar-May',5:'Mar-May',6:'Jun-Aug',7:'Jun-Aug',8:'Jun-Aug',9:'Sep-Nov',10:'Sep-Nov',11:'Sep-Nov'})
    assert np.array_equal(df.season,expected_season)
    audit={'rows':len(df),'canceled':int(df.canceled_y.sum()),'not_canceled':int((df.canceled_y==0).sum()),
      'missing_raw_cells':int(source.isna().sum().sum()),'invalid_dates':int(dates.isna().sum()),
      'zero_nights':int((df.total_nights==0).sum()),'zero_price':int((df.avg_price_per_room==0).sum()),
      'excel_formula_validation':'all 36,275 rows x 7 formula columns reconciled independently',
      'source_workbook_sha256':sha(root/'outputs/01_source_calculations.xlsx')}
    xraw=source.drop(columns=['Booking_ID','booking_status'])
    groups=pd.util.hash_pandas_object(xraw,index=False).astype(str).to_numpy()
    audit.update({'unique_groups':int(len(np.unique(groups))),'rows_in_repeated_groups':int(xraw.duplicated(keep=False).sum()),
       'duplicate_excess_rows':int(xraw.duplicated().sum()),'legacy_10275_definition':int(source.drop(columns='Booking_ID').duplicated().sum())})
    jsave(run/'audit_A.json',audit)
    y=df.canceled_y.to_numpy(dtype=int)
    X=df.drop(columns=['Booking_ID','booking_status','canceled_y','arrival_date']).copy()
    for c in CATEGORICAL:
        if c in X:X[c]=X[c].astype(str)
    X['arrival_weekday']=X.arrival_weekday.replace('0','Unknown')
    membership=pd.DataFrame({'row_id':np.arange(len(df)),'Booking_ID':df.Booking_ID,'group_id':groups})
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    train,test=next(cv.split(X,y,groups));membership['split']='development';membership.loc[test,'split']='holdout'
    membership['cv_fold']=-1;inner=list(cv.split(X.iloc[train],y[train],groups[train]))
    for fold,(tr,va) in enumerate(inner):
        assert not set(groups[train][tr])&set(groups[train][va]);assert len(np.unique(y[train][va]))==2
        membership.loc[train[va],'cv_fold']=fold
    assert not set(groups[train])&set(groups[test])
    membership.to_csv(run/'split_membership.csv',index=False)
    pd.DataFrame([{'split':s,'n':int((membership.split==s).sum()),'canceled':int(y[membership.split==s].sum())} for s in ['development','holdout']]).to_csv(run/'sample_sizes.csv',index=False)
    df.to_csv(run/'A_excel_formula_values.csv',index=False)
    ctx={'root':root,'run':run,'raw':source,'df':df,'X':X,'y':y,'groups':groups,'train':train,'test':test,'cv':inner,'membership':membership}
    event(run,'EXCEL_RECONCILED_AND_SPLITS_FROZEN',**audit,development_n=len(train),holdout_n=len(test))
    return ctx

class Winsorizer(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):self.low_=np.quantile(X,.01,axis=0);self.high_=np.quantile(X,.99,axis=0);return self
    def transform(self,X):return np.clip(np.asarray(X),self.low_,self.high_)

def pipeline(kind,X,winsor=False):
    cat=[c for c in CATEGORICAL if c in X];num=[c for c in X if c not in cat]
    transforms=[]
    if winsor:
        clip=[c for c in ['avg_price_per_room','lead_time'] if c in num];num=[c for c in num if c not in clip]
        steps=[('impute',SimpleImputer(strategy='median')),('winsor',Winsorizer())]
        if kind=='Logistic':steps.append(('scale',StandardScaler()))
        transforms.append(('winsor',Pipeline(steps),clip))
    steps=[('impute',SimpleImputer(strategy='median'))]
    if kind=='Logistic':steps.append(('scale',StandardScaler()))
    transforms += [('num',Pipeline(steps),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)]
    models={'Dummy':DummyClassifier(strategy='most_frequent'),'Logistic':LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=SEED),
      'Tree':DecisionTreeClassifier(class_weight='balanced',random_state=SEED),
      'Forest':RandomForestClassifier(class_weight='balanced_subsample',n_jobs=1,random_state=SEED)}
    return Pipeline([('preprocess',ColumnTransformer(transforms,remainder='drop',verbose_feature_names_out=True)),('model',models[kind])])

def search_spec(kind):
    if kind=='Logistic':return {'model__C':[.01,.1,1,10]}
    if kind=='Tree':return {'model__max_depth':[3,5,7,10,None],'model__min_samples_leaf':[1,5,10,20],'model__min_samples_split':[2,10,20],'model__ccp_alpha':[0,.001,.01]}
    return {'model__n_estimators':[300,500,800],'model__max_depth':[10,20,None],'model__min_samples_leaf':[1,3,5,10],'model__max_features':['sqrt','log2',.5]}

def refit_index(result):
    f=np.asarray(result['mean_test_f1']);a=np.asarray(result['mean_test_roc_auc'])
    return int(np.lexsort((a,f))[-1])

def fit_search(kind,X,y,cv,run,prefix='main'):
    event(run,'SEARCH_START',experiment=prefix,model=kind)
    start=time.perf_counter();p=pipeline(kind,X)
    if kind=='Dummy':p.fit(X,y);return p,{'model':'Dummy','cv_f1':0.,'cv_f1_sd':0.,'cv_roc_auc':.5,'seconds':time.perf_counter()-start},{}
    args=dict(estimator=p,scoring={'f1':'f1','roc_auc':'roc_auc','AP':'average_precision','precision':'precision','recall':'recall'},
      cv=cv,refit=refit_index,n_jobs=WORKERS,pre_dispatch=WORKERS,error_score='raise',return_train_score=True)
    search=RandomizedSearchCV(param_distributions=search_spec(kind),n_iter=50,random_state=SEED,**args) if kind=='Forest' else GridSearchCV(param_grid=search_spec(kind),**args)
    with joblib.parallel_backend('loky',inner_max_num_threads=1):search.fit(X,y)
    res=pd.DataFrame(search.cv_results_);res.to_csv(run/f'{prefix}_{kind}_search_results.csv',index=False)
    i=search.best_index_;record={'model':kind,'cv_f1':res.loc[i,'mean_test_f1'],'cv_f1_sd':res.loc[i,'std_test_f1'],
       'cv_roc_auc':res.loc[i,'mean_test_roc_auc'],'cv_AP':res.loc[i,'mean_test_AP'],'seconds':time.perf_counter()-start,
       'candidates':len(res),'cv_note':'selected-candidate search CV at threshold .50, not unbiased nested CV'}
    event(run,'SEARCH_COMPLETE',experiment=prefix,**record)
    joblib.dump(search.best_estimator_,run/'models'/f'{prefix}_{kind}.joblib',compress=3)
    return search.best_estimator_,record,search.best_params_

def tune_oof(model,X,y,cv,run,kind,prefix):
    with joblib.parallel_backend('loky',inner_max_num_threads=1):
        p=cross_val_predict(clone(model),X,y,cv=cv,method='predict_proba',n_jobs=WORKERS,pre_dispatch=WORKERS)[:,1]
    rows=[{'threshold':float(t),'F1':f1_score(y,p>=t,zero_division=0),'precision':precision_score(y,p>=t,zero_division=0),'recall':recall_score(y,p>=t,zero_division=0)} for t in np.arange(1,100)/100]
    tab=pd.DataFrame(rows);tab.to_csv(run/f'{prefix}_{kind}_threshold_search.csv',index=False)
    best=max(rows,key=lambda r:(r['F1'],-abs(r['threshold']-.5),r['threshold']))['threshold']
    event(run,'THRESHOLD_FROZEN',experiment=prefix,model=kind,threshold=best)
    return p,best

def train_main(ctx):
    run=ctx['run'];ix=ctx['train'];X=ctx['X'].iloc[ix];y=ctx['y'][ix]
    pilot=pipeline('Forest',X).set_params(model__n_estimators=300)
    tr,va=ctx['cv'][0];start=time.perf_counter();pilot.fit(X.iloc[tr],y[tr]);seconds=time.perf_counter()-start
    jsave(run/'pilot_timing.json',{'forest_300_one_fold_seconds':seconds,'full_RF_cv_fits':250,'workers':WORKERS,'estimate_note':'mixed tree counts and parallel overhead change total runtime'})
    event(run,'PILOT_COMPLETE',forest_300_one_fold_seconds=seconds)
    models={};records=[];params={};thresholds={};oof=pd.DataFrame({'row_id':ix,'y_true':y})
    for kind in ['Dummy','Logistic','Tree','Forest']:
        model,record,param=fit_search(kind,X,y,ctx['cv'],run)
        models[kind]=model;records.append(record);params[kind]=param
        if kind=='Dummy':oof[kind]=model.predict_proba(X)[:,1];thresholds[kind]=.5
        else:oof[kind],thresholds[kind]=tune_oof(model,X,y,ctx['cv'],run,kind,'main')
    comp=pd.DataFrame(records);comp.to_csv(run/'cv_comparison.csv',index=False)
    selected=max([r for r in records if r['model']!='Dummy'],key=lambda r:(r['cv_f1'],r['cv_roc_auc']))['model']
    frozen={'selected_family':selected,'selected_before_holdout':True,'parameters':params,'thresholds':thresholds,
      'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'features':list(X.columns)}
    jsave(run/'main_frozen_protocol.json',frozen);oof.to_csv(run/'main_oof_predictions.csv',index=False)
    ctx.update(models=models,thresholds=thresholds,selected=selected,params=params)
    event(run,'ALL_MAIN_MODELS_FROZEN',selected=selected)
    return comp

def metric(y,p,t,model,experiment='main',weights=None):
    pred=p>=t;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1],sample_weight=weights).ravel()
    return {'experiment':experiment,'model':model,'threshold':float(t),'n':len(y),'positives':int(np.sum(y)),
      'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'precision':precision_score(y,pred,zero_division=0,sample_weight=weights),
      'recall':recall_score(y,pred,zero_division=0,sample_weight=weights),'F1':f1_score(y,pred,zero_division=0,sample_weight=weights),
      'accuracy':accuracy_score(y,pred,sample_weight=weights),'ROC_AUC':roc_auc_score(y,p,sample_weight=weights),
      'AP':average_precision_score(y,p,sample_weight=weights),'Brier':brier_score_loss(y,p,sample_weight=weights)}

def evaluate_main(ctx):
    ix=ctx['test'];y=ctx['y'][ix];X=ctx['X'].iloc[ix];run=ctx['run'];rows=[]
    pred=ctx['membership'].iloc[ix].copy();pred['y_true']=y
    for kind,model in ctx['models'].items():
        p=model.predict_proba(X)[:,1];pred[kind]=p
        for name,t in [('default',.5),('OOF_tuned',ctx['thresholds'][kind])]:
            r=metric(y,p,t,kind);r['operating_point']=name;rows.append(r)
    pred.to_csv(run/'main_holdout_predictions.csv',index=False);tab=pd.DataFrame(rows);tab.to_csv(run/'main_metrics_python_check.csv',index=False)
    ctx['holdout']=pred;ctx['metrics']=tab
    event(run,'MAIN_HOLDOUT_EVALUATED',n=len(ix),selected=ctx['selected'])
    return tab

def bootstrap(ctx):
    run=ctx['run'];pred=ctx['holdout'];y=pred.y_true.to_numpy();g=pd.factorize(pred.group_id)[0];ng=g.max()+1
    rng=np.random.default_rng(SEED);rows=[];valid=0
    for b in range(1000):
        counts=rng.multinomial(ng,np.repeat(1/ng,ng));w=counts[g]
        if len(np.unique(y[w>0]))<2:continue
        valid+=1
        for kind in ctx['models']:
            p=pred[kind].to_numpy();q=p>=ctx['thresholds'][kind]
            rows.append({'replicate':b,'model':kind,'F1':f1_score(y,q,sample_weight=w,zero_division=0),'ROC_AUC':roc_auc_score(y,p,sample_weight=w)})
    samples=pd.DataFrame(rows);samples.to_csv(run/'bootstrap_samples.csv',index=False)
    ci=[]
    for kind,group in samples.groupby('model'):
        for m in ['F1','ROC_AUC']:
            lo,hi=np.quantile(group[m],[.025,.975]);ci.append({'model':kind,'metric':m,'lower_95':lo,'upper_95':hi,'replicates':valid,'unit':'predictor group'})
    intervals=pd.DataFrame(ci);intervals.to_csv(run/'bootstrap_intervals.csv',index=False)
    wide=samples.pivot(index='replicate',columns='model',values='F1');diff=[]
    for other in ['Logistic','Tree','Forest']:
        if other!=ctx['selected']:
            d=wide[ctx['selected']]-wide[other];diff.append({'selected':ctx['selected'],'other':other,'metric':'F1','lower_95':np.quantile(d,.025),'upper_95':np.quantile(d,.975)})
    pd.DataFrame(diff).to_csv(run/'paired_F1_intervals.csv',index=False)
    event(run,'GROUP_BOOTSTRAP_COMPLETE',valid_replicates=valid)
    return intervals

def eda(ctx):
    run=ctx['run'];df=ctx['df'].iloc[ctx['train']].copy();rows=[]
    for column in ['arrival_month','market_segment_type','no_of_special_requests','repeated_guest','arrival_year']:
        for level,g in df.groupby(column,dropna=False):
            rows.append({'dimension':column,'level':str(level),'n':len(g),'canceled':int(g.canceled_y.sum()),'rate':g.canceled_y.mean(),'population':'development'})
    bins=pd.qcut(df.lead_time,10,duplicates='drop')
    for level,g in df.groupby(bins,observed=True):rows.append({'dimension':'lead_time_decile','level':str(level),'n':len(g),'canceled':int(g.canceled_y.sum()),'rate':g.canceled_y.mean(),'population':'development'})
    tab=pd.DataFrame(rows);tab.to_csv(run/'eda_counts_python_check.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,4.6))
    for ax,col,title in zip(axes,['arrival_month','market_segment_type'],['Cancellation by arrival month','Cancellation by market segment']):
        t=tab[tab.dimension==col].copy()
        if col=='arrival_month':t=t.assign(order=t.level.astype(int)).sort_values('order')
        ax.bar(t.level,t.rate*100,color=COLORS[1]);ax.set_ylabel('Cancellation rate (%)');ax.set_title(title);ax.set_ylim(0,max(t.rate*100)*1.25)
        if col!='arrival_month':ax.tick_params(axis='x',rotation=30)
        for i,(_,r) in enumerate(t.iterrows()):ax.text(i,r.rate*100+.5,f'n={int(r.n):,}',ha='center',fontsize=8)
    fig.suptitle(f'Development sample only, n={len(df):,}; unadjusted associations');fig.tight_layout();fig.savefig(run/'figures/01_eda.png');plt.close(fig)
    return tab

def interpretation(ctx):
    run=ctx['run'];ix=ctx['test'];X=ctx['X'].iloc[ix];y=ctx['y'][ix];rows=[]
    cached=run/'permutation_importance.csv'
    for kind in ([] if cached.exists() else ['Logistic','Tree','Forest']):
        start=time.perf_counter()
        with joblib.parallel_backend('loky',inner_max_num_threads=1):
            imp=permutation_importance(ctx['models'][kind],X,y,scoring='roc_auc',n_repeats=10,random_state=SEED,n_jobs=WORKERS)
        for c,mean,sd in zip(X.columns,imp.importances_mean,imp.importances_std):rows.append({'model':kind,'feature':c,'mean_AUC_decrease':mean,'repeat_sd':sd})
        event(run,'PERMUTATION_COMPLETE',model=kind,seconds=time.perf_counter()-start)
    table=pd.read_csv(cached) if cached.exists() else pd.DataFrame(rows).sort_values(['model','mean_AUC_decrease'],ascending=[True,False])
    table.to_csv(cached,index=False)
    selected=table[table.model==ctx['selected']].head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,6));ax.barh(selected.feature,selected.mean_AUC_decrease,xerr=selected.repeat_sd,color=COLORS[3]);ax.set_xlabel('Hold-out ROC-AUC decrease after permutation');ax.set_title(f'{ctx["selected"]}: permutation importance, 10 repeats');fig.tight_layout();fig.savefig(run/'figures/04_importance.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    pdp_X=X.copy()
    for column in ['lead_time','avg_price_per_room','no_of_special_requests']:pdp_X[column]=pdp_X[column].astype(float)
    PartialDependenceDisplay.from_estimator(ctx['models'][ctx['selected']],pdp_X,features=['lead_time','avg_price_per_room','no_of_special_requests'],ax=axes,method='brute',grid_resolution=20)
    fig.suptitle('Partial dependence: model associations, not causal effects');fig.tight_layout();fig.savefig(run/'figures/05_partial_dependence.png');plt.close(fig)
    names=ctx['models']['Logistic'].named_steps['preprocess'].get_feature_names_out();coef=ctx['models']['Logistic'].named_steps['model'].coef_[0]
    pd.DataFrame({'feature':names,'coefficient':coef,'odds_ratio':np.exp(np.clip(coef,-700,700)),'note':'L2 penalized; standardized numeric features; redundant derived features retained'}).to_csv(run/'logistic_coefficients.csv',index=False)
    return table

def sensitivities(ctx):
    run=ctx['run'];kind=ctx['selected'];ix=ctx['train'];it=ctx['test'];X=ctx['X'];y=ctx['y'];df=ctx['df'];rows=[]
    variants={'exclude_invalid_dates':df.arrival_weekday.ne(0).to_numpy(),'exclude_zero_nights':df.total_nights.ne(0).to_numpy(),
              'exclude_zero_price':df.avg_price_per_room.ne(0).to_numpy(),'winsor_1_99':np.ones(len(df),bool),
              'without_year':np.ones(len(df),bool),'conservative_features':np.ones(len(df),bool)}
    for name,eligible in variants.items():
        tr=ix[eligible[ix]];te=it[eligible[it]];cols=list(X.columns)
        if name=='without_year':cols.remove('arrival_year')
        if name=='conservative_features':cols=[c for c in cols if c not in ['avg_price_per_room','price_per_guest','required_car_parking_space','no_of_special_requests']]
        model=pipeline(kind,X[cols],winsor=name=='winsor_1_99').set_params(**ctx['params'][kind]);model.fit(X.iloc[tr][cols],y[tr])
        p=model.predict_proba(X.iloc[te][cols])[:,1];r=metric(y[te],p,ctx['thresholds'][kind],kind,name)
        base=ctx['models'][kind].predict_proba(X.iloc[te])[:,1];r['baseline_same_eligible_F1']=f1_score(y[te],base>=ctx['thresholds'][kind],zero_division=0);r['training_n']=len(tr)
        htr=set(pd.util.hash_pandas_object(X.iloc[tr][cols],index=False).astype(str));hte=pd.util.hash_pandas_object(X.iloc[te][cols],index=False).astype(str)
        r['holdout_rows_matching_training_projected_features']=int(hte.isin(htr).sum());r['note']='fixed original split/parameters/threshold; descriptive sensitivity, not selection'
        pd.DataFrame({'row_id':te,'y_true':y[te],'probability':p,'baseline_probability':base}).to_csv(run/f'sensitivity_{name}_predictions.csv',index=False)
        rows.append(r);event(run,'SENSITIVITY_COMPLETE',variant=name,n=len(te))
    out=pd.DataFrame(rows);out.to_csv(run/'sensitivity_metrics.csv',index=False);return out

def external(ctx):
    run=ctx['run'];X=ctx['X'][REDUCED];y=ctx['y'];groups=pd.util.hash_pandas_object(X,index=False).astype(str).to_numpy();cvobj=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    tr,te=next(cvobj.split(X,y,groups));cv=list(cvobj.split(X.iloc[tr],y[tr],groups[tr]));assert not set(groups[tr])&set(groups[te])
    for a,b in cv:assert not set(groups[tr][a])&set(groups[tr][b])
    membership=pd.DataFrame({'row_id':np.arange(len(X)),'Booking_ID':ctx['df'].Booking_ID,'group_id':groups,'split':'development'})
    membership.loc[te,'split']='holdout';membership['cv_fold']=-1
    for k,(_,v) in enumerate(cv):membership.loc[tr[v],'cv_fold']=k
    membership.to_csv(run/'reduced_split_membership.csv',index=False)
    model,record,params=fit_search(ctx['selected'],X.iloc[tr],y[tr],cv,run,'reduced')
    oof,t=tune_oof(model,X.iloc[tr],y[tr],cv,run,ctx['selected'],'reduced')
    pd.DataFrame({'row_id':tr,'y_true':y[tr],'probability':oof}).to_csv(run/'reduced_oof_predictions.csv',index=False)
    jsave(run/'external_frozen_protocol.json',{'features':REDUCED,'model':ctx['selected'],'parameters':params,'threshold':t,
      'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'note':'freeze before reading B predictions; retrospective transfer evaluation, not proven booking-creation deployment'})
    # No B labels or B performance have been used for model selection.
    raw=pd.read_csv(ctx['root']/'data/raw/B.csv');B=pd.DataFrame(index=raw.index)
    mapping={'lead_time':'lead_time','no_of_adults':'adults','no_of_weekend_nights':'stays_in_weekend_nights','no_of_week_nights':'stays_in_week_nights','repeated_guest':'is_repeated_guest','no_of_previous_cancellations':'previous_cancellations','no_of_previous_bookings_not_canceled':'previous_bookings_not_canceled'}
    for a,b in mapping.items():B[a]=raw[b]
    B['no_of_children']=raw.children+raw.babies
    months={m:i+1 for i,m in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'])}
    B['arrival_month']=raw.arrival_date_month.map(months).astype('Int64').astype(str);B=B[REDUCED];yb=raw.is_canceled.to_numpy(dtype=int)
    pa=model.predict_proba(X.iloc[te])[:,1];pb=model.predict_proba(B)[:,1]
    out=pd.DataFrame([metric(y[te],pa,t,ctx['selected'],'reduced_A_holdout'),metric(yb,pb,t,ctx['selected'],'external_B')])
    out.to_csv(run/'external_metrics_python_check.csv',index=False)
    pd.DataFrame({'row_id':te,'group_id':groups[te],'y_true':y[te],'probability':pa}).to_csv(run/'reduced_A_holdout_predictions.csv',index=False)
    pd.DataFrame({'row_id':np.arange(len(raw)),'hotel':raw.hotel,'y_true':yb,'probability':pb}).to_csv(run/'external_B_predictions.csv',index=False)
    strata=[]
    for hotel,inds in raw.groupby('hotel').groups.items():strata.append(metric(yb[inds],pb[inds],t,ctx['selected'],hotel))
    pd.DataFrame(strata).to_csv(run/'external_by_hotel.csv',index=False)
    jsave(run/'audit_B.json',{'n':len(raw),'columns':len(raw.columns),'positives':int(yb.sum()),'mapped_missing_cells':int(B.isna().sum().sum()),'children_missing':int(raw.children.isna().sum()),'nonpositive_adr':int((raw.adr<=0).sum()),'No_Show_labels':raw.loc[raw.reservation_status=='No-Show','is_canceled'].value_counts().to_dict(),'timing':'source paper snapshot relative to day before arrival; not booking-creation time','label_semantics':'B is_canceled includes No-Show; A label semantics may differ'})
    ctx['external_metrics']=out;ctx['external_threshold']=t
    event(run,'EXTERNAL_EVALUATED',n=len(raw),threshold=t)
    return out

def result_figures(ctx):
    run=ctx['run'];m=ctx['metrics'];m=m[m.operating_point=='OOF_tuned']
    fig,ax=plt.subplots(figsize=(9,4.7));x=np.arange(len(m));width=.24
    for i,col in enumerate(['F1','ROC_AUC','AP']):ax.bar(x+(i-1)*width,m[col],width,label=col,color=COLORS[i+1])
    ax.set_xticks(x,m.model);ax.set_ylim(0,1.08);ax.set_ylabel('Score');ax.set_title(f'Fixed hold-out results, n={len(ctx["test"]):,}');ax.legend(loc='upper left',ncol=3);fig.tight_layout();fig.savefig(run/'figures/02_model_comparison.png');plt.close(fig)
    kind=ctx['selected'];p=ctx['holdout'][kind].to_numpy();y=ctx['holdout'].y_true.to_numpy();cm=confusion_matrix(y,p>=ctx['thresholds'][kind],labels=[0,1])
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));axes[0].imshow(cm,cmap='Blues')
    for i in range(2):
      for j in range(2):axes[0].text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#17365D',fontsize=15)
    axes[0].set_xticks([0,1],['Not canceled','Canceled']);axes[0].set_yticks([0,1],['Not canceled','Canceled']);axes[0].set_xlabel('Predicted');axes[0].set_ylabel('Actual');axes[0].set_title(f'{kind}, threshold={ctx["thresholds"][kind]:.2f}')
    for k in ['Logistic','Tree','Forest']:
        obs,mean=calibration_curve(y,ctx['holdout'][k],n_bins=10,strategy='quantile');axes[1].plot(mean,obs,marker='o',label=k)
    axes[1].plot([0,1],[0,1],'--',color='#555555');axes[1].set_xlabel('Mean predicted cancellation probability');axes[1].set_ylabel('Observed cancellation rate');axes[1].set_title('Hold-out calibration');axes[1].legend();fig.tight_layout();fig.savefig(run/'figures/03_confusion_calibration.png');plt.close(fig)
    e=ctx['external_metrics'];fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(3)
    for i,(_,r) in enumerate(e.iterrows()):ax.bar(x+(i-.5)*.32,[r.F1,r.ROC_AUC,r.AP],.32,label=r.experiment,color=[COLORS[3],COLORS[2]][i])
    ax.set_xticks(x,['F1','ROC-AUC','AP']);ax.set_ylim(0,1.08);ax.set_title('Reduced model: internal and external evaluation');ax.legend();fig.tight_layout();fig.savefig(run/'figures/06_external.png');plt.close(fig)

def _lr_bootstrap(b,X,y,groups,model,names):
    unique=np.unique(groups);rng=np.random.default_rng(SEED+10000+b);sample=rng.choice(unique,len(unique),replace=True)
    # Preserve exactly the same group order, draws and within-group row order,
    # while avoiding an O(groups * rows) equality scan for every replicate.
    order=np.argsort(groups,kind='stable');sorted_groups=groups[order]
    boundaries=np.flatnonzero(sorted_groups[1:]!=sorted_groups[:-1])+1
    lookup=dict(zip(unique,np.split(order,boundaries)))
    ix=np.concatenate([lookup[g] for g in sample]);m=clone(model).fit(X.iloc[ix],y[ix])
    return pd.Series(m.named_steps['model'].coef_[0],index=m.named_steps['preprocess'].get_feature_names_out()).reindex(names).to_numpy()

def logistic_intervals(ctx):
    run=ctx['run'];ix=ctx['train'];X=ctx['X'].iloc[ix];y=ctx['y'][ix];groups=ctx['groups'][ix]
    m=ctx['models']['Logistic'];names=m.named_steps['preprocess'].get_feature_names_out()
    with joblib.parallel_backend('loky',inner_max_num_threads=1):
        draws=joblib.Parallel(n_jobs=WORKERS)(joblib.delayed(_lr_bootstrap)(b,X,y,groups,m,names) for b in range(200))
    frame=pd.DataFrame(draws,columns=names);frame.to_csv(run/'logistic_bootstrap_coefficients.csv',index=False)
    coef=m.named_steps['model'].coef_[0]
    out=pd.DataFrame({'feature':names,'coefficient':coef,'odds_ratio':np.exp(np.clip(coef,-700,700)),
      'OR_lower_95':np.exp(np.clip(np.nanquantile(draws,.025,axis=0),-700,700)),
      'OR_upper_95':np.exp(np.clip(np.nanquantile(draws,.975,axis=0),-700,700)),
      'available_replicates':frame.notna().sum().values,'method':'200 development-group bootstrap L2 refits; descriptive, not causal'})
    out.to_csv(run/'logistic_OR_intervals.csv',index=False);event(run,'LR_COEFFICIENT_INTERVALS_COMPLETE',replicates=200)
    return out

def _table(df):return json.loads(df.to_json(orient='split'))

def prepare_excel_results(ctx):
    run=ctx['run'];main=ctx['holdout'][['Booking_ID','row_id','group_id','y_true','Dummy','Logistic','Tree','Forest']].copy()
    red=pd.read_csv(run/'reduced_A_holdout_predictions.csv');ext=pd.read_csv(run/'external_B_predictions.csv')
    red['dataset']='reduced_A_holdout';red['hotel']='A (unknown hotel)';ext['dataset']='external_B'
    external_pred=pd.concat([red[['dataset','row_id','y_true','probability','hotel']],ext[['dataset','row_id','y_true','probability','hotel']]],ignore_index=True)
    groups=[];blocks=[];start=2
    for experiment,model,y,p in [('main',k,main.y_true.to_numpy(),main[k].to_numpy()) for k in ctx['models']]+[
        ('reduced_A_holdout',ctx['selected'],red.y_true.to_numpy(),red.probability.to_numpy()),('external_B',ctx['selected'],ext.y_true.to_numpy(),ext.probability.to_numpy())]:
        a=pd.DataFrame({'probability':p,'positive':y,'negative':1-y}).groupby('probability',sort=True)[['positive','negative']].sum().sort_index(ascending=False).reset_index()
        a.insert(0,'model',model);a.insert(0,'experiment',experiment);groups.append(a)
        blocks.append({'experiment':experiment,'model':model,'start':start,'end':start+len(a)-1});start+=len(a)
    score_groups=pd.concat(groups,ignore_index=True)
    specs=[]
    for k in ctx['models']:
        for point,t in [('default',.5),('OOF_tuned',ctx['thresholds'][k])]:specs.append({'experiment':'main','model':k,'point':point,'threshold':t})
    for exp in ['reduced_A_holdout','external_B']:specs.append({'experiment':exp,'model':ctx['selected'],'point':'frozen','threshold':ctx['external_threshold']})
    df=ctx['df'].iloc[ctx['train']]
    eda_raw=df[['Booking_ID','arrival_month','market_segment_type','no_of_special_requests','repeated_guest','arrival_year','canceled_y']]
    eda=pd.read_csv(run/'eda_counts_python_check.csv');eda=eda[eda.dimension!='lead_time_decile']
    boot=pd.read_csv(run/'bootstrap_samples.csv').sort_values(['model','replicate'])
    oof=pd.read_csv(run/'main_oof_predictions.csv')
    threshold_rows=[]
    for k in ['Logistic','Tree','Forest']:
        tab=pd.read_csv(run/f'main_{k}_threshold_search.csv')
        for t in tab.threshold:threshold_rows.append([k,float(t)])
    fold_rows=[]
    cv=pd.read_csv(run/'cv_comparison.csv')
    for k in ['Logistic','Tree','Forest']:
        s=pd.read_csv(run/f'main_{k}_search_results.csv');idx=np.lexsort((s.mean_test_roc_auc,s.mean_test_f1))[-1]
        for fold in range(5):fold_rows.append([k,fold,float(s.loc[idx,f'split{fold}_test_f1']),float(s.loc[idx,f'split{fold}_test_roc_auc'])])
    payload={'run_id':run.name,'main':_table(main),'external':_table(external_pred),'scores':_table(score_groups),
      'blocks':blocks,'metrics':specs,'bootstrap':_table(boot),'oof':_table(oof),'threshold_rows':threshold_rows,
      'eda_raw':_table(eda_raw),'eda':_table(eda),'cv_folds':fold_rows,
      'sensitivity':_table(pd.read_csv(run/'sensitivity_metrics.csv')),
      'cv_summary':_table(cv),'sources':json.loads((ctx['root']/'data/source_manifest.json').read_text()),
      'selected_family':ctx['selected'],'external_threshold':ctx['external_threshold'],
      'code_sha256':sha(ctx['root']/'src/project.py'),'protocol_sha256':sha(ctx['root']/'protocol.md')}
    jsave(run/'excel_inputs.json',payload);event(run,'EXCEL_RESULTS_INPUTS_READY',score_groups=len(score_groups),external_prediction_rows=len(external_pred))

def verify_excel_results(ctx):
    import openpyxl
    run=ctx['run'];path=run/'02_evaluation_calculations.xlsx';w=openpyxl.load_workbook(path,read_only=True,data_only=True)
    rows=list(w['Metrics'].values);df=pd.DataFrame(rows[1:],columns=rows[0]);expected=pd.concat([ctx['metrics'].rename(columns={'operating_point':'point'}),ctx['external_metrics'].assign(point='frozen')],ignore_index=True)
    checks=[]
    for _,r in df.iterrows():
        e=expected[(expected.experiment==r.experiment)&(expected.model==r.model)&(expected.point==r.point)].iloc[0]
        for key in ['n','positives','TN','FP','FN','TP','precision','recall','F1','accuracy','ROC_AUC','AP','Brier']:
            delta=abs(float(r[key])-float(e[key]));checks.append({'experiment':r.experiment,'model':r.model,'point':r.point,'metric':key,'excel':r[key],'python':e[key],'absolute_difference':delta})
    check=pd.DataFrame(checks);check.to_csv(run/'excel_metric_reconciliation.csv',index=False)
    assert check.absolute_difference.max()<1e-10,check.sort_values('absolute_difference').tail()
    interval_rows=list(w['Intervals'].values);ci=pd.DataFrame(interval_rows[1:],columns=interval_rows[0]);ref=pd.read_csv(run/'bootstrap_intervals.csv')
    for _,r in ci.iterrows():
        e=ref[(ref.model==r.model)&(ref.metric==r.metric)].iloc[0]
        assert abs(float(r.lower_95)-e.lower_95)<1e-10;assert abs(float(r.upper_95)-e.upper_95)<1e-10
    trows=list(w['Thresholds'].values);t=pd.DataFrame(trows[1:],columns=trows[0])
    for k in ['Logistic','Tree','Forest']:
        e=pd.read_csv(run/f'main_{k}_threshold_search.csv');actual=t[t.model==k]
        assert np.allclose(actual.F1,e.F1,atol=1e-10)
    for name in w.sheetnames:
        for row in w[name].iter_rows():
            for cell in row:
                assert cell.data_type!='e',f'Excel error: {name}!{cell.coordinate}: {cell.value}'
    w.close();event(run,'EXCEL_RESULTS_RECONCILED',comparisons=len(check),maximum_difference=check.absolute_difference.max())
    return check.groupby('metric').absolute_difference.max().to_frame()

def write_summary(ctx):
    run=ctx['run'];m=ctx['metrics'];selected=m[(m.model==ctx['selected'])&(m.operating_point=='OOF_tuned')].iloc[0];e=ctx['external_metrics'].set_index('experiment');a=json.loads((run/'audit_A.json').read_text())
    summary=f'''# 本次重跑结果

运行编号：{run.name}。执行环境：本机 Anaconda Python {platform.python_version()}。

- 主实验 development 为 {len(ctx['train']):,} 条，hold-out 为 {len(ctx['test']):,} 条；按不含目标的预测特征分组，跨集合组交集为零。
- 按 development CV 预先选定模型：**{ctx['selected']}**，OOF 阈值 **{selected.threshold:.2f}**。
- 固定 hold-out：F1 **{selected.F1:.4f}**，ROC-AUC **{selected.ROC_AUC:.4f}**，AP **{selected.AP:.4f}**，Precision **{selected.precision:.4f}**，Recall **{selected.recall:.4f}**。
- 混淆矩阵 TN={selected.TN:,}，FP={selected.FP:,}，FN={selected.FN:,}，TP={selected.TP:,}。
- 九字段 reduced 模型内部 ROC-AUC **{e.loc['reduced_A_holdout','ROC_AUC']:.4f}**，外部 B 为 **{e.loc['external_B','ROC_AUC']:.4f}**；外部 F1 **{e.loc['external_B','F1']:.4f}**，固定阈值 **{ctx['external_threshold']:.2f}**。
- Excel 派生字段逐行核验通过；评价工作簿的指标与 Python 独立复算相符。完整逐条预测和分组保存在运行目录。

## 完成范围

完成原 Proposal 的三模型完整搜索、五折分组 OOF 阈值、固定 hold-out、1,000 次分组 bootstrap、三模型 10 次 permutation importance、部分依赖、六项敏感性、九字段外部验证和 200 次 LR 系数 bootstrap。没有执行 nested CV，搜索 CV 均值不能称为无偏的整个选择流程估计。

## 解释边界

A 包含 {a['invalid_dates']} 条非法日期、{a['zero_nights']} 条零晚和 {a['zero_price']} 条零价，主分析均保留；星期未知被单独编码。共享预测特征记录为 {a['rows_in_repeated_groups']:,} 条。A 的币种、最初预订时点可用性未证实；B 是到店前时点的回顾性数据，儿童和 no-show 定义有差异。外部结果支持迁移压力测试，不能据此认证部署或收益效果。模型关联不表示因果。

## 材料使用

用本次保存的 metrics、Excel 公式结果与图更新 PPT 和报告。旧 PPT 的 .782/.931/.48 等不是本次结果，不能混用。若老师追问，可由 run_id 追到源哈希、协议、代码、划分、参数和逐条预测。
'''
    (run/'results_summary.md').write_text(summary)

def recover(root,run_name):
    """Resume verified completed stages after a plotting-only dtype failure."""
    root=Path(root).resolve();run=root/'outputs'/run_name;manifest=json.loads((run/'run_manifest.json').read_text())
    assert sha(root/'protocol.md')==manifest['protocol_sha256']
    assert sha(root/'outputs/01_source_calculations.xlsx')==manifest['feature_workbook_sha256']
    for source in manifest['sources']:
        assert sha(root/'data/raw'/f"{source['dataset']}.csv")==source['sha256']
    before=pd.read_csv(run/'split_membership.csv',dtype={'group_id':str})
    ctx=load_excel(root,run);after=pd.read_csv(run/'split_membership.csv',dtype={'group_id':str})
    pd.testing.assert_frame_equal(before,after)
    frozen=json.loads((run/'main_frozen_protocol.json').read_text())
    models={k:joblib.load(run/'models'/f'main_{k}.joblib') for k in ['Logistic','Tree','Forest']}
    models['Dummy']=pipeline('Dummy',ctx['X']).fit(ctx['X'].iloc[ctx['train']],ctx['y'][ctx['train']])
    models={k:models[k] for k in ['Dummy','Logistic','Tree','Forest']}
    ctx.update(models=models,thresholds=frozen['thresholds'],params=frozen['parameters'],selected=frozen['selected_family'],
      holdout=pd.read_csv(run/'main_holdout_predictions.csv',dtype={'group_id':str}),metrics=pd.read_csv(run/'main_metrics_python_check.csv'),recovered=True)
    new_sha=sha(root/'src/project.py');manifest['training_source_sha256']=manifest['code_sha256'];manifest['postprocessing_source_sha256']=new_sha
    manifest['recovery_note']='PDP integer dtype converted to float for plotting only; LR resampling lookup optimized preserving exact draws. Original models, folds, thresholds and predictions retained.'
    jsave(run/'run_manifest.json',manifest);shutil.copy2(root/'src/project.py',run/'source_snapshot/project_postprocessing_v2.py')
    event(run,'RESUMED_FROM_VERIFIED_MODEL_OUTPUTS',postprocessing_source_sha256=new_sha,note=manifest['recovery_note'])
    return ctx

def finish(ctx):
    run=ctx['run'];manifest=json.loads((run/'run_manifest.json').read_text());manifest['status']='model_and_analysis_stages_complete';manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
    jsave(run/'run_manifest.json',manifest)
    inventory=[{'path':str(p.relative_to(run)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(run.rglob('*')) if p.is_file() and p.name!='artifact_inventory.json']
    jsave(run/'artifact_inventory.json',inventory);event(run,'MODEL_STAGES_COMPLETE',files=len(inventory))
    return pd.DataFrame(inventory).head(8)
