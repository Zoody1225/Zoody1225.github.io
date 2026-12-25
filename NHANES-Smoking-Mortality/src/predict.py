from prepare import *
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix,auc,precision_recall_curve)
from sklearn.inspection import permutation_importance
import joblib
seed=42
def split(d):
    return train_test_split(d,test_size=.30,stratify=d.death_10y,random_state=seed)
def scores(y,p):
    a,b,c,e=confusion_matrix(y,p>=.5,labels=[0,1]).ravel()
    pr,rc,_=precision_recall_curve(y,p)
    return [roc_auc_score(y,p),average_precision_score(y,p),auc(rc,pr),brier_score_loss(y,p),(a+e)/len(y),e/(c+e),a/(a+b),e/(e+b) if e+b else np.nan,2*e/(2*e+b+c),a,b,c,e]
def predict(d):
    train,test=split(d)
    y=test.death_10y.to_numpy()
    output=test[['SEQN','death_10y']].copy()
    save(pd.DataFrame([[k,len(g),g.death_10y.sum(),g.death_10y.mean()] for k,g in [('Train',train),('Test',test)]],columns=['split','N','events','rate']),'split')
    cv=StratifiedKFold(5,shuffle=True,random_state=seed)
    rows=[]
    for name in ['Dummy','BaseLR','LR','BaseRF','RF']:
        cats=cat[:-1] if name.startswith('Base') else cat
        cols=num+cats
        prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
            ('categorical',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',drop='first',sparse_output=False)),cats)])
        if name=='Dummy': model,grid=DummyClassifier(strategy='prior'),{}
        elif name.endswith('LR'):
            model=LogisticRegression(max_iter=1500,random_state=seed)
            grid={'fit__C':[.01,.1,1,10],'fit__class_weight':[None,'balanced']}
        else:
            model=RandomForestClassifier(n_estimators=200,random_state=seed,n_jobs=2)
            grid={'fit__min_samples_leaf':[5,20],'fit__max_depth':[6,None],'fit__class_weight':[None,'balanced']}
        search=GridSearchCV(Pipeline([('prep',prep),('fit',model)]),grid,scoring={'roc':'roc_auc','brier':'neg_brier_score'},refit='roc',cv=cv,error_score='raise')
        search.fit(train[cols],train.death_10y)
        save(pd.DataFrame(search.cv_results_),'cv_'+name)
        best=search.best_estimator_
        print(name,search.best_params_,search.best_score_,flush=True)
        joblib.dump(best,models/(name+'.joblib'),compress=3)
        p=best.predict_proba(test[cols])[:,1]
        output[name]=p
        rows.append([name,search.best_score_,str(search.best_params_)]+scores(y,p))
        if name=='LR':
            save(pd.DataFrame({'term':best[0].get_feature_names_out(),'coef':best[1].coef_[0]}),'LR_coefficients')
        if name=='RF':
            imp=permutation_importance(best,test[cols],y,n_repeats=20,scoring='roc_auc',random_state=seed)
            save(pd.DataFrame({'feature':cols,'drop':imp.importances_mean,'sd':imp.importances_std}),'permutation')
    save(output,'predictions')
    tab=pd.DataFrame(rows,columns=['model','cv_auc','params','ROC_AUC','AP','PR_AUC','Brier','Accuracy','Sensitivity','Specificity','Precision','F1','TN','FP','FN','TP'])
    print(tab.to_string(index=False),flush=True)
    save(tab,'Table3')
    bootstrap(output)
def bootstrap(output):
    # 同一次重抽样用于所有模型，保留模型间配对关系
    rng=np.random.default_rng(seed)
    y=output.death_10y.to_numpy()
    ids=[np.flatnonzero(y==v) for v in (0,1)]
    arr=output.iloc[:,2:].to_numpy().T
    def measure(i):
        return np.array([[roc_auc_score(y[i],p[i]),average_precision_score(y[i],p[i]),brier_score_loss(y[i],p[i]),auc(*precision_recall_curve(y[i],p[i])[:2][::-1])] for p in arr])
    b=np.stack([measure(np.concatenate([rng.choice(k,len(k)) for k in ids])) for _ in range(1000)])
    est=measure(np.arange(len(y)))
    out=[]
    for name,i,j in [(x,i,None) for i,x in enumerate(output.columns[2:])]+[('LR-BaseLR',2,1),('RF-BaseRF',4,3),('LR-RF',2,4)]:
        diff=b[:,i] if j is None else b[:,i]-b[:,j]
        for k,m in enumerate(['ROC_AUC','AP','Brier','PR_AUC']):
            out.append([name,m,est[i,k] if j is None else est[i,k]-est[j,k],*np.quantile(diff[:,k],[.025,.975])])
    save(pd.DataFrame(out,columns=['comparison','metric','value','low','high']),'bootstrap')
if __name__=='__main__': predict(pd.read_csv(data/'analysis.csv'))
