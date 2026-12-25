from predict import *
from scipy.optimize import minimize
from scipy.special import expit
from survey import design
def verify():
    d=pd.read_csv(data/'analysis.csv')
    assert d.SEQN.is_unique and len(d)==4767
    assert np.array_equal(d.death_10y,(d.MORTSTAT==1)&(d.PERMTH_EXM<=120))
    assert (d.loc[d.MORTSTAT==0,'PERMTH_EXM']>=120).all()
    assert d.death_10y.sum()==669
    tr,te=split(d)
    assert not set(tr.SEQN)&set(te.SEQN)
    pred=pd.read_csv(tables/'predictions.csv')
    tab=pd.read_csv(tables/'Table3.csv').set_index('model')
    assert np.array_equal(te.SEQN,pred.SEQN)
    for key in tab.index:
        model=joblib.load(models/(key+'.joblib'))
        cols=features[:-1] if key.startswith('Base') else features
        p=model.predict_proba(te[cols])[:,1]
        assert np.allclose(p,pred[key])
        assert np.allclose(scores(te.death_10y,p),tab.loc[key,'ROC_AUC':].astype(float),equal_nan=True)
    # 用独立优化器核对加权回归点估计
    a=d.dropna(subset=features)
    X,names=design(a,['Smoking']+num+cat[:-1])
    y=a.death_10y.values
    w=a.WTMEC2YR.values/a.WTMEC2YR.mean()
    def objective(b):
        eta=X@b
        return w@(np.logaddexp(0,eta)-y*eta),X.T@(w*(expit(eta)-y))
    b=minimize(objective,np.zeros(X.shape[1]),jac=True,method='BFGS').x
    ref=pd.read_csv(tables/'adjusted_all.csv')
    assert np.allclose(np.exp(b[1:]),ref.loc[ref.model=='M3','OR'],rtol=1e-5)
    assert len(list(figs.glob('*.png')))>=12
    lines=['PASS cohort and endpoint','PASS train/test separation','PASS predictions and metrics for 5 saved pipelines','PASS M3 odds ratios vs BFGS','PASS figures']
    (root/'results/validation.txt').write_text('\n'.join(lines),encoding='utf8')
    print(*lines,sep='\n')
if __name__=='__main__': verify()
