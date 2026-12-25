from prepare import *
from scipy.special import expit
from scipy.stats import t,f
levels={'Smoking':groups,'Sex':['Female','Male'],'Race':['NH White','NH Black','Mexican American','Other Hispanic','Other or mixed'],'Education':['Above HS','HS or GED','Below HS'],'death_10y':[0,1]}
def design(d,cols):
    x={'Intercept':np.ones(len(d))}
    for k in cols:
        if k in num: x[k]=d[k].values
        else:
            for v in levels[k][1:]: x[f'{k}={v}']=(d[k]==v).astype(float).values
    return np.column_stack(list(x.values())),list(x)
def vcov(d,linear):
    # Taylor 线性化：先汇总每个 PSU 的影响函数，再在每个层内中心化
    psu=pd.DataFrame(linear,index=d.index).groupby([d.SDMVSTRA,d.SDMVPSU]).sum()
    assert len(psu)==30 and psu.groupby(level=0).size().eq(2).all()
    diff=psu.values[::2]-psu.values[1::2]
    return diff.T@diff
def logistic(d,cols,label):
    a=d.dropna(subset=cols)
    X,names=design(a,cols)
    w=a.WTMEC2YR.to_numpy()
    y=a.death_10y.to_numpy()
    beta=np.zeros(X.shape[1])
    for _ in range(80):
        p=expit(X@beta)
        info=(X.T*(w*p*(1-p)))@X
        delta=np.linalg.solve(info,X.T@(w*(y-p)))
        beta+=delta
        if abs(delta).max()<1e-10: break
    else: raise RuntimeError('IRLS did not converge')
    linear=(X*(w*(y-expit(X@beta)))[:,None])@np.linalg.inv(info)
    se=np.sqrt(vcov(a,linear).diagonal())
    h=t.ppf(.975,15)*se
    return [[label,len(y),y.sum(),names[i],*np.exp([beta[i],beta[i]-h[i],beta[i]+h[i]]),2*t.sf(abs(beta[i]/se[i]),15)] for i in range(1,len(names))]
def baseline(d):
    rows=[]
    for k in num+['Sex','Race','Education','death_10y']:
        a=d.dropna(subset=[k])
        z=a[[k]].values if k in num else design(a,[k])[0][:,1:]
        w=a.WTMEC2YR.values
        est=[]; infl=[]; cells=[]
        for group in groups:
            g=(a.Smoking==group).values
            wt=w*g/(w@g)
            mu=wt@z
            est.append(mu)
            infl.append(wt[:,None]*(z-mu))
            if k in num: cells.append([f'{mu[0]:.2f} ± {np.sqrt(wt@((z-mu)**2))[0]:.2f}'])
            else:
                cells.append([f'{((a[k]==v)&g).sum()} ({100*(wt@(a[k]==v).values):.2f}%)' for v in levels[k]])
        contrast=np.r_[est[1]-est[0],est[2]-est[0]]
        V=vcov(a,np.hstack([infl[1]-infl[0],infl[2]-infl[0]]))
        q=len(contrast)
        p=f.sf(contrast@np.linalg.solve(V,contrast)/q,q,15)
        for i,v in enumerate(['mean ± SD'] if k in num else levels[k]):
            rows.append([k,v,len(a),*[c[i] for c in cells],p if i==0 else np.nan])
    save(pd.DataFrame(rows,columns=['variable','level','valid_N',*groups,'P_global']),'Table1')
def survey(d):
    baseline(d)
    headers=['model','N','deaths','term','OR','low','high','P']
    save(pd.DataFrame(sum([logistic(d,[k],k) for k in features],[]),columns=headers),'univariate')
    rows=[]
    for i,cols in enumerate([['Smoking'],['Smoking','Age','Sex'],['Smoking']+num+cat[:-1]],1):
        rows.extend(logistic(d,cols,'M'+str(i)))
    tab=pd.DataFrame(rows,columns=headers)
    save(tab,'adjusted_all')
    main=tab[tab.term.str.startswith('Smoking')]
    print(main.to_string(index=False))
    save(main,'Table2')
if __name__=='__main__': survey(pd.read_csv(data/'analysis.csv'))
