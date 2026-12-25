from download import root,raw,lmf,download
import pandas as pd
import numpy as np
tables=root/'results/tables'
figs=root/'results/figures'
models=root/'results/models'
data=root/'data/processed'
for folder in (tables,figs,models,data): folder.mkdir(parents=True,exist_ok=True)
def save(df,name):
    df.to_csv(tables/(name+'.csv'),index=False,encoding='utf-8-sig')
num=['Age','BMI','SBP','DBP','WBC']
cat=['Sex','Race','Education','Smoking']
features=num+cat
groups=['Never','Former','Current']
def keep_zero(z): return z.select_dtypes(include='number').columns
def prepare():
    download()
    fields={'DEMO':'RIDAGEYR RIAGENDR RIDRETH1 DMDEDUC2 RIDSTATR WTMEC2YR SDMVSTRA SDMVPSU',
            'SMQ':'SMQ020 SMQ040','BMX':'BMXBMI','BPX':' '.join(f'BPX{k}{j}' for k in ['SY','DI'] for j in range(1,5)),'CBC':'LBXWBCSI'}
    audit=[]
    for key in [*fields,'LMF']:
        if key=='LMF':
            # CDC 1-based columns 1–6, 15, 16, 43–45 and 46–48
            z=pd.read_fwf(raw/lmf,colspecs=[(0,6),(14,15),(15,16),(42,45),(45,48)],
                names=['SEQN','ELIGSTAT','MORTSTAT','PERMTH_INT','PERMTH_EXM'],na_values='.')
            keep=z.columns.tolist()
        else:
            z=pd.read_sas(raw/(key+'_D.xpt'))
            for c in keep_zero(z): z.loc[z[c].abs()<1e-30,c]=0
            keep=['SEQN']+fields[key].split()
        assert z.SEQN.is_unique and z.SEQN.notna().all()
        z.SEQN=z.SEQN.astype(int)
        if key=='DEMO': d=z[keep].copy()
        matched=d.SEQN.isin(z.SEQN).sum()
        audit.append([key,len(z),len(z.columns) if key!='LMF' else '5 selected',0,matched,matched/len(d),' '.join(keep)])
        if key!='DEMO': d=d.merge(z[keep],on='SEQN',how='left',validate='1:1')
    assert matched==len(d)==10348
    save(pd.DataFrame(audit,columns=['module','rows','fields','duplicates','matched','coverage','selected']),'read_log')
    d.to_csv(data/'merged.csv',index=False)
    save(pd.DataFrame({'field':d.columns,'dtype':d.dtypes.astype(str),'missing':d.isna().sum()}),'raw_qc')
    d['Smoking']=np.select([d.SMQ020.eq(2),d.SMQ020.eq(1)&d.SMQ040.eq(3),d.SMQ020.eq(1)&d.SMQ040.isin([1,2])],groups,default='Unknown')
    m,t=d.MORTSTAT,d.PERMTH_EXM
    valid=t.between(0,180)&m.isin([0,1])
    d['death_10y']=np.select([valid&m.eq(1)&t.le(120),valid&(t.ge(120)&m.eq(0)|t.gt(120)&m.eq(1))],[1,0],default=np.nan)
    flow=[['All',len(d),0]]
    mask=pd.Series(True,index=d.index)
    for label,ok in [('Age >=20',d.RIDAGEYR.ge(20)),('Eligible',d.ELIGSTAT.eq(1)),('Valid mortality status',m.isin([0,1])),('Valid MEC months',t.between(0,180)),('Known 10y outcome',d.death_10y.notna()),('Known smoking',d.Smoking.ne('Unknown')),('Positive MEC weight',d.WTMEC2YR.gt(0))]:
        mask &= ok
        flow.append([label,mask.sum(),flow[-1][1]-mask.sum()])
    print(flow)
    save(pd.DataFrame(flow,columns=['step','remaining','excluded']),'flow')
    d=d.loc[mask].copy()
    d.death_10y=d.death_10y.astype(int)
    d['Age']=d.RIDAGEYR
    d['Sex']=d.RIAGENDR.map({1:'Male',2:'Female'})
    d['Race']=d.RIDRETH1.map({1:'Mexican American',2:'Other Hispanic',3:'NH White',4:'NH Black',5:'Other or mixed'})
    d['Education']=d.DMDEDUC2.map({1:'Below HS',2:'Below HS',3:'HS or GED',4:'Above HS',5:'Above HS'})
    d['BMI']=d.BMXBMI
    d['WBC']=d.LBXWBCSI
    for field,prefix in [('SBP','BPXSY'),('DBP','BPXDI')]:
        readings=d.filter(regex='^'+prefix+'[1-4]$')
        d[field]=readings.mean(axis=1)
        d[field+'_n']=readings.count(axis=1)
    assert d.SBP.gt(d.DBP).where(d.SBP.notna()&d.DBP.notna(),True).all()
    save(d[num].describe(percentiles=[.01,.25,.5,.75,.99]).T.reset_index(),'range_check')
    qc=d[features+['death_10y']].isna().sum().rename('missing').rename_axis('field').reset_index()
    qc['percent']=100*qc.missing/len(d)
    print(qc,d[num].describe(),sep='\n')
    save(qc,'missing')
    summary=d.groupby('Smoking').death_10y.agg(['size','sum','mean']).loc[groups]
    summary['weighted_rate']=[np.average(g.death_10y,weights=g.WTMEC2YR) for g in [d[d.Smoking==s] for s in groups]]
    print(summary,d.death_10y.sum(),d.groupby('MORTSTAT').PERMTH_EXM.agg(['min','max','size']))
    save(summary.reset_index(),'groups')
    d.to_csv(data/'analysis.csv',index=False)
    return d
if __name__=='__main__': prepare()


