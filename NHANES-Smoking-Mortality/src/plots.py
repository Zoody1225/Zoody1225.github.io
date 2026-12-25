from predict import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve
import shap
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a9bccc','text.color':'#142f48','axes.labelcolor':'#142f48','font.size':11})
blue,green,orange='#224e80','#00837a','#c25a26'
def read(k): return pd.read_csv(tables/(k+'.csv'))
def finish(k):
    plt.savefig(figs/(k+'.png'),dpi=200,bbox_inches='tight',pad_inches=.2)
    plt.close('all')
def flow(labels,k):
    fig,ax=plt.subplots(figsize=(9,.78*len(labels)))
    ax.set(xlim=(0,1),ylim=(0,len(labels)))
    ax.axis('off')
    for i,(left,right) in enumerate(labels):
        y=len(labels)-i-.5
        ax.text(.3,y,left,color='white',ha='center',va='center',bbox=dict(boxstyle='round,pad=.55',fc=green if i==len(labels)-1 else blue,ec='none'))
        ax.text(.58,y,right,va='center')
        if i: ax.annotate('',(.3,y+.31),(.3,y+.7),arrowprops=dict(arrowstyle='->',color=green))
    finish(k)
def early_plots(d):
    stages=read('flow')
    checks=[(0,'调查总人数','合并问卷、体检和死亡随访资料'),
            (1,'年龄 ≥ 20 岁','年龄不足 20 岁'),
            (2,'可核实死亡情况','身份信息不足，无法核对死亡登记'),
            (4,'有体检随访记录','仅接受访谈，未参加体检'),
            (6,'最终纳入分析','无法确定吸烟状态')]
    assert stages.iloc[[3,5,7]].excluded.sum()==0
    flow([(f'{label}   {stages.iloc[i].remaining:,} 人',reason if not i else f'排除 {stages.iloc[i].excluded} 人：{reason}') for i,label,reason in checks],'01_cohort')
    q=read('missing').sort_values('percent')
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar_label(ax.barh(q.field.map(dict(Age='年龄',BMI='体质指数',SBP='收缩压',DBP='舒张压',WBC='白细胞计数',Education='教育水平',Smoking='吸烟状态',Race='种族或民族',Sex='性别',death_10y='10 年全因死亡')),q.percent,color=green),fmt='%.2f%%',padding=5)
    ax.set(xlabel='缺失比例（%）',xlim=(0,6.6))
    finish('02_missing')
    fig,axes=plt.subplots(2,5,figsize=(13,5),layout='constrained')
    for j,(k,lab) in enumerate(zip(num,['年龄（岁）','BMI（kg/m²）','收缩压（mmHg）','舒张压（mmHg）','白细胞（10^9/L）'])):
        ax,bx=axes[:,j]
        ax.hist(d[k].dropna(),bins=25,color=blue,edgecolor='white',linewidth=.45)
        ax.set_title(lab,fontsize=11)
        boxes=bx.boxplot([d.loc[d.death_10y==v,k].dropna() for v in [0,1]],tick_labels=['存活','死亡'],patch_artist=True,flierprops=dict(markersize=2,alpha=.4),medianprops=dict(color='black'))
        for patch,c in zip(boxes['boxes'],['#91c6dc','#f0b488']):patch.set_facecolor(c)
        bx.tick_params(labelsize=9)
        ax.tick_params(labelsize=9)
    axes[0,0].set_ylabel('人数')
    axes[1,0].set_ylabel('实测值')
    finish('QC_distribution')
    a=read('groups')
    fig,ax=plt.subplots(figsize=(8,4))
    for delta,col,label,color in [(-.18,'mean','样本比例',blue),(.18,'weighted_rate','体检权重加权比例',green)]:
        ax.bar_label(ax.bar(np.arange(3)+delta,100*a[col],.34,label=label,color=color),fmt='%.2f%%',padding=3)
    ax.set(xticks=range(3),xticklabels=['从不吸烟','既往吸烟','当前吸烟'],ylabel='10 年全因死亡比例（%）',ylim=(0,29))
    ax.legend(frameon=False,ncol=2)
    finish('03_mortality')
    tr,te=split(d)
    flow([('定义特征和结局','9 项基线特征，10 年全因死亡为结局'),
          ('按结局分层划分数据',f'训练集 {len(tr):,} 人，测试集 {len(te):,} 人'),
          ('训练集内五折交叉验证','每轮仅用其中四折确定预处理规则'),
          ('填补缺失值并转换特征','连续变量标准化，分类变量转为 0/1 指标'),
          ('训练模型并比较参数','按五折平均 ROC-AUC 选择参数'),
          ('用全部训练数据重新拟合','重新估计填补值、标准化参数并训练模型'),
          ('独立测试集评价','沿用训练集规则，分类阈值固定为 0.50')],'04_workflow')
def plots(d):
    early_plots(d)
    tr,te=split(d)
    pred=read('predictions')
    assert np.array_equal(te.SEQN,pred.SEQN)
    y=pred.death_10y
    colors={'LR':blue,'RF':orange}
    names={'Dummy':'无信息基线','LR':'逻辑回归','RF':'随机森林'}
    cal=[]
    for k in ['05_ROC','06_PR','08_calibration']:
        fig,ax=plt.subplots(figsize=(6.8,5))
        if k=='05_ROC': ax.plot([0,1],[0,1],'--',color='#788999',label='随机参考线')
        if k=='06_PR': ax.axhline(y.mean(),ls='--',color='#788999',label=f'测试集死亡比例 {y.mean():.1%}')
        for name,c in colors.items():
            p=pred[name]
            if k=='05_ROC':
                x,v,_=roc_curve(y,p)
                ax.plot(x,v,label=f'{names[name]}   AUC {roc_auc_score(y,p):.3f}',color=c,lw=2)
                ax.set(xlabel='1 − 特异度',ylabel='灵敏度')
            elif k=='06_PR':
                v,x,_=precision_recall_curve(y,p)
                ax.step(x,v,where='post',label=f'{names[name]}   AP {average_precision_score(y,p):.3f}',color=c)
                ax.set(xlabel='召回率',ylabel='精确率')
            else:
                v,x=calibration_curve(y,p,n_bins=10,strategy='quantile')
                cal.extend(zip([name]*len(v),x,v))
                ax.plot(x,v,'o-',color=c,label=f'{names[name]}   Brier {brier_score_loss(y,p):.4f}')
                ax.set(xlabel='分组平均预测概率',ylabel='实际死亡比例')
        if k=='08_calibration': ax.plot([0,.8],[0,.8],'--',color='#999999',label='理想校准')
        ax.legend(frameon=False,loc='lower right' if k=='05_ROC' else 'upper right' if k=='06_PR' else 'upper left')
        ax.grid(alpha=.15)
        finish(k)
    save(pd.DataFrame(cal,columns=['model','predicted','observed']),'calibration')
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for ax,name in zip(axes,colors):
        m=confusion_matrix(y,pred[name]>=.5)
        ax.imshow(m,vmin=0,vmax=1200,cmap='Blues',aspect='auto')
        for (i,j),n in np.ndenumerate(m):
            ax.text(j,i,str(n),ha='center',va='center',fontsize=21,color='white' if n>600 else '#132b42')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['预测存活','预测死亡'],yticklabels=['实际存活','实际死亡'],xlabel='模型预测',ylabel='真实结局')
        ax.set_title(names[name]+'混淆矩阵（阈值 = 0.50）',pad=12)
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values(): spine.set_visible(False)
    finish('07_confusion')
    a=read('permutation').sort_values('drop')
    fig,ax=plt.subplots(figsize=(8,4))
    ax.barh(a.feature,a['drop'],xerr=a.sd,color=green)
    ax.set_xlabel('置换后 ROC-AUC 平均下降值（误差线为 20 次置换的标准差）')
    finish('09_importance')
    a=read('LR_coefficients').sort_values('coef')
    fig,ax=plt.subplots(figsize=(7,5))
    ax.barh(a.term.str.split('__').str[-1],a.coef,color=np.where(a.coef>0,blue,orange))
    ax.set_xlabel('逻辑回归系数（连续变量已标准化）')
    finish('11_coefficients')
    rf=joblib.load(models/'RF.joblib')
    X=rf[0].transform(te[features])
    vals=shap.TreeExplainer(rf[1])(X)[:,:,1]
    vals.feature_names=[s.split('__')[-1] for s in rf[0].get_feature_names_out()]
    assert np.allclose(vals.base_values+vals.values.sum(1),pred.RF)
    save(pd.DataFrame({'term':vals.feature_names,'mean_abs_shap':abs(vals.values).mean(0)}),'SHAP')
    np.random.seed(seed)
    shap.plots.beeswarm(vals,max_display=X.shape[1],show=False)
    finish('10_SHAP')
    shap.plots.waterfall(vals[0],show=False)
    finish('12_case')
if __name__=='__main__': plots(pd.read_csv(data/'analysis.csv'))

