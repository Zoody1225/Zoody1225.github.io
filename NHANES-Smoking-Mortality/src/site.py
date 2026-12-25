"""Build the static results page from saved tables without refitting models."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve,precision_recall_curve
import shutil
root=Path(__file__).resolve().parents[1]
out=root/'docs'
out.mkdir(exist_ok=True)
repo='https://github.com/Zoody1225/Zoody1225.github.io/tree/main/NHANES-Smoking-Mortality'
def read(k):return pd.read_csv(root/'results/tables'/f'{k}.csv')
g=read('groups')
b=read('Table2')
perf=read('Table3').set_index('model')
lr,rf=perf.loc['LR'],perf.loc['RF']
pred=read('predictions')
cal=read('calibration')
assert len(pred)==int(read('split').N.iloc[1]) and g['sum'].sum()==b.deaths.iloc[0]
def p(x):return '' if pd.isna(x) else '&lt;0.001' if x<.001 else f'{x:.3f}'
def tab(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def bars(labels,values,fmt='.2%',scale=None):
    scale=scale or max(abs(v) for v in values)*1.12
    return ''.join(f'<div class="bar"><span>{l}</span><i><b style="width:{100*abs(v)/scale:.2f}%;background:{"#466493" if v<0 else "#087f79"}"></b></i><strong>{v:{fmt}}</strong></div>' for l,v in zip(labels,values))
def odds(df,labels):return tab('Comparison|N|OR|95% CI|P value',[[l,f'{r.N:,}',f'{r.OR:.2f}',f'{r.low:.2f} – {r.high:.2f}',p(r.P)] for r,l in zip(df.itertuples(),labels)])
def nice(t):
    return t.split('__')[-1].replace('_',' · ').replace('NH ','Non-Hispanic ').replace('HS','high school').replace('WBC','White blood cells').replace('SBP','Systolic BP').replace('DBP','Diastolic BP')
def chart(key,title,xlabel,ylabel):
    svg='<svg viewBox="0 0 430 290" role="img" aria-label="'+title+'">'
    for i in range(6):
        x,y=53+i*71,241-i*44
        svg+=f'<path d="M{x} 21V241M53 {y}H408" stroke="#dce5eb"/><text x="{x}" y="260">{i/5:.1f}</text><text x="32" y="{y+4}">{i/5:.1f}</text>'
    svg+=f'<text x="230" y="284">{xlabel}</text><text transform="translate(11 130) rotate(-90)">{ylabel}</text>'
    v=241-pred.death_10y.mean()*220
    line=f'M53 {v}H408' if key=='PR' else 'M53 241L408 21'
    svg+=f'<path d="{line}" stroke="#8499ab" stroke-dasharray="5 4"/>'
    for m,c in [('RF','#d57539'),('LR','#057b81')]:
        if key=='ROC':x,y,_=roc_curve(pred.death_10y,pred[m])
        elif key=='PR':y,x,_=precision_recall_curve(pred.death_10y,pred[m])
        else:
            a=cal[cal.model==m];x,y=a.predicted,a.observed
        pts=[]
        for u,w in zip(x,y):
            pair=f'{53+355*u:.1f},{241-220*w:.1f}'
            if not pts or pts[-1]!=pair:pts.append(pair)
        svg+=f'<polyline stroke="{c}" fill="none" stroke-width="2" points="{" ".join(pts)}"/>'
        if key=='cal':
            for pair in pts:
                u,w=pair.split(',')
                svg+=f'<circle cx="{u}" cy="{w}" r="3" fill="{c}"/>'
    return f'<article class="zoom" tabindex="0" role="button" aria-label="Enlarge {title}"><h3>{title} <small>↗</small></h3>'+svg+'</svg></article>'
style="""
*{box-sizing:border-box}html{scroll-padding-top:84px}body{margin:0;background:#f4f7f9;color:#16344c;font:16px/1.55 'Segoe UI',Arial,sans-serif}a{color:#086e71;text-decoration:none}a:hover{text-decoration:underline}main,nav,.wrap{width:min(1140px,91%);margin:auto}header{background:white;position:sticky;top:0;z-index:4;border-bottom:1px solid #dde7eb}nav,.links,.brand,.actions{display:flex;align-items:center;gap:22px}nav{min-height:70px;justify-content:space-between;font-size:14px;font-weight:600}.brand{gap:10px;font-size:19px;letter-spacing:-.5px;color:#133852}.brand svg{width:36px}.links a{color:#405b71}.links a:hover,.links a.active{color:#008479}.hero{background:#112f49;color:white;position:relative;overflow:hidden}.wrap{padding:40px 0 68px;position:relative}.kicker,small{font-size:12px;letter-spacing:1.8px;text-transform:uppercase;font-weight:700;color:#067970}.hero .kicker{color:#7de0d0}h1,h2,h3,p{margin:0}h1{font-size:clamp(34px,4.05vw,57px);line-height:1.09;letter-spacing:-.038em;max-width:800px;margin:14px 0 18px}.hero p{color:#c8dce9;font-size:18px;max-width:740px}.art{position:absolute;right:0;top:0;width:42%;height:100%;opacity:.82}.grid,.pair,.metrics,.charts{display:grid;gap:18px;grid-template-columns:1fr 1fr}.metrics{grid-template-columns:repeat(4,1fr);margin-top:-34px;position:relative}.metrics article{padding:18px 20px;box-shadow:0 5px 16px #12344408}.metrics span{display:block;font-size:14px;font-weight:600;color:#496379}.metrics b{display:block;font-size:35px;line-height:1.25;letter-spacing:-1px}.metrics em{font-size:13px;font-style:normal;color:#597389}.metrics article:nth-child(n+3) b{color:#057972}article,details{background:white;border:1px solid #dbe5eb;border-radius:13px;padding:24px;min-width:0}section{margin:42px 0}h2{font-size:30px;letter-spacing:-1px;line-height:1.25;margin:6px 0 18px}h3{font-size:18px;line-height:1.35;margin-bottom:12px}p,li{color:#465f73}p+p{margin-top:12px}article p{font-size:15px}.note{font-size:13px;color:#526d80;margin-top:14px}.bar{display:grid;grid-template-columns:minmax(100px,28%) 1fr 68px;align-items:center;gap:10px;font-size:14px;margin:15px 0}.bar i,.bar b{display:block;border-radius:3px;height:12px;background:#eaf0f4}.bar strong{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:9px 11px;border-bottom:1px solid #e4ebef;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf4f6;color:#35576d}tbody tr:hover{background:#effaf7}summary{cursor:pointer;color:#08706d;font-weight:600}details{margin-top:14px;padding:15px 22px}details[open] summary{margin-bottom:14px}.btn{display:inline-block;background:#057873;color:white;padding:11px 17px;border-radius:7px;font-weight:600;font-size:14px}.actions{flex-wrap:wrap;gap:16px;margin:20px 0}.flow{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}.flow div{flex:1;min-width:140px;background:white;border-top:3px solid #218680;padding:15px;font-size:14px}.flow b{display:block;font-size:20px}.charts{grid-template-columns:repeat(3,1fr);margin:14px 0}.charts article{padding:16px}.zoom{cursor:zoom-in}.zoom small{float:right}.zoom svg,img{display:block;width:100%}svg text{fill:#3f5f74;text-anchor:middle;font:13px Arial}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;font-weight:600}.legend span:before{content:'';display:inline-block;background:#057b81;width:18px;height:4px;margin:0 6px 3px 0}.legend span+span:before{background:#d57539}.matrix td{padding:17px;text-align:center;font-size:18px;background:#e8f4f6}.matrix td:first-child{background:white;font-size:14px;text-align:left}.matrix tr:first-child td:nth-child(2){background:#174967;color:white}.matrix tr:last-child td:last-child{background:#aedbd7}.matrix th{text-align:center}.matrix th:first-child{text-align:left}dialog{width:min(900px,94vw);border:0;background:white;border-radius:14px;padding:14px}dialog::backdrop{background:#0a213dcc}dialog img,dialog svg{max-height:75vh;object-fit:contain}button{cursor:pointer;border:0;font:inherit;color:#11696c;background:#e7f4f2;padding:7px 12px;border-radius:6px}footer{padding:24px 0;border-top:1px solid #d2e0e6;font-size:14px}.tag{display:inline-block;padding:6px 12px;color:#126a6b;background:#e4f3f2;border-radius:6px;font-size:14px;margin:4px 5px 4px 0}
@media(max-width:940px){nav{flex-wrap:wrap;padding:12px 0;gap:8px}.links{width:100%;overflow:auto;white-space:nowrap;gap:17px;padding:4px 0}html{scroll-padding-top:118px}.metrics{grid-template-columns:1fr 1fr}.art{opacity:.24}.charts,.pair{grid-template-columns:1fr}.charts article{max-width:100%}.wrap{padding-top:30px}.hero p{font-size:16px}.metrics article{padding:14px}.grid{grid-template-columns:1fr}article{padding:16px}.metrics,.charts{gap:10px}.flow div{flex-basis:42%}h2{font-size:25px}.metrics span{min-height:42px}.bar{font-size:13px}.zoom svg{max-height:390px}}
"""
brand='<a class="brand" href="#top"><svg viewBox="0 0 40 40"><rect width="40" height="40" rx="11" fill="#087a76"/><path d="M5 21H13L17 11L22 29L26 17L29 21H35" stroke="white" fill="none" stroke-width="2.4"/></svg>Zoody1225</a>'
art='<svg class="art" viewBox="0 0 460 320" preserveAspectRatio="xMidYMid slice">'+''.join(f'<path d="M-30 {80+i*7} C130 {370-i*9},220 {-110+i*14},500 {160+i*7}" stroke="#62d8cc" stroke-opacity=".52" fill="none"/>' for i in range(33))+'</svg>'
def start(title,links):
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style></head><body id="top"><header><nav>{brand}<div class="links">'+''.join(f'<a href="{url}">{name}</a>' for url,name in links)+'</div></nav></header>'
def project():
    html=start('Smoking and mortality | NHANES 2005–2006',[('#overview','Overview'),('#data','Data'),('#stats','Statistics'),('#models','Models'),('#performance','Performance'),('#interpret','Interpretation'),('#resources','Resources'),('https://zoody1225.github.io/','Profile ↗')])
    html+=f"""<div class="hero">{art}<div class="wrap"><div class="kicker">NHANES 2005–2006　 /　 Cohort study</div>
<h1>Smoking Status and<br>10-Year All-Cause Mortality</h1><p>Association Analysis and Predictive Modeling Using NHANES 2005–2006</p></div></div><main>
<div class="metrics">"""
    for name,n,sub in [('Study Population',f'{g["size"].sum():,}','U.S. adults aged 20+'),('10-Year Mortality Events',g['sum'].sum(),f'{g["sum"].sum()/g["size"].sum():.2%} of the sample'),('Logistic Regression ROC-AUC',f'{lr.ROC_AUC:.3f}','Held-out test set'),('Random Forest ROC-AUC',f'{rf.ROC_AUC:.3f}','Held-out test set')]:
        html+=f'<article><span>{name}</span><b>{n}</b><em>{sub}</em></article>'
    a=b.iloc[-1]
    html+=f"""</div><section id="overview"><div class="kicker">Project overview</div><h2>Smoking and mortality in U.S. adults</h2>
<div class="pair"><article><h3>10-year mortality by smoking status</h3>{bars(['Never','Former','Current'],g.weighted_rate)}<p class="note">Survey-weighted percentages, before age adjustment.</p></article>
<article><h3>Current vs. never smoking</h3><h2 style="color:#087a76">{a.OR:.2f} <span style="font-size:16px;letter-spacing:0">adjusted odds ratio</span></h2><p>95% CI {a.low:.2f}–{a.high:.2f} · P {p(a.P)}</p><p>We estimated the association with mortality and tested whether smoking status improved prediction beyond other baseline measures.</p></article></div>
<div class="actions"><a class="btn" href="#performance">Explore model performance ↓</a><a href="#stats">See regression results →</a></div></section>
<section id="data"><div class="kicker">01 / Data source and processing</div><h2>From survey records to an adult cohort</h2>
<p>We linked National Health and Nutrition Examination Survey demographics, smoking, body measurements, blood pressure and blood counts to the 2019 public-use mortality file by participant ID (SEQN). Death within 120 months of examination counted as an event. Later deaths and survivors followed for at least 120 months counted as non-events.</p>
<div class="flow">"""
    flow=read('flow')
    for i,l in [(0,'Survey participants'),(1,'Aged 20 or older'),(2,'Eligible for linkage'),(4,'Exam follow-up'),(7,'Known smoking status')]:
        html+=f'<div><b>{flow.remaining[i]:,}</b>{l}</div>'
    html+='</div><div class="pair"><article><h3>Participant selection</h3><p>Two adults had insufficient identifying information for linkage. Another 206 had no examination and four had unknown smoking status.</p><p>Never smokers reported fewer than 100 lifetime cigarettes. Among those who had smoked at least 100, former smokers no longer smoked and current smokers smoked daily or occasionally.</p></article><article><h3>Missing values before imputation</h3>'+bars(['BMI','Systolic BP','Diastolic BP','White cells','Education'],read('missing').percent.iloc[[1,2,3,4,7]]/100)+'<p class="note">All other model inputs were complete.</p></article></div></section>'
    labels=['Age, years','BMI, kg/m²','Systolic BP, mmHg','Diastolic BP, mmHg','White cells, 10⁹/L','Female','Male','Non-Hispanic White','Non-Hispanic Black','Mexican American','Other Hispanic','Other or mixed','Above high school','High school or GED','Below high school','Alive at 10 years','Died within 10 years']
    html+='<section id="stats"><div class="kicker">02 / Statistical analysis</div><h2>Baseline characteristics and associations</h2><article><h3>Mortality by smoking status</h3>'+tab('Smoking status|Participants|Deaths|Sample rate|Weighted rate',[[r.Smoking,f'{r.size:,}',r.sum,f'{r.mean:.2%}',f'{r.weighted_rate:.2%}'] for r in g.itertuples()])+'<p class="note">Former smokers were older on average. The overall weighted difference in mortality was significant (P &lt; 0.001).</p></article>'
    html+='<details><summary>Baseline characteristics by smoking group</summary>'+tab('Characteristic|Never|Former|Current|Overall P',[[l,r.Never,r.Former,r.Current,p(r.P_global)] for l,r in zip(labels,read('Table1').itertuples())])+'<p class="note">Weighted means ± SD or counts with weighted percentages. P values are joint Wald tests.</p></details>'
    html+='<article style="margin-top:16px"><h3>Survey-weighted logistic regression</h3>'+odds(b,[r.model+' · '+r.term.split('=')[1]+' vs. never' for r in b.itertuples()])+'<p class="note">M1: smoking only. M2: adds age and sex. M3: adds BMI, systolic and diastolic BP, white cell count, race/ethnicity and education. Models use complete observations, examination weights, strata and clusters.</p><p>For current smokers, the crude association was not significant at 0.05. Both smoking groups had significantly higher adjusted odds than never smokers in M3.</p></article>'
    u=read('univariate')
    html+='<details><summary>All univariable estimates</summary>'+odds(u,[nice(x) for x in u.term])+'<p class="note">Reference groups: female, non-Hispanic White, above high school and never smokers. Continuous estimates are per unit.</p></details></section>'
    tr,te=read('split').N
    html+=f'<section id="models"><div class="kicker">03 / Predictive modeling</div><h2>Training and validation</h2><div class="flow">'+''.join(f'<div><small>0{i}</small><b>{l}</b>{v}</div>' for i,(l,v) in enumerate([('Split',f'{tr:,} train · {te:,} test, stratified by outcome'),('Preprocess','Median or mode imputation, scaling and one-hot encoding'),('Tune','Five-fold cross-validation by ROC-AUC'),('Evaluate','Held-out predictions at a fixed 0.50 threshold')],1))+'</div><p>Each fold fitted its preprocessing pipeline using only training observations. DummyClassifier predicted the training event rate. Logistic regression and a 200-tree random forest used nine baseline features. Prediction metrics are unweighted.</p></section>'
    html+='<section id="performance"><div class="kicker">04 / Model performance</div><h2>Discrimination and calibration</h2><div class="legend"><span>Logistic regression</span><span>Random forest</span> Select a chart to enlarge</div><div class="charts">'+chart('ROC','ROC curve','1 − specificity','Sensitivity')+chart('PR','Precision–recall','Recall','Precision')+chart('cal','Calibration','Predicted probability','Observed mortality')+'</div>'
    rows=[]
    for k,l in [('Dummy','DummyClassifier'),('LR','Logistic regression'),('RF','Random forest')]:
        r=perf.loc[k]
        rows.append([l,f'{r.ROC_AUC:.3f}',f'{r.AP:.3f}',f'{r.PR_AUC:.3f}' if k!='Dummy' else '—',*[f'{v:.2%}' if pd.notna(v) else '—' for v in [r.Accuracy,r.Sensitivity,r.Specificity,r.Precision]],f'{r.F1:.3f}',f'{r.Brier:.4f}'])
    html+='<article><h3>Test set · '+f'{te:,} participants</h3>'+tab('Model|ROC-AUC|AP|PR-AUC|Accuracy|Sensitivity|Specificity|Precision|F1|Brier',rows)+'<p class="note">AP is average precision. PR-AUC uses trapezoidal integration for the two fitted classifiers. Calibration points represent groups of similar predicted risk.</p></article><div class="pair matrix" style="margin-top:16px">'
    for r,l in [(lr,'Logistic regression'),(rf,'Random forest')]:
        html+=f'<article><h3>{l} · confusion matrix</h3>'+tab('Observed|Predicted alive|Predicted death',[['Alive',int(r.TN),int(r.FP)],['Death',int(r.FN),int(r.TP)]])+'</article>'
    html+=f'</div><p class="note">Adding smoking status increased logistic regression ROC-AUC from {perf.loc["BaseLR","ROC_AUC"]:.4f} to {lr.ROC_AUC:.4f}. At the fixed threshold, both models missed more than half of deaths.</p></section>'
    imp=read('permutation').sort_values('drop',ascending=False)
    coef=read('LR_coefficients').sort_values('coef',ascending=False)
    shutil.copyfile(root/'results/figures/10_SHAP.png',out/'shap.png')
    html+='<section id="interpret"><div class="kicker">05 / Model interpretation</div><h2>Age was the strongest predictor</h2><div class="pair"><article><h3>Random forest · permutation importance</h3>'+bars([nice(x) for x in imp.feature],imp['drop'],'.4f')+'<p class="note">Mean decrease in ROC-AUC across 20 permutations.</p></article><article class="zoom" tabindex="0" role="button" aria-label="Enlarge SHAP plot"><h3>SHAP contributions <small>↗</small></h3><img src="shap.png" alt="Random forest SHAP beeswarm: age shows the widest spread of contributions"></article></div>'
    html+='<details open><summary>Logistic regression coefficients</summary>'+bars([nice(x) for x in coef.term],coef.coef,'+.3f')+'<p class="note">Continuous inputs were standardized. Reference groups: female, Mexican American, above high school and current smokers. Blue bars indicate negative coefficients.</p></details><p class="note">Higher ages generally shifted forest predictions toward greater mortality. Predictive importance does not imply causality.</p></section>'
    html+='<section><div class="kicker">06 / Discussion and conclusions</div><h2>Association and prediction answer different questions</h2><p>After adjustment, current and former smokers had higher odds of death than never smokers. Smoking added modest predictive value. Logistic regression had slightly better discrimination and a lower Brier score than the random forest.</p><p>This observational study used self-reported smoking at one time point in one survey cycle. The association analysis accounted for the complex sampling design. The prediction models were evaluated internally and have not been externally validated.</p></section>'
    html+='<footer id="resources"><h3>Resources</h3><div class="actions"><a href="'+repo+'/src">View Source Code ↗</a><a href="https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2005">NHANES Data Source ↗</a><a href="https://www.cdc.gov/nchs/data-linkage/mortality-public.htm">Mortality files ↗</a><a href="https://zoody1225.github.io/">Back to Personal Website</a>'+('<a class="btn" href="report.pdf" download>Download PDF Report ↓</a>' if (out/'report.pdf').is_file() else '')+'</div></footer></main>'
    html+="""<dialog><button>Close ×</button><div></div></dialog><script>
let d=document.querySelector('dialog');d.querySelector('button').onclick=()=>d.close();
for(const c of document.querySelectorAll('.zoom')){c.onclick=()=>{d.querySelector('div').innerHTML=c.innerHTML;d.showModal()};c.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();c.click()}}}
for(const a of document.querySelectorAll('nav a'))a.addEventListener('click',()=>{document.querySelectorAll('nav a').forEach(x=>x.classList.toggle('active',x===a))})
</script></body></html>"""
    (out/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':project()

