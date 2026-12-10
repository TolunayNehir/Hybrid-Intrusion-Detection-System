"""Summarize both completed studies and check stored event-level predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix,f1_score


def load_results(folder):
    rows=json.loads((folder/'measurements.json').read_text())
    assert len(rows)==12
    for row in rows:
        sid,n=row['split'],row['training_n']
        ids=np.load(folder/f'row_ids_{sid}.npz')
        assert np.unique(np.r_[ids['test'],ids['validation'],ids['training_order'][:n]]).size==n+14000
        d=np.load(folder/f'scores_{sid}_{n}.npz')
        y=d['test_y'];assert len(y)==7000
        calls={}
        for model,metrics in row['models'].items():
            yh=d['test_'+model]>metrics['threshold']
            calls[model]=yh
            assert metrics['confusion']==confusion_matrix(y,yh).tolist()
            assert abs(f1_score(y,yh,average='macro')-metrics['macro_f1'])<1e-12
        q,l=calls['QCNN']==y,calls['LR_rank']==y
        b,c=np.count_nonzero(q&~l),np.count_nonzero(l&~q)
        assert (int(b),int(c))==(row['paired']['q_only_correct'],row['paired']['lr_only_correct'])
        assert abs(binomtest(b,b+c).pvalue-row['paired']['mcnemar_p'])<1e-12
    return rows


def main():
    root=Path(__file__).resolve().parent
    summary=[];paired=[];long=[]
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),sharey=True)
    models=[('QCNN','QCNN + logistic','#0072b2','o','-'),('LR_rank','Angle logistic','#d55e00','s','--'),('HGB_8D','Angle boosted trees','#286f46','^','-.')]
    for ax,(name,folder,full) in zip(axes,[('NSL-KDD','results_complete','HGB_38D'),('UNSW-NB15','results_unsw','HGB_39D')]):
        rows=load_results(root/folder)
        order=['QCNN','LR_rank','QCNN_initial','HGB_8D','LR_original',full]
        ns=sorted(set(r['training_n'] for r in rows))
        for n in ns:
            selected=[r for r in rows if r['training_n']==n]
            avg={'dataset':name,'training_rows':n}
            for k in order:
                avg[k if k!=full else 'HGB_full']=np.mean([r['models'][k]['macro_f1'] for r in selected])
            summary.append(avg)
            for r in selected:
                comp=r['paired'].copy()
                ci=comp.pop('ci95')
                paired.append({'dataset':name,'training_rows':n,'split':r['split'],'delta_low':ci[0],'delta_high':ci[1],**comp})
                for model,metrics in r['models'].items():
                    tn,fp,fn,tp=np.array(metrics['confusion']).ravel()
                    long.append(dict(dataset=name,training_rows=n,split=r['split'],model=model,threshold=metrics['threshold'],test_macro_f1=metrics['macro_f1'],test_mcc=metrics['mcc'],TN=tn,FP=fp,FN=fn,TP=tp))
        for model,label,color,mark,style in models:
            vals=np.array([[r['models'][model]['macro_f1'] for r in rows if r['training_n']==n] for n in ns])
            ax.vlines(ns,vals.min(1),vals.max(1),color=color,alpha=.6,lw=1)
            ax.plot(ns,vals.mean(1),color=color,ls=style,marker=mark,lw=1.45,ms=4,label=label)
        ax.set_xscale('log');ax.set_xticks(ns,labels=['1,314','10k','50k',f'{ns[-1]//1000}k'])
        ax.tick_params(labelsize=8);ax.set_title(name,fontsize=10);ax.set_xlabel('Training records',fontsize=9)
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Test macro-F1',fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.09,right=.98,bottom=.27,top=.9,wspace=.18)
    fig.savefig(root/'scale_curves.pdf',metadata={'Title':'Circuit and matched-input comparisons by training size'})
    fig.savefig(root/'scale_curves.png',dpi=300)
    pd.DataFrame(summary).to_csv(root/'means_by_size.csv',index=False)
    pd.DataFrame(paired).to_csv(root/'paired_tests.csv',index=False)
    pd.DataFrame(long).to_csv(root/'metrics.csv',index=False)
    for r in summary:
        print(r['dataset'],r['training_rows'],*[round(v,4) for v in list(r.values())[2:]])
    print('Validated 24 split/size combinations and 144 model evaluations.')


if __name__=='__main__':
    main()
