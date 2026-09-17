from pathlib import Path
import sys, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fedssal_numpy as f
O=Path('results_numpy')
edge=Path('ML-EdgeIIoT-dataset.csv')
ton=Path('train_test_network.csv')
X,y,*_=f.load(edge,'Attack_type',f.EDGE_DROP)
D=pd.read_csv(O/'edge_raw.csv')
for a in [0.1,1.0]:
    for s in f.SEEDS:
        for m in ['entropy_al','fedssal']:
            if ((D.alpha==a)&(D.seed==s)&(D.method==m)).any(): continue
            r=f.run(X,y,s,a,m,O/'edge_runs',15); f.appendrow(O/'edge_raw.csv',r); print('EDGE_EXTRA',a,s,m,round(r['macro_f1'],5),flush=True)
D=pd.read_csv(O/'edge_raw.csv'); f.summarize(D).to_csv(O/'edge_summary.csv',index=False)
Xt,yt,*_=f.load(ton,'type',f.TON_DROP)
E=pd.read_csv(O/'ton_raw.csv')
for s in f.SEEDS:
    for m in ['fedavg_full','entropy_al','balanced_al','fedssal']:
        if ((E.seed==s)&(E.method==m)).any(): continue
        r=f.run(Xt,yt,s,0.5,m,O/'ton_runs',15); f.appendrow(O/'ton_raw.csv',r); print('TON_EXTRA',s,m,round(r['macro_f1'],5),flush=True)
E=pd.read_csv(O/'ton_raw.csv'); f.summarize(E).to_csv(O/'ton_summary.csv',index=False)
print('CONFIRMATORY_DONE',flush=True)
