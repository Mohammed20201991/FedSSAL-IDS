import os,json,time,random,argparse,warnings,copy
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
warnings.filterwarnings('ignore')
SEEDS=[42,123,777,2024,31415,2718,1618,8675,9001,1103]
EDGE_DROP={'frame.time','ip.src_host','ip.dst_host','http.file_data','http.request.uri.query','http.referer','http.request.full_uri','tcp.ack_raw','tcp.checksum','tcp.seq','tcp.payload','icmp.checksum','icmp.transmit_timestamp','dns.qry.name','dns.retransmit_request_in','mqtt.msg_decoded_as','mqtt.msg','mqtt.protoname','mqtt.topic','Attack_label','Attack_type'}
TON_DROP={'ts','src_ip','dst_ip','dns_query','ssl_subject','ssl_issuer','http_uri','http_user_agent','label','type'}
def clean(df,target,drop):
 y=df[target].astype(str).to_numpy();X=df.drop(columns=[c for c in drop if c in df.columns],errors='ignore').copy();parts=[]
 for c in X.columns:
  s=X[c]
  if s.dtype=='object':
   z=pd.to_numeric(s,errors='coerce')
   if z.notna().mean()>.95:parts.append(z.rename(c))
   elif 1<s.nunique(dropna=True)<=16:parts.append(pd.get_dummies(s.fillna('NA').astype(str),prefix=c,dtype=np.float64))
  else:parts.append(pd.to_numeric(s,errors='coerce').rename(c))
 X=pd.concat(parts,axis=1).replace([np.inf,-np.inf],np.nan);X=X.fillna(X.median(numeric_only=True)).fillna(0);X=X.loc[:,X.nunique()>1]
 return X.astype(np.float64),y
def load(path,target,drop):
 df=pd.read_csv(path,low_memory=False);raw=len(df);dups=int(df.duplicated().sum());df=df.drop_duplicates().reset_index(drop=True);X,y=clean(df,target,drop);return X,y,raw,dups,len(df)
def split(y,s):
 ix=np.arange(len(y));tr,tmp=train_test_split(ix,test_size=.30,random_state=s,stratify=y);va,te=train_test_split(tmp,test_size=.50,random_state=s,stratify=y[tmp]);return tr,va,te
def preprocess(Xdf,tr):
 A=Xdf.to_numpy(np.float64,copy=True);lo=np.quantile(A[tr],.001,axis=0);hi=np.quantile(A[tr],.999,axis=0);A=np.clip(A,lo,hi);sc=StandardScaler().fit(A[tr]);return sc.transform(A).astype(np.float32)
def dirpart(y,idx,K,a,s):
 rng=np.random.default_rng(s);cs=[[] for _ in range(K)]
 for cl in np.unique(y[idx]):
  ids=idx[y[idx]==cl].copy();rng.shuffle(ids);p=rng.dirichlet(np.repeat(a,K));cuts=(np.cumsum(p)*len(ids)).astype(int)[:-1];chunks=np.split(ids,cuts)
  for k,ch in enumerate(chunks):cs[k]+=ch.tolist()
 return [np.array(x,dtype=int) for x in cs]
def initlab(y,ids,f,s):
 rng=np.random.default_rng(s);o=[]
 for cl in np.unique(y[ids]):
  z=ids[y[ids]==cl].copy();rng.shuffle(z);o+=z[:max(1,int(round(f*len(z))))].tolist()
 return set(o)
class MLP:
 def __init__(self,d,c,seed=0):
  r=np.random.default_rng(seed);self.W=[(r.normal(0,np.sqrt(2/d),(d,128))).astype(np.float32),(r.normal(0,np.sqrt(2/128),(128,64))).astype(np.float32),(r.normal(0,np.sqrt(2/64),(64,c))).astype(np.float32)];self.b=[np.zeros(128,np.float32),np.zeros(64,np.float32),np.zeros(c,np.float32)]
 def clone(self):
  z=object.__new__(MLP);z.W=[w.copy() for w in self.W];z.b=[b.copy() for b in self.b];return z
 def logits(self,X):
  h1=np.maximum(0,X@self.W[0]+self.b[0]);h2=np.maximum(0,h1@self.W[1]+self.b[1]);return h2@self.W[2]+self.b[2]
 def proba(self,X,batch=8192):
  out=[]
  for i in range(0,len(X),batch):
   z=self.logits(X[i:i+batch]);z-=z.max(1,keepdims=True);e=np.exp(z);out.append(e/e.sum(1,keepdims=True))
  return np.vstack(out)
 def predict(self,X):return self.proba(X).argmax(1)
def fedavg(models,weights):
 t=float(sum(weights));g=models[0].clone()
 for j in range(3):g.W[j]=sum(m.W[j]*(n/t) for m,n in zip(models,weights));g.b[j]=sum(m.b[j]*(n/t) for m,n in zip(models,weights))
 return g
def train_local(m,X,y,L,pids,py,seed,epochs=2,lr=.002,l2=1e-5):
 rng=np.random.default_rng(seed);ids=np.array(sorted(L),int)
 if not len(ids):return m
 cnt=np.bincount(y[ids],minlength=m.b[-1].size).astype(float);cw=np.where(cnt>0,cnt.sum()/(np.maximum(cnt,1)*max(1,(cnt>0).sum())),0).astype(np.float32)
 mw=[np.zeros_like(w) for w in m.W];vw=[np.zeros_like(w) for w in m.W];mb=[np.zeros_like(b) for b in m.b];vb=[np.zeros_like(b) for b in m.b];step=0
 pids=np.asarray(pids,int);py=np.asarray(py,int)
 for ep in range(epochs):
  rng.shuffle(ids)
  for st in range(0,len(ids),512):
   bi=ids[st:st+512];xb=X[bi];yb=y[bi];sw=cw[yb]
   if len(pids):
    q=rng.integers(0,len(pids),size=min(256,len(pids)));xp=X[pids[q]]+rng.normal(0,.08,size=(len(q),X.shape[1])).astype(np.float32);xb=np.vstack([xb,xp]);yb=np.concatenate([yb,py[q]]);sw=np.concatenate([sw,np.repeat(.02,len(q)).astype(np.float32)])
   z1=xb@m.W[0]+m.b[0];h1=np.maximum(0,z1);z2=h1@m.W[1]+m.b[1];h2=np.maximum(0,z2);z3=h2@m.W[2]+m.b[2];z3-=z3.max(1,keepdims=True);pr=np.exp(z3);pr/=pr.sum(1,keepdims=True);dz=pr;dz[np.arange(len(yb)),yb]-=1;dz*=sw[:,None]/max(1,sw.sum())
   dW3=h2.T@dz+l2*m.W[2];db3=dz.sum(0);dh2=dz@m.W[2].T;dz2=dh2*(z2>0);dW2=h1.T@dz2+l2*m.W[1];db2=dz2.sum(0);dh1=dz2@m.W[1].T;dz1=dh1*(z1>0);dW1=xb.T@dz1+l2*m.W[0];db1=dz1.sum(0);grW=[dW1,dW2,dW3];grb=[db1,db2,db3];step+=1
   for j in range(3):
    mw[j]=.9*mw[j]+.1*grW[j];vw[j]=.999*vw[j]+.001*(grW[j]**2);mb[j]=.9*mb[j]+.1*grb[j];vb[j]=.999*vb[j]+.001*(grb[j]**2);mh=mw[j]/(1-.9**step);vh=vw[j]/(1-.999**step);m.W[j]-=lr*mh/(np.sqrt(vh)+1e-8);mhb=mb[j]/(1-.9**step);vhb=vb[j]/(1-.999**step);m.b[j]-=lr*mhb/(np.sqrt(vhb)+1e-8)
 return m
def pseudo(m,X,y,U,nc,rng):
 ids=np.array(sorted(U),int)
 if not len(ids):return [],[],0,np.nan,{}
 weak=X[ids]+rng.normal(0,.02,size=(len(ids),X.shape[1])).astype(np.float32);p=m.proba(weak);cf=p.max(1);yp=p.argmax(1);keep=np.where(cf>=.98)[0]
 if not len(keep):return [],[],0,np.nan,{}
 sel=[];per=max(1,500//nc)
 for c in range(nc):
  q=keep[yp[keep]==c];sel+=q[np.argsort(-cf[q])[:per]].tolist()
 seen=set(sel);sel=(sel+[int(j) for j in keep[np.argsort(-cf[keep])] if int(j) not in seen])[:500];sel=np.asarray(sel,int);ch=ids[sel];pr=yp[sel]
 return ch.tolist(),pr.tolist(),len(keep)/len(ids),float((pr==y[ch]).mean()),dict(Counter(pr.tolist()))
def query(m,X,y,U,b,pol,nc,rng):
 ids=np.array(sorted(U),int);q=min(b,len(ids))
 if q<=0:return [],{}
 if pol=='random':sel=rng.choice(len(ids),q,replace=False)
 else:
  p=m.proba(X[ids]);e=-(p*np.log(np.clip(p,1e-12,1))).sum(1);yp=p.argmax(1)
  if pol=='entropy':sel=np.argsort(-e)[:q]
  else:
   pick=[];per=max(1,q//nc)
   for c in range(nc):
    z=np.where(yp==c)[0];pick+=z[np.argsort(-e[z])[:per]].tolist()
   seen=set(pick);sel=np.asarray((pick+[int(j) for j in np.argsort(-e) if int(j) not in seen])[:q])
 ch=ids[sel];return ch.tolist(),dict(Counter(y[ch].tolist()))
def ev(m,X,y,ids):
 yp=m.predict(X[ids]);yt=y[ids];return dict(accuracy=accuracy_score(yt,yp),balanced_accuracy=balanced_accuracy_score(yt,yp),macro_f1=f1_score(yt,yp,average='macro',zero_division=0),weighted_f1=f1_score(yt,yp,average='weighted',zero_division=0))
def run(Xdf,yraw,s,a,method,out,rounds=15):
 le=LabelEncoder();y=le.fit_transform(yraw);tr,va,te=split(y,s);X=preprocess(Xdf,tr);nc=len(le.classes_);parts=dirpart(y,tr,5,a,s+11);full=method in {'fedavg_full','centralized_full'};ssl=method in {'ssl','ssl_entropy','fedssal'};pol={'random_al':'random','entropy_al':'entropy','ssl_entropy':'entropy','balanced_al':'balanced','fedssal':'balanced'}.get(method);rng=np.random.default_rng(s+999)
 if method=='centralized_full':
  m=MLP(X.shape[1],nc,s);m=train_local(m,X,y,set(tr.tolist()),[],[],s,epochs=rounds);z=ev(m,X,y,te);z.update(seed=s,alpha=a,method=method,features=X.shape[1],classes=nc,labels_used=1.0,best_val_macro_f1=ev(m,X,y,va)['macro_f1']);return z
 L=[];U=[]
 for k,ids in enumerate(parts):
  z=set(ids.tolist()) if full else initlab(y,ids,.2,s+100*k);L.append(z);U.append(set(ids.tolist())-z)
 m=MLP(X.shape[1],nc,s);best=m.clone();bv=-1;hist=[];plog=[];qlog=[]
 for r in range(rounds):
  ms=[];ns=[]
  for k,ids in enumerate(parts):
   pi=[];py=[];cov=0;pa=np.nan;cd={}
   if ssl and r>=3:pi,py,cov,pa,cd=pseudo(m,X,y,U[k],nc,rng)
   plog.append(dict(seed=s,alpha=a,method=method,round=r+1,client=k,coverage=cov,pseudo_accuracy=pa,n=len(pi),pred_class_dist=json.dumps(cd)))
   lm=train_local(m.clone(),X,y,L[k],pi,py,s+r*100+k,2);ms.append(lm);ns.append(max(1,len(ids)))
  m=fedavg(ms,ns);v=ev(m,X,y,va);hist.append(dict(round=r+1,**v))
  if v['macro_f1']>bv:bv=v['macro_f1'];best=m.clone()
  if pol and r<rounds-1:
   for k,ids in enumerate(parts):
    ch,dist=query(m,X,y,U[k],max(1,int(round(.02*len(ids)))),pol,nc,rng);L[k].update(ch);U[k].difference_update(ch);qlog.append(dict(seed=s,alpha=a,method=method,round=r+1,client=k,policy=pol,n=len(ch),true_class_dist=json.dumps(dist)))
 m=best;z=ev(m,X,y,te);z.update(seed=s,alpha=a,method=method,features=X.shape[1],classes=nc,labels_used=sum(map(len,L))/sum(map(len,parts)),best_val_macro_f1=bv)
 Path(out).mkdir(parents=True,exist_ok=True);pd.DataFrame(hist).to_csv(Path(out)/f'history_{method}_a{a}_s{s}.csv',index=False);pd.DataFrame(plog).to_csv(Path(out)/f'pseudo_{method}_a{a}_s{s}.csv',index=False);pd.DataFrame(qlog).to_csv(Path(out)/f'query_{method}_a{a}_s{s}.csv',index=False)
 cd=[]
 for k,ids in enumerate(parts):
  for c,n in Counter(y[ids].tolist()).items():cd.append(dict(seed=s,alpha=a,client=k,cls=str(le.classes_[c]),n=n))
 pd.DataFrame(cd).to_csv(Path(out)/f'clients_a{a}_s{s}.csv',index=False);return z
def appendrow(path,row):pd.DataFrame([row]).to_csv(path,mode='a',header=not Path(path).exists(),index=False)
def summarize(df):
 rows=[]
 for (a,m),g in df.groupby(['alpha','method']):
  r={'alpha':a,'method':m,'n_runs':len(g)}
  for c in ['accuracy','balanced_accuracy','macro_f1','weighted_f1','labels_used']:r[c+'_mean']=g[c].mean();r[c+'_sd']=g[c].std(ddof=1)
  rows.append(r)
 return pd.DataFrame(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--edge',required=True);ap.add_argument('--ton');ap.add_argument('--out',required=True);ap.add_argument('--rounds',type=int,default=15);ap.add_argument('--quick',action='store_true');A=ap.parse_args();O=Path(A.out);O.mkdir(parents=True,exist_ok=True);X,y,raw,dups,n=load(A.edge,'Attack_type',EDGE_DROP);meta=dict(edge_raw=raw,edge_duplicates_removed=dups,edge_clean_rows=n,edge_features=X.shape[1],edge_classes=len(np.unique(y)),rounds=A.rounds,seeds=SEEDS,local_epochs=2,initial_labels=.2,query_per_round=.02,learner='NumPy MLP 128-64 ReLU Adam');json.dump(meta,open(O/'metadata.json','w'),indent=2);rp=O/'edge_raw.csv';methods=['fedavg_full','ssl','random_al','entropy_al','balanced_al','ssl_entropy','fedssal'];seeds=SEEDS[:2] if A.quick else SEEDS
 for s in seeds:
  for meth in methods:
   t=time.time();r=run(X,y,s,.5,meth,O/'edge_runs',A.rounds);appendrow(rp,r);print('DONE EDGE',s,meth,round(r['macro_f1'],5),round(time.time()-t,1),flush=True)
 if not A.quick:
  for a in [.1,1.0]:
   for s in SEEDS[:5]:
    for meth in ['entropy_al','fedssal']:
     t=time.time();r=run(X,y,s,a,meth,O/'edge_runs',A.rounds);appendrow(rp,r);print('DONE ALPHA',a,s,meth,round(r['macro_f1'],5),round(time.time()-t,1),flush=True)
 D=pd.read_csv(rp);summarize(D).to_csv(O/'edge_summary.csv',index=False);d=D[D.alpha==.5];tests=[]
 for o in ['entropy_al','balanced_al','ssl','ssl_entropy','random_al','fedavg_full']:
  z=d[d.method=='fedssal'][['seed','macro_f1']].merge(d[d.method==o][['seed','macro_f1']],on='seed',suffixes=('_a','_b'));p=np.nan
  if len(z)>=6:
   try:p=wilcoxon(z.macro_f1_a,z.macro_f1_b).pvalue
   except:pass
  tests.append(dict(comparison='fedssal-'+o,n=len(z),delta_pp=100*(z.macro_f1_a-z.macro_f1_b).mean() if len(z) else np.nan,p_value=p))
 pd.DataFrame(tests).to_csv(O/'paired_tests.csv',index=False)
 if A.ton and Path(A.ton).exists() and not A.quick:
  Xt,yt,rt,dt,nt=load(A.ton,'type',TON_DROP);ep=O/'ton_raw.csv'
  for s in SEEDS[:3]:
   for meth in ['fedavg_full','entropy_al','balanced_al','fedssal']:
    t=time.time();r=run(Xt,yt,s,.5,meth,O/'ton_runs',A.rounds);appendrow(ep,r);print('DONE TON',s,meth,round(r['macro_f1'],5),round(time.time()-t,1),flush=True)
  E=pd.read_csv(ep);summarize(E).to_csv(O/'ton_summary.csv',index=False);meta.update(ton_raw=rt,ton_duplicates_removed=dt,ton_clean_rows=nt,ton_features=Xt.shape[1],ton_classes=len(np.unique(yt)));json.dump(meta,open(O/'metadata.json','w'),indent=2)
 print('ALL_DONE',flush=True)
if __name__=='__main__':main()
