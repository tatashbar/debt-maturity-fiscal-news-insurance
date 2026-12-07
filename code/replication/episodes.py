"""Episode screens, not identified counterfactuals or estimates of beliefs."""
import numpy as np,json
from timing import basis
from empirical import t,g,z
beta=.97;n,c,H,ng,b=basis()
C=2*b*ng;D=2*H*(1-ng)
def analyze(name,arrival,cut,years,mode,target='g_over_potential'):
 i=int(np.where(t==arrival)[0][0]); ix=np.arange(i,i+4*years)
 # Use all past transactions to avoid choosing a post-event base.
 series=g if target=='g_over_potential' else g/(v_real_over_potential())
 y=series[ix].reshape(-1,4).mean(axis=1)
 if mode=='last_four':base=np.repeat(np.mean(series[i-4:i]),years)
 elif mode=='last_eight':base=np.repeat(np.mean(series[i-8:i]),years)
 elif mode=='pretrend':
    trend=np.polyfit(np.arange(-20,0),series[i-20:i],1)
    base=np.polyval(trend,np.arange(4*years)).reshape(-1,4).mean(axis=1)
 else:raise ValueError(mode)
 a=y-base; j=int(np.argmax(a)); peak=float(a[j]); assert peak>0
 PV=float(sum(beta**l*x for l,x in enumerate(a)))
 A=np.array([C*PV+D*x for x in a])
 tail=a[j+1:];worst=float(min(tail)) if len(tail) else None
 wt=beta**np.arange(years)
 # Add a common increment to the assumed counterfactual along the fixed
 # clock. This is the exact tipping baseline for this window only.
 gap=float(A.min()/(C*wt.sum()+D))
 raw_decline=(y[j]-min(y[j+1:])) if j+1<len(y) else 0
 return dict(name=name,start=arrival,years=years,mode=mode,measure=target,levels=y.tolist(),baseline=base.tolist(),deviations=a.tolist(),
      peak_year=j,peak_gap=peak,minimum_post_peak=worst,naive_peak_to_trough_ratio=float(raw_decline/peak) if worst is not None else None,
      signed_trough_fraction=worst/peak if worst is not None else None,scores=(A/peak).tolist(),pv_over_peak=PV/peak,span=bool(min(A)<0<max(A)),
      tipping_uniform_baseline_shift=gap,demob_news_scaled=float(z[int(np.where(t==cut)[0][0])]))
def v_real_over_potential():
 from empirical import v,pot
 return v['rgdp']/pot
if __name__=='__main__':
 episodes=[('World War II',1940.25,1945.5),('Korea',1950.5,1953.5)]
 arr=[analyze(*ep,L,m,target) for ep in episodes for L in (6,8,10) for m in ('last_four','last_eight','pretrend')
          for target in ('g_over_potential','g_over_actual')]
 print(json.dumps(arr,indent=2))
