import csv,glob,sys,os
import numpy as np
def run(folder):
    tot=0; trials=0; fired_trials=[]
    for f in sorted(glob.glob(os.path.join(folder,'trial_*.csv'))):
        rows=list(csv.DictReader(open(f)))
        P=[r for r in rows if r['phase'].startswith('policy')]
        if not P: continue
        trials+=1
        t=np.array([float(r['t_s']) for r in P]); ee=np.array([[float(r['ee_x_mm']),float(r['ee_y_mm']),float(r['ee_z_mm'])] for r in P])
        jaw=np.array([float(r['q5']) for r in P])
        hist=[]; left_until=-1; n=0
        for i in range(len(P)):
            hist.append(i); hist=[j for j in hist if t[i]-t[j]<=1.0]
            if t[i]<left_until:
                if jaw[i]<0.35: left_until=-1
                continue
            if t[i]-t[hist[0]]>=0.95 and jaw[i]>0.40:
                spread=np.max(np.linalg.norm(ee[hist]-ee[i],axis=1))
                if spread<3.0:
                    n+=1; left_until=t[i]+3.0; hist=[]
        if n: fired_trials.append((os.path.basename(f)[6:21],n))
        tot+=n
    return trials,tot,fired_trials
for d in sys.argv[1:]:
    print(d, run(d))
