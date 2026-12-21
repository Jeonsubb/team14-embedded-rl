import csv, glob, os, re
D='/tmp/hs/eqt'
def rows(p):
    r=list(csv.reader(open(p)))
    h=r[0]; i=h.index('loop_ms') if 'loop_ms' in h else None
    return [[v for j,v in enumerate(x) if j!=i] for x in r[1:]]
def sim(lab,sd):
    t=open(f'{D}/{lab}_{sd}.txt',errors='ignore').read()
    m=re.search(r'\[SIM\].*',t); ok=bool(m and '복귀 후' in m.group(0) and re.search(r'복귀 후 \([^)]*\) 목표안=True',m.group(0)))
    return ok, t.count('[EXPLORE]'), bool(m)
same=diff=0; dl=[]; ok_new=ok_old0=ok_old3=0; expl_trials=0; expl_tot=0; o3diff=0; n=0
for sd in range(80):
    a=f'{D}/csv/old0_{sd}.csv'; b=f'{D}/csv/new_{sd}.csv'; c=f'{D}/csv/old3_{sd}.csv'
    if not (os.path.exists(a) and os.path.exists(b) and os.path.exists(c)): continue
    n+=1
    if rows(a)==rows(b): same+=1
    else: diff+=1; dl.append(sd)
    if rows(a)!=rows(c): o3diff+=1
    s0=sim('old0',sd); s1=sim('new',sd); s3=sim('old3',sd)
    ok_old0+=s0[0]; ok_new+=s1[0]; ok_old3+=s3[0]
    if s3[1]: expl_trials+=1; expl_tot+=s3[1]
print(f'seeds {n}: new==old(stall off) {same}, differ {diff} {dl[:10]}')
print(f'success (cube in goal after return): old_stall_off {ok_old0}, new {ok_new}, old_as_tested {ok_old3}')
print(f'old_as_tested: explore fired in {expl_trials} trials ({expl_tot} times); trajectories differing from stall-off: {o3diff}')
