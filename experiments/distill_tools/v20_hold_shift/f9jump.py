"""쥐기 전 큐브 추정이 처음 위치에서 얼마나 벗어났는지 + 그 순간 YOLO 박스 면적 변화. 사용: python -I f9jump.py <dir> <jsonl>"""
import csv, sys, json, math, os
for l in open(sys.argv[2]):
    R=json.loads(l)
    rows=list(csv.DictReader(open(os.path.join(sys.argv[1],'trial_'+R['name']+'.csv'))))
    pol=[r for r in rows if r['phase']=='policy']
    if not pol: continue
    t0=float(pol[0]['t_s'])
    c0=(float(pol[0]['cube_x_mm']),float(pol[0]['cube_y_mm']))
    areas=[float(r['det_area']) for r in pol[:40] if r['det_used']=='1' and float(r['det_area'] or 0)>0]
    a0=sorted(areas)[len(areas)//2] if areas else 0
    mx=(0,None,None)
    for r in pol:
        if r['hold']=='1': break
        c=(float(r['cube_x_mm']),float(r['cube_y_mm'])); d=math.dist(c,c0)
        if d>mx[0]: mx=(d,float(r['t_s'])-t0,float(r['det_area'] or 0))
    ok = R['end_kind']=='success_stop' and (R.get('margin') or -99)>=0
    print(f"{R['name'][9:]} {'OK ' if ok else 'X  '} c0({c0[0]:5.1f},{c0[1]:+6.1f}) pre-hold maxjump {mx[0]:5.1f} mm @t{mx[1] if mx[1] is None else round(mx[1],1)} area {mx[2]} (ref {a0:.0f}) nh{R['n_hold']} m{R.get('margin')}")
