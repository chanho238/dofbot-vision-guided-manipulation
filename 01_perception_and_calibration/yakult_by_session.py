# 녹화(묶음)별 야쿠르트 결과: python yakult_by_session.py weights_v2.pt runs\segment\v3a\weights\best.pt
import glob, os, re, sys, collections, numpy as np, cv2
from ultralytics import YOLO
names=['blue_zone','carton','green_zone','gripper','paper_ball','red_zone','snack_wrapper','vinyl_bag','yakult','yogurt_cup']
def box(p): return [*p.min(0), *p.max(0)]
def iou(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0])); ih=max(0,min(a[3],b[3])-max(a[1],b[1])); i=iw*ih
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
D=os.environ.get('YOLO_DATA', './dataset')
for wname in sys.argv[1:]:
    m=YOLO(wname); res=collections.defaultdict(collections.Counter); conf_y=[]
    for sp in ['test','valid']:
        for ip in sorted(glob.glob(f'{D}/{sp}/images/*.jpg')):
            ip=ip.replace('\\','/')
            s=re.match(r'(.+?_\d{8}_\d{6})',os.path.basename(ip)).group(1)[-6:]
            r=m.predict(ip,conf=0.5,verbose=False)[0]
            P=[(m.names[int(c)],b,float(cf)) for c,b,cf in zip(r.boxes.cls.tolist(),r.boxes.xyxy.tolist(),r.boxes.conf.tolist())]
            lp=ip.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
            for l in open(lp):
                a=l.split()
                if names[int(a[0])]!='yakult': continue
                g=box(np.array(a[1:],float).reshape(-1,2)*640)
                best=max([(iou(g,b),n,cf) for n,b,cf in P if not n.endswith('zone') and n!='gripper'],default=(0,None,0))
                key=best[1] if best[0]>=0.4 else 'miss'
                res[f'{sp}:{s}'][key]+=1
    print('##',wname)
    for k,v in sorted(res.items()): print('  ',k,dict(v))
