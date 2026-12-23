"""Regressions from the photo comparison: no holes at partly overhung fronts, windows on set-back storeys, checked colours reach blank walls."""
import sys; sys.dont_write_bytecode=True
import numpy as np, shapely as sh, collections, part as k
class P:
    def __init__(s): s.parts=collections.defaultdict(list)
road=sh.box(-50,-14,60,-6)
def street(polys,owners,tops): return k.StreetIndex([road],polys,[(sh.LineString([(-50,-10),(60,-10)]),False)],owners,tops)
def front(p,z,x0,x1,top):   # closed area of the wall plane z facing the road; recessed glass counts
    T=np.array([np.asarray(t,float) for t in p.parts[k.MATERIAL]]); T=T[(T[:,0,5]<-.99)&(T[:,:,2].min(1)>z-.3)&(T[:,:,2].max(1)<z+.6)]
    return sh.box(x0+.02,0,x1-.02,top).difference(sh.union_all(sh.polygons(T[:,:,:2]),grid_size=1e-3).buffer(.004)).area
body=sh.box(0,0,12,10); s=street([body],['1'],[9.6]); over=[(sh.box(0,-.8,5,0),3)]
for det in ('near','middle','far'):   # overhang along part of one straight edge: the rest of the wall must stay closed
    p=P(); k.building(p,[(body,3)],0.,'1','inner',s.classify,det,over=over,kind='mixed',upper=s.upper); assert front(p,0,5,12,9.6)<.02,(det,front(p,0,5,12,9.6))
back=sh.box(0,1,12,12); low=sh.box(0,0,12,1); s=street([back,low],['2','2'],[9.6,3.2])   # one-storey porch in front of a three-storey house
assert s.classify([(12,1)],[(0,1)])==[None]; assert s.upper([(12,1)],[(0,1)],'2',9.6)==['side'],s.upper([(12,1)],[(0,1)],'2',9.6)
other=sh.box(0,-3,12,0.99); s=street([back,other],['2','9'],[9.6,3.2]); assert s.upper([(12,1)],[(0,1)],'2',9.6)==[None]   # party wall above a lower neighbour stays blank
k.LOTS['77']=dict(colour='#1f3a6e',blank=True); K=k.look('77','south',2); assert K['raw'][1]==K['colour']
p=P(); s=street([body],['77'],[6.4]); k.building(p,[(body,2)],0.,'77','inner',s.classify,'near',kind='house',upper=s.upper); y,x=k.CELLS['window'][1],k.CELLS['window'][0]; T=np.array([np.asarray(t,float) for t in p.parts[k.MATERIAL]]); u,v=T[:,:,6].mean(1)%k.OUT*k.PX,T[:,:,7].mean(1)*k.PX; n=((u>x)&(u<x+192)&(v>y)&(v<y+192)).sum(); assert n==0,n
print('split, set-back and blank walls ok')
