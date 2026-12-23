"""Checks for part.py. Run: python test_part.py   (add tile ids to also check packed tiles in ./site)"""
import sys; sys.dont_write_bytecode=True
import math, json, itertools
from collections import defaultdict
import numpy as np, shapely as sh
import part as k
class Paint:
    def __init__(s): s.parts=defaultdict(list)
def make(a,b,base,floors,lot,dist,face,**kw): p=Paint(); n=k.facade(p,a,b,base,floors,lot,dist,face,**kw); return n,np.array(p.parts[k.MATERIAL],float).reshape(-1,3,11)
def storey_rows(T): return np.floor(T[:,:,7].mean(1)/3.2+1e-6).astype(int)
names=list(k.ROWS); count=0; worst=0; per=defaultdict(lambda:[0,0.])
for dist,face,L,fl,ang in itertools.product(k.STYLES,('main','corner','side',None),(.4,1.6,2.4,3.3,6.,9.7,24.,61.),(1,2,3,5,9),(0.,.7,2.4)):
    for s in range(3):
        a=np.array([-11400.+s,4300.]); t=np.array([math.cos(ang),math.sin(ang)]); b=a+t*L; lot=f'00{s}{int(L*10)}{fl}'
        n,T=make(a,b,5.,fl,lot,dist,face); n2,T2=make(a,b,5.,fl,lot,dist,face); assert np.array_equal(T,T2) and n==len(T)      # deterministic
        assert np.isfinite(T).all(); P=T[:,:,:3]; c=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); A=np.linalg.norm(c,axis=1); assert (A>1e-7).all(),(dist,L,A.min())
        assert (np.einsum('ij,ij->i',c/A[:,None],T[:,0,3:6])>.999).all()                                                      # winding agrees with normal
        nrm=np.array([-t[1],0,t[0]]); q=P-np.array([a[0],5.,a[1]]); d=q@nrm; x=q[:,:,0]*t[0]+q[:,:,2]*t[1]; y=q[:,:,1]
        assert d.min()>-.46 and d.max()<1.31 and x.min()>-.01 and x.max()<L+.01 and y.min()>-.01 and y.max()<3.2*fl+.01        # bounds
        wall=np.abs(T[:,0,3:6]@nrm-1)<1e-6; on=wall&(np.abs(d).max(1)<1e-6)
        area=(A[on]/2).sum(); assert area<=L*3.2*fl*1.02
        if face is None or L<1.5: assert abs(area-L*3.2*fl)<1e-3*L*fl+1e-6 and not {names[r] for r in storey_rows(T)}&k.GROUND_ROWS      # closed and plain
        up=P[:,:,1].min(1)>5+3.19; r=storey_rows(T[up]); body=np.abs(d[up]).max(1)<1e-6
        assert not {names[i] for i in r[body]}&(k.GROUND_ROWS|{'plain_tile'}) and (r[body]<9).all()                              # never a street row upstairs
        for i in np.flatnonzero(on):                                                                                           # V falls as the wall rises
            o=np.argsort(P[i,:,1]); assert T[i,o[0],7]>T[i,o[2],7]
        proud=d.max(1)>.05; assert ((T[:,:,6]>90)==proud[:,None]).all()                                                        # projecting parts are flagged for BuildingDamage
        assert T[:,:,8:].min()>=0 and T[:,:,8:].max()<=1.36 and T[:,:,7].min()>=0 and T[:,:,7].max()<=51.2
        if L>5: e=per[dist,face]; e[0]+=len(T); e[1]+=L
        count+=1
print(count,'walls ok'); print('triangles per metre, floors 1-9 mean:',{f'{a}/{b}':round(v[0]/v[1],2) for (a,b),v in per.items()})
# the ground-storey panel plus openings must cover the wall: no see-through gaps
for s in range(60):
    n,T=make((0,0),(17.3,0),0.,1,f'9{s}','center','main'); f=T[(T[:,0,5]>.99)&(T[:,:,2].max(1)<.01)]
    cover=sh.union_all(sh.polygons(f[:,:,:2]),grid_size=1e-4); assert sh.box(0,0,17.3,3.2).difference(cover.buffer(.003)).area<1e-3,(s,)
print('street storeys closed')
# street rule on a drawn block: road south, neighbour west, courtyard inside
house=sh.Polygon([(0,0),(8,0),(8,12),(0,12)],[[(3,5),(5,5),(5,8),(3,8)]]); west=sh.box(-8,0,0,12); back=sh.box(0,13,8,24); road=sh.box(-50,14+12,50,34); south=sh.box(-50,-12,50,-4)
S=k.StreetIndex([south,road],[house,west,back],[(sh.LineString([(-50,-8),(50,-8)]),True)]); ring=np.array(sh.orient_polygons(house,exterior_cw=True).exterior.coords); A,B=ring[:-1],ring[1:]; got={}
for a,b,f in zip(A,B,S.classify(A,B)): got[tuple(np.round((a+b)/2,1))]=f
assert got=={(4.,0.):'main',(0.,6.):None,(4.,12.):None,(8.,6.):None},got
h=np.array(sh.orient_polygons(house,exterior_cw=True).interiors[0].coords); assert S.classify(h[:-1],h[1:])==[None]*4; print('street rule ok')
p=Paint(); body=sh.box(0,0,8,12); jut=sh.box(0,-.9,8,0); n=k.overhang(p,jut,0.,3,'77','south',S.classify,body); T=np.array(p.parts[k.MATERIAL]); assert n==len(T) and T[:,:,1].min()>=3.19 and (T[:,:,6]>90).all(); P=T[:,:,:3]; c=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); assert (np.einsum('ij,ij->i',c,T[:,0,3:6])>0).all(); print('overhang ok',n,'triangles')
if len(sys.argv)>1:
    sys.path[:0]=['/opt/bogota/project/src/tools/corridor','/opt/bogota/project/src/prep/corridor']
    from pathlib import Path; from roadside_fixtures import read_glb; from intersection_surfaces import mesh_arrays,packed_array
    for t in sys.argv[1:]:
        doc,raw=read_glb(Path(f'site/build/assets/corridor/{t}.glb.gz')); n=0; bad=0; kit=0
        for node,q in [(a,q) for a in doc['nodes'] if 'mesh' in a for q in doc['meshes'][a['mesh']]['primitives']]:
            name=doc['materials'][q['material']]['name']
            if not name.startswith('building.') or name=='building.roof': continue
            v,ix=mesh_arrays(doc,raw,q,np.array(node['scale']),np.array(node['translation'])); T=v[ix]; w=np.abs(T[:,:,4]).max(1)<.02; T=T[w]; dy=T[:,:,1]-T[:,:1,1]; j=np.abs(dy).argmax(1); i=np.arange(len(T)); m=np.abs(dy[i,j])>.02
            bad+=int((((T[i,j,7]-T[i,0,7])*dy[i,j]>0)&m).sum()); n+=int(m.sum())
            kit+=len(ix)*(name==k.MATERIAL)
            if name==k.MATERIAL: assert 'COLOR_0' in q['attributes'] and np.isfinite(packed_array(doc,raw,q['attributes']['COLOR_0'])).all()
        print(t,n,'wall triangles, upside down:',bad,'| kit triangles',kit); assert kit and not bad
