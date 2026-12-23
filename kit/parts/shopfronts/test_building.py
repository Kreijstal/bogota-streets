"""Whole buildings: closed, finite, right winding, inside bounds, deterministic, and the triangle table."""
import sys; sys.dont_write_bytecode=True
import numpy as np, shapely as sh, collections, json, part as k
class P:
    def __init__(s): s.parts=collections.defaultdict(list)
def tris(p): return {m:np.array([np.asarray(t)[:,:] for t in v],float) for m,v in p.parts.items()}
CASES=dict(house=(sh.box(0,0,6,12),2,'south',True),mixed=(sh.box(0,0,7,16),4,'inner',True),apartment=(sh.box(0,0,18,16),6,'north',False),tower=(sh.box(0,0,28,24),16,'center',False),warehouse=(sh.box(0,0,22,38),1,'inner',True))
table={}
for kind,(poly,fl,dist,row) in CASES.items():
    x1,z1=poly.bounds[2:]; faces=k.given_faces([((0,z1),(x1,z1),'main')]+([] if row else [((x1,0),(x1,z1),'side')])); hid=(lambda a,b,n,h:abs(n[0])>.9) if row else None   # terraced types have equal neighbours
    for det in ('near','middle','far'):
        N=[]
        for i in range(60):
            lot=f'0060{i}'; p=P(); r=k.building(p,[(poly,fl)],3.,lot,dist,faces,det,hidden=hid,kind=kind); q=P(); k.building(q,[(poly,fl)],3.,lot,dist,faces,det,hidden=hid,kind=kind); a,b=tris(p),tris(q)
            assert all(np.array_equal(a[m],b[m]) for m in a) and r['triangles']==sum(map(len,a.values()))
            for m,T in a.items():
                assert np.isfinite(T).all(); X=T[:,:,:3]; c=np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]); A=np.linalg.norm(c,axis=1); assert (A>1e-7).all(),(kind,det,m); cs=np.einsum('ij,ij->i',c/A[:,None],T[:,:,3:6].mean(1)); assert cs.min()>.6,(kind,det,m,cs.min(),X[cs.argmin()])
                assert X[:,:,0].min()>-1.5 and X[:,:,0].max()<x1+1.5 and X[:,:,2].min()>-1.5 and X[:,:,2].max()<z1+1.5 and X[:,:,1].max()<3+3.2*fl+5
                if m==k.MATERIAL:
                    up=X[:,:,1].min(1)>3+3.2; v=T[up][:,:,7].mean(1); assert not ((v>k.ROWS['ground_home']*3.2)&(v<(k.ROWS['ground_north']+1)*3.2)).any()
            N.append(r['triangles'])
        table.setdefault(kind,{})[det]=[int(np.median(N)),max(N)]
print('triangles per building (median, max of 60 lots)'); [print(a,b) for a,b in table.items()]; json.dump(table,open('triangles.json','w'))

# an overhang lower than its building: every storey of the street wall must still be closed, at every level
for det in ('near','middle','far'):
    for jf in (2,3,4):
        for i in range(20):
            p=P(); body=sh.box(0,0,7,12); k.building(p,[(body,4)],0.,f'71{i}','south',k.given_faces([((0,0),(7,0),'main'),((0,-.8),(7,-.8),'main')]),det,over=[(sh.box(0,-.8,7,0),jf)],kind='mixed')
            T=np.array(p.parts[k.MATERIAL]); T=T[(T[:,0,5]<-.99)&(np.abs(T[:,:,2]+T[:,:1,2]*-1).max(1)<.01)&(T[:,:,2].max(1)<.5)]
            seen=sh.union_all(sh.polygons(T[:,:,:2]),grid_size=1e-3); gap=sh.box(.02,0,6.98,k.real_height(12.8,0.,k.storey_scale('south','mixed'))).difference(seen.buffer(.004)).area; assert gap<.01,(det,jf,i,gap)
print('walls above low overhangs closed')
