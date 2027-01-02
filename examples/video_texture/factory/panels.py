from afac import *
import open3d as o3d
PAN={'board A':(19,[(16,347),(279,380),(283,641),(19,733)]),'board B':(19,[(281,384),(380,404),(393,606),(287,639)]),'red panel':(19,[(1506,432),(1834,417),(1838,661),(1493,617)]),'white panel':(43,[(1201,448),(1614,426),(1534,856),(1149,641)]),'green panel':(43,[(1596,566),(1732,582),(1707,932),(1540,858)])}
def fit():
    out={}
    for n,(i,q) in PAN.items():
        q=np.array(q,float); R,C=cam(i); P=[]
        for j in (i-1,i+1,i-3,i+3):
            Z=np.load(f'facz1/{j}.npy'); Rj,Cj=cam(j); X=((RAY*Z[...,None])[::3,::3]@Rj.T+Cj).reshape(-1,3); p=(X-C)@R; z=np.maximum(p[:,2],.1); uv=np.c_[K[0,0]*p[:,0]/z+K[0,2],K[1,1]*p[:,1]/z+K[1,2]].astype(np.float32); c=q.mean(0); qi=(c+(q-c)*.8).astype(np.float32).reshape(-1,1,2); m=(p[:,2]>.2)&(uv[:,0]>0)&(uv[:,0]<1920)&(uv[:,1]>0)&(uv[:,1]<1080); I=np.where(m)[0]; I=[k for k in I if cv2.pointPolygonTest(qi,(float(uv[k,0]),float(uv[k,1])),False)>0]; P.append(X[I])
        P=np.concatenate(P); r=np.random.default_rng(0); best=None
        for _ in range(400):
            a=P[r.choice(len(P),3,replace=False)]; nn=np.cross(a[1]-a[0],a[2]-a[0]); nn/=np.linalg.norm(nn)+1e-9; s=(np.abs((P-a[0])@nn)<.04).sum()
            if best is None or s>best[0]: best=(s,nn,a[0])
        k=np.abs((P-best[2])@best[1])<.05; c=P[k].mean(0); nn=np.linalg.svd(P[k]-c,full_matrices=False)[2][2]; d=(np.c_[q,np.ones(4)]@np.linalg.inv(K).T)@R.T; t=((c-C)@nn)/(d@nn); Q=C+d*t[:,None]; out[n]=(Q,nn,c); print(n,'inliers',round(k.mean(),2),Q.round(2).tolist())
    return out
def apply(m,quad):
    S=fit(); P=np.asarray(m.vertices); kill=np.zeros(len(P),bool); add=[]
    for n,(Q,nn,c) in S.items():
        e=(Q[1]-Q[0]+Q[2]-Q[3]); e/=np.linalg.norm(e); f=np.cross(nn,e); f/=np.linalg.norm(f); f=f if f[2]>0 else -f; qs=Q@e; qt=Q@f; C=cam(PAN[n][0])[1]; sgn=np.sign((C-c)@nn); dd=((P-c)@nn)*sgn; g=.05 if n=='green panel' else .11
        kill|=(dd>-.07)&(dd<.2)&(P@e>qs.min()-g)&(P@e<qs.max()+g)&(P@f>qt.min()-.02)&(P@f<qt.max()+g)
        add.append(quad(*Q,90,60)); k=Q.mean(0); u=(Q-k)@e; v=(Q-k)@f; B=Q+np.sign(u)[:,None]*e*(g+.02)+np.where(v>0,g+.02,0)[:,None]*f-nn*sgn*.075; add.append(quad(*B,90,60))      # skirt: what shows just past the panel's edge
    m.remove_vertices_by_mask(kill)
    for v,fa in add: m+=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(fa.astype(np.int32)))
    return m
