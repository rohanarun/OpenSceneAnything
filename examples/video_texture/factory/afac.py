import numpy as np,cv2
from dfac import *
from scipy.spatial import cKDTree
pt=np.load('runs/factory/points.npz')['xyz']; os.makedirs('facz',exist_ok=True); IDX=list(range(0,87,2))
def cam(i): M=np.array(V[i]['c2w']); return M[:3,:3],M[:3,3]
def sparse(i):
    R,C=cam(i); q=(pt-C)@R; z=q[:,2]; u=K[0,0]*q[:,0]/z+K[0,2]; v=K[1,1]*q[:,1]/z+K[1,2]; m=(z>.3)&(z<40)&(u>4)&(v>4)&(u<1915)&(v<1075); return u[m],v[m],z[m]
gx,gy=np.meshgrid(np.arange(1920)+.5,np.arange(1080)+.5); RAY=np.stack([gx,gy,np.ones_like(gx)],-1)@np.linalg.inv(K).T
if __name__=='__main__':
    for i in IDX:
        d=np.load(f'facd/r{i}.npy')[1].astype(np.float32); u,v,z=sparse(i); D=d[v.astype(int),u.astype(int)]; y=1/z; m=np.ones(len(z),bool)
        for it in range(12):
            w=z[m]**1.; A=np.c_[D[m],np.ones(m.sum())]; k=np.linalg.lstsq(A*w[:,None],y[m]*w,rcond=None)[0]; r=(D*k[0]+k[1])*z-1; s=1.48*np.median(np.abs(r[m])); m=np.abs(r)<max(2.5*s,.03)
        # local correction: nearby solved points of similar depth pull the surface onto them (coarse grid, edge aware)
        lin=np.maximum(d*k[0]+k[1],1/45.); R,C=cam(i); g=lin[4::8,4::8]; yy,xx=np.mgrid[4:1080:8,4:1920:8]; ok=np.abs(r)<.35; lz=np.log(np.maximum(lin,1e-3)); f=8.
        P=np.c_[u[ok]/110,v[ok]/110,lz[v.astype(int),u.astype(int)][ok]/.10]; T=cKDTree(P); res=np.log(y[ok])-lz[v.astype(int),u.astype(int)][ok]
        q=np.c_[xx.ravel()/110,yy.ravel()/110,np.log(g).ravel()/.10]; dd,ii=T.query(q,k=24); w=np.exp(-.5*dd**2)+1e-9; rs=res[ii]; med=np.median(rs,1,keepdims=True); w*=np.exp(-.5*((rs-med)/.05)**2); cor=(w*rs).sum(1)/(w.sum(1)+.15); cor=cor.reshape(g.shape).astype(np.float32)
        # joint upsampling keeps the correction on its own side of depth edges
        e=cv2.resize(cor,(1920,1080),interpolation=cv2.INTER_LINEAR); Z=np.exp(-(lz+e)).astype(np.float32); X=(RAY*Z[...,None])@R.T+C; fl=(np.abs(X[...,2])<.13+.012*Z)&(gy>560); zf=-C[2]/(RAY@R.T)[...,2]; Z=np.where(fl&(zf>0),zf,Z).astype(np.float32); np.save(f'facz/{i}.npy',Z.astype(np.float32))
        if i%10==0: print(i,'pts',len(z),'inl',round(m.mean(),2),'rms',round(float(np.sqrt(np.mean(r[m]**2))),4),'after',round(float(np.median(np.abs(np.log(Z[v.astype(int),u.astype(int)]*y)))),4))
    def cons(a,b):
        Ra,Ca=cam(a); Rb,Cb=cam(b); Za=np.load(f'facz/{a}.npy'); Zb=np.load(f'facz/{b}.npy'); X=((RAY*Za[...,None])[::6,::6]@Ra.T+Ca).reshape(-1,3); q=(X-Cb)@Rb; z=q[:,2]; u=K[0,0]*q[:,0]/z+K[0,2]; v=K[1,1]*q[:,1]/z+K[1,2]; m=(z>.2)&(u>0)&(v>0)&(u<1920)&(v<1080); e=Zb[v[m].astype(int),u[m].astype(int)]/z[m]-1; return np.median(np.abs(e)).round(4),(np.abs(e)<.05).mean().round(3)
    for a,b in ((10,20),(20,40),(40,50),(40,70),(60,78)): print(a,b,cons(a,b))
