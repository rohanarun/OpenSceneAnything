import sys; sys.argv=['x']
import numpy as np,cv2,open3d as o3d,json,glob,warnings; warnings.filterwarnings('ignore')
from dense import K,V,get
import scipy.sparse as sp
import os; os.makedirs('tex_msm',exist_ok=True); TV=[0,9,18,28,37,46,55]; json.dump({'size':[1920,1080],'t':[f't{a}.png' for a in TV],'b':[f'b{a}.png' for a in TV]},open('tex_msm/names.json','w')); m=o3d.io.read_triangle_mesh('msm_mesh.ply'); q=np.asarray(m.vertices); m.remove_vertices_by_mask((q[:,2]>85.5)&(q[:,0]>-61)&(q[:,0]<61)&(q[:,1]>-5)&(q[:,1]<75)); mf=o3d.io.read_triangle_mesh('msm_fine.ply'); q=np.asarray(mf.vertices); mf.remove_vertices_by_mask((q[:,2]<84.9)|(q[:,0]<-61.3)|(q[:,0]>61.3)|(q[:,1]<-5.3)|(q[:,1]>75.3)); m=m+mf
from tsk import skymask
def axis():
    """Tower axis from the spire's centre line seen in several frames: least squares on the horizontal rays."""
    A=np.zeros((2,2)); b=np.zeros(2)
    for a in (0,9,18,28,37,46,55):
        sk=skymask(get(a)); M=np.array(V[a]['c2w'])
        for y in (4,12,20):
            x=np.where(~sk[y,880:1040])[0]+880; d=M[:3,:3]@np.linalg.inv(K)@np.array([(x[0]+x[-1])/2+.5,y+.5,1]); n_=np.array([-d[1],d[0]])/np.hypot(d[0],d[1]); A+=np.outer(n_,n_); b+=n_*(n_@M[:2,3])
    return np.linalg.solve(A,b)
def spire(a=28):
    AX=axis(); print('axis',AX); sk=skymask(get(a)); M=np.array(V[a]['c2w']); ax=((np.array([*AX,135.])-M[:3,3])@M[:3,:3])[2]; pr=[]
    for y in range(2,64,2):
        x=np.where(~sk[y,880:1040])[0]+880
        if len(x)<3: continue
        c=(x[0]+x[-1])/2; X=M[:3,:3]@(np.linalg.inv(K)@np.array([c+.5,y+.5,1])*ax)+M[:3,3]; pr.append((X[0],X[1],X[2],(x[-1]-x[0]+1)/2*ax/K[0,0]))
    pr=np.array(pr); t=pr[0]; pr=np.r_[[[t[0],t[1],t[2]+22,.03]],[[t[0],t[1],t[2]+.4,t[3]]],pr]; n=24; th=np.arange(n)*2*np.pi/n; cx,cy=AX
    v=np.concatenate([np.c_[cx+r*np.cos(th),cy+r*np.sin(th),np.full(n,z)] for _,_,z,r in pr]); f=[]
    for i in range(len(pr)-1):
        for j in range(n): a_,b_=i*n+j,i*n+(j+1)%n; f+=[(a_,a_+n,b_),(b_,a_+n,b_+n)]
    print('spire z',pr[-1,2],pr[2,2],'r',pr[2,3],pr[-1,3]); return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(np.array(f,np.int32)))
m=m+spire(); P=np.asarray(m.vertices).astype(np.float32); F=np.asarray(m.triangles); m.compute_vertex_normals(); N=np.asarray(m.vertex_normals); N=N*np.sign(((cams:=np.array(V[28]['c2w'])[:3,3]-P)*N).sum(1).clip(-1e9).mean()+0*0+((cams*N).sum(1)>0).mean()-.5) if 0 else N
mk=np.load('msm_masks.npz'); sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
def cam(a): M=np.array(V[a]['c2w']); return M[:3,:3],M[:3,3]
def proj(P,a): R,C=cam(a); q=(P-C)@R; return K[0,0]*q[:,0]/q[:,2]+K[0,2],K[1,1]*q[:,1]/q[:,2]+K[1,2],q[:,2]
def vis(P,a,eps=1.2):
    C=cam(a)[1]; d=P-C; L=np.linalg.norm(d,axis=1); r=np.c_[np.broadcast_to(C,P.shape),d/L[:,None]].astype(np.float32); t=sc.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy(); return t>L-eps
def inside(u,v,m=6): return np.clip(np.minimum(np.minimum(u,1920-u),np.minimum(v,1080-v)+(v<540)*200)/60,0,1)
def wm(u,v): return 1-((u>22)&(u<186)&(v>942)&(v<1054)).astype(np.float32)
def skymask(im):
    """Sky: bright/smooth region connected to the top edge; the island silhouette is kept sharp."""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    col=cv2.GaussianBlur(im.astype(np.float32),(0,0),40); # row-wise sky model from the two side bands
    L=im[:,20:330].astype(np.float32).mean(1); R=im[:,1500:1900].astype(np.float32).mean(1); x=np.linspace(0,1,1920)[None,:,None]; m=L[:,None]*(1-x)+R[:,None]*x
    d=np.abs(im.astype(np.float32)-m).max(-1); s=((d<38)|((g>150)&(d<75)))&(np.arange(1080)[:,None]<300); lab,n=nd.label(s); keep=np.unique(lab[0]); keep=keep[keep>0]; return np.isin(lab,keep)
from scipy import ndimage as nd
W=[]
z0=P[:,2]>165; 
if (N[(P[:,1]<-100)][:,1]).mean()>0: N=-N
for a in TV:
    u,v,z=proj(P,a); d=cam(a)[1]-P; d/=np.linalg.norm(d,axis=1,keepdims=True); c=np.clip((N*d).sum(1),.02,1); W.append(vis(P,a)*c**1.5*inside(u,v)*wm(u,v)*(1.25 if a==28 else 1))
W=np.stack(W,1).astype(np.float32); n=len(P); e=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; A=sp.csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),(n,n)); A=A+A.T; A.data[:]=1; A=sp.diags(1/np.maximum(A.sum(1).A1,1))@A
seen=W.max(1)>.01; print('seen',seen.mean()); X=W/np.maximum(W.max(1,keepdims=True),1e-6); X=np.where(seen[:,None],X**6,0)
for _ in range(25): X=.5*X+.5*(A@X)            # blend between views over a few metres
X=X*(W>.003)+1e-5*(W>.003); 
for _ in range(60):                              # unseen skin takes the nearest seen mix
    q=A@X; bad=X.sum(1)<1e-9; X[bad]=q[bad]
X[X.sum(1)<1e-12,3]=1; X/=X.sum(1,keepdims=True)
# ground plane and sky sphere: polar grids
def grid(r,az,z): r,az=np.meshgrid(r,az,indexing='ij'); return np.stack([r*np.cos(az),r*np.sin(az),np.full(r.shape,z)],-1)
def faces(a,b): i=np.arange(a*b).reshape(a,b); return np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4)
def bgw(P):
    inside=lambda u,v: np.clip(np.minimum(np.minimum(u,1920-u),np.minimum(v,1080-v)+(v<540)*200)/12,0,1)
    w=[]
    for a in TV: u,v,z=proj(P,a); w.append((z>1)*inside(u,v)*wm(u,v)*(3. if a==28 else 1)*vis(P,a,3.).clip(.02,1))
    w=np.stack(w,1)+1e-6*np.array([1,1,1,5,1,1,1]); w=w/w.max(1,keepdims=True); w=w**5; return (w/w.sum(1,keepdims=True)).astype(np.float32)
az=np.linspace(-np.pi,np.pi,721); r=np.r_[np.linspace(0,420,211),np.geomspace(430,60000,130)]; g=grid(r,az,0.); G=(g.reshape(-1,3).astype(np.float32),faces(*g.shape[:2]))
el=np.radians(np.r_[-.6,np.linspace(-.3,30,120)]); e2,a2=np.meshgrid(el,az,indexing='ij'); R0=59000; s=np.stack([np.cos(e2)*np.cos(a2),np.cos(e2)*np.sin(a2),np.sin(e2)],-1)*R0+[0,0,60]; Sk=(s.reshape(-1,3).astype(np.float32),faces(*s.shape[:2]))
np.savez('msm_scene.npz',P=P,F=F.astype(np.int32),W=X.astype(np.float32),GP=G[0],GF=G[1],GW=bgw(G[0]),SP=Sk[0],SF=Sk[1],SW=bgw(Sk[0]),C=np.array([V[a]['c2w'] for a in TV]),K=K)
for a in TV:
    im=get(a); cv2.imwrite(f'tex_msm/t{a}.png',im)
    gy,gx=np.mgrid[0:1080,0:1920]; rr=sc.create_rays_pinhole(o3d.core.Tensor(K),o3d.core.Tensor(np.linalg.inv(np.array(V[a]['c2w']))),1920,1080); hit=np.isfinite(sc.cast_rays(rr)['t_hit'].numpy()).astype(np.uint8)
    sky=skymask(im); ms=cv2.dilate(hit,np.ones((5,5)))>0; ms[:300]|=cv2.dilate((~sky[:300]).astype(np.uint8),np.ones((11,11)))>0
    wmk=(gx>22)&(gx<186)&(gy>942)&(gy<1054); full=ms|wmk; ii=nd.distance_transform_edt(full,return_indices=True); near=im[ii[1][0],ii[1][1]].astype(np.float32); near=cv2.blur(near,(25,5)); dst=ii[0]
    out=im.astype(np.float32); row=out.copy()
    for y in range(1080):
        x=np.where(ms[y])[0]
        if len(x)==0: continue
        x0,x1=max(x[0]-1,0),min(x[-1]+1,1919); L=out[y,max(0,x0-25):x0+1].mean(0); Rr=out[y,x1:x1+25].mean(0); t=np.linspace(0,1,x1-x0+1)[:,None]; row[y,x0:x1+1]=L*(1-t)+Rr*t
    row=cv2.GaussianBlur(row,(0,0),5); al=np.clip((dst-30)/40,0,1)[...,None]; al=np.where((gy<330)[...,None],1.,al); al=np.where(wmk[...,None],0,al); out=np.where(full[...,None],near*(1-al)+row*al,out); cv2.imwrite(f'tex_msm/b{a}.png',out)
print('done')
