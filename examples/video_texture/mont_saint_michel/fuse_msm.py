import sys; sys.argv=['x']
import numpy as np,cv2,time
from dense import K,V
import open3d as o3d
from skimage import measure
from scipy import ndimage as nd
Dz=np.load('msm_depths.npz'); REF=list(range(0,56,5)); S=.42; lo=np.array([-142.,-118.,-1.2]); hi=np.array([132.,98.,172.]); n=np.ceil((hi-lo)/S).astype(int); print(n,n.prod()/1e6)
T=np.zeros(n,np.float16); Wt=np.zeros(n,np.uint8); fr=np.zeros(n,np.uint8); tr=1.8; t0=time.time()
Zs={a:(cv2.medianBlur(np.nan_to_num(Dz[f'z{a}']).astype(np.float32),5),cv2.erode(Dz[f's{a}'].astype(np.uint8),np.ones((3,3)))) for a in REF}
FREE={}
gx,gy=np.meshgrid(np.arange(1920)+.5,np.arange(1080)+.5); RY=np.stack([gx,gy,np.ones_like(gx)],-1)@np.linalg.inv(K).T
for a in REF:
    M=np.array(V[a]['c2w']); d,s=Zs[a]; X=(RY*d[...,None])@M[:3,:3].T+M[:3,3]; on=(d>0)&(X[...,2]>.45)&(X[...,0]>lo[0])&(X[...,0]<hi[0])&(X[...,1]<hi[1])&(s==0)
    on=cv2.morphologyEx(cv2.morphologyEx(on.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5))),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(31,31))); lab,nn=nd.label(on); k=np.bincount(lab.ravel())[1:].argmax()+1; on=nd.binary_fill_holes(lab==k)
    up=(gy<300)&(Dz[f's{a}']==0); lab,_=nd.label(up|on); on=(lab==np.bincount(lab[on]).argmax())&(up|on); on&=~((gy>=300)&~cv2.dilate((d>0).astype(np.uint8)*on.astype(np.uint8),np.ones((13,13))).astype(bool))
    on&=(s==0); FREE[a]=(~on).astype(np.uint8); g=(d>0)&on; ax=((np.array([-7.,41,0])-M[:3,3])@M[:3,:3])[2]                     # depth of the tower axis
    ii=nd.distance_transform_edt(~g,return_distances=False,return_indices=True); d2=np.where(on&~g,d[ii[0],ii[1]],d); cx=gx[on&(gy<12)].mean(); ns=on&~g&(gy<130)&(np.abs(gx-cx)<45); top=(gy<60)&on&(np.abs(gx-cx)<45); d2[ns|top]=ax-1; Zs[a]=(d2.astype(np.float32),s)
np.savez_compressed('msm_masks.npz',**{f'm{a}':1-FREE[a] for a in REF})
ys=lo[1]+np.arange(n[1])*S; zs=lo[2]+np.arange(n[2])*S; YY,ZZ=np.meshgrid(ys,zs,indexing='ij')
print({a:(int(gx[(FREE[a]==0)&(gy<8)].min()),int(gx[(FREE[a]==0)&(gy<8)].max())) if ((FREE[a]==0)&(gy<8)).any() else None for a in REF})
for i in range(n[0]):
    x=lo[0]+i*S; P=np.stack([np.full(YY.size,x),YY.ravel(),ZZ.ravel()],1); num=np.zeros(len(P),np.float32); w=np.zeros(len(P),np.float32); f=np.zeros(len(P),np.uint8)
    for a in REF:
        M=np.array(V[a]['c2w']); q=(P-M[:3,3])@M[:3,:3]; z=q[:,2]; u=(K[0,0]*q[:,0]/z+K[0,2]); v=(K[1,1]*q[:,1]/z+K[1,2]); ok=(u>=0)&(v>=0)&(u<1920)&(v<1080); ui,vi=np.clip(u,0,1919).astype(int),np.clip(v,0,1079).astype(int)
        d=Zs[a][0][vi,ui]; sk=FREE[a][vi,ui]>0; sd=(d-z)/tr; hit=ok&(d>0)&(sd>-1)&~sk; num+=np.where(hit,np.clip(sd,-1,1),0); w+=hit; f+=(ok&sk).astype(np.uint8)
    w_=np.maximum(w,1); t=num/w_; t=np.where(w>0,t,-1.); t=np.where(f>=2,1.,t); T[i]=t.reshape(n[1],n[2]); Wt[i]=((w>=2)|(f>=2)).reshape(n[1],n[2])
print('integrated',time.time()-t0)
del Zs
hz=np.zeros((n[0],n[1]),np.float32)
for i in range(n[0]): q=(Wt[i]>0)&(T[i]<0); hz[i]=np.where(q.any(1),n[2]-1-np.argmax(q[:,::-1],axis=1),0)
q=int(14/S)|1; hc=cv2.morphologyEx(hz,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(q,q))); hc=cv2.erode(hc,np.ones((9,9)))-3/S; J=np.arange(n[1])[:,None]; Zi=np.arange(n[2])[None]
for i in range(n[0]):
    kn=Wt[i]>0; q=kn&(T[i]<0); last=np.maximum.accumulate(np.where(q,J,-10000),axis=0); t=T[i]; t[~kn]=-1; t[~kn&((J-last)*S>12)&(Zi>hc[i][:,None])]=1; T[i]=t
del Wt
bz=int(2.7/S)+3; T[:,:,1:bz]=np.where((T[:,:,bz]<0)&(np.array(nd.binary_opening(T[:,:,bz+3]<0,iterations=2)))[:,:],-1,1)[:,:,None]; T[:,:,0]=1; T[0]=1;T[-1]=1;T[:,0]=1;T[:,-1]=1;T[:,:,-1]=1
T=T.astype(np.float32); nd.gaussian_filter(T,.6,output=T)
v,fc,_,_=measure.marching_cubes(T,0.); v=v*S+lo; print('mesh',len(v),len(fc))
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(fc[:,::-1].astype(np.int32)))
c,cn,_=m.cluster_connected_triangles(); c,cn=np.array(c),np.array(cn); m.remove_triangles_by_mask(cn[c]<900); m.remove_unreferenced_vertices(); m.orient_triangles()if 0 else None; m.compute_vertex_normals(); print(len(m.vertices),len(m.triangles),time.time()-t0)
o3d.io.write_triangle_mesh('msm_mesh.ply',m)
