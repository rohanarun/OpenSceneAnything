import time,gc
from afac import *
import open3d as o3d
from skimage import measure
from scipy import ndimage as nd
S=.036; lo=np.array([-11.8,-18.6,-.08]); hi=np.array([11.9,10.2,8.75]); n=np.ceil((hi-lo)/S).astype(int); print(n,n.prod()/1e6); t0=time.time()
T=np.zeros(n,np.float16); Wt=np.zeros(n,bool); REF=list(range(0,87,4)); Zs={a:np.load(f'facz/{a}.npy') for a in REF}
def edge(z): g=cv2.morphologyEx(z,cv2.MORPH_GRADIENT,np.ones((3,3)))/z; return (g>.12)
ED={a:cv2.dilate(edge(Zs[a]).astype(np.uint8),np.ones((3,3)))>0 for a in REF}
ys=lo[1]+np.arange(n[1])*S; zs=lo[2]+np.arange(n[2])*S; YY,ZZ=np.meshgrid(ys,zs,indexing='ij'); YY,ZZ=YY.ravel().astype(np.float32),ZZ.ravel().astype(np.float32)
for i in range(n[0]):
    x=lo[0]+i*S; num=np.zeros(len(YY),np.float32); w=np.zeros(len(YY),np.float32)
    for a in REF:
        R,C=cam(a); R=R.astype(np.float32); dx,dy,dz=np.float32(x-C[0]),YY-np.float32(C[1]),ZZ-np.float32(C[2]); z=dx*R[0,2]+dy*R[1,2]+dz*R[2,2]; ok=z>.25; zz=np.where(ok,z,1); u=K[0,0]*(dx*R[0,0]+dy*R[1,0]+dz*R[2,0])/zz+K[0,2]; v=K[1,1]*(dx*R[0,1]+dy*R[1,1]+dz*R[2,1])/zz+K[1,2]; ok&=(u>1)&(v>1)&(u<1918)&(v<1078); j=np.where(ok)[0]
        if len(j)==0: continue
        ui,vi=u[j].astype(int),v[j].astype(int); d=Zs[a][vi,ui]; tr=.07+.022*z[j]; sd=(d-z[j])/tr; h=sd>-1; j,sd=j[h],sd[h]; ww=1/(z[j]**2+.3)*np.where(ED[a][vi[h],ui[h]],.15,1)*np.where(sd>1,.35,1); num[j]+=ww*np.minimum(sd,1); w[j]+=ww
    k=w>0; T[i]=np.where(k,num/np.maximum(w,1e-9),-1).reshape(n[1],n[2]); Wt[i]=k.reshape(n[1],n[2])
    if i%150==0: print(i,round(time.time()-t0),flush=True)
del Wt,Zs,ED; gc.collect(); iz=int((0-lo[2])/S)+1; T[:,:,:iz]=-1
T=T.astype(np.float32); nd.gaussian_filter(T,.7,output=T); v,f,_,_=measure.marching_cubes(T,0.); del T; gc.collect(); v=v*S+lo; print('mesh',len(v),len(f))
m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(f[:,::-1].astype(np.int32))); c,cn,_=m.cluster_connected_triangles(); c,cn=np.array(c),np.array(cn); m.remove_triangles_by_mask(cn[c]<800); m.remove_unreferenced_vertices(); o3d.io.write_triangle_mesh('fac_mesh.ply',m); print(len(m.triangles),time.time()-t0)
