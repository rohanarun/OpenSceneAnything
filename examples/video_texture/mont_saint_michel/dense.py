import cv2,numpy as np,json,glob,sys
from osa import cameras
c=cameras.load('runs/msm'); V=c['views']; K=np.array(c['K']); k=1920/c['W']; K=np.diag([k,k,1])@K
N=sorted(glob.glob('src_msm/*.jpg')); sm=lambda im:cv2.resize(im,(480,270),interpolation=3).astype(float)
def native(i):
    f=sm(cv2.imread('runs/msm/frames/'+V[i]['name'])); q=round(i*1.0125/6*29.97); r=range(max(0,q-3),min(len(N),q+4)); e=[np.abs(f-sm(cv2.imread(N[j]))).mean() for j in r]; j=list(r)[int(np.argmin(e))]; return j,min(e),cv2.imread(N[j])
im={}
def get(i):
    if i not in im: j,e,a=native(i); im[i]=a; print(i,j,round(e,2))
    return im[i]
def stereo(a,b):
    """depth (camera z) of frame a from pair a,b"""
    Ca,Cb=np.array(V[a]['c2w']),np.array(V[b]['c2w']); R=Cb[:3,:3].T@Ca[:3,:3]; t=Cb[:3,:3].T@(Ca[:3,3]-Cb[:3,3]); S=(1920,1080)
    R1,R2,P1,P2,Q,_,_=cv2.stereoRectify(K,np.zeros(5),K,np.zeros(5),S,R,t.reshape(3,1),flags=cv2.CALIB_ZERO_DISPARITY,alpha=0); left=P2[0,3]<0
    m1=cv2.initUndistortRectifyMap(K,np.zeros(5),R1,P1,S,cv2.CV_32FC1); m2=cv2.initUndistortRectifyMap(K,np.zeros(5),R2,P2,S,cv2.CV_32FC1)
    A,B=cv2.remap(get(a),*m1,1),cv2.remap(get(b),*m2,1)
    if not left: A,B=A[:,::-1].copy(),B[:,::-1].copy()
    f,base=P1[0,0],abs(P2[0,3]/P2[0,0]); cx1,cx2=P1[0,2],P2[0,2]
    dmin=int(f*base/600)-8; nd=int(np.ceil((f*base/150-dmin)/16)*16)
    sg=cv2.StereoSGBM_create(dmin,nd,5,8*3*25,32*3*25,1,31,8,120,2,cv2.STEREO_SGBM_MODE_HH if 0 else cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d=sg.compute(A,B).astype(np.float32)/16; d[d<=dmin]=np.nan
    if not left: d=d[:,::-1]
    z=f*base/d                                         # depth in rectified frame
    # map back to frame a pixels
    gx,gy=np.meshgrid(np.arange(1920.),np.arange(1080.)); ray=np.stack([gx,gy,np.ones_like(gx)],-1)@np.linalg.inv(K).T@R1.T; u=(ray[...,0]/ray[...,2]*f+cx1).astype(np.float32); v=(ray[...,1]/ray[...,2]*P1[1,1]+P1[1,2]).astype(np.float32)
    zr=cv2.remap(z.astype(np.float32),u,v,cv2.INTER_NEAREST,borderValue=np.nan); return zr/ray[...,2]
def fused(a,ds=(-14,-10,-7,7,10,14)):
    Z=[stereo(a,a+d) for d in ds if 0<=a+d<56]; Z=np.stack(Z); n=np.isfinite(Z).sum(0); m=np.nanmedian(Z,0); ok=(np.abs(Z-m)<2.0).sum(0); m=np.where(ok>=2,np.nanmean(np.where(np.abs(Z-m)<2.,Z,np.nan),0),np.nan); return m.astype(np.float32)
def world(a,z):
    gx,gy=np.meshgrid(np.arange(1920.)+.5,np.arange(1080.)+.5); M=np.array(V[a]['c2w']); return (np.stack([gx,gy,np.ones_like(gx)],-1)@np.linalg.inv(K).T*z[...,None])@M[:3,:3].T+M[:3,3]
if __name__=='__main__':
    import warnings; warnings.filterwarnings('ignore')
    for a in (14,30,44):
        z=fused(a); X=world(a,z); np.save(f'X{a}.npy',X.astype(np.float32)); isl=X[250:800,350:1700]; print(a,'valid',np.isfinite(isl[...,0]).mean(), 'z pct',np.nanpercentile(isl[...,2],[1,50,99]))
        cv2.imwrite(f'Z{a}.jpg',cv2.applyColorMap(np.nan_to_num(np.clip((z-200)/180,0,1)*255).astype(np.uint8),2)); cv2.imwrite(f'N{a}.png',get(a))
