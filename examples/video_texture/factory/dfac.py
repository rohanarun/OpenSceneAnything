"""Factory: monocular depth per frame, tied to the solved points of the scene (visible ones) with a smooth local correction."""
import sys,json,glob,numpy as np,cv2,time,onnxruntime as ort
from osa import cameras
c=cameras.load('runs/factory'); V=c['views']; K0=np.array(c['K']); K=np.diag([1920/c['W'],1920/c['W'],1])@K0
import os
def get(i):
    p=f'fac/{i:04d}.png'
    return cv2.imread(p)
if __name__=='__main__':
    os.makedirs('fac',exist_ok=True); os.makedirs('facd',exist_ok=True)
    os.system("ffmpeg -v error -y -i factory.mp4 -start_number 0 fac/%04d.png"); print(len(glob.glob('fac/*.png')))
    for i in (10,40,70): a=cv2.resize(get(i),(960,540),interpolation=3).astype(float); b=cv2.imread('runs/factory/frames/'+V[i]['name']).astype(float); print('sync',i,np.abs(a-b).mean())
    s=ort.InferenceSession('depth_anything_v2_vits.onnx',providers=['CPUExecutionProvider']); mu=np.array([.485,.456,.406]); sd=np.array([.229,.224,.225])
    def net(im): x=cv2.resize(im,(518,518),interpolation=cv2.INTER_AREA)[...,::-1]/255.; return s.run(None,{'l_x_':(((x-mu)/sd).transpose(2,0,1)[None]).astype(np.float32)})[0][0]
    t=time.time()
    for i in range(0,87,2):
        im=get(i); big=cv2.resize(net(im),(1920,1080),interpolation=cv2.INTER_CUBIC); big=(big-big.min())/np.ptp(big)
        # finer detail from overlapping tiles, each matched to the whole-frame prediction
        out=np.zeros((1080,1920),np.float32); w=np.zeros_like(out); T=720; ww=np.outer(np.hanning(T+2)[1:-1],np.hanning(T+2)[1:-1]).astype(np.float32)+1e-3
        for y in (0,360):
            for x in (0,300,600,900,1200):
                q=cv2.resize(net(im[y:y+T,x:x+T]),(T,T),interpolation=cv2.INTER_CUBIC); g=big[y:y+T,x:x+T]; A=np.c_[q[::8,::8].ravel(),np.ones(8100)]; k=np.linalg.lstsq(A,g[::8,::8].ravel(),rcond=None)[0]; out[y:y+T,x:x+T]+=(q*k[0]+k[1])*ww; w[y:y+T,x:x+T]+=ww
        d=out/w; np.save(f'facd/r{i}.npy',np.stack([big,d]).astype(np.float16))
        if i%20==0: print(i,round(time.time()-t),flush=True)
