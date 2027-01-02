import numpy as np,cv2
from scipy import ndimage as nd
def skymask(im):
    """Sky: bright/smooth region connected to the top edge; the island silhouette is kept sharp."""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    col=cv2.GaussianBlur(im.astype(np.float32),(0,0),40); # row-wise sky model from the two side bands
    L=im[:,20:330].astype(np.float32).mean(1); R=im[:,1500:1900].astype(np.float32).mean(1); x=np.linspace(0,1,1920)[None,:,None]; m=L[:,None]*(1-x)+R[:,None]*x
    d=np.abs(im.astype(np.float32)-m).max(-1); s=((d<38)|((g>150)&(d<75)))&(np.arange(1080)[:,None]<300); lab,n=nd.label(s); keep=np.unique(lab[0]); keep=keep[keep>0]; return np.isin(lab,keep)
