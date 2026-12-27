"""Draw same-scale XY plots of the original and candidate boundaries."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from exchange import MAT

PALETTE = {'water':(198,156,111),'asphalt':(165,174,183),'grass':(177,196,146),
           'crop':(170,190,154),'soil_dry':(195,211,219),'soil_wet':(183,201,211),
           'concrete':(216,215,211),'stone':(171,176,181)}
SCALE = 22
PANEL_W, PANEL_H = 600, 375
ROW_CELLS, COL_CELLS = 16, 26


def column(canvas, origin, edge_path, mats, shift, title, top, left, mode):
    crop_y,crop_x=origin
    crop = mats[crop_y:crop_y+ROW_CELLS,crop_x:crop_x+COL_CELLS]
    cv2.putText(canvas,title,(left,top-12),cv2.FONT_HERSHEY_SIMPLEX,.64,(39,46,53),1,cv2.LINE_AA)
    paper = canvas[top:top+PANEL_H,left:left+PANEL_W]
    paper[:] = (245,245,243)
    def xy(p):
        y,x = p
        dx,dy = shift[y,x]*2
        return np.rint([13+(x-crop_x+dx)*SCALE, PANEL_H-13-(y-crop_y+dy)*SCALE]).astype(np.int32)
    for j,i in np.ndindex(crop.shape):
        y,x=j+crop_y,i+crop_x
        p=np.array([xy((y,x)),xy((y,x+1)),xy((y+1,x+1)),xy((y+1,x))])
        cv2.fillConvexPoly(paper,p,PALETTE.get(MAT[int(crop[j,i])],(220,225,225)),lineType=cv2.LINE_AA)
    center=edge_path.mean(axis=1)
    amin=np.array(origin)-.5
    amax=np.array(origin)+[ROW_CELLS+.5,COL_CELLS+.5]
    show=((center>=amin)&(center<=amax)).all(axis=1)
    for segment in edge_path[show]:
        cv2.line(paper,xy(segment[0]),xy(segment[1]),(106,63,34) if mode=='water' else (79,85,93),2,cv2.LINE_AA)
    cv2.line(paper,(24,28),(24+4*SCALE,28),(42,47,54),3,cv2.LINE_AA)
    cv2.putText(paper,'2 m',(25,52),cv2.FONT_HERSHEY_SIMPLEX,.49,(42,47,54),1,cv2.LINE_AA)


def section(canvas, filename, mode, title, top):
    with np.load(filename,allow_pickle=False) as d:
        mat = d['before']
        after = d['after']
        delta = d['delta']
        edges = d['water_edges' if mode=='water' else 'road_edges']
    interest=np.zeros(delta.shape[:2],np.float32)
    for side in range(2):
        coords=edges[:,side].T
        np.maximum.at(interest,tuple(coords),np.linalg.norm(delta[tuple(coords)],axis=1))
    score=ndimage.uniform_filter(interest,size=(ROW_CELLS,COL_CELLS))
    score[:ROW_CELLS] = score[-ROW_CELLS:] = 0
    score[:,:COL_CELLS] = score[:,-COL_CELLS:] = 0
    y,x=np.unravel_index(score.argmax(),score.shape)
    origin=(y-ROW_CELLS//2,x-COL_CELLS//2)
    cv2.putText(canvas,title,(24,top+21),cv2.FONT_HERSHEY_SIMPLEX,.72,(34,41,49),2,cv2.LINE_AA)
    column(canvas,origin,edges,mat,np.zeros_like(delta),'Frozen mesh',top+71,24,mode)
    column(canvas,origin,edges,after,delta,'Stage 2 candidate',top+71,644,mode)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('water','road','output'):
        p.add_argument(name,type=Path)
    q=p.parse_args()
    canvas=np.full((958,1268,3),252,np.uint8)
    section(canvas,q.water,'water','Reservoir | shore boundary',10)
    section(canvas,q.road,'road','Industrial | paved-road boundary',484)
    cv2.imwrite(str(q.output),canvas)
