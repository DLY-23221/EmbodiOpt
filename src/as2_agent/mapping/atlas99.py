"""Offline, local inspection atlas. The display rotation never changes map poses."""
import json
from pathlib import Path

import cv2
import numpy as np


def floor_view(marks,grid,lo):
    layer=np.full((*grid.shape,3),[238,241,239],np.uint8)
    layer[grid==0]=[255,255,255]
    layer[grid==100]=[94,72,46]
    # Image columns are map Y and rows are map X. Rotate both around the GLIM origin.
    theta=np.radians(marks['axes_deg'])
    c,s=np.cos(theta),np.sin(theta)
    transform=np.array([[s,c],[-c,s]])
    offset=transform@(lo[::-1]+.5)-.5
    limits=np.array([[-14.4,8.6],[14.8,-14.]])
    anchor=limits[0]*[-50,50]
    size=tuple(np.rint(np.abs(limits[0]-limits[1])*50).astype(int))
    img=cv2.warpAffine(layer,np.column_stack((transform,offset+anchor)),size,
                       flags=cv2.INTER_NEAREST,borderValue=(238,241,239))
    return img,anchor,size


def render(out,data,audit,marks,grid,lo):
    img,anchor,size=floor_view(marks,grid,lo)
    if not cv2.imwrite(str(out/'floor.png'),img):
        raise OSError('无法写入地图预览')
    features=dict(data=data,marks=marks,anchor=anchor.tolist(),size=list(map(int,size)),
                  routes=audit['connections'],entry=audit['meeting']['open_only'])
    payload=json.dumps(features,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    page=Path(__file__).with_suffix('.html').read_text()
    (out/'index.html').write_text(page.replace('__ATLAS__',payload))
