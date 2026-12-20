"""Fit local ground transitions without generating new cells. Only previously accepted cells can move."""
import numpy as np
from scipy import ndimage as nd
def blend(prior,requested,enabled,mask,anchors,observed):
    # Work in disjoint neighbourhoods. Keep independent road fits at tyre samples,
    # downweight discontinuities caused by the previous constant-height fallback.
    # No change in topology, a false mask never becomes true.
    active=nd.maximum_filter(enabled,size=29)&mask
    lab,n=nd.label(active)
    grade=prior.copy()
    for j,sl in enumerate(nd.find_objects(lab),1):
        if not sl:continue
        region=(lab[sl]==j)
        old=prior[sl].astype('f8');a=anchors[sl]&region
        area=enabled[sl]&region
        if not area.any():continue
        dist=nd.distance_transform_edt(~area)
        valid=mask[sl]
        end=np.clip((dist-6)/7,0,1)
        weight=np.where(area,.09,.006+2*end**2)
        mark=observed[sl]&~area
        weight[mark]=np.maximum(weight[mark],.22)
        weight[a]=100
        target=np.where(area|a,requested[sl],old)
        now=target.copy()
        kernel=np.array([[0,1,0],[1,0,1],[0,1,0]],'f8')
        total=nd.convolve(valid.astype('f8'),kernel,mode='constant')
        for _ in range(180):
            center=nd.convolve(now*valid,kernel,mode='constant')
            x=(center+weight*target)/(total+weight)
            now[region]=x[region]
        take=region&(np.abs(now-old)>.004)
        grade[sl][take]=now[take]
    return grade
