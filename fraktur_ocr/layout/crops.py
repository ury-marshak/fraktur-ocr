"""Join line fragments within regions and extract paired deskewed crops."""
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image


def _column_order(groups, stats):
    """Read a sustained pair of separated text runs downwards, not alternately.

    A heading can connect both columns in one region. Seed the gutter only
    on a very wide, vertically aligned gap, then stop at spanning lines.
    """
    boxes = []
    for group in groups:
        a = stats[list(group)]
        x, y = a[:, :2].min(axis=0)
        r, b = (a[:, :2] + a[:, 2:4]).max(axis=0)
        boxes.append((x, y, r, b))
    for i, (x, y, r, b) in enumerate(boxes[:-1]):
        l, t, u, v = boxes[i+1]
        height = max(b-y, v-t)
        gap = max(x, l) - min(r, u)
        if gap < 6 * height or min(b, v) - t < .6 * height:
            continue
        # The open space can narrow above or below the illustration. Keep
        # a common vertical gutter rather than fixing its center at the seed.
        low, high = min(r, u), max(x, l)
        start, end = i, i+2
        for direction in (-1, 1):
            while True:
                j = start-1 if direction < 0 else end
                if not 0 <= j < len(groups):
                    break
                a, _, c, _ = boxes[j]
                # Assign to the side that leaves the widest gutter.
                if max(high-c, a-low) < height:
                    break
                if high-c >= a-low:
                    low = max(low, c)
                else:
                    high = min(high, a)
                if direction < 0:
                    start -= 1
                else:
                    end += 1
        left = [j for j in range(start, end) if boxes[j][2] <= low]
        right = [j for j in range(start, end) if boxes[j][0] >= high]
        if min(len(left), len(right)) < 4:
            continue
        return groups[:start] + [groups[j] for j in left + right] + groups[end:]
    return groups


def components(mask,regions):
    # Assign intact neural components by majority area. Ignore a component
    # if less than half of its area is covered by predicted text regions.
    _,cc,stats,_=cv2.connectedComponentsWithStats(mask)
    grouped=defaultdict(list)
    for i,(x,y,w,h,a) in enumerate(stats):
        if not i or w<16 or h<5 or a<100:continue
        sl=np.s_[y:y+h,x:x+w];votes=np.bincount(regions[sl][cc[sl]==i]);votes[0]=0
        if votes.sum()<a*.5:continue
        grouped[int(votes.argmax())].append(i)
    lines=[]
    for rid,ids in sorted(grouped.items()):
        parent={i:i for i in ids}
        def find(i):
            while parent[i]!=i:i=parent[i]
            return i
        for n,i in enumerate(ids):
            x,y,w,h,_=stats[i]
            for j in ids[:n]:
                l,t,u,v,_=stats[j]
                if min(y+h,t+v)-max(y,t)<.60*max(h,v):continue
                # A connected region can wrap both sides of an illustration.
                # Allow word gaps but not arbitrary whitespace. Two long runs
                # can be adjacent columns with a relatively narrow gutter.
                gap = max(x, l) - min(x+w, l+u)
                if gap < -.10 * min(w, u):continue
                height = min(h, v)
                limit = height if min(w, u) >= 4 * height and w + u >= 16 * height else 2.5 * height
                if gap > limit:continue
                parent[find(i)]=find(j)
        merged=defaultdict(list)
        for i in ids:merged[find(i)].append(i)
        ordered = sorted(merged.values(), key=lambda g: min(stats[i, 1] for i in g))
        for group in _column_order(ordered, stats):
            lines.append((rid,tuple(group)))
    return cc,stats,lines


def crop(gray,cc,stats,group,*,original=None):
    sx=gray.shape[1]/cc.shape[1];sy=gray.shape[0]/cc.shape[0]
    a=stats[list(group)];x,y=np.maximum(0,a[:,:2].min(0)-5);r,b=(a[:,:2]+a[:,2:4]).max(0)+5
    r=min(r,cc.shape[1]);b=min(b,cc.shape[0]);sl=cc[y:b,x:r]
    l,t,u,v=round(x*sx),round(y*sy),round(r*sx),round(b*sy)
    own=np.isin(sl,group)
    mask=cv2.dilate(own.astype('B'),np.ones((7,7),'B'));mask[(sl!=0)&~own]=0
    outside=cv2.resize(mask,(u-l,v-t),interpolation=cv2.INTER_NEAREST)==0
    # Straighten the detected line from its mask, without any manual zones.
    yy,xx=np.nonzero(own);slope=0.
    if r-x>90:
        dx=xx-xx.mean();slope=float(np.clip(dx@(yy-yy.mean())/(dx@dx),-.045,.045))
    def extract(page):
        pix=page[t:v,l:u].copy()
        pix[outside]=255
        if not slope:return pix
        matrix=np.float32([[1,0,0],[-slope,1,slope*(u-l)/2]])
        return cv2.warpAffine(pix,matrix,(u-l,v-t),flags=cv2.INTER_CUBIC,borderValue=255)
    pix=extract(gray)
    yy,xx=np.nonzero(pix<156)
    if len(xx)<10:return None
    left,top=max(0,int(xx.min())-2),max(0,int(yy.min())-2)
    right,bot=min(u-l,int(xx.max())+3),min(v-t,int(yy.max())+3)
    if bot-top<6 or (right-left)/(bot-top)>110:return None
    box=(l+left,t+top,l+right,t+bot)
    result=box,Image.fromarray(pix[top:bot,left:right])
    if original is None:return result
    # Use the enhanced ink bounds for both models, even on low-contrast originals.
    return (*result,extract(original)[top:bot,left:right])
