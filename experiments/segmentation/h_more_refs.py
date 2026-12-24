"""Hand-selected prose bands on 1:4 previews, independent of model outputs.
Only long lines; avoid short terminal lines and lists interwoven with diagrams.
"""
import json
from PIL import Image, ImageDraw, ImageOps
from h_more import OUT

# x start/end, first/last center, number of consecutive rows
BLOCKS={
    '1897-01_page12':[(92,609,327.8,399.5,9),(93,606,663.5,779.8,14),(93,609,908,988.5,10)],
    '1898-10_page14':[(94,434,380.2,478.5,12),(94,452,597.5,731.8,16),(94,470,823.5,886.5,8)],
    '1913-02_page20':[(49,267,185.2,225.5,7),(49,267,909.5,929.5,4),(49,267,998.8,1025.5,5),
                      (69,486,1292,1318,4)],
    '1919-06_page18':[(38,254,188,308.8,19),(268,484,268.5,346.5,11),(268,484,417.2,464.2,8),(39,256,724.5,831.8,17)]}


def main():
    refs={}
    for page,blocks in BLOCKS.items():
        with Image.open(OUT/(page+'.jpg')) as im:
            offset=im.width-2600 if page.startswith('1897') else 0
            preview=ImageOps.autocontrast(im.crop((offset,0,offset+2600,5400)).convert('L').resize((1300,2700)),cutoff=1).convert('RGB')
        draw=ImageDraw.Draw(preview);refs[page]=[]
        for x,r,first,last,n in blocks:
            step=(last-first)/(n-1)
            for i in range(n):
                center=first+step*i
                half=2.6*step if first==1292 else 1.95*step
                box=(x*4,round(4*center-half),r*4,round(4*center+half))
                refs[page].append([box[0]+offset,box[1],box[2]+offset,box[3]])
                draw.rectangle(tuple(round(v/2) for v in box),outline='#d12c20')
        preview.crop((0,0,1300,2700 if page.startswith('1913') else 2050)).save(OUT/(page+'-refs.jpg'),quality=93)
    (OUT/'refs.json').write_text(json.dumps(refs,indent=1))


if __name__=='__main__':main()
