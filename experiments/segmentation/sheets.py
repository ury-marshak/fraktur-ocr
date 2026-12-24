"""Create a 20-up overview and an offline 4-up contact sheet PDF of G0 regions."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path('tmp/segG')
SCANS=Path('tmp/test-samples/bazar')
INK='#142838'
BLUE='#0068ac'
PAPER='#f5f5f1'


def font(size,bold=False):
    name='Arial Bold' if bold else 'Arial'
    try:
        return ImageFont.truetype(f'/System/Library/Fonts/Supplemental/{name}.ttf',size)
    except OSError:
        return ImageFont.load_default(size=size)


def tile(src,diag,width,height,stroke):
    with Image.open(src) as im:
        w,h=im.size
        im.draft('RGB',(width,height))
        im.thumbnail((width,height), Image.Resampling.LANCZOS)
        img=im.convert('RGB')
    brush=ImageDraw.Draw(img,'RGBA')
    for contour in diag['regions']:
        points=[(round(x*img.width/w),round(y*img.height/h)) for x,y in contour]
        if len(points)<3:continue
        brush.polygon(points,fill=(0,160,255,32))
        brush.line(points+[points[0]],fill=(0,97,175,240),width=stroke,joint='curve')
    return img


def run():
    paths=sorted(SCANS.glob('*.jpg'))
    assert len(paths)==20
    sheets=[]
    overview=Image.new('RGB',(2500,3000),PAPER)
    small=ImageDraw.Draw(overview)
    small.text((32,22),'DER BAZAR    /    1888 + 1898     •     Detected text regions',font=font(44,True),fill=INK)
    small.text((32,84),'G0    /    Blue outlines show the baseline region masks, not the line boxes. Numbers refer to PDF pages.',font=font(27),fill=BLUE)
    for i,p in enumerate(paths):
        diag=json.loads((ROOT/'diag'/f'{p.stem}.json').read_text());d=diag['stats']
        label=f'{p.stem[6:10]}    /    PDF {p.stem[-3:]}'
        if not i%4:
            sheet=Image.new('RGB',(2420,3430),PAPER);sheets.append(sheet)
            draw=ImageDraw.Draw(sheet)
            draw.text((46,36),'DER BAZAR     /     Segmentation review',font=font(48,True),fill=INK)
            draw.text((46,104),'G0    •    Blue contours: accepted text regions    /    Unshaded print: inspect for possible omissions',font=font(29),fill=BLUE)
            draw.text((2374,48),f'{i//4+1:02}    /    05',anchor='ra',font=font(36,True),fill=INK)
        x=46+i%2*1184;y=174+i%4//2*1620
        draw.line((x,y,x+1140,y),fill='#abbac2',width=2)
        draw.text((x,y+16),label,font=font(31,True),fill=INK)
        draw.text((x+1140,y+17),f"{d['regions']} regions    /    {d['frozen']} lines",font=font(28),anchor='ra',fill=BLUE)
        large=tile(p,diag,1140,1510,3)
        sheet.paste(large,(x+(1140-large.width)//2,y+70+(1510-large.height)//2))
        sx=20+i%5*496;sy=145+i//5*710
        small.text((sx,sy),label,font=font(22,True),fill=INK)
        small.text((sx+460,sy),f"{d['regions']} regions",anchor='ra',font=font(22),fill=BLUE)
        large.thumbnail((460,642),Image.Resampling.LANCZOS)
        overview.paste(large,(sx+(460-large.width)//2,sy+36+(642-large.height)//2))
    overview.save(ROOT/'contact.jpg',quality=92,subsampling=0)
    sheets[0].save(ROOT/'regions.pdf',save_all=True,append_images=sheets[1:],resolution=200,quality=92,subsampling=0,title='Der Bazar | G0 region contact sheets')


if __name__=='__main__':
    run()
