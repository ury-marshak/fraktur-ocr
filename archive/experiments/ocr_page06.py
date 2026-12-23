"""One-page 1896 test. Run with the path to page06.jpg after sourcing kraken-env.sh."""
import json,sys
from pathlib import Path
from time import perf_counter
import mlx.core as mx
from PIL import Image,ImageDraw
from enhance import enhance
from benchmark_geometry import warp,layout,RecognitionTaskModel,Segmentation,net,config,run
from geometry_fit import estimate

# Coordinates in a 1100 px wide preview. Body follows the article flow; captions last.
regions=[('page',108,(550,575,123)),
 ('left',128,(109,273,357),(108,392,475)),
 ('centerleft',636,(392,492,765)),
 ('lowerleft',856,(100,355,1116)),
 ('upperright',134,(903,1012,366),(725,1012,491)),
 ('centerright',636,(622,752,731),(621,703,762)),
 ('lowerright',865,(682,1008,903),(835,1008,1171)),
 ('cap73',341,(286,426,356)),('cap74',343,(703,894,360)),('cap75',290,(616,693,316)),
 ('cap76',602,(414,705,630)),('cap77',744,(504,607,768)),('cap78',805,(113,264,852)),
 ('cap80',834,(701,998,862)),('cap82',1119,(676,829,1145)),('cap83',1374,(148,313,1390)),
 ('cap84',1367,(373,740,1394)),('cap86',1378,(773,983,1394))]
zones=[(name,t/1.1,*[(x/1.1,r/1.1,b/1.1) for x,r,b in bands]) for name,t,*bands in regions]


def main(source):
    out=Path('tmp/page06');out.mkdir(exist_ok=True,parents=True)
    raw=Image.open(enhance(source,out)).convert('L')
    mx.enable_compile();net._step=mx.compile(net._step)
    model=RecognitionTaskModel.load_model('models/german_print_best.mlmodel').eval()
    engine=net.GermanPrint.load('models/german_print_fp16.safetensors')
    start=perf_counter();params=estimate(raw,zones,6)
    im,_=warp(raw,6,'auto',params,zones)
    lines=list(layout(im,zones,min_spacing=6.0));print('layout',len(lines),perf_counter()-start,params)
    def ratio(i):
        x,y,r,b=lines[i].bbox;return (r-x)/(b-y)
    order=sorted(range(len(lines)),key=ratio)
    seg=Segmentation(type='bbox',imagename=source.name,text_direction='horizontal-lr',script_detection=False,lines=[lines[i] for i in order])
    text,_,timing=run('resize',(im,seg,order),model,config(model,'cpu',96),engine,allow_blank=True)
    print(timing);marked=im.convert('RGB');draw=ImageDraw.Draw(marked)
    rows=[];blocks=[];prev=None
    for i,(line,t) in enumerate(zip(lines,text,strict=True)):
        name=line.id.rsplit('_',1)[0]
        if prev!=name: blocks.append([]);prev=name
        blocks[-1].append(t)
        x,y,r,b=line.bbox
        draw.rectangle((x,y,r,b),outline=('#008FB8' if i%2 else '#E64B24'),width=2)
        rows.append(dict(id=line.id,bbox=line.bbox,text=t))
        print(line.id,round(y*1100/im.width),b-y,t)
    (out/'page06.txt').write_text('\n\n'.join('\n'.join(block) for block in blocks)+'\n')
    (out/'page06.json').write_text(json.dumps(dict(source=str(source),coordinates='deskewed pixels',regions=params,lines=rows),ensure_ascii=False,indent=2))
    im.save(out/'deskewed.png');marked.thumbnail((2200,3100));marked.save(out/'lines.jpg',quality=93)


if __name__=='__main__':main(Path(sys.argv[1]))
