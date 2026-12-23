"""Build a reference-line inspection PDF from benchmark_geometry.py outputs."""
import csv,json
from tempfile import TemporaryDirectory
from PIL import Image
from dewarp_report import Report,ink,muted,teal,amber
from geometry_fit import out
from compare_kraken import normalize,distance

methods={'none':'No correction','manual':'Manual shear','auto':'Regional tilt','smooth':'Regional curve','uvdoc':'py-reform / UVDoc','cubic':'page-dewarp'}
models=['german_print','digitue']
refs=[(int(p),int(i),normalize(t)) for p,i,t in csv.reader(open('kraken-reference.tsv'),delimiter='\t')]


def render(pdf):
    data={}
    for key in methods:
        for p in (1,2):
            d=out/f'{key}-{p}'
            data[key,p]=[json.loads((d/f'{m}-resize.json').read_text()) for m in models]
    pdf.text(42,42,'Page geometry and Fraktur recognition',39,ink,True)
    pdf.text(44,104,'Two ANNO scans   /   40 reference lines   /   Proportional Lanczos line resizing',20,teal)
    for x,s in [(45,'PAGE CORRECTION'),(370,'MATCHED / 395'),(596,'GERMAN PRINT'),(830,'DIGITUE')]:pdf.text(x,179,s,16,muted,True)
    for j,(key,label) in enumerate(methods.items()):
        y=215+j*54
        reports=[json.loads((out/f'{key}-{p}'/'results.json').read_text()) for p in (1,2)]
        pdf.rect(44,y,985,1,'#CBD9DF');pdf.text(45,y+11,label,21,ink,True)
        pdf.text(370,y+11,str(sum(r['matched'] for r in reports)),21)
        for k,m in enumerate(models):
            errors=sum(r[m+'-resize']['edits'] for r in reports)
            pdf.text(596+k*234,y+11,f'{errors}  /  {errors/sum(len(t) for _,_,t in refs):.2%}',21,teal,True)
    for j,s in enumerate(['Cells show character edits / error rate. Missing reference lines count as deletions.',
        'Line detection is repeated inside the known zones. Matches use geometry, not OCR text.',
        'The two external methods provide page grids. Both use the same grayscale bicubic sampler.',
        'Each following page shows one reference and the crops before resizing, fitted independently.',
        'GP = German Print. DT = Digitue. Numbers beside the model labels are edit counts.']):pdf.text(45,575+j*35,s,17,muted)
    pdf.show_page()
    for n,(p,i,ref) in enumerate(refs,2):
        pdf.rect(0,0,1080,92,'#142E40');pdf.text(32,12,f'Scan {p}     /     Line index {i}     /     Reference',18,'#FFFFFF',True)
        pdf.text(944,12,f'{n} / 41',18,'#FFFFFF');pdf.text(32,48,ref,22,'#FFFFFF',width=1010)
        for j,(key,label) in enumerate(methods.items()):
            y=101+115*j
            pdf.rect(25,y,1030,1,'#CBD9DF');pdf.text(32,y+9,label,16,teal,True,width=157)
            path=out/f'{key}-{p}'/f'{i}.png'
            if path.exists():
                with Image.open(path) as im: pdf.image(im,y+8,54,205,838)
            else:pdf.text(205,y+20,'No geometric match',16,amber)
            for k,short in enumerate(['GP','DT']):
                t=data[key,p][k][i];e=distance(ref,normalize(t));yy=y+64+22*k
                pdf.text(32,yy,f'{short}    {e}',15,amber if e else muted,True)
                pdf.text(112,yy,t or '[empty]',16,ink,width=928)
        pdf.show_page()


if __name__=='__main__':
    with TemporaryDirectory(dir=out) as tmp:
        pdf=Report(out/'geometry.pdf',tmp);render(pdf);pdf.close()
