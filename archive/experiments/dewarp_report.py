"""Render benchmark_dewarp.py disagreements with Homebrew Cairo and Pango."""
import csv
import ctypes as C
from difflib import SequenceMatcher
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from kraken.models import ctc
from benchmark_dewarp import prepare, options
from benchmark_mlx import load_pages
from compare_kraken import distance, normalize
from kraken_pages import PAGES, root

# Use native PDF text and losslessly embedded image crops, not screenshots.
def bind(lib, name, result, *args):
    fn = getattr(lib,name)
    fn.restype, fn.argtypes = result,args
    return fn


P,S,I,D = C.c_void_p,C.c_char_p,C.c_int,C.c_double
cairo = C.CDLL('/opt/homebrew/lib/libcairo.dylib')
pango = C.CDLL('/opt/homebrew/lib/libpangocairo-1.0.dylib')
release = bind(C.CDLL('/opt/homebrew/lib/libgobject-2.0.dylib'),'g_object_unref',None,P)
create = bind(cairo,'cairo_pdf_surface_create',P,S,D,D)
context = bind(cairo,'cairo_create',P,P)
from_png = bind(cairo,'cairo_image_surface_create_from_png',P,S)
status = bind(cairo,'cairo_surface_status',I,P)
destroy = bind(cairo,'cairo_surface_destroy',None,P)
layout = bind(pango,'pango_cairo_create_layout',P,P)
markup = bind(pango,'pango_layout_set_markup',None,P,S,I)
size = bind(pango,'pango_layout_get_pixel_size',None,P,C.POINTER(I),C.POINTER(I))
show = bind(pango,'pango_cairo_show_layout',None,P,P)
missing = bind(pango,'pango_layout_get_unknown_glyphs_count',I,P)
ink,muted,teal,amber = '#142E40','#496072','#006C67','#994900'


class Report:
    def __init__(self,path,temp):
        self.surface = create(bytes(path),1080,800)
        self.ctx = context(self.surface)
        self.tmp = Path(temp)/'crop.png'
        for key,args in {'save':(), 'restore':(), 'move_to':(D,D), 'scale':(D,D), 'translate':(D,D),
                         'set_source_surface':(P,D,D),'paint':(), 'show_page':(), 'fill':(),
                         'rectangle':(D,D,D,D), 'set_source_rgb':(D,D,D)}.items():
            fn = bind(cairo,'cairo_'+key,None,P,*args)
            setattr(self,key,lambda *a,f=fn:f(self.ctx,*a))

    def close(self):
        bind(cairo,'cairo_destroy',None,P)(self.ctx)
        bind(cairo,'cairo_surface_finish',None,P)(self.surface)
        assert status(self.surface)==0
        destroy(self.surface)

    def rect(self,x,y,w,h,color):
        self.set_source_rgb(*(v/255 for v in bytes.fromhex(color[1:])))
        self.rectangle(x,y,w,h)
        self.fill()

    def text(self,x,y,s,pt=16,color=ink,bold=False,width=990,rich=False):
        label = layout(self.ctx)
        body = s if rich else escape(s)
        w,h = I(),I()
        while True:
            style = 'bold' if bold else 'normal'
            msg = f'<span font_family="Arial" size="{int(pt*768)}" weight="{style}" foreground="{color}">{body}</span>'
            markup(label,msg.encode(),-1)
            size(label,C.byref(w),C.byref(h))
            if w.value<=width:
                break
            pt -= .5
            assert pt>=9, s
        assert not missing(label), s
        self.move_to(x,y)
        show(self.ctx,label)
        release(label)

    def image(self,im,y,height,left=48,width=984):
        im.save(self.tmp)
        src = from_png(bytes(self.tmp))
        assert status(src)==0
        scale = min(width/im.width,height/im.height)
        self.save()
        self.translate(left,y+(height-im.height*scale)/2)
        self.scale(scale,scale)
        self.set_source_surface(src,0,0)
        self.paint()
        self.restore()
        destroy(src)


def highlight(a,b):
    result = ['', '']
    for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        for side,part in enumerate((a[i:j],b[k:l])):
            if op=='equal':
                result[side] += escape(part)
            elif part:
                part = escape(part.replace(' ','·'))
                result[side] += f'<span background="#FFE2A2" foreground="#702D00" weight="bold">{part}</span>'
    return result


def collect(out):
    records = []
    for p,(stem,(image,seg,order)) in enumerate(zip(PAGES,load_pages(),strict=True),1):
        raw = Image.open(stem+'.jpeg').convert('RGB')
        with (out/f'page-{p}.tsv').open() as f:
            rows = list(csv.DictReader(f,delimiter='\t'))
        assert len(rows)==len(order)
        for n,task in enumerate(ctc._prepare_line_tasks(image,seg)):
            idx = order[n]
            row = rows[idx]
            assert idx==int(row['index'])
            a,b,ref = row['kraken'],row['resize'],row['reference']
            if a==b:
                continue
            line = seg.lines[n]
            crop = ctc._extract_line(task)[0]
            x,y,r,t = line.bbox
            # Include the complete unrotated envelope for the deskewed article.
            shifted = p==2 and line.id.startswith(('upper_', 'lower_', 'cap12_'))
            if shifted:
                y += int(.021*(x-raw.width*.51))-1
                t += int(.021*(r-raw.width*.51))+2
            original = raw.crop((x,y,r,t))
            errors = [distance(normalize(text),normalize(ref)) for text in (a,b)]
            group = 3 if not ref else 0 if errors[0]<errors[1] else 1 if errors[1]<errors[0] else 2
            records.append((group,p,idx,line.id,original,crop,shifted,row,errors))
    return sorted(records,key=lambda r:r[:3])


GROUPS = ['Fewer errors with Kraken','Fewer errors with resize','Equal error count','No reference text']


def render(pdf,records,name):
    pdf.rect(0,0,1080,800,'#F3F6F7')
    pdf.rect(0,0,1080,10,teal)
    title = name.replace('_',' ').upper()
    pdf.text(54,50,f'FRAKTUR OCR    /    {title}    /    TWO ANNO SCANS',15,teal,True)
    pdf.text(52,92,'What changes when we straighten a line?',45,ink,True)
    pdf.text(54,163,f'{len(records)} lines with different OCR text   /   395 lines tested   /   One comparison per page',22)
    pdf.text(54,237,'PDF PAGES',14,muted,True)
    pdf.text(225,237,'COMPARISON GROUP',14,muted,True)
    pdf.text(926,237,'LINES',14,muted,True)
    start = 2
    for g,name in enumerate(GROUPS):
        count = sum(rec[0]==g for rec in records)
        y = 270+g*56
        pdf.rect(54,y,972,1,'#C3D3D9')
        pdf.text(54,y+13,str(start) if count==1 else f'{start}–{start+count-1}',21,teal,True)
        pdf.text(225,y+13,name,21)
        pdf.text(926,y+13,str(count),21,ink,True)
        start += count
    for i,s in enumerate(['The first two strips show the source scan and the enhanced line fed to both methods.',
        'The last two show Kraken centerline normalization and proportional Lanczos resizing, both 120 px high.',
        'Strips fit independently without stretching. Pixel dimensions show the actual size. Zoom in for detail.',
        'Gold marks OCR differences. A highlighted middle dot represents a differing space.',
        'Groups use character edits against the sample reference, normalizing long ſ and spacing before fractions.',
        'Without a reference, disagreement alone does not tell us which reading is correct.']):
        pdf.text(54,533+34*i,s,18,muted,width=970)
    pdf.show_page()
    for number,(group,p,index,line_id,original,crop,shifted,row,errors) in enumerate(records,2):
        pdf.rect(0,0,1080,800,'#FFFFFF')
        pdf.rect(0,0,1080,72,'#142E40')
        pdf.text(44,14,GROUPS[group],22,'#FFFFFF',True)
        pdf.text(44,43,f'{list(PAGES)[p-1]}.jpeg    /    Line {index+1}    /    {line_id}    /    TSV index {index}',14,'#DFECF1')
        pdf.text(929,23,f'{number:02} / {len(records)+1}',20,'#FFFFFF',True)
        diff = highlight(row['kraken'],row['resize'])
        panels = [('Original scan',original,88,90,muted),
                  ('OCR input   /   Enhanced'+(' and deskewed' if shifted else ''),crop,224,90,muted),
                  ('Kraken   /   Centerline dewarping',prepare('kraken',[crop])[0],360,112,teal),
                  ('No dewarp   /   Proportional Lanczos resize',prepare('resize',[crop])[0],551,112,amber)]
        for j,(name,im,y,h,color) in enumerate(panels):
            pdf.rect(44,y,992,26,'#EDF2F4')
            pdf.rect(44,y,4,26,color)
            pdf.text(57,y+4,name,15,color,True)
            if row['reference'] and j>=2:
                e = errors[j-2]
                pdf.text(735,y+4,f'{e} edit'+('' if e==1 else 's'),15,color,True)
            pdf.text(892,y+4,f'{im.width} × {im.height} px',15,muted)
            pdf.image(im,y+31,h)
            if j>=2:
                pdf.text(48,y+149,diff[j-2],22,rich=True,width=984)
        pdf.rect(44,747,992,1,'#CBD9DF')
        if row['reference']:
            pdf.text(45,762,'Reference',15,muted,True)
            pdf.text(138,759,row['reference'],18,width=895)
        else:
            pdf.text(45,763,'No reference available. Compare the highlighted readings with the original scan.',15,muted)
        pdf.show_page()


if __name__=='__main__':
    name, out = options()
    records = collect(out)
    path = out/'line-comparisons.pdf'
    with TemporaryDirectory(dir=path.parent) as tmp:
        pdf = Report(path,tmp)
        render(pdf,records,name)
        pdf.close()
    print(path,len(records),'comparisons')
