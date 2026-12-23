from pathlib import Path
from PIL import Image
out=Path('tmp/heldout')
# Body and caption rectangles on 700-pixel previews, prior to OCR.
boxes={
1897: [(53,64,262,114),(253,299,477,317)],
1898: [(85,67,294,104.5),(237,648,486,666)],
1899: [(69,388,324,421),(70,590,210,604)],
1904: [(292,62,582,105),(85,219,286,243)],
1905: [(159,47,338,70),(300,222,491,241)],
1906: [(315,97,456,140),(82,499,352,517)],
1907: [(66,54,238,89),(69,364,208,386)],
1909: [(63,595,278,638),(62,572,286,595)],
1910: [(59,445,228,478),(60,365,262,404)],
1912: [(475,246,640,288),(524,516,632,550)],
1917: [(295,59,525,102),(453,230,669,268)],
1919: [(480,538,662,568),(106,443,250,487)]}

def source(year):return Image.open(next(out.glob(f'{year}*-levels.png'))).convert('L')
if __name__=='__main__':
 for year,pair in boxes.items():
    im=source(year);s=im.width/700
    for i,(l,t,r,b) in enumerate(pair):
        crop=im.crop(tuple(round(a*s) for a in (l-2,t-3,r+2,b+3)))
        crop.save(out/f'{year}-{i}.png')
