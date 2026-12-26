"""Standalone viewer compatibility probe: PDF widget tooltip vs a margin note."""
from reportlab.pdfbase.pdfdoc import PDFArray, PDFDictionary, PDFName, PDFString, PDFStream
from reportlab.pdfgen.canvas import Canvas
from PIL import Image
from .prepare import OUT


SAMPLES = [
    ((760,165,2050,230), 'A baby layette in the German and English styles.'),
    ((230,286,1400,405), 'The shirt in illustration 1 is made of batiste chiffon. Figures 44 and 45 give the pattern pieces; complete them using the measurements in figure 46. The little sleeves taper toward the top and overlap by 5 cm. A drawstring gathers the shirt at the neck.'),
]


def build():
    pdf = Canvas(str(OUT/'translation-notes.pdf'), pagesize=(650,490), pdfVersion=(1,7))
    pdf.setTitle('Translation notes | two ways to read')
    fields = []
    for i, (box, text) in enumerate(SAMPLES,1):
        y = 360 if i==1 else 172
        pdf.setFont('Helvetica-Bold',12)
        pdf.drawString(30,y+64,f'{i}  /  Hover on the German text or open the note at right')
        with Image.open(OUT/'page10/scan.jpg') as scan:
            crop = scan.crop(box)
        h = crop.height * 540/crop.width
        pdf.drawInlineImage(crop,30,y,540,h)
        rect = [30,y,570,y+h]
        blank = PDFStream(PDFDictionary(dict(Type=PDFName('XObject'),Subtype=PDFName('Form'),
                        BBox=PDFArray([0,0,540,h]),Resources=PDFDictionary())),b'q Q')
        field = PDFDictionary(dict(Type=PDFName('Annot'),Subtype=PDFName('Widget'),
                    FT=PDFName('Btn'),Ff=65536,F=0,T=PDFString(f'translation{i}'),TU=PDFString(text),
                    H=PDFName('N'),Rect=PDFArray(rect),Border=PDFArray([0,0,0]),
                    AP=PDFDictionary(dict(N=pdf._doc.Reference(blank)))))
        name = f'tooltip{i}'
        pdf._addAnnotation(field,name=name)
        fields.append(pdf._doc.refAnnotation(name))
        pdf.textAnnotation(text,Rect=(590,y,610,y+20),Name=PDFName('Comment'),Color=(1,.78,.2))
        pdf.setFont('Helvetica',10)
        line = ''
        for word in text.split():
            if pdf.stringWidth(line+' '+word,'Helvetica',10)>550:
                pdf.drawString(30,y-20,line); y -= 14; line = ''
            line += (' ' if line else '')+word
        pdf.drawString(30,y-20,line)
    pdf._doc.Catalog.AcroForm = PDFDictionary(dict(Fields=PDFArray(fields)))
    pdf.drawString(30,34,'Viewer test only. The English text below each crop is the expected tooltip. No JavaScript or external actions.')
    pdf.showPage()
    pdf.save()


if __name__ == '__main__':
    build()
