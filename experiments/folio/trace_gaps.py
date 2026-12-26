"""Trace wide unmatched boxes back to pre-eligibility detections. No OCR edits."""
import json
from pathlib import Path
from collections import Counter


def overlap(box, other):
    x,y,r,b = box
    l,t,u,v = other
    return (min(r,u)-max(x,l) >= .5*min(r-x,u-l)
            and abs((y+b)-(t+v)) <= .8*max(b-y,v-t))


def main():
    out = Path("tmp/folio")
    rows = []
    for file in sorted(out.glob("page??-links.json")):
        page = file.name[:6]
        links = json.loads(file.read_text())
        root = Path("tmp/phase-l")/page
        lines = json.loads((root/"trace.json").read_text())["lines"]
        flags = json.loads((root/"l3-eligibility.json").read_text())
        matched = {j for hits in links["links"].values() for j in hits}
        for j,box in enumerate(links["boxes"]):
            x,y,r,b = box
            if j in matched or r-x < 5*(b-y):
                continue
            hits = [l for l in lines if overlap(box,l["box"])]
            assert not any(flags[str(l["id"])]["prose"] for l in hits)
            rows.append(dict(page=page, folio=j, box=box, held=[dict(id=l["id"],text=l["text"],
                review=flags[str(l["id"])]["review"]) for l in hits]))
    (out/"trace-gaps.json").write_text(json.dumps(rows,ensure_ascii=False,indent=1))
    print(Counter((r["page"],bool(r["held"])) for r in rows))
    for r in rows:
        if (r["page"],r["folio"]) in [("page13",309),("page13",317),("page13",352),("page17",151),("page21",2)]:
            print(r)


if __name__ == "__main__":
    main()
