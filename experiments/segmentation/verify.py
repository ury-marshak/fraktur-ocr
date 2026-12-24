"""Validate the frozen replay, all comparisons, and unique detection counts."""
from collections import Counter
from itertools import combinations
import json

from compare import ROOT, ARMS, WINDOWS, compare


def checks():
    def view(rect, *boxes):
        return dict(rect=rect,boxes=boxes)
    page=[0,0,1000,1400]
    a=view(page,[0,0,90,24],[400,30,670,60],[250,100,650,120],[200,250,440,270])
    b=view([300,0,1000,980],[401,31,670,60],[300,100,650,120],[320,250,440,270],[330,400,480,420])
    result=compare(a,b,page)
    assert result['pairs']==[[1,0]] and result['right_only']==[3]
    assert result['edge_left']==[2,3] and result['edge_right']==[1,2]
    duplicate=view(page,[0,0,90,24],[0,0,90,24])
    assert compare(a,duplicate,page)['counts']['matched']==1
    assert compare(view(page),view(page),page)['pairs']==[]


def run():
    checks()
    files=sorted((ROOT/'views').glob('*.json'))
    assert len(files)==20
    totals=Counter();methods=Counter();sums={};flags=Counter()
    for file in files:
        views=json.loads(file.read_text());page=views['A']['rect']
        diag=json.loads((ROOT/'diag'/file.name).read_text());stats=diag['stats']
        assert stats['box_mismatches']==stats['region_mismatches']==0
        assert stats['covered_ink']+stats['residual_ink']==stats['ink']
        totals.update({k:v for k,v in stats.items() if k!='residual_fraction'})
        comp=json.loads((ROOT/'comparisons'/file.name).read_text())
        assert len(comp['details'])==16+(5 if page[2]>page[3] else 0)
        assert all(a+'-'+b in comp['details'] for a,b in combinations(WINDOWS,2))
        for name,v in views.items():
            if name in ('A',*WINDOWS):
                assert len(v['texts'])==len(v['boxes'])
            l,t,r,b=v['rect']
            assert all(l<=x<u<=r and t<=y<z<=b for x,y,u,z,_ in v['boxes'])
            methods[name]+=len(v['boxes'])
        for key,result in comp['details'].items():
            a,b=key.split('-');c=result['counts'];pairs=result['pairs']
            assert len(pairs)==c['matched']
            for j,side in enumerate(('left','right')):
                ids=[pair[j] for pair in pairs]+result[side+'_only']
                assert len(set(ids))==len(ids)==c[side]
                assert not set(ids).intersection(result['edge_'+side])
            if a=='frozen':continue
            label='windows' if a in WINDOWS else 'page_window' if b in WINDOWS else b
            sums.setdefault(label,Counter()).update(c)
            if page[2]<page[3]:sums.setdefault(label+'_portrait',Counter()).update(c)
        for p in comp['proposals']:
            flags['all']+=1
            hit=set(p['hits']);variants=hit.intersection(ARMS+('A',))
            if p['windows']:flags['any_window']+=1
            if p['windows'] and not variants:flags['window_only']+=1
            if p['windows']>=2:
                flags['multiple_windows']+=1
                if not variants:flags['multiple_windows_only']+=1
            if p['windows']==4:flags['four_windows']+=1
            if p['support']:flags['with_residual_signal']+=1
            for method in hit:flags[method]+=1
    assert totals['frozen']==4115
    for k,c in sums.items():
        c['box_f1']=round(2*c['matched']/(c['left']+c['right']),5)
        for field in ('gp_equal','ey_equal'):
            if field in c:c[field+'_rate']=round(c[field]/c['matched'],5)
    results=dict(diagnostics=totals,view_counts=methods,consistency=sums,proposals=flags)
    (ROOT/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print('All 20 scans validated. See',ROOT/'summary.json')


if __name__=='__main__':
    run()
