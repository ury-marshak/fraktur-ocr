"""Finish a development sweep. Wait for specifically identified writers before resuming."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, ctime

from h_run import ROOT, MODELS


def execute(tool, *args):
    print(ctime(),tool,*args,flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name('h_'+tool+'.py')), *args],check=True)


def active(pid):
    proc=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    return 'h_run.py' in proc.stdout


def main():
    pids=list(map(int,sys.argv[1:]))
    plan=json.loads((ROOT/'plan.json').read_text())
    assert len(plan)==40 and all(Path(p['file']).parent==Path('development') for p in plan.values())
    while any(active(pid) for pid in pids):
        sleep(30)
    for model in MODELS:
        for page,p in plan.items():
            f=ROOT/model/(page+'.json')
            if not f.exists() or set(sum(p['arms'].values(),[]))-json.loads(f.read_text()).keys():
                execute('run','all',model)
                break
    assert Path(__file__).with_name('h_reference.json').exists()
    for tool,args in [('audit',['--strict']),('patterns',['--strict']),('rejection',[]),('metrics_verify',[]),('metrics',[]),('viewer',[]),('retention',[]),('ocr',[]),('summary',[])]:
        execute(tool,*args)
    print(ctime(),'Complete',flush=True)


if __name__=='__main__':main()
