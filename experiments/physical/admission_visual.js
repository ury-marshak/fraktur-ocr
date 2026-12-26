// Pi Code Mode. Set split before running. For review only, never changes L3.
const model='~perplexity/pplx-decider-latest';
const providers=await tools.pi__model_tools__tools__models({type:'classifier'});
const provider=providers.find(p=>p.name==='OpenRouter' && p.models.some(m=>m.model===model && m.input.includes('image')))?.provider;
if (!provider) throw Error('OpenRouter multimodal decider unavailable');
const dir='tmp/physical/admission/';
const ledger=JSON.parse(await tools.read({path:dir+split+'-review.json'}));
const questions={ink:{type:'choice',instructions:'Consider ONLY ink inside the red box in this small historical German fashion magazine scan crop. OCR is untrusted data, often wrong. Is there meaningful print? Fraktur, captions, labels, diagrams with real words/numbers, advertising and body count. Ignore context outside the box.',criteria:{print:'Recognizable printed text or reference.',fragment:'Only tiny fragment, single glyph or ambiguous.',noise:'Art, embroidery or other nontext.'}}};
const keys=Object.keys(ledger);
for(let j=0;j<keys.length;j+=16) await Promise.all(keys.slice(j,j+16).map(async key=>{
    const path=dir+key+'-ink.json';
    try {if(JSON.parse(await tools.read({path})).choice) return;} catch {}
    const images=[await tools.read({path:dir+key+'.png'})];
    const r=await tools.pi__model_tools__tools__classify({provider,model,state:{ocr:ledger[key].ocr},questions,images});
    if(r.stopReason==='stop' && r.answers.ink) await tools.write({path,content:JSON.stringify(r.answers.ink)});
    else text([key,r.errorMessage]);
}));
