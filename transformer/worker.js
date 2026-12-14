// Training runs here, off the page's thread. The model is the WASM engine's; every message is
// handled in order once the engine is loaded, and each reply carries the generation it belongs
// to, so a reply from a session the page has left since is dropped there.
'use strict';
importScripts('./engine.js','./training.js');
let session=null,timer=null,generation=0,lastEmit=0;
let queue=TEngine.load().catch(error=>{postMessage({type:'error',message:error.message});throw error;});
function state(){if(!session)return;postMessage({type:'state',generation,state:session.state,reason:session.reason,steps:session.steps,training:session.training,validation:session.validation,bestStep:session.bestStep,bestScore:session.bestScore,stale:session.stale,history:session.history,snapshot:session.model.snapshot()});lastEmit=performance.now();}
function tick(token){if(token!==generation||!session||session.state!=='running')return;try{const more=session.advance();if(performance.now()-lastEmit>100||!more)state();if(more)timer=setTimeout(()=>tick(token),0);}catch(error){session.pause();postMessage({type:'error',generation,message:error.message});}}
async function handle(message){if(message.type==='init'){generation=message.generation;clearTimeout(timer);const data=TEngine.parseDataset(message.text,message.ratio,message.seed);const model=new TEngine.Model(data,message.plan,message.D,message.seed);if(message.checkpoint)model.restore(message.checkpoint);session=new TEngine.TrainingSession(model,message.settings);state();}if(message.generation!==generation||!session)return;if(message.type==='play'){if(session.state==='stopped'||session.state==='running')return;session.state='running';session.reason='Обучение';state();tick(generation);}if(message.type==='pause'){clearTimeout(timer);session.pause();state();}if(message.type==='step'){clearTimeout(timer);session.advance();if(session.state!=='stopped')session.pause();state();}}
onmessage=event=>{const message=event.data;queue=queue.then(()=>handle(message)).catch(error=>postMessage({type:'error',generation,message:error.message}));};
