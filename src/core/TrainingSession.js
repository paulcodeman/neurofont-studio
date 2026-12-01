import {Trainer,chooseBackend} from './Trainer.js';
import {WorkerClient} from './WorkerClient.js';
import {yieldUI} from './Benchmark.js';

async function makeTrainer(backend,args){
  if(backend!=='cpu'||!globalThis.Worker)return new Trainer(...args);
  const worker=new WorkerClient(new Worker(new URL('../workers/training.worker.js',import.meta.url),{type:'module'}));
  const call=(method,...args)=>worker.send({method,args});
  try{await call('init',...args);}catch(e){worker.close();throw e;}
  return Object.assign(Object.fromEntries(['train','validate','snapshot','memory','checkpoint','restore'].map(method=>[method,(...args)=>call(method,...args)])),{dispose:()=>worker.close()});
}
export class TrainingSession{
  static async create({architecture,metadata,contours,outlines,config,weights,optimizer,step=0,seconds=0,history=[],best,stale=0}){
    const backend=await chooseBackend(config.backend), trainer=await makeTrainer(backend,[architecture,metadata,config,weights]);
    const worker=new WorkerClient(new Worker(new URL('../workers/dataset.worker.js',import.meta.url),{type:'module'}));
    worker.worker.postMessage({init:[metadata,config.geometry==='curve'?outlines:contours,config]});
    try{await trainer.restore(optimizer);}catch(e){trainer.dispose();worker.close();throw e;}
    return Object.assign(new TrainingSession(),{architecture,metadata,config,backend,trainer,worker,step,seconds,history,best:best??Infinity,stale,active:false});
  }
  async run({limit,learningRate,onUpdate,onStep,deadline=Infinity}){
    this.active=true;
    let update=performance.now(), count=this.step;
    try{
      while(this.active&&this.step<limit&&performance.now()<deadline){
        const started=performance.now();
        const batch=await this.worker.send({step:this.step,size:this.config.batch});
        if(!this.active||performance.now()>=deadline)break;
        const lr=learningRate()*this.config.decay**Math.floor(this.step/100);
        const loss=await this.trainer.train(batch,lr);
        if(!Number.isFinite(loss))throw Error('Loss стал нечисловым — уменьшите learning rate');
        this.step++;this.seconds+=(performance.now()-started)/1000;onStep?.(this.step);
        const validationTick=this.step===1||this.step%this.config.every===0||this.step===limit;
        if(validationTick&&(this.step===1||this.step===limit||performance.now()-update>180)){
          const size=Math.min(8192,Math.max(256,this.metadata.glyphs.length*2));
          const validation=this.config.geometry==='curve'?null:await this.trainer.validate(await this.worker.send({step:0,size,validation:true}));
          const now=performance.now(), point={step:this.step,loss,validation,speed:(this.step-count)*1000/Math.max(1,now-update),lr};
          count=this.step;update=now;
          if(validation!==null){if(validation<this.best-1e-6){this.best=validation;this.stale=0;}else this.stale++;}
          this.history.push(point);await onUpdate?.(point,await this.trainer.snapshot(),await this.trainer.memory());
          if(this.config.patience&&this.stale>=this.config.patience)return 'Early stopping';
        }
        await yieldUI();
      }
      return this.active?(this.step>=limit?'Цель по шагам достигнута':'Лимит времени'):'Пауза';
    }finally{this.active=false;}
  }
  async checkpoint(){return {step:this.step,seconds:this.seconds,history:this.history,best:this.best,stale:this.stale,weights:await this.trainer.snapshot(),optimizer:await this.trainer.checkpoint()};}
  dispose(){this.trainer.dispose();this.worker.close();}
}
