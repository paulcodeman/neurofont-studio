import {NeuralFont} from '../core/InferenceEngine.js';
import {createSDF} from '../core/SDFGenerator.js';
import {benchmark} from '../core/Benchmark.js';
self.onmessage=async ({data:{model,contours,resolutions}})=>{
  try{
    const engine=new NeuralFont(model),fields=contours.map(c=>createSDF(c,model.metadata.truncation));
    const result=await benchmark(engine,fields,resolutions,(...progress)=>self.postMessage({progress}));
    self.postMessage({result});
  }catch(error){self.postMessage({error:error.message});}
};
