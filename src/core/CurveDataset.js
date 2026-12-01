import {curveKeys,curveTypes,curvePosition,curveSlot} from './CurveData.js';
import {random} from './DatasetBuilder.js';

export function curveDataset(metadata,outlines,settings){
  const samples=outlines.map(path=>{
    const n=path.reduce((sum,c)=>sum+curveKeys[curveTypes.indexOf(c.type)].length,0), data=new Float32Array(n*3);
    let offset=0;
    path.forEach((c,i)=>{
      const x=curvePosition(i,path.length);
      curveKeys[curveTypes.indexOf(c.type)].forEach((key,slot)=>{data[offset++]=x;data[offset++]=curveSlot(slot);data[offset++]=c[key]/metadata.units;});
    });return data;
  });
  const order=samples.map((_,i)=>i).filter(i=>samples[i].length);
  return {batch(step,n){
    if(!order.length)throw Error('В выбранных глифах нет кривых или линий для обучения');
    const rng=random(settings.seed^Math.imul(step+1,0x27d4eb2d));
    const ids=new Int32Array(n),xy=new Float32Array(n*2),target=new Float32Array(n*2);
    for(let i=0;i<n;i++){
      const id=order[(step*n+i)%order.length],data=samples[id],k=Math.floor(rng()*(data.length/3))*3;
      ids[i]=id;xy[i*2]=data[k];xy[i*2+1]=data[k+1];target[i*2]=data[k+2];
    }return {ids,xy,target};
  }};
}
