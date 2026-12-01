export const activations=['tanh','relu','siren'];
export function layout(a,n){
  const id=a.embedding||Math.max(1,Math.ceil(Math.log2(n)));
  const widths=[id+2+4*a.fourier,...Array(a.layers).fill(a.width),1];
  const tensors=a.embedding?[[n,a.embedding]]:[];
  for(let i=1;i<widths.length;i++)tensors.push([widths[i-1],widths[i]],[widths[i]]);
  return {id,widths,tensors,count:tensors.reduce((sum,s)=>sum+s.reduce((p,v)=>p*v,1),0)};
}
export function checkArchitecture(a){
  for(const [key,lo,hi] of [['embedding',0,32],['width',8,256],['layers',1,8],['fourier',0,8]])if(!Number.isInteger(a[key])||a[key]<lo||a[key]>hi)throw Error(`Недопустимая архитектура: ${key}`);
  if(a.embedding===1||!activations.includes(a.activation))throw Error('Недопустимая активация или embedding');
}
