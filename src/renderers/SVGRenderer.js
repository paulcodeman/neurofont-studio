import {svgPath} from '../core/Vectorizer.js';
export function renderVector(svg,commands,domain,{zoom,pan,points}){
  svg.hidden=!commands;if(!commands)return;
  const side=domain.size/zoom,left=domain.x+(domain.size-side)/2-pan[0]*side,top=-domain.y-domain.size+(domain.size-side)/2-pan[1]*side;
  svg.setAttribute('viewBox',`${left} ${top} ${side} ${side}`);
  svg.innerHTML=`<path d="${svgPath(commands)}" fill="${points?'none':'#bca9ff'}" stroke="#bca9ff" stroke-width="${side/235}"/>${points?commands.filter(c=>c.type!=='Z').map(c=>`<circle cx="${c.x}" cy="${-c.y}" r="${side/145}" fill="#6fe2ce"/>${c.type==='Q'?`<circle cx="${c.x1}" cy="${-c.y1}" r="${side/180}" fill="#ffc184"/>`:''}`).join(''):''}`;
}
