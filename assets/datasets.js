"use strict";
function synthetic(kind, size, seed, noise) {
    const random=ML.rng(seed);
    const normal=()=>Math.sqrt(-2*Math.log(Math.max(1e-9,random())))*Math.cos(2*Math.PI*random());
    const records=[];
    const regression=["linear","polynomial"].includes(kind), cluster=kind==="kmeans";
    for(let i=0;i<size;i++){
        let x,y,t;
        if(regression){
            x=random()*10-5;
            y=kind==="polynomial"?0.7*x*x+1.2*x-2+normal()*noise:2.4*x+3+normal()*noise;
            records.push([x.toFixed(3),y.toFixed(3)]);
        }else if(cluster){
            const centers=[[-3,-2],[3,0],[0,4]],c=centers[i%3];
            x=c[0]+normal()*(.35+noise*.22);y=c[1]+normal()*(.35+noise*.22);
            records.push([x.toFixed(3),y.toFixed(3)]);
        }else{
            x=random()*8-4;y=random()*8-4;
            t=kind==="knn"?Number(x*x+y*y<7+normal()*noise):Number(x+.8*y+normal()*noise>0);
            records.push([x.toFixed(3),y.toFixed(3),String(t)]);
        }
    }
    return {headers:regression?["x","target"]:cluster?["x1","x2"]:["x1","x2","class"],records};
}
