"use strict";
const MLCharts = (() => {
    const palette = ["#e6a16c","#6da9f2","#8ce0bb","#d6a0e9","#f6d66f","#f1849f","#8bc6d2","#a3a6ff"];
    const fmt = n => Number(n.toPrecision(3)).toString();
    function setup(canvas) {
        const r = canvas.getBoundingClientRect(), w = Math.max(260,r.width), h = Math.max(140,r.height);
        const dpr = Math.min(2,window.devicePixelRatio||1);
        canvas.width=w*dpr;canvas.height=h*dpr;
        const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);
        const css=getComputedStyle(document.documentElement), color=k=>css.getPropertyValue(k).trim();
        ctx.fillStyle=color("--surface");ctx.fillRect(0,0,w,h);
        const text=(s,x,y,align="left",size=11)=>{ctx.fillStyle=color("--muted");ctx.font=size+"px system-ui";ctx.textAlign=align;ctx.fillText(s,x,y);};
        return {ctx,w,h,color,text};
    }
    function range(values) {
        let lo=Math.min(...values),hi=Math.max(...values);
        if(lo===hi){lo-=1;hi+=1;}
        const pad=(hi-lo)*.08;return [lo-pad,hi+pad];
    }
    function axes(s,xr,yr,xLabel,yLabel){
        const {ctx,w,h,text,color}=s,p={l:56,r:w-18,t:21,b:h-41};
        const x=v=>p.l+(v-xr[0])/(xr[1]-xr[0])*(p.r-p.l);
        const y=v=>p.b-(v-yr[0])/(yr[1]-yr[0])*(p.b-p.t);
        ctx.strokeStyle=color("--line");ctx.lineWidth=1;
        for(let i=0;i<=4;i++){
            const a=xr[0]+(xr[1]-xr[0])*i/4,b=yr[0]+(yr[1]-yr[0])*i/4;
            ctx.beginPath();ctx.moveTo(x(a),p.t);ctx.lineTo(x(a),p.b);ctx.moveTo(p.l,y(b));ctx.lineTo(p.r,y(b));ctx.stroke();
            text(fmt(a),x(a),p.b+16,"center");text(fmt(b),p.l-7,y(b)+4,"right");
        }
        text(xLabel,(p.l+p.r)/2,h-8,"center");
        text(yLabel,p.l,14);
        return {p,x,y};
    }
    function plot(canvas,rows,kind,model,heldOut,labels){
        const s=setup(canvas),{ctx,w,h,text}=s;
        if(!rows.length){text("Train a model to visualize your data.",w/2,h/2,"center",13);return;}
        const regression=kind==="linear"||kind==="polynomial",cluster=kind==="kmeans";
        const xr=range(rows.map(r=>r.x[0])),yr=range(rows.map(r=>regression?r.y:r.x[1]));
        const a=axes(s,xr,yr,labels[0],labels[1]);
        ctx.save();ctx.beginPath();ctx.rect(a.p.l,a.p.t,a.p.r-a.p.l,a.p.b-a.p.t);ctx.clip();
        if(model&&!regression){
            const steps=kind==="knn"?24:48,dx=(xr[1]-xr[0])/steps,dy=(yr[1]-yr[0])/steps;
            ctx.globalAlpha=.15;
            for(let i=0;i<steps;i++)for(let j=0;j<steps;j++){
                const x=xr[0]+dx*i,y=yr[0]+dy*j,k=model.predict([x+dx/2,y+dy/2]);
                ctx.fillStyle=palette[k%palette.length];ctx.fillRect(a.x(x),a.y(y+dy),a.x(x+dx)-a.x(x)+.5,a.y(y)-a.y(y+dy)+.5);
            }ctx.globalAlpha=1;
        }
        if(model&&regression){
            ctx.strokeStyle=palette[2];ctx.lineWidth=2.5;ctx.beginPath();
            for(let i=0;i<=120;i++){
                const v=xr[0]+(xr[1]-xr[0])*i/120, p=model.predict([v]);
                if(i===0)ctx.moveTo(a.x(v),a.y(p));else ctx.lineTo(a.x(v),a.y(p));
            }ctx.stroke();
        }
        for(const r of rows){
            const v=heldOut.has(r.index),color=regression?(v?palette[0]:palette[1]):cluster?(model?palette[model.predict(r.x)%palette.length]:palette[1]):palette[r.y];
            const x=a.x(r.x[0]),y=a.y(regression?r.y:r.x[1]);
            ctx.beginPath();ctx.arc(x,y,v?4:3,0,2*Math.PI);ctx.fillStyle=color;ctx.globalAlpha=v?1:.72;ctx.fill();ctx.globalAlpha=1;
            if(v&&!regression){ctx.strokeStyle=s.color("--ink");ctx.lineWidth=1;ctx.stroke();}
        }
        ctx.restore();
    }
    function loss(canvas,history){
        const s=setup(canvas),{ctx,w,h,text}=s;
        if(!history.length){text("Loss appears during iterative training.",w/2,h/2,"center",12);return;}
        const max=Math.max(1e-8,...history.map(p=>p.loss));
        const a=axes(s,[1,Math.max(2,history.at(-1).epoch)],[0,max*1.05],"Epoch","Loss");
        ctx.strokeStyle=palette[2];ctx.lineWidth=2;ctx.beginPath();
        history.forEach((p,i)=>{if(i===0)ctx.moveTo(a.x(p.epoch),a.y(p.loss));else ctx.lineTo(a.x(p.epoch),a.y(p.loss));});ctx.stroke();
    }
    return {plot,loss,palette};
})();
