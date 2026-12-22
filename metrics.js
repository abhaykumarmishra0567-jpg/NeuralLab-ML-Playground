"use strict";
const Metrics = (() => {
    function regression(actual, predicted) {
        const n = actual.length, mean = actual.reduce((s,x)=>s+x,0)/n;
        let abs=0, sq=0, total=0;
        actual.forEach((x,i)=>{const e=x-predicted[i]; abs+=Math.abs(e);sq+=e*e;total+=(x-mean)**2;});
        return { MAE:abs/n, MSE:sq/n, RMSE:Math.sqrt(sq/n), "R²":total===0?null:1-sq/total };
    }
    function classification(actual, predicted) {
        let tp=0,tn=0,fp=0,fn=0;
        actual.forEach((y,i)=>{const p=predicted[i];if(y===1){if(p===1)tp++;else fn++;}else{if(p===1)fp++;else tn++;}});
        const precision=tp+fp?tp/(tp+fp):null, recall=tp+fn?tp/(tp+fn):null;
        return { Accuracy:(tp+tn)/actual.length, Precision:precision, Recall:recall,
            "F1 score":precision===null||recall===null?null:precision+recall?2*precision*recall/(precision+recall):0,
            tp,tn,fp,fn };
    }
    return {regression,classification};
})();
if(typeof module!=="undefined")module.exports=Metrics;
