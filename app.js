"use strict";
const $ = id => document.getElementById(id);
const definitions = {
    linear: ["Linear regression", "Regression", "Fit a straight line to predict a continuous target."],
    polynomial: ["Polynomial regression", "Regression", "Fit a nonlinear curve using polynomial features."],
    logistic: ["Logistic regression", "Classification", "Learn a linear boundary between two classes."],
    knn: ["K-nearest neighbors", "Classification", "Classify observations by their nearest training examples."],
    perceptron: ["Perceptron", "Classification", "Learn a linear classifier using prediction errors."],
    kmeans: ["K-means clustering", "Clustering", "Discover groups of similar observations without labels."]
};
let kind = "linear", data, imported, prepared, model, history = [], predictions = [], heldOut = new Set();
let busy = false, cancelled = false, exportHeaders = [];
const regression = () => ["linear", "polynomial"].includes(kind);
const classification = () => !regression() && kind !== "kmeans";
const format = n => n === null || !Number.isFinite(n) ? "—" : Number(n.toPrecision(4)).toString();
const pause = () => new Promise(resolve => setTimeout(resolve, 0));
function number(id, min, max, integer = false) {
    const n = Number($(id).value);
    if (!$(id).value.trim() || !Number.isFinite(n) || n < min || n > max || (integer && !Number.isInteger(n)))
        throw Error("Check the " + id + " setting (" + min + "–" + max + ").");
    return n;
}
function status(message, error = false) {
    $("status").textContent = message;
    $("status").classList.toggle("error", error);
}
function element(tag, value) {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    return node;
}
function setBusy(value) {
    busy = value;
    document.querySelectorAll(".config input, .config select, .config button, #models button").forEach(e => e.disabled = value);
    $("stop").disabled = !value;
    $("export").disabled = value || !predictions.length;
    $("train").disabled = value || !prepared;
}
function redraw() {
    const headers = data?.headers || [];
    MLCharts.plot($("plot"), prepared?.rows || [], kind, model, heldOut,
        [headers[Number($("x").value)] || "X", headers[Number($(regression() ? "target" : "y").value)] || "Y"]);
    MLCharts.loss($("loss"), history);
}
function legend() {
    const items = regression() ? [["Training",1],["Held-out",0],["Fitted curve",2]] :
        kind === "kmeans" ? (model ? Array.from({length:model.actualK},(_,i)=>["Cluster "+(i+1),i]) : [["Observations",1]]) :
        (prepared?.labels || []).map((name,i)=>["Class "+name,i]);
    $("legend").replaceChildren(...items.map(([label,i]) => {
        const span=element("span"), dot=element("i");
        dot.style.background=MLCharts.palette[i%MLCharts.palette.length];
        span.append(dot,document.createTextNode(label)); return span;
    }));
    if (!regression() && model) $("legend").append(element("span","Outlined: held-out data"));
}
function showMetrics(values = {}) {
    const keys = regression() ? ["MAE","MSE","RMSE","R²"] :
        classification() ? ["Accuracy","Precision","Recall","F1 score"] : ["Clusters","Test distance²","Train distance²","Test samples"];
    $("metrics").replaceChildren(...keys.map(key => {
        const card=element("div"); card.className="metric";
        const val=values[key];
        card.append(element("span",key),element("strong",classification() && val != null ? (100*val).toFixed(1)+"%" : format(val)));
        return card;
    }));
}
function clearResults() {
    model=null; history=[]; predictions=[]; heldOut=new Set();
    $("export").disabled=true; $("progress").value=0;
    $("lossLabel").textContent=kind==="knn"?"No iterative loss (KNN)":"";
    $("plotLabel").textContent="Dataset preview";
    $("partition").textContent=""; $("predictionTable").replaceChildren();
    $("predictionNote").textContent="Train a model to see held-out predictions.";
    showMetrics();
}
function preview() {
    clearResults(); prepared=null;
    try {
        if(!data) throw Error("Choose a CSV file to import.");
        prepared=ML.prepare(data,kind,Number($("x").value),Number($("y").value),Number($("target").value));
        $("datasetInfo").textContent=prepared.rows.length+" valid observations · "+prepared.dropped+" skipped";
        status("Ready to train.");
    } catch(e) { $("datasetInfo").textContent=data?data.records.length+" records":"";status(e.message,true); }
    $("train").disabled=!prepared || busy; legend(); redraw();
}
function columns() {
    for(const id of ["x","y","target"]){
        $(id).replaceChildren(...(data?.headers || []).map((name,i)=>{
            const opt=element("option",name);opt.value=i;return opt;
        }));
    }
    $("x").value="0"; $("y").value="1";
    $("target").value=String(regression()?1:2);
}
function generate() {
    try {
        const size=number("size",30,1000,true), seed=number("seed",0,4294967295,true);
        data=synthetic(kind,size,seed,Number($("noise").value)); columns(); preview();
    } catch(e) { status(e.message,true); }
}
function changeDataset() {
    const custom=$("datasetMode").value==="custom";
    $("generator").hidden=custom;
    if(custom){ data=imported;columns();preview(); }else generate();
}
function selectModel(name) {
    if(busy)return;
    kind=name;
    const [title,category,description]=definitions[name];
    $("title").textContent=title; $("category").textContent=category; $("description").textContent=description;
    document.querySelectorAll("#models button").forEach(b=>{
        const selected=b.dataset.kind===kind;b.classList.toggle("selected",selected);b.setAttribute("aria-pressed",selected);
    });
    $("yLabel").hidden=regression(); $("targetLabel").hidden=kind==="kmeans";
    $("rateLabel").hidden=["knn","kmeans"].includes(kind); $("epochsLabel").hidden=kind==="knn";
    $("degreeLabel").hidden=kind!=="polynomial"; $("kLabel").hidden=!["knn","kmeans"].includes(kind);
    $("kText").textContent=kind==="kmeans"?"Clusters":"Neighbors";$("k").value=kind==="kmeans"?3:5;$("k").max=kind==="kmeans"?8:20;
    changeDataset();
}
function renderTable(test, values) {
    const label=v=>classification()?prepared.labels[v]:kind==="kmeans"?"Cluster "+(v+1):v;
    exportHeaders=["Row",data.headers[Number($("x").value)]];
    if(!regression())exportHeaders.push(data.headers[Number($("y").value)]);
    if(kind!=="kmeans")exportHeaders.push("Actual");
    exportHeaders.push("Predicted");
    if(regression())exportHeaders.push("Absolute error");
    predictions=test.map((r,i)=>[r.index,...r.x,...(kind==="kmeans"?[]:[label(r.y)]),label(values[i]),...(regression()?[Math.abs(r.y-values[i])]:[])]);
    const head=element("thead"), row=element("tr");row.append(...exportHeaders.map(h=>element("th",h)));head.append(row);
    const body=element("tbody");
    for(const values of predictions.slice(0,100)){
        const tr=element("tr");tr.append(...values.map(v=>element("td",typeof v==="number"?format(v):v)));body.append(tr);
    }
    $("predictionTable").replaceChildren(head,body);
    $("predictionNote").textContent="Showing "+Math.min(100,predictions.length)+" of "+predictions.length+" held-out predictions. Export includes all.";
}
async function train() {
    if(busy || !prepared)return;
    clearResults();setBusy(true);cancelled=false;
    try {
        const options={
            seed:number("seed",0,4294967295,true),
            rate: $("rateLabel").hidden ? .05 : number("rate",.001,.2),
            epochs:kind==="knn"?1:number("epochs",1,1000,true),
            degree:Number($("degree").value),
            k:$("kLabel").hidden?1:number("k",1,kind==="kmeans"?8:20,true)
        };
        const {train: training,test}=ML.split(prepared.rows,number("split",50,90,true)/100,options.seed,classification());
        if(["knn","kmeans"].includes(kind) && options.k>training.length)throw Error("K cannot exceed the number of training observations.");
        status("Training…"); await pause();
        const iterator=ML.train(kind,training,options);let step=iterator.next();
        while(!step.done){
            history.push(step.value);
            if(history.length%10===0){
                $("progress").value=100*step.value.epoch/options.epochs;
                status("Training epoch "+step.value.epoch+"…");await pause();
                if(cancelled)break;
            }
            step=iterator.next();
        }
        if(cancelled){clearResults();status("Training stopped.");return;}
        model=step.value;
        const values=test.map(r=>model.predict(r.x));
        if(values.some(v=>!Number.isFinite(v)))throw Error("Some predictions are not finite. Try a different dataset or lower polynomial degree.");
        heldOut=new Set(test.map(r=>r.index));
        let metrics;
        if(regression())metrics=Metrics.regression(test.map(r=>r.y),values);
        else if(classification())metrics=Metrics.classification(test.map(r=>r.y),values);
        else metrics={"Clusters":model.actualK,"Test distance²":test.reduce((s,r)=>s+model.distance(r.x),0)/test.length,
            "Train distance²":training.reduce((s,r)=>s+model.distance(r.x),0)/training.length,"Test samples":test.length};
        showMetrics(metrics);renderTable(test,values);legend();redraw();
        $("plotLabel").textContent=regression()?"Fitted curve":kind==="kmeans"?"Cluster regions":"Decision regions";
        $("lossLabel").textContent=model.lossName;
        $("partition").textContent=training.length+" train / "+test.length+" test";
        $("progress").value=100;
        status("Training complete."+ (classification()?" Positive class: "+prepared.labels[1]+".":""));
    } catch(e){clearResults();legend();redraw();status(e.message,true);}
    finally{setBusy(false);}
}
function csvCell(v){
    let s=String(v);
    if(typeof v==="string" && /^[\s]*[=+\-@\t\r]/.test(s))s="'"+s;
    return '"'+s.replace(/"/g,'""')+'"';
}
$("export").onclick=()=>{
    const csv=[exportHeaders,...predictions].map(r=>r.map(csvCell).join(",")).join("\r\n");
    const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
    const a=element("a");a.href=url;a.download="neurallab-"+kind+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$("file").onchange=async()=>{
    const file=$("file").files[0];if(!file||busy)return;
    try{
        if(file.size>2*1024*1024)throw Error("CSV must be 2 MB or smaller.");
        imported=ML.parseCSV(await file.text());$("datasetMode").value="custom";changeDataset();
    }catch(e){status(e.message,true);}finally{$("file").value="";}
};
$("upload").onclick=()=>$("file").click();
$("datasetMode").onchange=changeDataset;
$("generate").onclick=generate;
$("noise").oninput=()=>$("noiseValue").textContent=$("noise").value;
for(const id of ["x","y","target","split","seed","rate","epochs","degree","k"])$(id).onchange=preview;
$("train").onclick=train;
$("stop").onclick=()=>{cancelled=true;status("Stopping…");};
function theme(value){
    document.documentElement.dataset.theme=value;
    $("theme").textContent=value==="dark"?"Light mode":"Dark mode";
    try{localStorage.setItem("neurallab-theme",value);}catch{}
    redraw();
}
$("theme").onclick=()=>theme(document.documentElement.dataset.theme==="light"?"dark":"light");
for(const category of ["Regression","Classification","Clustering"]){
    $("models").append(element("h3",category));
    for(const [name,info] of Object.entries(definitions)){
        if(info[1]!==category)continue;
        const b=element("button",info[0]);b.dataset.kind=name;b.onclick=()=>selectModel(name);$("models").append(b);
    }
}
selectModel(kind);
try{theme(localStorage.getItem("neurallab-theme")==="light"?"light":"dark");}catch{}
let frame;
window.addEventListener("resize",()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(redraw);});
