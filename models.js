"use strict";

const ML = (() => {
    const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
    const distance = (a, b) => a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0);
    const sigmoid = z => 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, z))));
    function rng(seed = 42) {
        let state = seed >>> 0;
        return () => ((state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 4294967296);
    }
    function shuffle(a, random) {
        const b = [...a];
        for (let i = b.length - 1; i > 0; i--) {
            const j = Math.floor(random() * (i + 1));
            [b[i], b[j]] = [b[j], b[i]];
        }
        return b;
    }
    function split(rows, fraction, seed, stratify = false) {
        const random = rng(seed);
        const groups = stratify ? [rows.filter(r => r.y === 0), rows.filter(r => r.y === 1)] : [rows];
        const train = [], test = [];
        for (const group of groups) {
            if (group.length < 2) throw Error("At least two observations per class are required.");
            const s = shuffle(group, random), n = Math.max(1, Math.min(s.length - 1, Math.round(s.length * fraction)));
            train.push(...s.slice(0, n)); test.push(...s.slice(n));
        }
        return { train: shuffle(train, random), test: shuffle(test, random) };
    }
    function scaler(rows) {
        const center = rows[0].x.map((_, i) => mean(rows.map(r => r.x[i])));
        const scale = center.map((m, i) => Math.sqrt(mean(rows.map(r => (r.x[i] - m) ** 2))) || 1);
        return { apply: x => x.map((v, i) => (v - center[i]) / scale[i]) };
    }
    function* train(kind, rows, options) {
        if (!rows.length) throw Error("No training observations.");
        const scale = scaler(rows);
        const X = rows.map(r => scale.apply(r.x));
        const binary = ["logistic", "knn", "perceptron"].includes(kind);
        if (kind === "knn") {
            const k = Math.max(1, Math.min(rows.length, options.k));
            const predict = x => {
                const p = scale.apply(x);
                const neighbors = X.map((v, i) => [distance(v, p), rows[i].y]).sort((a, b) => a[0] - b[0]).slice(0, k);
                return neighbors.filter(n => n[1] === 1).length > k / 2 ? 1 : 0;
            };
            return { predict, lossName: "No iterative loss (KNN)", actualK: k };
        }
        if (kind === "kmeans") {
            const k = Math.min(options.k, X.length), random = rng(options.seed);
            const unique = [...new Map(X.map(p => [JSON.stringify(p), p])).values()];
            if (unique.length < k) throw Error("Cluster count exceeds distinct training points.");
            const centers = shuffle(unique, random).slice(0, k).map(p => [...p]);
            const nearest = p => {
                let best = 0;
                for (let j = 1; j < centers.length; j++) if (distance(p, centers[j]) < distance(p, centers[best])) best = j;
                return best;
            };
            for (let epoch = 0; epoch < options.epochs; epoch++) {
                const assignment = X.map(nearest);
                const sums = centers.map(p => p.map(() => 0)), counts = centers.map(() => 0);
                X.forEach((p, i) => { const j = assignment[i]; counts[j]++; p.forEach((v, d) => sums[j][d] += v); });
                let shift = 0;
                for (let j = 0; j < k; j++) {
                    if (!counts[j]) continue;
                    const next = sums[j].map(v => v / counts[j]);
                    shift += distance(next, centers[j]); centers[j] = next;
                }
                const loss = mean(X.map(p => distance(p, centers[nearest(p)])));
                yield { epoch: epoch + 1, loss };
                if (shift < 1e-10) break;
            }
            return { predict: x => nearest(scale.apply(x)), lossName: "Mean squared cluster distance", actualK: k,
                distance: x => { const p = scale.apply(x); return distance(p, centers[nearest(p)]); } };
        }
        const polynomial = kind === "polynomial";
        const features = x => polynomial ? Array.from({ length: options.degree }, (_, i) => x[0] ** (i + 1)) : x;
        const raw = X.map(features);
        const featureScale = scaler(raw.map(x => ({ x })));
        const A = raw.map(x => [1, ...featureScale.apply(x)]);
        const ys = rows.map(r => r.y), center = binary ? 0 : mean(ys);
        const spread = binary ? 1 : Math.sqrt(mean(ys.map(y => (y - center) ** 2))) || 1;
        const target = ys.map(y => (y - center) / spread);
        const w = A[0].map(() => 0);
        const dot = a => a.reduce((s, v, i) => s + v * w[i], 0);
        const perceptron = kind === "perceptron";
        for (let epoch = 0; epoch < options.epochs; epoch++) {
            const gradient = w.map(() => 0);
            let loss = 0;
            for (let i = 0; i < A.length; i++) {
                const z = dot(A[i]), t = target[i];
                const p = perceptron ? Number(z >= 0) : binary ? sigmoid(z) : z;
                const error = p - t;
                loss += perceptron ? Number(p !== t) : binary ? (Math.max(z,0) - z*t + Math.log1p(Math.exp(-Math.abs(z)))) : error ** 2;
                for (let j = 0; j < w.length; j++) gradient[j] += error * A[i][j];
            }
            for (let j = 0; j < w.length; j++) w[j] -= options.rate * gradient[j] / A.length;
            if (!Number.isFinite(loss) || w.some(v => !Number.isFinite(v))) throw Error("Training diverged. Reduce the learning rate.");
            yield { epoch: epoch + 1, loss: loss / A.length };
        }
        const score = x => dot([1, ...featureScale.apply(features(scale.apply(x)))]);
        return {
            predict: x => binary ? Number(score(x) >= 0) : score(x) * spread + center,
            lossName: perceptron ? "Misclassification rate" : binary ? "Cross-entropy" : "Normalized mean squared error"
        };
    }
    function parseCSV(text) {
        const records = [];
        let row = [], cell = "", quoted = false, closed = false;
        const field = () => { row.push(cell); cell = ""; closed = false; };
        const line = () => { field(); if (row.some(v => v.trim())) records.push(row); row = []; };
        text = text.replace(/^\uFEFF/, "");
        for (let i = 0; i < text.length; i++) {
            const c = text[i];
            if (quoted) {
                if (c === '"') {
                    if (text[i+1] === '"') { cell += '"'; i++; }
                    else { quoted = false; closed = true; }
                } else cell += c;
            } else if (c === ",") field();
            else if (c === "\r" || c === "\n") { if (c === "\r" && text[i+1] === "\n") i++; line(); }
            else if (closed) throw Error("Unexpected text after a quoted field.");
            else if (c === '"') { if (cell) throw Error("Unexpected quote in field."); quoted = true; }
            else cell += c;
        }
        if (quoted) throw Error("Unclosed quoted CSV field.");
        if (row.length || cell || closed) line();
        const headers = records.shift()?.map(s => s.trim());
        if (!headers?.length || headers.some(h => !h) || new Set(headers).size !== headers.length) throw Error("CSV requires unique column headers.");
        if (headers.length < 2 || headers.length > 30 || records.length > 2000 || records.length < 6) throw Error("Use 6–2,000 records and 2–30 columns.");
        if (records.some(r => r.length !== headers.length)) throw Error("CSV rows have inconsistent column counts.");
        return { headers, records };
    }
    const numeric = v => {
        const s = String(v ?? "").trim();
        if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(s)) return null;
        const n = Number(s);
        return Number.isFinite(n) && Math.abs(n) <= 1e9 ? n : null;
    };
    function prepare(data, kind, a, b, target) {
        const regression = ["linear","polynomial"].includes(kind), cluster = kind === "kmeans";
        if (a < 0 || a >= data.headers.length || (!cluster && (target < 0 || target >= data.headers.length)) ||
            (!regression && (b < 0 || b >= data.headers.length))) throw Error("Choose valid columns.");
        if ((!cluster && a === target) || (!regression && (a === b || (!cluster && b === target)))) throw Error("Select distinct feature and target columns.");
        const rows = [];
        for (const [i, row] of data.records.entries()) {
            const x = regression ? [numeric(row[a])] : [numeric(row[a]), numeric(row[b])];
            const y = cluster ? null : regression ? numeric(row[target]) : String(row[target] ?? "").trim();
            if (x.some(v => v === null) || (!cluster && (y === null || y === ""))) continue;
            rows.push({ x, y, index: i + 1 });
        }
        if (rows.length < 6) throw Error("At least six valid observations are needed.");
        let labels = null;
        if (!regression && !cluster) {
            labels = [...new Set(rows.map(r => r.y))].sort();
            if (labels.length !== 2) throw Error("Classification requires exactly two target labels.");
            rows.forEach(r => r.y = labels.indexOf(r.y));
        }
        return { rows, labels, dropped: data.records.length - rows.length };
    }
    return { rng, split, train, parseCSV, prepare, numeric };
})();
if (typeof module !== "undefined") module.exports = ML;
