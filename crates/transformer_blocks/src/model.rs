//! The block-constructor model: a chain of blocks applied to token
//! embeddings, then a softmax over the vocabulary from the last position.
//!
//! Weights of every parameter lie end to end in one `Vec<f64>`, in the order
//! the parameters are created, so the WASM side hands them over as one array.

use serde::Serialize;

pub type M = Vec<Vec<f64>>;

const MAX_TOKENS: usize = 24;
const BLOCK_KINDS: [&str; 10] =
    ["position", "learned", "attention", "ffn", "linear", "norm", "activation", "dropout", "scale", "pool"];

fn zeros(n: usize, m: usize) -> M {
    vec![vec![0.0; m]; n]
}

fn mm(a: &M, b: &M) -> M {
    let mut out = zeros(a.len(), b[0].len());
    for i in 0..a.len() {
        for k in 0..b.len() {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..b[0].len() {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

fn add(a: &mut M, b: &M) {
    for i in 0..a.len() {
        for j in 0..a[i].len() {
            a[i][j] += b[i][j];
        }
    }
}

fn tr(a: &M) -> M {
    let mut out = zeros(a[0].len(), a.len());
    for (i, row) in a.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            out[j][i] = *v;
        }
    }
    out
}

fn softmax(v: &[f64]) -> Vec<f64> {
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = v.iter().map(|&x| (x - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|&x| x / sum).collect()
}

fn act(x: f64, kind: &str) -> f64 {
    match kind {
        "relu" => x.max(0.0),
        "silu" => x / (1.0 + (-x).exp()),
        "gelu" => {
            0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
        }
        _ => x.tanh(),
    }
}

fn dact(x: f64, kind: &str) -> f64 {
    match kind {
        "relu" => f64::from(x > 0.0),
        "silu" => {
            let v = 1.0 / (1.0 + (-x).exp());
            v + x * v * (1.0 - v)
        }
        "gelu" => {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            let v = (c * (x + 0.044715 * x * x * x)).tanh();
            0.5 * (1.0 + v) + 0.5 * x * (1.0 - v * v) * c * (1.0 + 3.0 * 0.044715 * x * x)
        }
        _ => 1.0 - x.tanh() * x.tanh(),
    }
}

/// The JS engine's seeded generator, kept bit for bit so a run set up in
/// the browser with the same seed draws the same weights and batches.
#[derive(Clone, Copy)]
pub struct Rng(pub i32);

impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let u = self.0 as u32;
        let mut t = (u ^ (u >> 15)).wrapping_mul(u | 1);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61)) ^ t;
        (t ^ (t >> 14)) as f64 / 4294967296.0
    }
}

/// One block of the chain, as the builder laid it down.
#[derive(Clone, Debug, Serialize)]
pub struct Spec {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub name: String,
    #[serde(skip_serializing_if = "is_zero_count", default)]
    pub heads: usize,
    #[serde(skip_serializing_if = "is_false", default)]
    pub causal: bool,
    #[serde(skip_serializing_if = "is_false", default)]
    pub residual: bool,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub activation: String,
    #[serde(skip_serializing_if = "is_zero_count", default)]
    pub expansion: usize,
    #[serde(rename = "kind", skip_serializing_if = "String::is_empty", default)]
    pub norm_kind: String,
    #[serde(skip_serializing_if = "is_zero", default)]
    pub rate: f64,
    #[serde(skip_serializing_if = "is_zero", default)]
    pub factor: f64,
    #[serde(rename = "pool", skip_serializing_if = "String::is_empty", default)]
    pub pool_kind: String,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}
fn is_zero_count(v: &usize) -> bool {
    *v == 0
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// `kind` names the norm (`layer`/`rms`) and `pool` the aggregation
/// (`mean`/`last`); both arrive as `kind` in the builder's JSON.
#[derive(serde::Deserialize, Default)]
struct RawSpec {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    heads: usize,
    #[serde(default)]
    causal: bool,
    #[serde(default)]
    residual: bool,
    #[serde(default)]
    activation: String,
    #[serde(default)]
    expansion: usize,
    #[serde(rename = "kind", default)]
    kind2: Option<String>,
    #[serde(default)]
    rate: f64,
    #[serde(default)]
    factor: f64,
}

impl Spec {
    fn from_raw(raw: RawSpec) -> Result<Self, String> {
        let kind2 = raw.kind2.unwrap_or_default();
        let kind = raw.kind.as_str();
        let kind = String::from(kind);
        Ok(Self {
            kind: kind.clone(),
            name: raw.name,
            heads: raw.heads,
            causal: raw.causal,
            residual: raw.residual,
            activation: raw.activation,
            expansion: raw.expansion,
            norm_kind: if kind == "norm" { kind2.clone() } else { String::new() },
            rate: raw.rate,
            factor: raw.factor,
            pool_kind: if kind == "pool" { kind2 } else { String::new() },
        })
    }
}

struct Param {
    key: String,
    n: usize,
    m: usize,
}

#[derive(Serialize)]
pub struct Head {
    /// Scaled scores `[row][col]`, before the softmax.
    pub scores: M,
    /// Attention probabilities `[row][col]`.
    #[serde(rename = "A")]
    pub probs: M,
}

/// What one block saw and produced, for the page's matrices.
#[derive(Serialize)]
pub struct Cache {
    pub input: M,
    pub output: M,
    #[serde(rename = "Q", skip_serializing_if = "Option::is_none")]
    pub q: Option<M>,
    #[serde(rename = "K", skip_serializing_if = "Option::is_none")]
    pub k: Option<M>,
    #[serde(rename = "V", skip_serializing_if = "Option::is_none")]
    pub v: Option<M>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub joined: Option<M>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heads: Option<Vec<Head>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre: Option<M>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden: Option<M>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normalized: Option<M>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<M>,
    /// `1 / sqrt(variance + eps)` of each row, for the norm blocks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inv: Option<Vec<f64>>,
    /// The temperature an attention block softmaxed with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
}

struct Node {
    spec: Spec,
    /// Key and parameter index of each weight, in creation order.
    w: Vec<(String, usize)>,
}

impl Node {
    fn weight(&self, key: &str) -> usize {
        self.w.iter().find(|(k, _)| k == key).map(|(_, p)| *p).expect("weight of the block")
    }
}

/// A next-word example: the first `len` of the flat ids, and the target.
#[derive(Clone, Copy)]
struct Sample {
    at: usize,
    len: usize,
    target: usize,
}

#[derive(Default)]
struct Data {
    ids: Vec<usize>,
    train: Vec<Sample>,
    validation: Vec<Sample>,
}

/// Result of a forward pass: the chain's caches and the next-word distribution.
pub struct Forward {
    /// The token embeddings the chain starts from.
    pub base: M,
    /// Scores of every vocabulary word for the last position.
    pub logits: Vec<f64>,
    pub output: M,
    pub caches: Vec<Cache>,
    pub probs: Vec<f64>,
}

pub struct Model {
    pub d: usize,
    pub vocab: usize,
    /// The generator's state: it moves with every draw, so a snapshot
    /// carries it and the restored run draws the same batches.
    pub seed: Rng,
    pub step: u32,
    params: Vec<Param>,
    offs: Vec<usize>,
    /// Every weight, end to end; see the module note.
    pub weights: Vec<f64>,
    /// Adam's first and second moments, laid out like `weights`.
    moments: Option<(Vec<f64>, Vec<f64>)>,
    nodes: Vec<Node>,
    data: Data,
}

pub struct Metrics {
    pub loss: f64,
    pub accuracy: f64,
}

pub struct Step {
    pub loss: f64,
    pub gradient_norm: f64,
}

impl Model {
    /// `plan` is the builder's chain of blocks as JSON.
    pub fn new(plan: &str, dimension: usize, vocab: usize, seed: u32) -> Result<Self, String> {
        if !(2..=32).contains(&dimension) {
            return Err("Размерность должна быть целым числом от 2 до 32.".into());
        }
        let raw: Vec<RawSpec> = serde_json::from_str(plan).map_err(|e| format!("граф: {e}"))?;
        if raw.len() > 16 {
            return Err("Не более 16 вычислительных блоков.".into());
        }
        let d = dimension;
        let mut model = Self {
            d,
            vocab,
            seed: Rng(seed as i32),
            step: 0,
            params: Vec::new(),
            offs: Vec::new(),
            weights: Vec::new(),
            moments: None,
            nodes: Vec::new(),
            data: Data::default(),
        };
        model.weight("E", vocab, d, 0.6);
        model.weight("Wout", vocab, d, 0.3);
        for (index, raw) in raw.into_iter().enumerate() {
            let spec = Spec::from_raw(raw).map_err(|e| e)?;
            if !BLOCK_KINDS.contains(&spec.kind.as_str()) {
                return Err("Неизвестный вычислительный блок.".into());
            }
            let name = |key: &str| format!("{index}.{key}");
            let mut w = Vec::new();
            let scale_q = 0.3 / (d as f64 / 4.0).sqrt();
            match spec.kind.as_str() {
                "attention" => {
                    if ![1, 2, 4, 8].contains(&spec.heads) || d % spec.heads != 0 {
                        return Err("Число голов должно делить размерность.".into());
                    }
                    for key in ["Q", "K", "V", "O"] {
                        w.push((key.to_string(), model.weight(&name(key), d, d, scale_q)));
                    }
                }
                "ffn" => {
                    if ![1, 2, 4].contains(&spec.expansion)
                        || !["tanh", "relu", "gelu", "silu"].contains(&spec.activation.as_str())
                    {
                        return Err("Недопустимая конфигурация полносвязного блока.".into());
                    }
                    let e = d * spec.expansion;
                    w.push(("A".to_string(), model.weight(&name("A"), d, e, 0.4 / (d as f64).sqrt())));
                    w.push(("b".to_string(), model.weight(&name("b"), 1, e, 0.0)));
                    w.push(("B".to_string(), model.weight(&name("B"), e, d, 0.4 / (d as f64).sqrt())));
                    w.push(("c".to_string(), model.weight(&name("c"), 1, d, 0.0)));
                }
                "linear" => {
                    w.push(("A".to_string(), model.weight(&name("A"), d, d, 0.5 / (d as f64).sqrt())));
                    w.push(("b".to_string(), model.weight(&name("b"), 1, d, 0.0)));
                }
                "learned" => w.push(("P".to_string(), model.weight(&name("P"), MAX_TOKENS, d, 0.1))),
                "norm" => {
                    if !["layer", "rms"].contains(&spec.norm_kind.as_str()) {
                        return Err("Неизвестная нормализация.".into());
                    }
                    let g = model.weight(&name("g"), 1, d, 0.0);
                    model.weights[model.offs[g]..model.offs[g] + d].fill(1.0);
                    w.push(("g".to_string(), g));
                    if spec.norm_kind != "rms" {
                        w.push(("b".to_string(), model.weight(&name("b"), 1, d, 0.0)));
                    }
                }
                "activation" => {
                    if !["tanh", "relu", "gelu", "silu"].contains(&spec.activation.as_str()) {
                        return Err("Неизвестная активация.".into());
                    }
                }
                "pool" => {
                    if !["mean", "last"].contains(&spec.pool_kind.as_str()) {
                        return Err("Неизвестная агрегация.".into());
                    }
                }
                "dropout" => {
                    if !spec.rate.is_finite() || !(0.0..=0.8).contains(&spec.rate) {
                        return Err("Вероятность отключения должна быть от 0 до 0,8.".into());
                    }
                }
                "scale" => {
                    if !spec.factor.is_finite() || spec.factor.abs() > 5.0 {
                        return Err("Масштаб должен быть от −5 до 5.".into());
                    }
                }
                _ => {}
            }
            model.nodes.push(Node { spec, w });
        }
        Ok(model)
    }

    /// Creates a parameter filled from the seeded generator; returns its index.
    fn weight(&mut self, key: &str, n: usize, m: usize, scale: f64) -> usize {
        self.offs.push(self.weights.len());
        self.params.push(Param { key: key.to_string(), n, m });
        for _ in 0..n * m {
            // A zero scale draws nothing, as in the JavaScript engine.
            self.weights.push(if scale != 0.0 { (self.seed.next() * 2.0 - 1.0) * scale } else { 0.0 });
        }
        self.params.len() - 1
    }

    /// Restarts the batch and dropout generator.
    pub fn reseed(&mut self, seed: i32) {
        self.seed = Rng(seed);
    }

    pub fn plan(&self) -> Result<String, String> {
        serde_json::to_string(&self.nodes.iter().map(|n| &n.spec).collect::<Vec<_>>()).map_err(|e| e.to_string())
    }

    /// Token ids of each sample, the sample lengths, and the target of each;
    /// the first `validation_len` samples are the validation set.
    pub fn set_data(
        &mut self,
        ids: Vec<usize>,
        lens: Vec<usize>,
        targets: Vec<usize>,
        validation_len: usize,
    ) -> Result<(), String> {
        let mut at = 0;
        let mut all = Vec::with_capacity(lens.len());
        for (&len, &target) in lens.iter().zip(&targets) {
            if len == 0 || len > MAX_TOKENS || at + len > ids.len() || target >= self.vocab {
                return Err("Некорректные примеры для обучения.".into());
            }
            all.push(Sample { at, len, target });
            at += len;
        }
        if at != ids.len() || validation_len > all.len() {
            return Err("Некорректные примеры для обучения.".into());
        }
        let rest = all.split_off(validation_len.min(all.len()));
        self.data = Data { ids, train: rest, validation: all };
        Ok(())
    }

    pub fn sample_count(&self) -> (usize, usize) {
        (self.data.train.len(), self.data.validation.len())
    }

    fn sample_ids(&self, s: Sample) -> &[usize] {
        &self.data.ids[s.at..s.at + s.len]
    }

    /// Row `i` of parameter `p`.
    fn row(&self, p: usize, i: usize) -> &[f64] {
        let m = self.params[p].m;
        let at = self.offs[p] + i * m;
        &self.weights[at..at + m]
    }

    pub fn forward(&mut self, ids: &[usize], training: bool, temperature: f64) -> Result<Forward, String> {
        if ids.is_empty() || ids.len() > MAX_TOKENS {
            return Err("Контекст: от 1 до 24 токенов.".into());
        }
        if ids.iter().any(|&i| i >= self.vocab) {
            return Err("Слово вне словаря.".into());
        }
        let d = self.d;
        let mut x: M = ids.iter().map(|&i| self.row(0, i).to_vec()).collect();
        let mut caches = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let spec = &node.spec;
            let input = x.clone();
            let n = input.len();
            let mut cache = Cache {
                input,
                output: Vec::new(),
                q: None,
                k: None,
                v: None,
                joined: None,
                heads: None,
                pre: None,
                hidden: None,
                normalized: None,
                mask: None,
                inv: None,
                temperature: None,
            };
            let mut y = match spec.kind.as_str() {
                "position" => x
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(|(dd, &v)| {
                                let shift = if dd % 2 == 1 {
                                    (i as f64 / 10000f64.powf((dd as f64 - 1.0) / d as f64)).cos()
                                } else {
                                    (i as f64 / 10000f64.powf(dd as f64 / d as f64)).sin()
                                };
                                v + 0.6 * shift
                            })
                            .collect()
                    })
                    .collect(),
                "learned" => {
                    let p = node.weight("P");
                    x.iter()
                        .enumerate()
                        .map(|(i, row)| row.iter().enumerate().map(|(dd, &v)| v + self.row(p, i)[dd]).collect())
                        .collect()
                }
                "attention" => {
                    let (q, k, v) = (node.weight("Q"), node.weight("K"), node.weight("V"));
                    let q = mm(&x, &self.matrix(q));
                    let k = mm(&x, &self.matrix(k));
                    let v = mm(&x, &self.matrix(v));
                    let mut joined = zeros(n, d);
                    let dk = d / spec.heads;
                    let mut heads = Vec::with_capacity(spec.heads);
                    for h in 0..spec.heads {
                        let mut scores = zeros(n, n);
                        for i in 0..n {
                            for j in 0..n {
                                let mut s = 0.0;
                                for dd in h * dk..(h + 1) * dk {
                                    s += q[i][dd] * k[j][dd];
                                }
                                scores[i][j] = s / (dk as f64).sqrt();
                            }
                        }
                        let cache_temperature = Some(temperature);
                        let probs: M = scores
                            .iter()
                            .enumerate()
                            .map(|(i, row)| {
                                softmax(
                                    &row.iter()
                                        .enumerate()
                                        .map(|(j, &v)| {
                                            if spec.causal && j > i { f64::NEG_INFINITY } else { v / temperature }
                                        })
                                        .collect::<Vec<_>>(),
                                )
                            })
                            .collect();
                        for i in 0..n {
                            for j in 0..n {
                                let a = probs[i][j];
                                if a == 0.0 {
                                    continue;
                                }
                                for dd in h * dk..(h + 1) * dk {
                                    joined[i][dd] += a * v[j][dd];
                                }
                            }
                        }
                        cache.temperature = cache_temperature;
                        heads.push(Head { scores, probs });
                    }
                    cache.q = Some(q);
                    cache.k = Some(k);
                    cache.v = Some(v);
                    cache.joined = Some(joined.clone());
                    cache.heads = Some(heads);
                    mm(&joined, &self.matrix(node.weight("O")))
                }
                "ffn" => {
                    let (a, b, bw, c) =
                        (node.weight("A"), node.weight("b"), node.weight("B"), node.weight("c"));
                    let pre: M = mm(&x, &self.matrix(a))
                        .into_iter()
                        .map(|row| row.iter().enumerate().map(|(j, v)| v + self.row(b, 0)[j]).collect())
                        .collect();
                    let hidden: M = pre
                        .iter()
                        .map(|row| row.iter().map(|&v| act(v, &spec.activation)).collect())
                        .collect();
                    cache.pre = Some(pre);
                    cache.hidden = Some(hidden.clone());
                    mm(&hidden, &self.matrix(bw))
                        .into_iter()
                        .map(|row| row.iter().enumerate().map(|(j, v)| v + self.row(c, 0)[j]).collect())
                        .collect()
                }
                "linear" => {
                    let (a, b) = (node.weight("A"), node.weight("b"));
                    mm(&x, &self.matrix(a))
                        .into_iter()
                        .map(|row| row.iter().enumerate().map(|(j, v)| v + self.row(b, 0)[j]).collect())
                        .collect()
                }
                "activation" => x
                    .iter()
                    .map(|row| row.iter().map(|&v| act(v, &spec.activation)).collect())
                    .collect(),
                "norm" => {
                    let g = self.row(node.weight("g"), 0).to_vec();
                    let b = (spec.norm_kind != "rms").then(|| self.row(node.weight("b"), 0).to_vec());
                    let mut normalized = Vec::with_capacity(n);
                    let mut inv = Vec::with_capacity(n);
                    let mut out = Vec::with_capacity(n);
                    for row in &x {
                        let mean =
                            if spec.norm_kind == "rms" { 0.0 } else { row.iter().sum::<f64>() / d as f64 };
                        let centered: Vec<f64> = row.iter().map(|v| v - mean).collect();
                        let i = 1.0 / (centered.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-5).sqrt();
                        let norm: Vec<f64> = centered.iter().map(|v| v * i).collect();
                        inv.push(i);
                        out.push(norm.iter().enumerate().map(|(j, &v)| v * g[j] + b.as_ref().map_or(0.0, |b| b[j])).collect());
                        normalized.push(norm);
                    }
                    cache.normalized = Some(normalized);
                    cache.inv = Some(inv);
                    out
                }
                "dropout" => {
                    let mut mask = zeros(n, d);
                    if training {
                        for row in &mut mask {
                            for v in row.iter_mut() {
                                *v = if self.seed.next() < spec.rate { 0.0 } else { 1.0 / (1.0 - spec.rate) };
                            }
                        }
                    } else {
                        for row in &mut mask {
                            for v in row.iter_mut() {
                                *v = 1.0;
                            }
                        }
                    }
                    cache.mask = Some(mask.clone());
                    x.iter().enumerate().map(|(i, row)| row.iter().enumerate().map(|(j, &v)| v * mask[i][j]).collect()).collect()
                }
                "scale" => x.iter().map(|row| row.iter().map(|v| v * spec.factor).collect()).collect(),
                "pool" => {
                    let mut out = vec![vec![0.0; d]];
                    if spec.pool_kind == "last" {
                        out[0] = x[n - 1].clone();
                    } else {
                        for row in &x {
                            for dd in 0..d {
                                out[0][dd] += row[dd] / n as f64;
                            }
                        }
                    }
                    out
                }
                _ => unreachable!("checked at construction"),
            };
            if spec.residual && ["attention", "ffn", "linear"].contains(&spec.kind.as_str()) {
                add(&mut y, &cache.input);
            }
            cache.output = y.clone();
            caches.push(cache);
            x = y;
        }
        let last = x[x.len() - 1].clone();
        let logits: Vec<f64> = (0..self.vocab).map(|v| self.row(1, v).iter().zip(&last).map(|(a, b)| a * b).sum()).collect();
        let probs = softmax(&logits);
        let base = caches.first().map(|c| c.input.clone()).unwrap_or_default();
        Ok(Forward { base, logits, output: x, caches, probs })
    }

    /// Parameter `p` as a matrix — used where the backward pass transposes.
    fn matrix(&self, p: usize) -> M {
        (0..self.params[p].n).map(|i| self.row(p, i).to_vec()).collect()
    }

    /// Forward and backward on one example; the loss, and the gradient of
    /// every weight laid out like `weights`.
    /// The loss of one example and the gradient of every weight, laid out like `weights`.
    pub fn gradients(
        &mut self,
        ids: &[usize],
        target: usize,
        objective: &str,
    ) -> Result<(f64, Vec<f64>), String> {
        let f = self.forward(ids, true, 1.0)?;
        let d = self.d;
        let v = self.vocab;
        let mut grads = vec![0.0; self.weights.len()];
        let mut dl = f.probs.clone();
        let loss;
        if objective == "mse" {
            loss = f.probs.iter().enumerate().map(|(i, &p)| (p - f64::from(i == target)).powi(2)).sum::<f64>() / v as f64;
            let dp: Vec<f64> =
                f.probs.iter().enumerate().map(|(i, &p)| 2.0 * (p - f64::from(i == target)) / v as f64).collect();
            let dot: f64 = dp.iter().zip(&f.probs).map(|(a, b)| a * b).sum();
            for i in 0..v {
                dl[i] = f.probs[i] * (dp[i] - dot);
            }
        } else {
            loss = -(f.probs[target] + 1e-15).ln();
            dl[target] -= 1.0;
        }
        let mut dx = zeros(f.output.len(), d);
        let last = &f.output[f.output.len() - 1];
        let last_row = f.output.len() - 1;
        {
            let gw = self.offs[1];
            for i in 0..v {
                let w = self.row(1, i);
                let g = &mut grads[gw + i * d..gw + (i + 1) * d];
                for dd in 0..d {
                    g[dd] += dl[i] * last[dd];
                    dx[last_row][dd] += dl[i] * w[dd];
                }
            }
        }
        for index in (0..f.caches.len()).rev() {
            let cache = &f.caches[index];
            let node = &self.nodes[index];
            let spec = &node.spec;
            let x = &cache.input;
            let n = x.len();
            let dy = &dx;
            let mut d_input = zeros(n, d);
            // Adds `m` to the gradient of the block's weight `key`.
            macro_rules! to_weight {
                ($key:expr, $m:expr) => {{
                    let p = node.weight($key);
                    let cols = self.params[p].m;
                    let off = self.offs[p];
                    for (i, row) in $m.iter().enumerate() {
                        for (j, gv) in row.iter().enumerate() {
                            grads[off + i * cols + j] += gv;
                        }
                    }
                }};
            }
            let w = |key: &str| self.matrix(node.weight(key));
            match spec.kind.as_str() {
                "position" => d_input = dy.clone(),
                "learned" => {
                    d_input = dy.clone();
                    for i in 0..n {
                        for dd in 0..d {
                            let p = node.weight("P");
                            grads[self.offs[p] + i * d + dd] += dy[i][dd];
                        }
                    }
                }
                "attention" => {
                    let v = cache.v.as_ref().expect("attention cache");
                    let q_cache = cache.q.as_ref().expect("attention cache");
                    let k_cache = cache.k.as_ref().expect("attention cache");
                    let a_probs = cache.heads.as_ref().expect("attention cache");
                    let joined = cache.joined.as_ref().expect("attention cache");
                    to_weight!("O", mm(&tr(joined), dy));
                    let o = w("O");
                    let dj = mm(dy, &tr(&o));
                    let (qw, kw) = (w("Q"), w("K"));
                    let (mut dq, mut dkv, mut dv) = (zeros(n, d), zeros(n, d), zeros(n, d));
                    let dk = d / spec.heads;
                    for (h, head) in a_probs.iter().enumerate() {
                        let a = &head.probs;
                        let mut da = zeros(n, n);
                        for i in 0..n {
                            for j in 0..n {
                                for dd in h * dk..(h + 1) * dk {
                                    da[i][j] += dj[i][dd] * v[j][dd];
                                    dv[j][dd] += a[i][j] * dj[i][dd];
                                }
                            }
                        }
                        for i in 0..n {
                            let dot: f64 = da[i].iter().zip(&a[i]).map(|(x, y)| x * y).sum();
                            for j in 0..n {
                                let ds = a[i][j] * (da[i][j] - dot) / (dk as f64).sqrt();
                                for dd in h * dk..(h + 1) * dk {
                                    dq[i][dd] += ds * k_cache[j][dd];
                                    dkv[j][dd] += ds * q_cache[i][dd];
                                }
                            }
                        }
                    }
                    to_weight!("Q", mm(&tr(x), &dq));
                    to_weight!("K", mm(&tr(x), &dkv));
                    to_weight!("V", mm(&tr(x), &dv));
                    add(&mut d_input, &mm(&dq, &tr(&qw)));
                    add(&mut d_input, &mm(&dkv, &tr(&kw)));
                    add(&mut d_input, &mm(&dv, &tr(&w("V"))));
                }
                "ffn" => {
                    let hidden = cache.hidden.as_ref().expect("ffn cache");
                    let pre = cache.pre.as_ref().expect("ffn cache");
                    to_weight!("B", mm(&tr(hidden), dy));
                    for row in dy.iter() {
                        for j in 0..d {
                            let p = node.weight("c");
                            grads[self.offs[p] + j] += row[j];
                        }
                    }
                    let dh = mm(dy, &tr(&w("B")));
                    let dp: M = dh
                        .iter()
                        .enumerate()
                        .map(|(i, row)| {
                            row.iter().enumerate().map(|(j, &v)| v * dact(pre[i][j], &spec.activation)).collect()
                        })
                        .collect();
                    to_weight!("A", mm(&tr(x), &dp));
                    for row in &dp {
                        for (j, gv) in row.iter().enumerate() {
                            let p = node.weight("b");
                            grads[self.offs[p] + j] += gv;
                        }
                    }
                    d_input = mm(&dp, &tr(&w("A")));
                }
                "linear" => {
                    to_weight!("A", mm(&tr(x), dy));
                    for row in dy.iter() {
                        for j in 0..d {
                            let p = node.weight("b");
                            grads[self.offs[p] + j] += row[j];
                        }
                    }
                    d_input = mm(dy, &tr(&w("A")));
                }
                "activation" => {
                    d_input = dy
                        .iter()
                        .enumerate()
                        .map(|(i, row)| row.iter().enumerate().map(|(j, &v)| v * dact(x[i][j], &spec.activation)).collect())
                        .collect()
                }
                "norm" => {
                    let normalized = cache.normalized.as_ref().expect("norm cache");
                    let inv = cache.inv.as_ref().expect("norm cache");
                    let g = self.row(node.weight("g"), 0).to_vec();
                    let has_b = spec.norm_kind != "rms";
                    let pb = has_b.then(|| node.weight("b"));
                    let (pg, d) = (node.weight("g"), d);
                    d_input = dy
                        .iter()
                        .enumerate()
                        .map(|(i, row)| {
                            let dz: Vec<f64> = row.iter().enumerate().map(|(j, &v)| v * g[j]).collect();
                            let mean = dz.iter().sum::<f64>() / d as f64;
                            let dot: f64 = dz.iter().zip(&normalized[i]).map(|(a, b)| a * b).sum::<f64>() / d as f64;
                            for j in 0..d {
                                grads[self.offs[pg] + j] += row[j] * normalized[i][j];
                                if let Some(pb) = pb {
                                    grads[self.offs[pb] + j] += row[j];
                                }
                            }
                            dz.iter()
                                .enumerate()
                                .map(|(j, &v)| {
                                    inv[i] * (v - if spec.norm_kind == "rms" { 0.0 } else { mean } - normalized[i][j] * dot)
                                })
                                .collect()
                        })
                        .collect()
                }
                "dropout" => {
                    let mask = cache.mask.as_ref().expect("dropout cache");
                    d_input = dy
                        .iter()
                        .enumerate()
                        .map(|(i, row)| row.iter().enumerate().map(|(j, &v)| v * mask[i][j]).collect())
                        .collect()
                }
                "scale" => d_input = dy.iter().map(|row| row.iter().map(|v| v * spec.factor).collect()).collect(),
                "pool" => {
                    if spec.pool_kind == "last" {
                        d_input[n - 1] = dy[0].clone();
                    } else {
                        for i in 0..n {
                            for dd in 0..d {
                                d_input[i][dd] = dy[0][dd] / n as f64;
                            }
                        }
                    }
                }
                _ => unreachable!("checked at construction"),
            }
            if spec.residual && ["attention", "ffn", "linear"].contains(&spec.kind.as_str()) {
                add(&mut d_input, dy);
            }
            dx = d_input;
        }
        for (i, &id) in ids.iter().enumerate() {
            if id >= 2 {
                let at = self.offs[0] + id * d;
                for dd in 0..d {
                    grads[at + dd] += dx[i][dd];
                }
            }
        }
        Ok((loss, grads))
    }

    /// One optimizer step on a random minibatch (or the whole training set).
    pub fn train_step(
        &mut self,
        lr: f64,
        objective: &str,
        optimizer: &str,
        clip: f64,
        batch: usize,
    ) -> Result<Step, String> {
        let total = self.data.train.len();
        if total == 0 {
            return Err("Нет примеров для обучения.".into());
        }
        let pick = |rng: &mut Rng| (rng.next() * total as f64).floor() as usize;
        // The whole batch is drawn before any example runs, so dropout masks
        // and batches come off the generator in the JavaScript engine's order.
        let sampled = batch > 0 && total > batch;
        let batch = if sampled { batch } else { total };
        // A full batch takes every example once, in order, and draws nothing.
        let picked: Vec<(Vec<usize>, usize)> = (0..batch)
            .map(|k| {
                let s = self.data.train[if sampled { pick(&mut self.seed).min(total - 1) } else { k }];
                (self.sample_ids(s).to_vec(), s.target)
            })
            .collect();
        let mut sums = vec![0.0; self.weights.len()];
        let mut loss = 0.0;
        for (ids, target) in &picked {
            let (l, g) = self.gradients(ids, *target, objective)?;
            loss += l;
            for (s, gv) in sums.iter_mut().zip(g) {
                *s += gv;
            }
        }
        let counted = picked.len() as f64;
        let norm: f64 = sums.iter().map(|g| (g / counted) * (g / counted)).sum::<f64>().sqrt();
        if !norm.is_finite() || !loss.is_finite() {
            return Err("Обучение остановлено: нечисловые значения. Уменьшите скорость обучения.".into());
        }
        let scale = clip / (norm).max(1e-300);
        let scale = scale.min(1.0);
        self.step += 1;
        if self.moments.is_none() {
            self.moments = Some((vec![0.0; self.weights.len()], vec![0.0; self.weights.len()]));
        }
        if norm == 0.0 {
            return Ok(Step { loss: loss / counted, gradient_norm: norm });
        }
        let (m, v) = self.moments.as_mut().expect("just allocated");
        let step = self.step;
        for p in 0..self.params.len() {
            let skip = self.params[p].key == "E";
            for i in 0..self.params[p].n {
                if skip && i < 2 {
                    continue;
                }
                for j in 0..self.params[p].m {
                    let at = self.offs[p] + i * self.params[p].m + j;
                    let g = sums[at] / counted * scale;
                    if optimizer == "sgd" {
                        self.weights[at] -= lr * g;
                    } else {
                        m[at] = 0.9 * m[at] + 0.1 * g;
                        v[at] = 0.999 * v[at] + 0.001 * g * g;
                        self.weights[at] -=
                            lr * (m[at] / (1.0 - 0.9f64.powi(step as i32))) / ((v[at] / (1.0 - 0.999f64.powi(step as i32))).sqrt() + 1e-8);
                    }
                }
            }
        }
        Ok(Step { loss: loss / counted, gradient_norm: norm })
    }

    /// Loss and next-word accuracy, `validation` or training set.
    pub fn evaluate(&mut self, validation: bool, objective: &str) -> Result<Metrics, String> {
        let samples = if validation { self.data.validation.clone() } else { self.data.train.clone() };
        // Enough to read the curve off, and cheap enough to run every few steps.
        let probe: Vec<Sample> = samples[..samples.len().min(1200)].to_vec();
        let mut loss = 0.0;
        let mut correct = 0;
        for s in probe {
            let ids = self.sample_ids(s).to_vec();
            let probs = self.forward(&ids, false, 1.0)?.probs;
            let target = s.target;
            if objective == "mse" {
                loss += probs
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (p - f64::from(i == target)).powi(2))
                    .sum::<f64>()
                    / probs.len() as f64;
            } else {
                loss += -(probs[target] + 1e-15).ln();
            }
            // The first of equal maxima, as `indexOf(Math.max(...))` reads it.
            let mut best = 0;
            for (i, &p) in probs.iter().enumerate().skip(1) {
                if p > probs[best] {
                    best = i;
                }
            }
            if best == target {
                correct += 1;
            }
        }
        let n = samples.len().min(1200).max(1) as f64;
        Ok(Metrics { loss: loss / n, accuracy: correct as f64 / n })
    }

    /// Adam's moments, laid out like the weights (zeros where not yet used).
    pub fn moments(&self) -> Vec<f64> {
        let n = self.weights.len();
        let mut flat = vec![0.0; 2 * n];
        if let Some((m, v)) = &self.moments {
            flat[..n].copy_from_slice(m);
            flat[n..].copy_from_slice(v);
        }
        flat
    }

    pub fn set_moments(&mut self, flat: &[f64]) -> Result<(), String> {
        let n = self.weights.len();
        if flat.len() != 2 * n || flat.iter().any(|v| !v.is_finite()) {
            return Err("Некорректное состояние оптимизатора.".into());
        }
        // A snapshot taken before the first step carries no state: stay without one.
        self.moments = if flat.iter().all(|&v| v == 0.0) { None } else { Some((flat[..n].to_vec(), flat[n..].to_vec())) };
        Ok(())
    }
    /// Whether the optimizer holds a state, as a snapshot tells.
    pub fn has_moments(&self) -> bool {
        self.moments.is_some()
    }
}
