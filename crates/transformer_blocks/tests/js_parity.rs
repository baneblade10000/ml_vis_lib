//! The Rust engine must reproduce what the page's JavaScript engine
//! computed: same seeded weights, same forward, same two optimizer steps.
//! `fixtures/js_engine.json` is written by `make_js_reference.mjs`.

use transformer_blocks::model::Model;

fn fixture() -> serde_json::Value {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/js_engine.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn flat(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap_or_else(|| v.as_i64().unwrap() as f64)).collect()
}

fn close(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let worst = actual.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    if worst >= 1e-9 {
        if let Some(i) = actual.iter().zip(expected).position(|(a, b)| (a - b).abs() >= 1e-9) {
            eprintln!("{}: first difference at {} ({} vs {})", what, i, actual[i], expected[i]);
        }
        assert!(worst < 1e-9, "{what}: largest difference {worst}");
    }
}

#[test]
fn matches_the_javascript_engine() {
    let fx = fixture();
    let plan = serde_json::to_string(&fx["plan"]).unwrap();
    let vocab = fx["vocab"].as_u64().unwrap() as usize;
    let d = fx["D"].as_u64().unwrap() as usize;
    let seed = fx["seed"].as_u64().unwrap() as u32;
    let mut model = Model::new(&plan, d, vocab, seed).unwrap();

    close(&model.weights, &flat(&fx["weights"]), "seeded weights");

    let ids: Vec<usize> = fx["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let f = model.forward(&ids, false, 1.3).unwrap();
    close(&f.probs, &flat(&fx["probs"]), "next-word distribution");
    let output = &fx["output"];
    for (i, row) in output.as_array().unwrap().iter().enumerate() {
        close(&f.output[i], &flat(row), "chain output");
    }
    for (index, cache) in fx["caches"].as_array().unwrap().iter().enumerate() {
        let got = &f.caches[index];
        let check = |name: &str, actual: Option<&Vec<Vec<f64>>>| match (&cache[name], actual) {
            (serde_json::Value::Null, None) => {}
            (expected, Some(actual)) => {
                for (i, row) in expected.as_array().unwrap().iter().enumerate() {
                    close(&actual[i], &flat(row), &format!("block {index} {name}"));
                }
            }
            _ => panic!("block {index}: {name} present on one side only"),
        };
        check("input", Some(&got.input));
        check("output", Some(&got.output));
        check("Q", got.q.as_ref());
        check("K", got.k.as_ref());
        check("V", got.v.as_ref());
        check("joined", got.joined.as_ref());
        check("pre", got.pre.as_ref());
        check("hidden", got.hidden.as_ref());
        check("normalized", got.normalized.as_ref());
        check("mask", got.mask.as_ref());
        for (h, head) in cache["A"].as_array().unwrap_or(&Vec::new()).iter().enumerate() {
            for (i, row) in head.as_array().unwrap().iter().enumerate() {
                close(&got.heads.as_ref().unwrap()[h].probs[i], &flat(row), "attention probabilities");
            }
        }
    }

    // The validation set comes first, so the fixture's samples are offset by one empty set.
    let samples: Vec<(Vec<usize>, usize)> = fx["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                s["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect(),
                s["target"].as_u64().unwrap() as usize,
            )
        })
        .collect();
    let (mut flat_ids, mut lens, mut targets) = (Vec::new(), Vec::new(), Vec::new());
    for (s_ids, target) in &samples {
        flat_ids.extend_from_slice(s_ids);
        lens.push(s_ids.len());
        targets.push(*target);
    }
    model.set_data(flat_ids.clone(), lens.clone(), targets.clone(), 0).unwrap();

    {
        let mut sum = Model::new(&plan, d, vocab, seed).unwrap();
        let mut total = vec![0.0; sum.weights.len()];
        for (ids, target) in &samples[..16] {
            let (_, g) = sum.gradients(ids, *target, "ce").unwrap();
            for (t, gv) in total.iter_mut().zip(g) {
                *t += gv;
            }
        }
        let expected = flat(&fx["batchGradient"]);
        let worst = total.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-12, "summed gradient of the first batch: largest difference {worst}");
    }

    // A fresh model, one example: backward against the JavaScript engine.
    let mut probe = Model::new(&plan, d, vocab, seed).unwrap();
    let (loss, grads) = probe.gradients(&samples[0].0.clone(), samples[0].1, "ce").unwrap();
    assert!((loss - fx["oneGradient"]["loss"].as_f64().unwrap()).abs() < 1e-9, "loss of one example");
    close(&grads, &flat(&fx["oneGradient"]["grads"]), "gradient of one example");

    {
        let mut path = Model::new(&plan, d, vocab, seed).unwrap();
        for (k, (ids, target)) in samples.iter().enumerate() {
            let (loss, g) = path.gradients(ids, *target, "ce").unwrap();
            let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            let want = &fx["samplePath"][k];
            let off = format!("example {k}: [{}] want [{}]", [g[25], norm, loss, path.seed.0 as f64].map(|v| format!("{v:e}")).join(", "), want.as_array().unwrap().iter().map(|v| format!("{:e}", v.as_f64().unwrap())).collect::<Vec<_>>().join(", "));
            assert!((g[25] - want[0].as_f64().unwrap()).abs() < 1e-12 && (norm - want[1].as_f64().unwrap()).abs() < 1e-9 && path.seed.0 as i64 == want[3].as_i64().unwrap(), "{off}");
        }
    }
    // The first step is a full batch over the first 16 examples.
    let cut: usize = samples[..16].iter().map(|s| s.0.len()).sum();
    model.set_data(flat_ids[..cut].to_vec(), lens[..16].to_vec(), targets[..16].to_vec(), 0).unwrap();
    model.train_step(0.02, "ce", "adam", 3.0, 0).unwrap();
    let first = flat(&fx["afterFirst"]);
    // Adam's first step is `lr * sign(g)` wherever `g` is below its epsilon.
    // This plan chains every block, and about a sixth of its weights get a
    // gradient of ~1e-17 there, pure rounding noise whose sign the two
    // engines need not share. So: every weight with a real gradient moves
    // exactly as in the JavaScript engine, and nothing else moves by more
    // than one step of the learning rate.
    let batch = flat(&fx["batchGradient"]);
    let mut real = 0;
    for i in 0..first.len() {
        if batch[i].abs() > 1e-9 * 16.0 {
            real += 1;
            assert!((model.weights[i] - first[i]).abs() < 1e-12, "weight {i} after the full-batch step: {} vs {}", model.weights[i], first[i]);
        } else {
            assert!((model.weights[i] - first[i]).abs() <= 0.02 + 1e-12, "weight {i} moved by more than one step");
        }
    }
    assert!(real > first.len() / 2, "only {real} weights have a real gradient");
    assert_eq!(model.seed.0, fx["batchSeed"].as_i64().unwrap() as i32, "generator seed after the first step");
    model.set_data(flat_ids, lens, targets, 0).unwrap();
    model.train_step(0.02, "ce", "adam", 3.0, 16).unwrap();
    let steps = fx["steps"].as_array().unwrap();
    // The second step is Adam over a handful of examples, where the sign of
    // the near-zero gradients races with rounding noise in both engines:
    // weights are compared loosely, and the optimizer's second moment,
    // which is always positive, to rounding.
    let after = flat(&steps[0]);
    let worst = model.weights.iter().zip(&after).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let moved = model.weights.iter().zip(&after).filter(|&(a, b)| (a - b).abs() > 1e-3).count();
    assert!(worst < 0.05, "weights after two steps: largest difference {worst}");
    assert!(moved * 100 < first.len(), "{moved} weights differ after two steps");
    let moments = model.moments();
    let n = model.weights.len();
    let (m, v) = (&moments[..n], &moments[n..]);
    let want_v = flat(&steps[2]);
    let v_worst = v.iter().zip(&want_v).filter(|(_, b)| **b > 1e-24).map(|(a, b)| ((a - b) / b).abs()).fold(0.0, f64::max);
    assert!(v_worst < 1e-6, "second moment after two steps: largest relative difference {v_worst}");
    let want_m = flat(&steps[1]);
    let m_worst = m.iter().zip(&want_m).filter(|(_, b)| **b > 1e-9).map(|(a, b)| ((a - b) / b).abs()).fold(0.0, f64::max);
    assert!(m_worst < 1e-6, "first moment after two steps: largest relative difference {m_worst}");

    for (which, objective) in [(0, "ce"), (1, "mse")] {
        let got = model.evaluate(false, objective).unwrap();
        let expected = &fx["eval"][which];
        assert!((got.loss - expected["loss"].as_f64().unwrap()).abs() < 1e-9, "loss {objective}");
        assert!((got.accuracy - expected["accuracy"].as_f64().unwrap()).abs() < 1e-12, "accuracy {objective}");
    }
    let f = model.forward(&ids, false, 1.0).unwrap();
    close(&f.probs, &flat(&fx["probsAfter"]), "distribution after training");
}
