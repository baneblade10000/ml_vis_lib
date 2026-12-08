//! Trains on a dataset given as whitespace-separated `x y` pairs and prints
//! the metrics — used to compare the crate with the page's JavaScript model:
//! `cargo run -p autoencoder --release --example train -- <kind> <hidden>
//! <depth> <latent> <seed> <lr> <w> <beta> <steps> <file>`
//! (`kind` is `ae` or `vae`; every 500 steps a line `step mse kl` is printed).
use autoencoder::Model;
use std::io::Read;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (kind, hidden, depth, latent, seed, lr, w, beta, steps, file) = match args.as_slice() {
        [a, b, c, d, e, f, g, h, i, j] => (
            a.as_str(),
            b.parse().unwrap(),
            c.parse().unwrap(),
            d.parse().unwrap(),
            e.parse().unwrap(),
            f.parse().unwrap(),
            g.parse().unwrap(),
            h.parse().unwrap(),
            i.parse().unwrap(),
            j.as_str(),
        ),
        _ => panic!("expected 10 arguments"),
    };
    let mut text = String::new();
    std::fs::File::open(file).unwrap().read_to_string(&mut text).unwrap();
    let x: Vec<f64> = text.split_whitespace().map(|t| t.parse().unwrap()).collect();
    let mut model = Model::new(kind == "vae", hidden, depth, latent, seed).unwrap();
    for k in 1..=steps {
        model.train_step(&x, lr, w, beta, 128).unwrap();
        if k % 500 == 0 {
            let [mse, kl, _, sigma] = model.evaluate(&x, w, beta);
            println!("{k} {:.6} {:.6} {:.6}", mse, kl, sigma);
        }
    }
}
