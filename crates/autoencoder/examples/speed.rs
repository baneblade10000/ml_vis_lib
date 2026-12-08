//! Times a training step and the redraw work of the page (encoding and
//! decoding 800 points, with metrics): `cargo run -p autoencoder --release
//! --example speed -- <hidden> <depth> <latent> [steps]`.
//! With SIMD: `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo run …`.
use autoencoder::Model;
use std::time::Instant;

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let [hidden, depth, latent, steps] = args[..] else { panic!("expected 3 or 4 arguments") };
    // 800 points of a ring of radius 2 — only the shape of the data matters here.
    let x: Vec<f64> = (0..800)
        .flat_map(|i| {
            let a = std::f64::consts::TAU * i as f64 / 800.0;
            [2.0 * a.cos(), 2.0 * a.sin()]
        })
        .collect();
    for vae in [false, true] {
        let mut model = Model::new(vae, hidden, depth, latent, 1).unwrap();
        model.train_step(&x, 0.01, 1.0, 1.0, 128).unwrap();
        let start = Instant::now();
        for _ in 0..steps {
            model.train_step(&x, 0.01, 1.0, 1.0, 128).unwrap();
        }
        let train = start.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let start = Instant::now();
        for _ in 0..steps {
            let code = model.encode(&x);
            model.decode(&code[..latent * 800]);
            model.decode(&code[..latent * 1600]);
            model.evaluate(&x, 1.0, 1.0);
        }
        let view = start.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!("{} {hidden}x{depth} latent {latent}: train {train:.3} ms/step, redraw {view:.3} ms", if vae { "vae" } else { "ae " });
    }
}
