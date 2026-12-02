use rand::prelude::SliceRandom;
use cnn::build_network;
use cnn::io::{load_dataset, Dataset};
use cnn::network::Network;
use cnn::tensor::Tensor;

const NUM_EPOCHS: usize = 10;
const INITIAL_LEARNING_RATE: f32 = 0.02;
const LEARNING_RATE_DECAY: f32 = 0.1;
const LEARNING_RATE_STEP_SIZE: f32 = 10.0;

const MODEL_PATH: &str = "model.bin";

fn learning_rate(epoch: usize) -> f32 {
    INITIAL_LEARNING_RATE * LEARNING_RATE_DECAY.powf(epoch as f32 / LEARNING_RATE_STEP_SIZE)
}

fn evaluate(network: &mut Network, data: &Dataset) -> f32 {
    let correct = data.images
        .iter()
        .zip(&data.labels)
        .filter(|&(img, &label)| network.predict(&Tensor::from_image(img)) == label as usize)
        .count();

    correct as f32 / data.images.len() as f32
}

fn main() {
    let train = load_dataset("data/cells-train").expect("failed to load cells-train dataset");
    let test = load_dataset("data/cells-test").expect("failed to load cells-test dataset");
    let chars74k_test = load_dataset("data/test").expect("failed to load the Chars74K test dataset");
    println!("{} train and {} test examples", train.images.len(), test.images.len());

    let mut network = build_network();

    // Train model and eval at each epoch
    for epoch in 1..=NUM_EPOCHS {
        let mut order: Vec<usize> = (0..train.images.len()).collect();
        order.shuffle(&mut rand::rng());

        let mut total_loss = 0.0;
        for i in order {
            let input = Tensor::from_image(&train.images[i]);
            total_loss += network.train(&input, train.labels[i] as usize, learning_rate(epoch));
        }

        let loss = total_loss / train.images.len() as f32;
        let accuracy = evaluate(&mut network, &test);
        let chars74k_accuracy = evaluate(&mut network, &chars74k_test);
        println!(
            "epoch {epoch}, train loss: {loss:.4}, cells-test accuracy: {:.2}%, chars74K accuracy: {:.2}%",
            accuracy * 100.0,
            chars74k_accuracy * 100.0,
        );
    }

    network.save(MODEL_PATH).expect("failed to save");
    println!("saved model to {MODEL_PATH}");
}
