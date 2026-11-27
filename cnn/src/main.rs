use rand::prelude::SliceRandom;
use crate::io::{load_dataset, Dataset};
use crate::layers::{Convolution, Dense, Flatten, MaxPool, ReLU};
use crate::network::Network;
use crate::tensor::Tensor;

mod io;
mod matrix;
mod tensor;
mod layers;
mod network;

const INPUT_SIZE_X: usize = 28;
const INPUT_SIZE_Y: usize = 28;
const NUM_INPUTS: usize = INPUT_SIZE_X * INPUT_SIZE_Y;
const NUM_OUTPUTS: usize = 10;

const NUM_EPOCHS: usize = 10;
const INITIAL_LEARNING_RATE: f32 = 0.02;
const LEARNING_RATE_DECAY: f32 = 0.1;
const LEARNING_RATE_STEP_SIZE: f32 = 10.0;

fn he_uniform_init(fan_in: usize) -> f32 {
    let limit = (6.0 / fan_in as f32).sqrt();
    (rand::random::<f32>() * 2.0 * limit) - limit
}

fn learning_rate(epoch: usize) -> f32 {
    INITIAL_LEARNING_RATE * LEARNING_RATE_DECAY.powf(epoch as f32 / LEARNING_RATE_STEP_SIZE)
}

fn build_network() -> Network {
    Network::new(vec![
        Box::new(Convolution::new(1, 8, 3)),
        Box::new(ReLU::new()),
        Box::new(MaxPool::new(2)),
        Box::new(Convolution::new(8, 16, 3)),
        Box::new(ReLU::new()),
        Box::new(MaxPool::new(2)),
        Box::new(Flatten::new()),
        Box::new(Dense::new(16 * 5 * 5, 64)),
        Box::new(ReLU::new()),
        Box::new(Dense::new(64, NUM_OUTPUTS)),
    ])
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
    let train = load_dataset("data/train").expect("failed to load train dataset");
    let test = load_dataset("data/test").expect("failed to load test dataset");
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
        println!("epoch {epoch}, train loss: {loss:.4}, test accuracy: {:.2}%", accuracy * 100.0);
    }
}

#[cfg(test)]
mod tests {
    use crate::{build_network, he_uniform_init, INPUT_SIZE_X, INPUT_SIZE_Y, NUM_INPUTS, NUM_OUTPUTS};
    use crate::layers::{Convolution, Dense, Layer, MaxPool, ReLU};
    use crate::network::{softmax, Network};
    use crate::tensor::{Shape, Tensor};

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "expected {expected:?}, got {actual:?}");
        }
    }

    fn small_network() -> Network {
        let mut dense1 = Dense::new(3, 2);
        dense1.weights.data = vec![
            1.0, 1.0, -0.5,
            -3.0, 1.0, 0.0,
        ];
        dense1.biases = Tensor::from_vec(Shape::vector(2), vec![0.5, 0.5]);

        let mut dense2 = Dense::new(2, 2);
        dense2.weights.data = vec![
            1.0, 3.0,
            0.5, 2.0,
        ];
        dense2.biases = Tensor::zeros(Shape::vector(2));

        Network::new(vec![
            Box::new(dense1),
            Box::new(ReLU::new()),
            Box::new(dense2),
        ])
    }

    #[test]
    fn forward_propagation_small_network() {
        let mut network = small_network();
        let input = Tensor::from_vec(Shape::vector(3), vec![1.0; 3]);

        let hidden = network.layers[0].forward(&input);
        let hidden = network.layers[1].forward(&hidden);
        assert_close(&hidden.data, &[2.0, 0.0]);

        let e = std::f32::consts::E;
        let output = softmax(&network.forward(&input));
        assert_close(&output.data, &[e / (e + 1.0), 1.0 / (e + 1.0)]);
    }

    #[test]
    fn he_uniform_init_stays_within_limit() {
        let fan_in = 784;
        let limit = (6.0 / fan_in as f32).sqrt();

        for _ in 0..10_000 {
            let x = he_uniform_init(fan_in);
            assert!(x.abs() <= limit, "{x} is outside +-{limit}");
        }
    }

    #[test]
    fn forward_propagation_large_size_outputs_probabilities() {
        let mut network = build_network();
        let input = Tensor::from_vec(
            Shape::new(1, INPUT_SIZE_X, INPUT_SIZE_Y),
            (0..NUM_INPUTS).map(|_| rand::random::<f32>()).collect()
        );

        let output = softmax(&network.forward(&input)).data;
        assert_eq!(output.len(), NUM_OUTPUTS);
        for &probability in &output {
            assert!(probability.is_finite() && (0.0..=1.0).contains(&probability), "bad output {output:?}");
        }

        let sum: f32 = output.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "outputs sum to {sum}");
    }

    fn param(network: &mut Network, layer: usize, index: usize) -> Vec<f32> {
        network.layers[layer].params()[index].values.to_vec()
    }

    #[test]
    fn backward_propagation_small_network() {
        let mut network = small_network();
        let input = Tensor::from_vec(Shape::vector(3), vec![1.0; 3]);

        network.train(&input, 0, 1.0);

        let q = 1.0 / (std::f32::consts::E + 1.0);

        assert_close(&param(&mut network, 2, 0), &[
            1.0 + 2.0 * q, 3.0,
            0.5 - 2.0 * q, 2.0,
        ]);
        assert_close(&param(&mut network, 2, 1), &[q, -q]);

        assert_close(&param(&mut network, 0, 0), &[
            1.0 + 0.5 * q, 1.0 + 0.5 * q, -0.5 + 0.5 * q,
            -3.0, 1.0, 0.0,
        ]);
        assert_close(&param(&mut network, 0, 1), &[0.5 + 0.5 * q, 0.5]);
    }

    #[test]
    fn convolution_forward_small_size() {
        let input = Tensor::from_vec(Shape::new(1, 4, 3), (0..12).map(|v| v as f32).collect());

        let mut conv = Convolution::new(1, 1, 2);
        conv.filters[0] = Tensor::from_vec(Shape::new(1, 2, 2), vec![1.0, 2.0, 3.0, 4.0]);
        conv.biases = Tensor::from_vec(Shape::vector(1), vec![0.5]);

        let output = conv.forward(&input);

        assert_eq!(output.shape, Shape::new(1, 3, 2));
        assert_close(&output.data, &[
            34.5, 44.5, 54.5,
            74.5, 84.5, 94.5,
        ]);
    }

    #[test]
    fn convolution_backward_small_size() {
        let input = Tensor::from_vec(Shape::new(1, 4, 3), (0..12).map(|v| v as f32).collect());

        let mut conv = Convolution::new(1, 1, 2);
        conv.filters[0] = Tensor::from_vec(Shape::new(1, 2, 2), vec![1.0, 2.0, 3.0, 4.0]);
        conv.forward(&input);

        let gradient_output = Tensor::from_vec(Shape::new(1, 3, 2), vec![
            1.0, 10.0, 0.0,
            0.0, 0.0, 0.0,
        ]);
        let gradient_input = conv.backward(&gradient_output);

        assert_close(&gradient_input.data, &[
            1.0, 2.0 + 10.0, 20.0, 0.0,
            3.0, 4.0 + 30.0, 40.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ]);

        assert_close(&conv.params()[0].gradients, &[
            0.0 + 10.0, 1.0 + 20.0,
            4.0 + 50.0, 5.0 + 60.0,
        ]);
    }

    #[test]
    fn max_pool_forward_backward_small_size() {
        let input = Tensor::from_vec(Shape::new(1, 4, 4), vec![
            1.0, 5.0, 2.0, 0.0,
            3.0, 2.0, 8.0, 1.0,
            0.0, 4.0, 6.0, 7.0,
            9.0, 1.0, 3.0, 2.0
        ]);

        let mut max_pool = MaxPool::new(2);
        let output = max_pool.forward(&input);

        assert_eq!(output.shape, Shape::new(1, 2, 2));
        assert_close(&output.data, &[
            5.0, 8.0,
            9.0, 7.0,
        ]);

        let gradient_input = max_pool.backward(&Tensor::from_vec(Shape::new(1, 2, 2), vec![
            10.0, 20.0,
            30.0, 40.0,
        ]));

        assert_close(&gradient_input.data, &[
            0.0, 10.0, 0.0, 0.0,
            0.0, 0.0, 20.0, 0.0,
            0.0, 0.0, 0.0, 40.0,
            30.0, 0.0, 0.0, 0.0,
        ]);
    }
}
