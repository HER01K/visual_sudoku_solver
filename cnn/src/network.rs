use std::fs;
use crate::layers::Layer;
use crate::tensor::Tensor;

pub struct Network {
    pub layers: Vec<Box<dyn Layer>>,
}

impl Network {
    pub fn new(layers: Vec<Box<dyn Layer>>) -> Self {
        Self { layers }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut x = input.clone();

        for layer in &mut self.layers {
            x = layer.forward(&x);
        }

        x
    }

    pub fn backward(&mut self, gradient: Tensor) {
        let mut gradient = gradient;

        for layer in self.layers.iter_mut().rev() {
            gradient = layer.backward(&gradient);
        }
    }

    pub fn update(&mut self, learning_rate: f32) {
        for layer in &mut self.layers {
            layer.update(learning_rate);
        }
    }

    pub fn train(&mut self, input: &Tensor, label: usize, learning_rate: f32) -> f32 {
        let score = self.forward(input);
        let (loss, gradient) = softmax_cross_entropy(&score, label);
        self.backward(gradient);
        self.update(learning_rate);

        loss
    }

    pub fn predict(&mut self, input: &Tensor) -> usize {
        self.forward(input)
            .data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    }

    pub fn save(&mut self, path: &str) -> std::io::Result<()> {
        let mut bytes = Vec::new();

        for layer in &mut self.layers {
            for param in layer.params() {
                for value in param.values.iter() {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }

        fs::write(path, bytes)
    }

    pub fn load(&mut self, path: &str) -> std::io::Result<()> {
        let bytes = fs::read(path)?;

        let expected_value: usize = self.layers
            .iter_mut()
            .flat_map(|layer| layer.params().into_iter().map(|param| param.values.len()))
            .sum();

        if bytes.len() != expected_value * 4 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{path} has {} values but the network has {expected_value}", bytes.len() / 4)
            ));
        }

        let mut values = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));

        for layer in &mut self.layers {
            for param in layer.params() {
                for value in param.values.iter_mut() {
                    *value = values.next().unwrap();
                }
            }
        }

        Ok(())
    }
}

pub fn softmax(score: &Tensor) -> Tensor {
    let max = score.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = score.data.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();

    Tensor::from_vec(score.shape, exps.into_iter().map(|e| e / sum).collect())
}

pub fn softmax_cross_entropy(score: &Tensor, label: usize) -> (f32, Tensor) {
    let mut gradient = softmax(score);
    let loss = -gradient.data[label].ln();
    gradient.data[label] -= 1.0;

    (loss, gradient)
}