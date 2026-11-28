mod dense;
mod relu;
mod flatten;
mod convolution;
mod max_pool;

use crate::tensor::Tensor;

pub use convolution::Convolution;
pub use dense::Dense;
pub use flatten::Flatten;
pub use relu::ReLU;
pub use max_pool::MaxPool;

pub struct Param<'a> {
    pub values: &'a mut [f32],
    pub gradients: &'a mut [f32],
}

pub trait Layer: Send + Sync {
    fn forward(&mut self, input: &Tensor) -> Tensor;
    fn backward(&mut self, gradient_output: &Tensor) -> Tensor;
    fn params(&mut self) -> Vec<Param<'_>> {
        Vec::new()
    }

    fn update(&mut self, learning_rate: f32) {
        for p in self.params() {
            for (value, gradient) in p.values.iter_mut().zip(p.gradients.iter_mut()) {
                *value -= learning_rate * *gradient;
                *gradient = 0.0;
            }
        }
    }
}