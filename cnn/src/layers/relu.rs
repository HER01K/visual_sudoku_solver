use crate::layers::Layer;
use crate::tensor::Tensor;

pub struct ReLU {
    input: Option<Tensor>,
}

impl ReLU {
    pub fn new() -> Self {
        Self {
            input: None,
        }
    }
}

impl Layer for ReLU {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut output = input.clone();
        for x in &mut output.data {
            if *x < 0.0 {
                *x = 0.0;
            }
        }

        self.input = Some(input.clone());
        output
    }

    fn backward(&mut self, gradient_output: &Tensor) -> Tensor {
        let input = self.input.as_ref().expect("backward called before forward");

        let mut gradient_input = gradient_output.clone();
        for (gradient, &x) in gradient_input.data.iter_mut().zip(&input.data) {
            if x <= 0.0 {
                *gradient = 0.0;
            }
        }

        gradient_input
    }
}