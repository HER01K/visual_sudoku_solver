use crate::he_uniform_init;
use crate::layers::{Layer, Param};
use crate::matrix::Matrix;
use crate::tensor::{Shape, Tensor};

pub struct Dense {
    pub weights: Matrix,
    pub biases: Tensor,
    weight_gradients: Matrix,
    bias_gradients: Tensor,
    input: Option<Tensor>,
}

impl Dense {
    pub fn new (inputs: usize, outputs: usize) -> Self {
        Self {
            weights: Matrix::new(|| he_uniform_init(inputs), outputs, inputs),
            biases: Tensor::zeros(Shape::vector(outputs)),
            weight_gradients: Matrix::new(|| 0.0, outputs, inputs),
            bias_gradients: Tensor::zeros(Shape::vector(outputs)),
            input: None
        }
    }
}

impl Layer for Dense {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut output = self.weights.vector_mult(input);
        output.add(&self.biases);

        self.input = Some(input.clone());
        output
    }

    fn backward(&mut self, gradient_output: &Tensor) -> Tensor {
        let input = self.input.as_ref().expect("backward called before forward");

        self.weight_gradients.outer_product_add(gradient_output, input, 1.0);
        self.bias_gradients.add(gradient_output);

        self.weights.transpose_vector_mult(gradient_output)
    }

    fn params(&mut self) -> Vec<Param<'_>> {
        vec![
            Param {
                values: &mut self.weights.data,
                gradients: &mut self.weight_gradients.data,
            },
            Param {
                values: &mut self.biases.data,
                gradients: &mut self.bias_gradients.data,
            },
        ]
    }
}