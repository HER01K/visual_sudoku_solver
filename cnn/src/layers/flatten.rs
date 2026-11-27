use crate::layers::Layer;
use crate::tensor::{Shape, Tensor};

pub struct Flatten {
    input_shape: Option<Shape>
}

impl Flatten {
    pub fn new() -> Self {
        Self {
            input_shape: None
        }
    }
}

impl Layer for Flatten {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        self.input_shape = Some(input.shape);
        input.reshape(Shape::vector(input.shape.len()))
    }

    fn backward(&mut self, gradient_output: &Tensor) -> Tensor {
        let input_shape = self.input_shape.expect("backward called before forward");
        gradient_output.reshape(input_shape)
    }
}