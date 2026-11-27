use crate::layers::Layer;
use crate::tensor::{Shape, Tensor};

pub struct MaxPool {
    size: usize,
    input_shape: Option<Shape>,
    max_positions: Vec<(usize, usize, usize)>,
}

impl MaxPool {
    pub fn new(size: usize) -> Self {
        Self {
            size,
            input_shape: None,
            max_positions: Vec::new(),
        }
    }
}

impl Layer for MaxPool {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut output = Tensor::zeros(Shape::new(input.shape.c, input.shape.w / self.size, input.shape.h / self.size));
        self.max_positions.clear();
        
        for c in 0..output.shape.c {
            for y in 0..output.shape.h {
                for x in 0..output.shape.w {
                    let mut max_pos = (c, x * self.size, y * self.size);
                    
                    for i in 0..self.size {
                        for j in 0..self.size {
                            let pos = (c, x * self.size + j, y * self.size + i);
                            if input[pos] > input[max_pos] {
                                max_pos = pos;
                            }
                        }
                    }
                    
                    output[(c, x, y)] = input[max_pos];
                    self.max_positions.push(max_pos);
                }
            }
        }
        
        self.input_shape = Some(input.shape);
        output
    }

    fn backward(&mut self, gradient_output: &Tensor) -> Tensor {
        let input_shape = self.input_shape.expect("backward called before forward");
        let mut gradient_input = Tensor::zeros(input_shape);
        
        for (&gradient, &pos) in gradient_output.data.iter().zip(&self.max_positions) {
            gradient_input[pos] += gradient;
        }
        
        gradient_input
    }
}