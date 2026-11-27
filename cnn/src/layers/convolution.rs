use crate::he_uniform_init;
use crate::layers::{Layer, Param};
use crate::tensor::{Shape, Tensor};

pub struct Convolution {
    pub filters: Vec<Tensor>,
    pub biases: Tensor,
    filter_gradients: Vec<Tensor>,
    bias_gradients: Tensor,
    kernel_size: usize,
    input: Option<Tensor>,
}

impl Convolution {
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize) -> Self {
        let filter_shape = Shape::new(in_channels, kernel_size, kernel_size);
        let fan_in = filter_shape.len();

        Self {
            filters: (0..out_channels)
                .map(|_| Tensor::from_vec(filter_shape, (0..fan_in).map(|_| he_uniform_init(fan_in)).collect()))
                .collect(),
            biases: Tensor::zeros(Shape::vector(out_channels)),
            filter_gradients: (0..out_channels)
                .map(|_| Tensor::zeros(filter_shape)).collect(),
            bias_gradients: Tensor::zeros(Shape::vector(out_channels)),
            kernel_size,
            input: None,
        }
    }

    fn output_shape(&self, input: Shape) -> Shape {
        Shape::new(self.filters.len(), input.w - self.kernel_size + 1, input.h - self.kernel_size + 1)
    }
}

impl Layer for Convolution {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut output = Tensor::zeros(self.output_shape(input.shape));

        for (i, filter) in self.filters.iter().enumerate() {
            for y in 0..output.shape.h {
                for x in 0..output.shape.w {
                    let mut sum = self.biases.data[i];

                    for c in 0..input.shape.c {
                        for j in 0..self.kernel_size {
                            for k in 0..self.kernel_size {
                                sum += filter[(c, k, j)] * input[(c, x + k, y + j)];
                            }
                        }
                    }

                    output[(i, x, y)] = sum;
                }
            }
        }

        self.input = Some(input.clone());
        output
    }

    fn backward(&mut self, gradient_output: &Tensor) -> Tensor {
        let input = self.input.as_ref().expect("backward called before forward");
        let mut gradient_input = Tensor::zeros(input.shape);

        for i in 0..self.filters.len() {
            for y in 0..gradient_output.shape.h {
                for x in 0..gradient_output.shape.w {
                    let gradient = gradient_output[(i, x, y)];
                    self.bias_gradients.data[i] += gradient;
                    
                    for c in 0..input.shape.c {
                        for j in 0..self.kernel_size {
                            for k in 0..self.kernel_size {
                                self.filter_gradients[i][(c, k, j)] += gradient * input[(c, x + k, y + j)];
                                gradient_input[(c, x + k, y + j)] += gradient * self.filters[i][(c, k, j)];
                            }
                        }
                    }
                }
            }
        }
        
        gradient_input
    }

    fn params(&mut self) -> Vec<Param<'_>> {
        let mut params: Vec<Param> = self.filters
            .iter_mut()
            .zip(&mut self.filter_gradients)
            .map(|(filter, gradient)| Param { values: &mut filter.data, gradients: &mut gradient.data })
            .collect();
        
        params.push(Param { values: &mut self.biases.data, gradients: &mut self.bias_gradients.data });
        
        params
    }
}
