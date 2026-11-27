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
        let width = output.shape.w;

        for (i, filter) in self.filters.iter().enumerate() {
            for y in 0..output.shape.h {
                output.row_mut(i, y).fill(self.biases.data[i]);
            }

            for c in 0..input.shape.c {
                for j in 0..self.kernel_size {
                    for k in 0..self.kernel_size {
                        let weight = filter[(c, k, j)];

                        for y in 0..output.shape.h {
                            let input_row = &input.row(c, y + j)[k..k + width];

                            for (x, &value) in output.row_mut(i, y).iter_mut().zip(input_row) {
                                *x += weight * value;
                            }
                        }
                    }
                }
            }
        }

        self.input = Some(input.clone());
        output
    }

    fn backward(&mut self, gradient_output: &Tensor) -> Tensor {
        let input = self.input.as_ref().expect("backward called before forward");
        let mut gradient_input = Tensor::zeros(input.shape);
        let width = gradient_output.shape.w;

        for i in 0..self.filters.len() {
            for y in 0..gradient_output.shape.h {
                self.bias_gradients.data[i] += gradient_output.row(i, y).iter().sum::<f32>();
            }

            for c in 0..input.shape.c {
                for j in 0..self.kernel_size {
                    for k in 0..self.kernel_size {
                        let weight = self.filters[i][(c, k, j)];
                        let mut weight_gradient = 0.0;

                        for y in 0..gradient_output.shape.h {
                            let gradient_row = gradient_output.row(i, y);
                            let input_row = &input.row(c, y + j)[k..k + width];

                            weight_gradient += gradient_row.iter()
                                .zip(input_row)
                                .map(|(gradient, value)| gradient * value)
                                .sum::<f32>();

                            let gradient_input_row = &mut gradient_input.row_mut(c, y + j)[k..k + width];
                            for (gradient_input, &gradient) in gradient_input_row.iter_mut().zip(gradient_row) {
                                *gradient_input += weight * gradient;
                            }
                        }

                        self.filter_gradients[i][(c, k, j)] += weight_gradient;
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
