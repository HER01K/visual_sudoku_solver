use crate::tensor::{Shape, Tensor};

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub(crate) data: Vec<f32>,
    pub m: usize,
    pub n: usize,
}

impl Matrix {
    pub fn new(value: impl Fn() -> f32, m: usize, n: usize) -> Self {
        Self {
            data: (0..m * n).into_iter().map(|_| value()).collect(),
            m,
            n
        }
    }

    pub fn vector_mult(&self, vector: &Tensor) -> Tensor {
        let mut output = Tensor::zeros(Shape::vector(self.m));

        for i in 0..self.m {
            let mut sum = 0.0;
            for j in 0..self.n {
                sum += self.data[i * self.n + j] * vector.data[j];
            }

            output.data[i] = sum;
        }

        output
    }

    pub fn transpose_vector_mult(&self, vector: &Tensor) -> Tensor {
        let mut output = Tensor::zeros(Shape::vector(self.n));

        for i in 0..self.m {
            for j in 0..self.n {
                output.data[j] += self.data[i * self.n + j] * vector.data[i];
            }
        }

        output
    }

    pub fn outer_product_add(&mut self, vector_m: &Tensor, vector_n: &Tensor, scalar: f32) {
        for i in 0..self.m {
            for j in 0..self.n {
                self.data[i * self.n + j] += vector_m.data[i] * vector_n.data[j] * scalar;
            }
        }
    }
}