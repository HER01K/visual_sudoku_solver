use std::ops::{Index, IndexMut};
use crate::{INPUT_SIZE_X, INPUT_SIZE_Y};
use crate::io::Image;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct Shape {
    pub c: usize,
    pub w: usize,
    pub h: usize,
}

impl Shape {
    pub fn new(c: usize,  w: usize, h: usize) -> Self {
        Self { c, w, h }
    }

    pub fn vector(n: usize) -> Self {
        Self {
            c: n,
            w: 1,
            h: 1,
        }
    }

    pub fn len(&self) -> usize {
        self.c * self.h * self.w
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Shape,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: Shape) -> Self {
        Self {
            shape,
            data: vec![0.0; shape.len()],
        }
    }

    pub fn from_vec(shape: Shape, data: Vec<f32>) -> Self {
        Self {
            shape,
            data,
        }
    }

    pub fn from_image(img: &Image) -> Self {
        Self::from_vec(
            Shape::new(1, INPUT_SIZE_X, INPUT_SIZE_Y),
            img.iter().map(|&p| p as f32 / 255.0).collect()
        )
    }

    pub fn reshape(&self, shape: Shape) -> Self {
        Self::from_vec(shape, self.data.clone())
    }

    fn offset(&self, c: usize, x: usize, y: usize) -> usize {
        (c * self.shape.h + y) * self.shape.w + x
    }

    pub fn add(&mut self, other: &Tensor) {
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }

    pub fn row(&self, c: usize, y: usize) -> &[f32] {
        let start = self.offset(c, 0, y);
        &self.data[start..start + self.shape.w]
    }

    pub fn row_mut(&mut self, c: usize, y: usize) -> &mut [f32] {
        let start = self.offset(c, 0, y);
        let w = self.shape.w;
        &mut self.data[start..start + w]
    }
}

impl Index<(usize, usize, usize)> for Tensor {
    type Output = f32;

    fn index(&self, (c, x, y): (usize, usize, usize)) -> &Self::Output {
        &self.data[self.offset(c, x, y)]
    }
}

impl IndexMut<(usize, usize, usize)> for Tensor {
    fn index_mut(&mut self, (c, x, y): (usize, usize, usize)) -> &mut Self::Output {
        let i = self.offset(c, x, y);
        &mut self.data[i]
    }
}