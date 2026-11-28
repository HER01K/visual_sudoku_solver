use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use crate::build_network;
use crate::io::Image;
use crate::network::{softmax, Network};
use crate::tensor::Tensor;

#[pyclass]
struct Model {
    network: Network,
}

#[pymethods]
impl Model {
    fn predict(&mut self, images: Vec<Vec<u8>>) -> PyResult<Vec<Vec<f32>>> {
        images
            .iter()
            .map(|image| {
                let image: &Image = image.as_slice().try_into().map_err(|_| {
                    PyValueError::new_err(format!("each image must be 784 bytes (28x28), got {}", image.len()))
                })?;

                let scores = self.network.forward(&Tensor::from_image(image));
                Ok(softmax(&scores).data)
            })
            .collect()
    }
}

#[pyfunction]
fn load(path: &str) -> PyResult<Model> {
    let mut network = build_network();
    network.load(path).map_err(|e| PyIOError::new_err(format!("couldn't load {path}: {e}")))?;

    Ok(Model { network })
}

#[pymodule]
fn cnn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    Ok(())
}