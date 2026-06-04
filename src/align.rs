use anyhow::Result;
use opencv::{core, imgproc, prelude::*};
use std::path::PathBuf;
use opencv::core::CV_64F;

fn calculate_sharpness(img: &core::Mat) -> Result<f64>{
    let mut gray_m = core::Mat::default();
    let mut lap_m = core::Mat::default();

    imgproc::cvt_color(img, &mut gray_m, imgproc::COLOR_BGR2GRAY, 0, core::AlgorithmHint::ALGO_HINT_DEFAULT)?;

    imgproc::laplacian(
        &gray_m,
        &mut lap_m,
        CV_64F,
        3,
        0.0,
        0.0,
        core::BORDER_DEFAULT,
    )?;

    Ok(0.0)
}