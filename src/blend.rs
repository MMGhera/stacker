use opencv::{core, imgproc, prelude::*};
use anyhow::Result;

pub fn blend_image(stack: &[core::Mat]) -> Result<core::Mat>{
    if stack.is_empty(){
        anyhow::bail!("Stack is empty");
    }

    println!("Initializing master canvas from anchor...");

    let mut blended_output = stack[0].clone();

    let mut max_sharpness = compute_laplacian_map(&stack[0])?;

    println!("Fusing focal planes...");
    for img in stack.iter().skip(1){
        let current_sharpness = compute_laplacian_map(img)?;

        let mut sharper_pixel_map = core::Mat::default();
        core::compare(
            &current_sharpness,
            &max_sharpness,
            &mut sharper_pixel_map,
            core::CMP_GT,
        )?;

        img.copy_to_masked(&mut blended_output, &sharper_pixel_map)?;

        current_sharpness.copy_to_masked(&mut max_sharpness, &sharper_pixel_map)?;
    }

    Ok(blended_output)
}

fn compute_laplacian_map(img: &core::Mat) -> Result<core::Mat>{
    let mut gray = core::Mat::default();
    let mut laplacian = core::Mat::default();
    let mut abs_laplacian = core::Mat::default();

    imgproc::cvt_color(img, &mut gray, imgproc::COLOR_BGR2GRAY, 0, core::AlgorithmHint::ALGO_HINT_DEFAULT)?;

    imgproc::laplacian(&gray, &mut laplacian, core::CV_32F, 3, 1.0, 0.0, core::BORDER_DEFAULT)?;

    core::absdiff(&laplacian, &core::Scalar::all(0.0), &mut abs_laplacian)?;

    Ok(abs_laplacian)
}