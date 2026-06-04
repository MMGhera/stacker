use anyhow::{Context, Result};
use std::fs;
use std::path::PathBuf;
use opencv::{core, imgcodecs, prelude::*};

pub fn scan_directory(path: &str) -> Result<Vec<PathBuf>> {
    let paths = fs::read_dir(path)?;
    let mut pthvec = Vec::new();

    for ip in paths {
        let entry = ip?;
        pthvec.push(entry.path());
    }

    Ok(pthvec)
}

pub fn load_image(path: &PathBuf) -> Result<core::Mat> {
    let path_str = path.to_str().context("Path contains invalid UTF-8 characters")?;
    let img = imgcodecs::imread(path_str, imgcodecs::IMREAD_UNCHANGED)?;

    if img.empty(){
        anyhow::bail!("Image empty");
    }

    if img.depth() != core::CV_16U {
        anyhow::bail!("Image depth mismatch");
    }

    let mut img_float = core::Mat::default();
    img.convert_to(&mut img_float, core::CV_32F, 1.0, 0.0)?;

    Ok(img_float)

}

pub fn save_image(output_path: &str, final_image_32f: &core::Mat) -> Result<()>{
    let mut nmat = core::Mat::default();
    final_image_32f.convert_to(&mut nmat, core::CV_16U, 1.0, 0.0)?;

    // let mut params = core::Vector::<i32>::new();
    // params.push(imgcodecs::IMWRITE_TIFF_RESUNIT);
    // params.push(256);

    //imgcodecs::imwrite(output_path, &nmat, &params)?;//or core::Vector::default(()) for no params

    imgcodecs::imwrite(output_path, &nmat, &core::Vector::default())?;

    Ok(())
}