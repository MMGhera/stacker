use anyhow::Result;
use opencv::{core, imgproc, prelude::*, features2d, calib3d};
use std::path::PathBuf;
use opencv::core::{kernel_to_str_def, CV_64F};

fn calculate_sharpness(img: &core::Mat) -> Result<f64>{
    let mut gray_m = core::Mat::default();
    let mut lap_m = core::Mat::default();

    imgproc::cvt_color(img, &mut gray_m, imgproc::COLOR_BGR2GRAY, 0, core::AlgorithmHint::ALGO_HINT_DEFAULT)?;

    imgproc::laplacian(
        &gray_m,
        &mut lap_m,
        CV_64F,
        3,
        1.0,
        0.0,
        core::BORDER_DEFAULT,
    )?;

    let mut mean = core::Scalar::default();
    let mut stddev = core::Scalar::default();

    core::mean_std_dev(&lap_m, &mut mean, &mut stddev, &core::no_array())?;

    let sigma = stddev.0[0];

    let variance = sigma*sigma;

    Ok(variance)
}

pub fn find_anchor_image(paths: &[PathBuf]) -> Result<PathBuf>{
    let mut max_variance = -1.0;

    let mut anchor_path = PathBuf::new();

    println!("Finding anchor image");

    for path in paths{
        let img = crate::io::load_image(path)?;

        let variance = calculate_sharpness(&img)?;

        if let Some(filename) = path.file_name().and_then(|f| f.to_str()){
            println!("  File: {} -> Sharpness Score: {:.2}", filename, variance);
        }

        if variance > max_variance{
            max_variance=variance;
            anchor_path=path.clone();
        }
    }

    if max_variance < 0.0 || anchor_path.as_os_str().is_empty(){
        anyhow::bail!("Could not determine anchor");
    }

    if let Some(anchor_name) = anchor_path.file_name().and_then(|f| f.to_str()){
        println!("--> Selected Anchor Frame: {} (Score: {:.2})", anchor_name, max_variance);
    }

    Ok(anchor_path)
}

pub fn aling_image(anchor: &core::Mat, target: &core::Mat) -> Result<core::Mat>{
    let mut aligned_target = core::Mat::default();

    let mut orb = features2d::ORB::create(
       5000,
       1.2,
       8,
       31,
       0,
       2,
       features2d::ORB_ScoreType::HARRIS_SCORE,
       31,
       20,
    )?;

    let mut anchor_kps = core::Vector::<core::KeyPoint>::new();
    let mut target_kps = core::Vector::<core::KeyPoint>::new();
    let mut anchor_desc = core::Mat::default();
    let mut target_desc = core::Mat::default();

    orb.detect_and_compute(&anchor, &core::no_array(), & mut anchor_kps, & mut anchor_desc, false)?;
    orb.detect_and_compute(&target, &core::no_array(), & mut target_kps, & mut target_desc, false)?;

    let mut matcher = features2d::BFMatcher::new(core::NORM_HAMMING, true)?;
    let mut matches = core::Vector::<core::DMatch>::new();

    matcher.add(&target_desc)?;

    matcher.match_(&anchor_desc, & mut matches, &core::no_array())?;

    //-------------

    let mut matches_vec = matches.to_vec();

    matches_vec.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());

    let num_good_matches = (matches_vec.len() as f32 * 0.15) as usize;
    matches_vec.truncate(num_good_matches.max(10));

    let mut anchor_pts = core::Vector::<core::Point2f>::new();
    let mut target_pts = core::Vector::<core::Point2f>::new();

    for m in &matches_vec{
        let anchor_kp = anchor_kps.get(m.query_idx as usize)?;
        let target_kp = target_kps.get(m.train_idx as usize)?;

        anchor_pts.push(anchor_kp.pt());
        target_pts.push(target_kp.pt());
    }

    let mut homography_mask = core::Mat::default();
    let homography = calib3d::find_homography(
        &target_pts,
        &anchor_pts,
        &mut homography_mask,
        calib3d::RANSAC,
        3.0,
    )?;

    imgproc::warp_perspective(
       &target,
       &mut aligned_target,
       &homography,
       target.size()?,
       imgproc::INTER_LINEAR,
       core::BORDER_TRANSPARENT,
       core::Scalar::default(),
    )?;

    Ok(aligned_target)
}