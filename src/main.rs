mod align;
mod blend;
mod io;

use std::path::PathBuf;
use anyhow::{Result, Context};
use clap::Parser;


#[derive(Parser,Debug)]
#[command(author, version, about= "A high-performance linear focus stacker")]
struct Args{
    #[arg(short, long)]
    input_directory: String,

    #[arg(short, long)]
    output_path: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    println!("Starting...");
    let files = io::scan_directory(&args.input_directory)?;

    if files.is_empty(){
        anyhow::bail!("No files found");
    }

    println!("Found {} files.", files.len());
    //---------------------

    let anchor_path = align::find_anchor_image(&files)?;

    println!("Loading into memory");
    let anchor_mat = io::load_image(&anchor_path)?;

    //-----------

    let mut aligned_stack = Vec::new();

    println!("Executing alignment queue...");
    for path in &files{

        if path == &anchor_path {
                aligned_stack.push(anchor_mat.clone());
                continue;
            }

            if let Some(filename) = path.file_name().and_then(|f| f.to_str()){
                println!("  Aligning {} ...",filename);
            }

            let target_mat = io::load_image(path)?;

            let aligned_mat =  align::aling_image(&anchor_mat, &target_mat)?;

            aligned_stack.push(aligned_mat);
    }

    println!("Successfully aligned {} images! Moving to blending...", aligned_stack.len());

    let fused_result = blend::blend_image(&aligned_stack)?;

    println!("Writing processed 16-bit TIFF image to disk at: {}", args.output_path);

    io::save_image(&args.output_path, &fused_result)?;

    println!("Stack completed!");

    Ok(())
}
