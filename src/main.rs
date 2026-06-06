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

    let anchor = align::find_anchor_image(&files)?;

    println!("Loading into memory");
    let anchor_mat = io::load_image(&anchor)?;

    Ok(())
}
