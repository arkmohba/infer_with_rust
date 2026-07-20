use opencv;

use clap::Parser;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Args {
    input_path: String,
    output_path: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = Args::parse();
    let mut image =
        opencv::imgcodecs::imread(args.input_path.as_str(), opencv::imgcodecs::IMREAD_COLOR)?;

    let bbox = opencv::core::Rect::new(50, 50, 200, 200);
    let color = opencv::core::Scalar::new(0.0, 255.0, 0.0, 0.0);
    opencv::imgproc::rectangle(&mut image, bbox, color, 2, opencv::imgproc::LINE_8, 0)?;

    let _ = opencv::imgcodecs::imwrite(
        args.output_path.as_str(),
        &image,
        &opencv::core::Vector::new(),
    );

    println!("Saved {}", args.output_path);
    Ok(())
}
