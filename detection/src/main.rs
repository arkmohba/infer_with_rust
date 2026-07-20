use ndarray::Array4;
use opencv::{
    core::{self, MatTraitConst},
    imgcodecs, imgproc,
};
use ort::session::Session;

mod coco;

fn preprocess(mat: &opencv::core::Mat, width: i32, height: i32) -> anyhow::Result<Array4<f32>> {
    let mut resized = opencv::core::Mat::default();
    opencv::imgproc::resize(
        mat,
        &mut resized,
        opencv::core::Size::new(width, height),
        0.0,
        0.0,
        opencv::imgproc::INTER_LINEAR,
    )?;

    opencv::imgproc::cvt_color(
        &resized.clone(),
        &mut resized,
        opencv::imgproc::COLOR_BGR2RGB,
        0,
    )?;

    let mut preprocessed = ndarray::Array4::<f32>::zeros((1, 3, height as usize, width as usize));

    for y in 0..height as usize {
        for x in 0..width as usize {
            let pixel = resized.at_2d::<core::Vec3b>(y as i32, x as i32)?;

            preprocessed[[0, 0, y, x]] = pixel[0] as f32 / 255.0;
            preprocessed[[0, 1, y, x]] = pixel[1] as f32 / 255.0;
            preprocessed[[0, 2, y, x]] = pixel[2] as f32 / 255.0;
        }
    }

    Ok(preprocessed)
}

#[derive(Debug, Clone, PartialEq)]
struct BBox {
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub height: f32,
    pub confidence: f32,
    pub class_id: i32,
    pub label: String,
}

fn postprocess(
    outputs: &ndarray::ArrayViewD<f32>,
    threshold: f32,
    scale_x: f32,
    scale_y: f32,
) -> Vec<BBox> {
    let mut detections: Vec<BBox> = Vec::new();

    for i in 0..outputs.shape()[1] {
        let bbox = BBox {
            left: outputs[[0, i, 0]] * scale_x,
            top: outputs[[0, i, 1]] * scale_y,
            width: (outputs[[0, i, 2]] - outputs[[0, i, 0]]) * scale_x,
            height: (outputs[[0, i, 3]] - outputs[[0, i, 1]]) * scale_y,
            confidence: outputs[[0, i, 4]],
            class_id: outputs[[0, i, 5]] as i32,
            label: coco::COCO_LABELS[outputs[[0, i, 5]] as usize].to_string(),
        };
        if bbox.confidence <= threshold {
            continue;
        }
        detections.push(bbox);
    }

    return detections;
}

fn main() -> anyhow::Result<()> {
    // 1. モデル読み込みと画像前処理 (省略: 先ほどのコードと同様)
    let mut session = Session::builder()?.commit_from_file("yolo26m.onnx")?;
    let model_width: i32 = 640;
    let model_height: i32 = 640;

    // 描画用にOpenCV形式で読み直す
    let mut image = imgcodecs::imread("image.jpg", imgcodecs::IMREAD_COLOR)?;

    let preprocessed = preprocess(&image, model_width, model_height)?;

    let outputs = session.run(
        ort::inputs!["images" =>  ort::value::TensorRef::from_array_view(preprocessed.view())?],
    )?;

    let output = outputs["output0"].try_extract_array::<f32>()?;

    println!("Success to detect: {:?}", output.shape());

    let detected_boxes = postprocess(
        &output,
        0.5,
        image.cols() as f32 / model_width as f32,
        image.rows() as f32 / model_height as f32,
    );


    // 3. BBOXの描画ループ
    for bbox in detected_boxes {
        let rect = core::Rect::new(
            bbox.left as i32,
            bbox.top as i32,
            bbox.width as i32,
            bbox.height as i32,
        );
        let color = coco::CLASS_COLORS[bbox.class_id as usize];
        let color = core::Scalar::new(color[0]*255., color[1]*255., color[2]*255., 0.0);

        // BBOXを描画
        imgproc::rectangle(&mut image, rect, color, 2, imgproc::LINE_8, 0)?;

        // ラベル（クラス名）などを描画する場合
        let text = format!("{}: {:.2}", bbox.label, bbox.confidence);
        imgproc::put_text(
            &mut image,
            &text,
            core::Point::new(bbox.left as i32, bbox.top as i32 - 10),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            imgproc::LINE_8,
            false,
        )?;
    }

    // 4. 保存
    imgcodecs::imwrite("detected_output.jpg", &image, &core::Vector::<i32>::new())?;
    println!("検出完了: detected_output.jpg");

    Ok(())
}
