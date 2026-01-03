use clap::Parser;
use opencv::{
    core::*,
    imgcodecs::*,
    imgproc::*,
    photo::*,
    prelude::*,
};
use rayon::prelude::*;
use std::{env, fs, path::{Path, PathBuf}};

/// Fast ultrasound preprocessing: center-mask + denoise + multi-scale DoG blobness.
/// Outputs *_proc.png (denoised base) and *_blob.png (soft blobness heatmap).
#[derive(Parser, Debug, Clone)]
#[command(version, about)]
struct Args {
    /// Input directory containing .bmp/.png
    #[arg(long)]
    input: Option<PathBuf>,

    /// Output directory
    #[arg(long)]
    output: Option<PathBuf>,

    /// Final square size
    #[arg(long, default_value_t = 512)]
    size: i32,

    /// CLAHE clip limit; 0 disables CLAHE
    #[arg(long, default_value_t = 1.4)]
    clahe_clip: f64,

    /// Rough border threshold (0..255)
    #[arg(long, default_value_t = 10.0)]
    border_thr: f64,

    /// Non-local means h (strength)
    #[arg(long, default_value_t = 6.0)]
    nlm_h: f32,

    /// Gaussian sigma before DoG
    #[arg(long, default_value_t = 0.9)]
    pre_gauss_sigma: f64,

    /// DoG sigmas (pixels) e.g. 4,6,8,10,12
    #[arg(long, value_delimiter = ',', default_values_t = vec![4.0,6.0,8.0,10.0,12.0])]
    dog_sigmas: Vec<f64>,

    /// DoG scale factor k
    #[arg(long, default_value_t = f64::sqrt(2.0))]
    dog_k: f64,

    /// Final blob smoothing sigma
    #[arg(long, default_value_t = 1.2)]
    smooth_blob_sigma: f64,
}

fn default_paths(a: &Args) -> (PathBuf, PathBuf) {
    let home = env::var("HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."));
    let input = a.input.clone().unwrap_or(home.join("US_Pictures"));
    let output = a.output.clone().unwrap_or(home.join("US_Pictures_processed"));
    (input, output)
}

fn main() -> opencv::Result<()> {
    let args = Args::parse();
    let (input, output) = default_paths(&args);
    fs::create_dir_all(&output).ok();

    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&input).unwrap_or_else(|_| fs::read_dir(".").unwrap()) {
        if let Ok(e) = entry {
            let p = e.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if ext.eq_ignore_ascii_case("bmp") || ext.eq_ignore_ascii_case("png") {
                        files.push(p);
                    }
                }
            }
        }
    }
    eprintln!("Found {} files in {}", files.len(), input.display());

    files.par_iter().for_each(|p| {
        if let Err(e) = process_one(p, &output, &args) {
            eprintln!("{}: {e:?}", p.display());
        }
    });

    Ok(())
}

fn process_one(path: &Path, outdir: &Path, a: &Args) -> opencv::Result<()> {
    // 1) Load grayscale
    let mut img = imread(path.to_str().unwrap(), IMREAD_GRAYSCALE)?;
    if img.empty() { return Ok(()); }

    // 2) Rough crop black borders
    img = rough_crop(&img, a.border_thr)?;

    // 3) CLAHE (optional)
    if a.clahe_clip > 0.0 {
        let mut clahe = create_clahe(a.clahe_clip, Size::new(8,8))?;
        let mut tmp = Mat::default();
        clahe.apply(&img, &mut tmp)?;
        img = tmp;
    }

    // 4) Normalize to [0,1] via min-max (fast)
    let mut base = to_float01_minmax(&img)?;

    // 5) Center mask
    base = apply_center_mask(&base)?;

    // 6) Strong denoise: NLM + Gaussian
    let mut base_u8 = Mat::default();
    base.convert_to(&mut base_u8, CV_8U, 255.0, 0.0)?;
    let mut den_u8 = Mat::default();
    fast_nl_means_denoising(&base_u8, &mut den_u8, a.nlm_h, 7, 21)?;
    let mut den = Mat::default();
    den_u8.convert_to(&mut den, CV_32F, 1.0/255.0, 0.0)?;
    gaussian_blur_sep_inplace(&mut den, a.pre_gauss_sigma)?;  // separable Gauss

    // 7) Resize
    let mut den_res = Mat::default();
    resize(&den, &mut den_res, Size::new(a.size, a.size), 0.0, 0.0, INTER_AREA)?;

    // Save den as _proc
    let mut out_u8 = Mat::default();
    den_res.convert_to(&mut out_u8, CV_8U, 255.0, 0.0)?;
    let proc_path = out_path(path, outdir, "_proc.png");
    imwrite(proc_path.to_str().unwrap(), &out_u8, &Vector::new())?;

    // 8) DoG blobness
    let mut blob = dog_blobness(&den_res, &a.dog_sigmas, a.dog_k)?;

    // 9) Final smoothing + min-max
    gaussian_blur_sep_inplace(&mut blob, a.smooth_blob_sigma)?;
    minmax01_inplace(&mut blob)?;

    let mut blob_u8 = Mat::default();
    blob.convert_to(&mut blob_u8, CV_8U, 255.0, 0.0)?;
    let blob_path = out_path(path, outdir, "_blob.png");
    imwrite(blob_path.to_str().unwrap(), &blob_u8, &Vector::new())?;

    eprintln!("✅ {} → {}, {}", path.file_name().unwrap().to_string_lossy(), proc_path.file_name().unwrap().to_string_lossy(), blob_path.file_name().unwrap().to_string_lossy());
    Ok(())
}

fn out_path(src: &Path, out_dir: &Path, suffix: &str) -> PathBuf {
    let stem = src.file_stem().unwrap().to_string_lossy();
    out_dir.join(format!("{stem}{suffix}"))
}

fn rough_crop(img: &Mat, thr: f64) -> opencv::Result<Mat> {
    // mask = img > thr; bbox of largest contour
    let mut bw = Mat::default();
    threshold(img, &mut bw, thr, 255.0, THRESH_BINARY)?;

    let mut contours: Vector<Vector<Point>> = Vector::new();
    find_contours(&bw, &mut contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE, Point::new(0,0))?;
    if contours.len() == 0 {
        return Ok(img.clone());
    }
    // largest contour bbox
    let mut best_idx = 0usize;
    let mut best_area = 0.0f64;
    for (i, c) in contours.iter().enumerate() {
        let r = bounding_rect(&c)?;
        let area = (r.width * r.height) as f64;
        if area > best_area { best_area = area; best_idx = i; }
    }
    let r = bounding_rect(&contours.get(best_idx)?)?;

    // roi() returns a borrowed BoxedRef<Mat>; copy it to own the data
    let roi = img.roi(r)?;
    let mut out = Mat::default();
    roi.copy_to(&mut out)?;
    Ok(out)
}

fn to_float01_minmax(img_u8: &Mat) -> opencv::Result<Mat> {
    let mut f = Mat::default();
    img_u8.convert_to(&mut f, CV_32F, 1.0/255.0, 0.0)?;
    minmax01_inplace(&mut f)?;
    Ok(f)
}

fn minmax01_inplace(f: &mut Mat) -> opencv::Result<()> {
    let mut minv = 0.0;
    let mut maxv = 0.0;
    min_max_loc(f, Some(&mut minv), Some(&mut maxv), None, None, &no_array())?;
    let range = if maxv > minv { maxv - minv } else { 1.0 };
    add_weighted_inplace(f, -minv, 1.0 / range)?;
    // clip to [0,1]
    let mut tmp = Mat::default();
    threshold(f, &mut tmp, 0.0, 0.0, THRESH_TOZERO)?;
    let mut tmp2 = Mat::default();
    min(&tmp, &Scalar::from(1.0), &mut tmp2)?;
    *f = tmp2;
    Ok(())
}

fn add_weighted_inplace(f: &mut Mat, beta: f64, alpha: f64) -> opencv::Result<()> {
    let zeros = Mat::zeros(f.rows(), f.cols(), f.typ())?;
    let mut zeros_mat = zeros.to_mat()?;
    zeros_mat.set_to(&Scalar::all(0.0), &no_array())?;
    let mut g = Mat::default();
    add_weighted(f, alpha, &zeros_mat, 0.0, beta, &mut g, -1)?;
    *f = g;
    Ok(())
}

/// Gaussian blur via separable filtering (binding-friendly).
fn gaussian_blur_sep_inplace(srcdst: &mut Mat, sigma: f64) -> opencv::Result<()> {
    if sigma <= 0.0 { return Ok(()); }

    // ksize ≈ 6σ+1, must be odd
    let mut k = (sigma * 6.0 + 1.0).round() as i32;
    if k % 2 == 0 { k += 1; }
    k = k.max(3);

    // 1D Gaussian kernels (OpenCV returns Mat directly in this binding)
    let kcol = get_gaussian_kernel(k, sigma, CV_32F)?; // column kernel
    let krow = kcol.t()?;                              // row kernel

    // Apply separable Gaussian blur in one pass
    let src = srcdst.clone();
    let mut dst = Mat::default();
    sep_filter_2d(
        &src,
        &mut dst,
        -1,            // same depth as src
        &krow,         // horizontal
        &kcol,         // vertical
        Point::new(-1,-1),
        0.0,
        BORDER_DEFAULT
    )?;
    *srcdst = dst;
    Ok(())
}

fn apply_center_mask(img01: &Mat) -> opencv::Result<Mat> {
    // threshold ~10/255, close, pick largest contour, erode, apply mask
    let mut u8 = Mat::default();
    img01.convert_to(&mut u8, CV_8U, 255.0, 0.0)?;

    let mut bw = Mat::default();
    threshold(&u8, &mut bw, 10.0, 255.0, THRESH_BINARY)?;

    let k = get_structuring_element(MORPH_ELLIPSE, Size::new(15,15), Point::new(-1,-1))?;
    let mut closed = Mat::default();
    morphology_ex(&bw, &mut closed, MORPH_CLOSE, &k, Point::new(-1,-1), 1, BORDER_CONSTANT, morphology_default_border_value()?)?;

    let mut contours: Vector<Vector<Point>> = Vector::new();
    find_contours(&closed, &mut contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE, Point::new(0,0))?;
    if contours.len() == 0 {
        let z = Mat::zeros(u8.rows(), u8.cols(), CV_32F)?;
        return Ok(z.to_mat()?);
    }

    // largest contour → mask
    let mut best_idx = 0usize;
    let mut best_area = 0.0;
    for (i, c) in contours.iter().enumerate() {
        let a = contour_area(&c, false)?;
        if a > best_area { best_area = a; best_idx = i; }
    }
    let mut mask = Mat::zeros(u8.rows(), u8.cols(), CV_8U)?.to_mat()?;
    draw_contours(&mut mask, &contours, best_idx as i32, Scalar::from(255.0), FILLED, LINE_8, &no_array(), i32::MAX, Point::new(0,0))?;

    let k2 = get_structuring_element(MORPH_ELLIPSE, Size::new(9,9), Point::new(-1,-1))?;
    let mut mask_er = Mat::default();
    erode(&mask, &mut mask_er, &k2, Point::new(-1,-1), 1, BORDER_CONSTANT, morphology_default_border_value()?)?;

    let mut mask_f = Mat::default();
    mask_er.convert_to(&mut mask_f, CV_32F, 1.0/255.0, 0.0)?;
    let mut out = Mat::default();
    multiply(img01, &mask_f, &mut out, 1.0, -1)?;
    Ok(out)
}

fn dog_blobness(den01: &Mat, sigmas: &Vec<f64>, k: f64) -> opencv::Result<Mat> {
    // acc = max_{s} max(0, G(s*k)-G(s))
    let rows = den01.rows();
    let cols = den01.cols();
    let mut acc = Mat::zeros(rows, cols, CV_32F)?.to_mat()?;
    acc.set_to(&Scalar::all(0.0), &no_array())?;

    for &s in sigmas {
        let s1 = s;
        let s2 = s * k;

        let mut g1 = den01.clone();
        gaussian_blur_sep_inplace(&mut g1, s1)?;
        let mut g2 = den01.clone();
        gaussian_blur_sep_inplace(&mut g2, s2)?;

        let mut diff = Mat::default();
        subtract(&g2, &g1, &mut diff, &no_array(), -1)?;
        let mut diff_pos = Mat::default();
        threshold(&diff, &mut diff_pos, 0.0, 0.0, THRESH_TOZERO)?;

        // acc = max(acc, diff_pos)
        let mut m = Mat::default();
        max(&acc, &diff_pos, &mut m)?;
        acc = m;
    }

    Ok(acc)
}


