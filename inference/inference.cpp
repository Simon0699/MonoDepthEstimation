// Runs the AOTInductor-compiled DepthEstimator (DepthModelInference.pt2, CPU) on frames from
// OpenCV and shows the input next to a colorized depth map.
//
//   inference.exe [source] [model]
//     source  camera index (default 0), a video file, or an image file
//     model   path to the .pt2 package (default ..\DepthModelInference.pt2, i.e. the repo root
//             when run from the inference\ folder, which is what `nmake run` does)
//
// Press q or Esc to quit.

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

namespace {

// The model was exported with a fixed (1, 3, 224, 736) input, the size of Dataset.KittiTriple's frames.
constexpr int kHeight = 224;
constexpr int kWidth = 736;

// Largest centered kWidth:kHeight region of a frame (a view into it, no copy). The frame is cropped
// rather than squashed to that aspect ratio, because squashing distorts the geometry the depth is
// learned from. A KITTI frame (1242x375) loses only a few columns at each side.
cv::Mat center_crop(const cv::Mat& frame) {
    int w = std::min(frame.cols, frame.rows * kWidth / kHeight);
    int h = std::min(frame.rows, w * kHeight / kWidth);
    return frame(cv::Rect((frame.cols - w) / 2, (frame.rows - h) / 2, w, h));
}

// BGR uint8 frame with the model's aspect ratio -> (1, 3, 224, 736) float32 RGB in [0, 1].
// Matches training: Dataset.py resizes to a height of 224, crops 736 columns and divides by 255.
// Mean/std normalization happens inside the model.
torch::Tensor preprocess(const cv::Mat& bgr) {
    cv::Mat resized, rgb;
    // INTER_AREA is the closest OpenCV match to torchvision's antialiased downscale.
    cv::resize(bgr, resized, cv::Size(kWidth, kHeight), 0, 0, cv::INTER_AREA);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // from_blob wraps rgb's memory without copying; .to() makes an owned copy,
    // so the tensor stays valid after rgb goes out of scope.
    torch::Tensor hwc = torch::from_blob(rgb.data, {kHeight, kWidth, 3}, torch::kUInt8);
    return hwc.permute({2, 0, 1}).unsqueeze(0).to(torch::kFloat32).div_(255.0).contiguous();
}

// (1, 1, 224, 736) depth tensor -> 224x736 CV_32F Mat that owns its data.
cv::Mat to_mat(const torch::Tensor& depth) {
    torch::Tensor d = depth.squeeze().to(torch::kFloat32).contiguous();
    return cv::Mat(kHeight, kWidth, CV_32F, d.data_ptr<float>()).clone();
}

// Colorize inverse depth so near is bright and far is dark. Depth from self-supervised
// monocular training has no absolute scale, so normalize per frame.
cv::Mat colorize(const cv::Mat& depth, cv::Size out_size) {
    cv::Mat inv = 1.0 / depth;
    cv::Mat u8, color;
    cv::normalize(inv, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(u8, color, cv::COLORMAP_INFERNO);
    cv::resize(color, color, out_size, 0, 0, cv::INTER_LINEAR);
    return color;
}

bool is_number(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

bool is_image(std::string path) {
    std::transform(path.begin(), path.end(), path.begin(), [](unsigned char c) { return std::tolower(c); });
    for (const char* ext : {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}) {
        const std::string e(ext);
        if (path.size() >= e.size() && path.compare(path.size() - e.size(), e.size(), e) == 0) return true;
    }
    return false;
}

// Runs the model on the frame's center crop and returns that crop above its depth map.
cv::Mat run_frame(torch::inductor::AOTIModelPackageLoader& model, const cv::Mat& full_frame, double& ms) {
    cv::Mat frame = center_crop(full_frame);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<torch::Tensor> outputs = model.run({preprocess(frame)});
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    cv::Mat depth = to_mat(outputs[0]);
    cv::Mat vis;
    cv::vconcat(frame, colorize(depth, frame.size()), vis);  // wide frames: stack vertically

    // Depth at the image center, in the model's (scale-ambiguous) units.
    float center = depth.at<float>(kHeight / 2, kWidth / 2);
    char text[96];
    std::snprintf(text, sizeof(text), "%.1f ms  (%.0f fps)   center depth %.2f", ms, 1000.0 / ms, center);
    cv::putText(vis, text, {10, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 0}, 3, cv::LINE_AA);
    cv::putText(vis, text, {10, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1, cv::LINE_AA);
    return vis;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string source = argc > 1 ? argv[1] : "0";
    const std::string model_path = argc > 2 ? argv[2] : "..\\DepthModelInference.pt2";

    c10::InferenceMode guard;  // no autograd bookkeeping on the input tensors

    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> model;
    try {
        model = std::make_unique<torch::inductor::AOTIModelPackageLoader>(model_path);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load " << model_path << ":\n" << e.what() << "\n";
        return 1;
    }
    std::cout << "Loaded " << model_path << "\n";

    // Warm-up run so the first displayed frame isn't paying one-time setup costs.
    model->run({torch::zeros({1, 3, kHeight, kWidth})});

    const char* window = "Mono depth (q / Esc to quit)";
    cv::namedWindow(window, cv::WINDOW_NORMAL);
    double ms = 0.0;

    if (is_image(source)) {
        cv::Mat img = cv::imread(source, cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "Could not read image " << source << "\n";
            return 1;
        }
        cv::imshow(window, run_frame(*model, img, ms));
        std::cout << "Inference: " << ms << " ms\n";
        cv::waitKey(0);
        return 0;
    }

    cv::VideoCapture cap;
    if (is_number(source)) {
        cap.open(std::stoi(source));
    } else {
        cap.open(source);
    }
    if (!cap.isOpened()) {
        std::cerr << "Could not open video source " << source << "\n";
        return 1;
    }

    cv::Mat frame;
    while (cap.read(frame) && !frame.empty()) {
        cv::imshow(window, run_frame(*model, frame, ms));
        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) break;
        if (cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1) break;  // window closed
    }
    return 0;
}
