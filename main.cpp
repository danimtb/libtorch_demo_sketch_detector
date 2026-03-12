#include <torch/script.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <memory>
#include <string>

int main(int argc, const char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: sketch_detector <path-to-exported-model>\n";
        return -1;
    }

    // 1. Setup Device (CUDA for Jetson)
    torch::DeviceType device_type = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
    torch::Device device(device_type);
    if (device_type == torch::kCUDA) {
        std::cout << "CUDA is available! Running on GPU." << std::endl;
    }

    // 2. Load the TorchScript Model
    torch::jit::script::Module module;
    try {
        module = torch::jit::load(argv[1]);
        module.to(device);
        module.eval();
        std::cout << "Model loaded successfully." << std::endl;
    } catch (const c10::Error& e) {
        std::cerr << "Error loading the model\n";
        return -1;
    }

    // 3. Initialize Camera Feed
    // Note: '0' is usually the default USB webcam. 
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera feed." << std::endl;
        return -1;
    }

    cv::Mat frame, resized_frame, rgb_frame;
    std::cout << "Press 'q' to quit." << std::endl;

    // 4. Real-time Processing Loop
    while (true) {
        cap >> frame; // Capture a new frame
        if (frame.empty()) {
            std::cerr << "Warning: Empty frame grabbed." << std::endl;
            break;
        }

        // --- Preprocessing ---
        cv::cvtColor(frame, rgb_frame, cv::COLOR_BGR2RGB);
        cv::resize(rgb_frame, resized_frame, cv::Size(224, 224));

        // Convert to tensor
        torch::Tensor tensor_image = torch::from_blob(resized_frame.data, {1, 224, 224, 3}, torch::kByte);
        tensor_image = tensor_image.permute({0, 3, 1, 2});
        tensor_image = tensor_image.toType(torch::kFloat).div(255.0);
        
        // Normalize (Example ImageNet stats)
        tensor_image[0][0] = tensor_image[0][0].sub(0.485).div(0.229);
        tensor_image[0][1] = tensor_image[0][1].sub(0.456).div(0.224);
        tensor_image[0][2] = tensor_image[0][2].sub(0.406).div(0.225);

        // Move to GPU
        tensor_image = tensor_image.to(device);

        // --- Inference ---
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(tensor_image);
        torch::Tensor output = module.forward(inputs).toTensor();

        // --- Post-Processing ---
        int predicted_class = output.argmax(1).item<int>();

        // Display the result on the video feed
        std::string label = "Class ID: " + std::to_string(predicted_class);
        cv::putText(frame, label, cv::Point(20, 50), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);

        cv::imshow("Sketch Detector Live", frame);

        // Break the loop if the user presses 'q'
        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    // Clean up
    cap.release();
    cv::destroyAllWindows();
    return 0;
}