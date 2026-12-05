#include "dataset_loader.hpp"
#include "feature_sampling.hpp"
#include "s_step_sgd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Options {
    std::string dataset_path;
    int batch_size{32};
    int steps{128};
    float learning_rate{0.128f};
    std::size_t maximum_width{256};
    std::size_t leverage_rank{256};
    std::size_t leverage_rows{512};
    unsigned int first_seed{6402};
    int seed_count{32};
};

const char* value_after(int argc, char** argv, int& index, const std::string& option) {
    if (++index >= argc)
        throw std::invalid_argument("Missing value for " + option);
    return argv[index];
}

Options parse_options(int argc, char** argv) {
    if (argc < 2)
        throw std::invalid_argument(
            "Usage: approximation_error_diagnostic DATASET [--batch-size N] [--s N] "
            "[--eta X] [--max-l N] [--leverage-rank N] [--leverage-rows N] "
            "[--first-seed N] [--seed-count N]");
    Options options{};
    options.dataset_path = argv[1];
    for (int index = 2; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--batch-size")
            options.batch_size = std::stoi(value_after(argc, argv, index, option));
        else if (option == "--s")
            options.steps = std::stoi(value_after(argc, argv, index, option));
        else if (option == "--eta")
            options.learning_rate = std::stof(value_after(argc, argv, index, option));
        else if (option == "--max-l")
            options.maximum_width = std::stoull(value_after(argc, argv, index, option));
        else if (option == "--leverage-rank")
            options.leverage_rank = std::stoull(value_after(argc, argv, index, option));
        else if (option == "--leverage-rows")
            options.leverage_rows = std::stoull(value_after(argc, argv, index, option));
        else if (option == "--first-seed")
            options.first_seed =
                static_cast<unsigned int>(std::stoul(value_after(argc, argv, index, option)));
        else if (option == "--seed-count")
            options.seed_count = std::stoi(value_after(argc, argv, index, option));
        else
            throw std::invalid_argument("Unknown option: " + option);
    }
    if (options.batch_size <= 0 || options.steps <= 1 || options.seed_count <= 0 ||
        options.learning_rate <= 0.0f || options.maximum_width < 2 ||
        (options.maximum_width & (options.maximum_width - 1)) != 0 || options.maximum_width > 512 ||
        options.leverage_rank == 0 || options.leverage_rows < options.leverage_rank)
        throw std::invalid_argument("Invalid diagnostic dimensions or parameters");
    return options;
}

float norm(cublasHandle_t handle, const float* values, std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Vector is too large for cublasSnrm2");
    float result = 0.0f;
    check_cublas(cublasSnrm2(handle, static_cast<int>(count), values, 1, &result));
    return result;
}

float relative_difference(cublasHandle_t handle, cudaStream_t stream, const float* approximate,
                          const float* reference, float* difference, std::size_t count,
                          float reference_norm) {
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Vector is too large for cublasSaxpy");
    check_cuda(cudaMemcpyAsync(difference, approximate, count * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    constexpr float minus_one = -1.0f;
    check_cublas(
        cublasSaxpy(handle, static_cast<int>(count), &minus_one, reference, 1, difference, 1));
    return norm(handle, difference, count) / std::max(reference_norm, 1.0e-30f);
}

void form_gram(cublasHandle_t handle, const float* row_major_factor, float* gram, int row_count,
               int width) {
    constexpr float one = 1.0f;
    constexpr float zero = 0.0f;
    // Row-major [row_count,width] is column-major [width,row_count].
    check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, row_count, row_count, width, &one,
                             row_major_factor, width, row_major_factor, width, &zero, gram,
                             row_count));
}

void form_update(cublasHandle_t handle, const float* signed_block, const float* residuals,
                 float* update, int feature_count, int row_count, float alpha) {
    constexpr float zero = 0.0f;
    // Row-major A is viewed as the column-major matrix A^T.
    check_cublas(cublasSgemv(handle, CUBLAS_OP_N, feature_count, row_count, &alpha, signed_block,
                             feature_count, residuals, 1, &zero, update, 1));
}

int run(const Options& options) {
    DataParams data_params{};
    data_params.dataset_path = options.dataset_path;
    std::vector<float> host_features;
    std::vector<float> host_labels;
    load_dataset(data_params, host_features, host_labels);
    data_params.sample_count = host_labels.size();

    const int row_count = options.batch_size * options.steps;
    if (data_params.sample_count < static_cast<std::size_t>(row_count))
        throw std::invalid_argument("Dataset has fewer rows than one requested s-step block");
    if (data_params.feature_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Feature count exceeds cuBLAS integer dimensions");
    const int feature_count = static_cast<int>(data_params.feature_count);
    const std::size_t dataset_entry_count = data_params.sample_count * data_params.feature_count;
    const std::size_t block_entry_count =
        static_cast<std::size_t>(row_count) * data_params.feature_count;
    const std::size_t gram_entry_count = static_cast<std::size_t>(row_count) * row_count;

    std::vector<float> host_signed_block(block_entry_count);
    for (int row = 0; row < row_count; ++row) {
        const float label = host_labels[static_cast<std::size_t>(row)];
        const std::size_t offset = static_cast<std::size_t>(row) * data_params.feature_count;
        for (std::size_t feature = 0; feature < data_params.feature_count; ++feature)
            host_signed_block[offset + feature] = host_features[offset + feature] * label;
    }

    DeviceBuffer<float> device_features(dataset_entry_count);
    DeviceBuffer<float> device_signed_block(block_entry_count);
    check_cuda(cudaMemcpy(device_features, host_features.data(),
                          dataset_entry_count * sizeof(float), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(device_signed_block, host_signed_block.data(),
                          block_entry_count * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float>{}.swap(host_features);
    std::vector<float>{}.swap(host_labels);
    std::vector<float>{}.swap(host_signed_block);

    CudaStream stream;
    CublasHandle handle;
    check_cublas(cublasSetStream(handle, stream));
    check_cublas(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));

    DeviceBuffer<float> exact_gram(gram_entry_count);
    DeviceBuffer<float> approximate_gram(gram_entry_count);
    DeviceBuffer<float> gram_difference(gram_entry_count);
    DeviceBuffer<float> base_residuals(row_count);
    DeviceBuffer<float> exact_residuals(row_count);
    DeviceBuffer<float> approximate_residuals(row_count);
    DeviceBuffer<float> residual_difference(row_count);
    DeviceBuffer<float> exact_update(data_params.feature_count);
    DeviceBuffer<float> approximate_update(data_params.feature_count);
    DeviceBuffer<float> update_difference(data_params.feature_count);
    DeviceBuffer<RecurrenceStats> recurrence_stats(1);
    DeviceBuffer<float> probabilities(data_params.feature_count);
    DeviceBuffer<float> alias_probabilities(data_params.feature_count);
    DeviceBuffer<int> alias_indices(data_params.feature_count);
    DeviceBuffer<float> random_values(2 * options.maximum_width);
    DeviceBuffer<std::size_t> sampled_indices(options.maximum_width);
    DeviceBuffer<float> sampled_scales(options.maximum_width);
    DeviceBuffer<float> sampled_features(static_cast<std::size_t>(row_count) *
                                         options.maximum_width);

    std::vector<float> host_base_residuals(row_count, 0.5f);
    check_cuda(cudaMemcpyAsync(base_residuals, host_base_residuals.data(),
                               host_base_residuals.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream));
    form_gram(handle, device_signed_block, exact_gram, row_count, feature_count);
    check_cuda(cudaMemsetAsync(exact_residuals, 0, row_count * sizeof(float), stream));
    const float alpha = options.learning_rate / static_cast<float>(options.batch_size);
    cuda_fused_gram_recurrence(stream, exact_gram, base_residuals, exact_residuals, row_count,
                               options.batch_size, alpha, recurrence_stats);
    form_update(handle, device_signed_block, exact_residuals, exact_update, feature_count,
                row_count, alpha);
    const float exact_gram_norm = norm(handle, exact_gram, gram_entry_count);
    const float exact_residual_norm = norm(handle, exact_residuals, row_count);
    const float exact_update_norm = norm(handle, exact_update, data_params.feature_count);

    std::cout << "seed\tl\tgram_relative_frobenius\tresidual_relative_l2\t"
                 "update_relative_l2\n";
    std::cout << std::setprecision(9);
    for (int seed_offset = 0; seed_offset < options.seed_count; ++seed_offset) {
        const unsigned int seed = options.first_seed + static_cast<unsigned int>(seed_offset);
        RunParams run_params{};
        run_params.sketch_seed = seed;
        run_params.leverage_rank = options.leverage_rank;
        run_params.leverage_row_count = options.leverage_rows;
        run_params.uniform_probability_mix = 0.1f;
        estimate_column_leverage_probabilities(data_params, run_params, device_features,
                                               probabilities, alias_probabilities, alias_indices);

        CurandGenerator sampler(static_cast<unsigned long long>(seed) + 2ULL);
        sampler.set_stream(stream);
        sampler.generate_uniform(random_values, 2 * options.maximum_width);

        for (std::size_t width = 2; width <= options.maximum_width; width *= 2) {
            cuda_sample_leverage_columns(stream, probabilities, alias_probabilities, alias_indices,
                                         data_params.feature_count, random_values,
                                         options.maximum_width, width, sampled_indices,
                                         sampled_scales);
            const float scale_multiplier =
                std::sqrt(static_cast<float>(options.maximum_width) / static_cast<float>(width));
            cuda_gather_weighted_columns(stream, device_signed_block, sampled_features, row_count,
                                         data_params.feature_count, sampled_indices, sampled_scales,
                                         width, scale_multiplier);
            form_gram(handle, sampled_features, approximate_gram, row_count,
                      static_cast<int>(width));
            check_cuda(
                cudaMemsetAsync(approximate_residuals, 0, row_count * sizeof(float), stream));
            cuda_fused_gram_recurrence(stream, approximate_gram, base_residuals,
                                       approximate_residuals, row_count, options.batch_size, alpha,
                                       recurrence_stats);
            form_update(handle, device_signed_block, approximate_residuals, approximate_update,
                        feature_count, row_count, alpha);

            const float gram_error =
                relative_difference(handle, stream, approximate_gram, exact_gram, gram_difference,
                                    gram_entry_count, exact_gram_norm);
            const float residual_error =
                relative_difference(handle, stream, approximate_residuals, exact_residuals,
                                    residual_difference, row_count, exact_residual_norm);
            const float update_error = relative_difference(
                handle, stream, approximate_update, exact_update, update_difference,
                data_params.feature_count, exact_update_norm);
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << seed << '\t' << width << '\t' << gram_error << '\t' << residual_error
                      << '\t' << update_error << '\n';
        }
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
