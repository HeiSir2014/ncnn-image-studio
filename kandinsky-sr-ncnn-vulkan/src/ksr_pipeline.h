#pragma once

#include "ksr_ops.h"
#include "ksr_vae.h"
#include "mat.h"
#include "net.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace ksr {

struct EngineConfig {
    std::string model_dir;
    int gpu_id = 0;
    int num_threads = 4;
    bool keep_resident = true;
};

struct UpscaleParams {
    int scale = 2;       // 1, 2, or 4
    int creativity = 4;  // 0..8 (default 4)
    int tile_size = 1024;
    float overlap = 0.25f;
};

struct Timings {
    double preprocess_ms = 0.0;
    double vae_encode_ms = 0.0;
    double dit_load_ms = 0.0;
    double dit_ms = 0.0;
    double vae_decode_ms = 0.0;
    double wavelet_ms = 0.0;
    double total_ms = 0.0;
};

class KsrPipeline {
public:
    KsrPipeline() = default;
    ~KsrPipeline();

    bool init(const EngineConfig& cfg, std::string& err);
    void unload_all();
    bool is_loaded() const;

    bool run(
        const ncnn::Mat& input_rgb_u8,
        const UpscaleParams& params,
        ncnn::Mat& output_rgb_u8,
        Timings& timings,
        std::string& err
    );

private:
    bool load_tables(std::string& err);
    bool load_dit(std::string& err);
    void unload_dit();
    void configure_dit_net(ncnn::Net& net);
    int resolve_timestep_index(int scale, int creativity, float& out_t, std::string& err) const;

    EngineConfig cfg_;
    KsrGridContext grid_ctx_;

    // Pre-baked tables loaded from transformer/tables.bin
    uint32_t num_timesteps_ = 0;
    uint32_t num_blocks_ = 0;
    uint32_t model_dim_ = 0;
    std::vector<float> baked_timesteps_;
    std::vector<float> block_mods_; // [47][num_t][7 * 2560]
    std::vector<float> bridge_bias_; // [2560]
    std::vector<float> out_mods_;    // [num_t][2 * 2560]
    bool tables_loaded_ = false;

    ncnn::Net dit_[4];
    bool dit_loaded_ = false;
    KsrVae vae_;
};

} // namespace ksr
