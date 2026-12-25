#pragma once

#include "mat.h"
#include "net.h"

#include <string>

namespace ksr {

/// FLUX.1-schnell 16-channel AutoencoderKL with Kandinsky-ImageSR boundary-aware Hann tiling.
/// Note: Kandinsky ImageSR scales latents by `scaling_factor = 0.3611` ONLY (no shift_factor).
class KsrVae {
public:
    static constexpr float kScalingFactor = 0.3611f;

    bool load_encoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err);
    bool load_decoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err);
    void unload_encoder();
    void unload_decoder();
    void unload_all();

    bool encoder_loaded() const { return enc_loaded_; }
    bool decoder_loaded() const { return dec_loaded_; }

    /// Encode RGB planar float [W, H, 3] in [0, 1] -> latent [W/8, H/8, 16] scaled by 0.3611.
    bool encode_tiled(
        const ncnn::Mat& rgb_f32,
        ncnn::Mat& out_latent,
        int tile_size,
        float overlap,
        std::string& err
    );

    /// Decode latent [W/8, H/8, 16] (scaled by 0.3611) -> RGB planar float [W, H, 3] in [0, 1].
    bool decode_tiled(
        const ncnn::Mat& latent,
        ncnn::Mat& out_rgb_f32,
        int tile_size,
        float overlap,
        std::string& err
    );

private:
    void configure_net(ncnn::Net& net, int gpu_id, int num_threads);

    ncnn::Net encoder_;
    ncnn::Net decoder_;
    bool enc_loaded_ = false;
    bool dec_loaded_ = false;
};

} // namespace ksr
