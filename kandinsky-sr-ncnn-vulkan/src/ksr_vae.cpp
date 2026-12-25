#include "ksr_vae.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#if NCNN_VULKAN
#include "gpu.h"
#endif

namespace ksr {

static constexpr float kPi = 3.14159265358979323846f;

/// Exact port of kandinsky_image_sr/fast.py::vae_grid
static void compute_vae_grid(int n, int side, float overlap, std::vector<int>& starts, int& tile_len)
{
    starts.clear();
    if (n <= side)
    {
        starts.push_back(0);
        tile_len = n;
        return;
    }
    const double step = static_cast<double>(side) * (1.0 - static_cast<double>(overlap));
    const int count = 1 + static_cast<int>(std::ceil((static_cast<double>(n - side)) / step));
    const double raw_len = (static_cast<double>(n) + static_cast<double>(count - 1) * static_cast<double>(side) * static_cast<double>(overlap))
                         / static_cast<double>(count);
    tile_len = std::min(side, static_cast<int>(std::ceil(raw_len / 16.0)) * 16);
    starts.resize(count);
    for (int i = 0; i < count; ++i)
    {
        const double pos = static_cast<double>(i) * static_cast<double>(n - tile_len) / static_cast<double>(count - 1);
        starts[i] = static_cast<int>(std::llround(pos / 16.0)) * 16;
    }
}

/// Exact port of kandinsky_image_sr/tiling.py::boundary_aware_window
static void build_boundary_window(
    int height,
    int width,
    bool top,
    bool bottom,
    bool left,
    bool right,
    std::vector<float>& wy,
    std::vector<float>& wx
)
{
    wy.resize(height);
    wx.resize(width);
    for (int i = 0; i < height; ++i)
        wy[i] = 0.5f - 0.5f * std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(height));
    for (int j = 0; j < width; ++j)
        wx[j] = 0.5f - 0.5f * std::cos(2.0f * kPi * static_cast<float>(j) / static_cast<float>(width));
    if (top)
        for (int i = 0; i < height / 2; ++i) wy[i] = 1.0f;
    if (bottom)
        for (int i = height / 2; i < height; ++i) wy[i] = 1.0f;
    if (left)
        for (int j = 0; j < width / 2; ++j) wx[j] = 1.0f;
    if (right)
        for (int j = width / 2; j < width; ++j) wx[j] = 1.0f;
}

void KsrVae::configure_net(ncnn::Net& net, int gpu_id, int num_threads)
{
    net.opt.num_threads = num_threads > 0 ? num_threads : 4;
#if NCNN_VULKAN
    if (gpu_id >= 0 && gpu_id < ncnn::get_gpu_count())
    {
        net.set_vulkan_device(gpu_id);
        net.opt.use_vulkan_compute = true;
    }
#endif
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = false;
    net.opt.use_bf16_storage = false;
    net.opt.use_local_pool_allocator = false;
}

bool KsrVae::load_encoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err)
{
    if (enc_loaded_) return true;
    configure_net(encoder_, gpu_id, num_threads);
    const std::string p = model_dir + "/vae/vae_encoder.ncnn.param";
    const std::string b = model_dir + "/vae/vae_encoder.ncnn.bin";
    if (encoder_.load_param(p.c_str()) != 0 || encoder_.load_model(b.c_str()) != 0)
    {
        err = "failed to load VAE encoder from " + p;
        encoder_.clear();
        return false;
    }
    enc_loaded_ = true;
    return true;
}

bool KsrVae::load_decoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err)
{
    if (dec_loaded_) return true;
    configure_net(decoder_, gpu_id, num_threads);
    const std::string p = model_dir + "/vae/vae_decoder.ncnn.param";
    const std::string b = model_dir + "/vae/vae_decoder.ncnn.bin";
    if (decoder_.load_param(p.c_str()) != 0 || decoder_.load_model(b.c_str()) != 0)
    {
        err = "failed to load VAE decoder from " + p;
        decoder_.clear();
        return false;
    }
    dec_loaded_ = true;
    return true;
}

void KsrVae::unload_encoder()
{
    encoder_.clear();
    enc_loaded_ = false;
}

void KsrVae::unload_decoder()
{
    decoder_.clear();
    dec_loaded_ = false;
}

void KsrVae::unload_all()
{
    unload_encoder();
    unload_decoder();
}

bool KsrVae::encode_tiled(
    const ncnn::Mat& rgb_f32,
    ncnn::Mat& out_latent,
    int tile_size,
    float overlap,
    std::string& err
)
{
    if (!enc_loaded_)
    {
        err = "VAE encoder not loaded";
        return false;
    }
    const int H = rgb_f32.h;
    const int W = rgb_f32.w;
    if (H % 8 != 0 || W % 8 != 0 || rgb_f32.c != 3)
    {
        err = "VAE encode input must be 3-channel with dimensions divisible by 8";
        return false;
    }
    const int LH = H / 8;
    const int LW = W / 8;

    std::vector<int> ys, xs;
    int th = 0, tw = 0;
    compute_vae_grid(H, tile_size, overlap, ys, th);
    compute_vae_grid(W, tile_size, overlap, xs, tw);

    out_latent.create(LW, LH, 16);
    out_latent.fill(0.0f);
    std::vector<float> weights((size_t)LH * LW, 0.0f);

#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> staging_alloc;
    if (const ncnn::VulkanDevice* vkdev = encoder_.vulkan_device())
    {
        blob_alloc.reset(new ncnn::VkBlobAllocator(vkdev));
        staging_alloc.reset(new ncnn::VkStagingAllocator(vkdev));
    }
#endif

    for (int y0 : ys)
    {
        for (int x0 : xs)
        {
            // Crop tile [tw, th, 3] and map [0, 1] -> [-1, 1]
            ncnn::Mat tile_in(tw, th, 3);
            for (int c = 0; c < 3; ++c)
            {
                const ncnn::Mat src_c = rgb_f32.channel(c);
                ncnn::Mat dst_c = tile_in.channel(c);
                for (int r = 0; r < th; ++r)
                {
                    const float* sp = src_c.row(y0 + r) + x0;
                    float* dp = dst_c.row(r);
                    for (int col = 0; col < tw; ++col)
                        dp[col] = sp[col] * 2.0f - 1.0f;
                }
            }

            ncnn::Mat tile_lat;
            {
                ncnn::Extractor ex = encoder_.create_extractor();
#if NCNN_VULKAN
                if (blob_alloc && staging_alloc)
                {
                    ex.set_blob_vkallocator(blob_alloc.get());
                    ex.set_workspace_vkallocator(blob_alloc.get());
                    ex.set_staging_vkallocator(staging_alloc.get());
                }
#endif
                if (ex.input("in0", tile_in) != 0 || ex.extract("out0", tile_lat) != 0)
                {
                    err = "VAE encoder tile inference failed";
                    return false;
                }
            }

            const int tlh = th / 8;
            const int tlw = tw / 8;
            const int ly0 = y0 / 8;
            const int lx0 = x0 / 8;

            if (ys.size() == 1 && xs.size() == 1)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const float* sp = tile_lat.channel(c);
                    float* dp = out_latent.channel(c);
                    const size_t n = (size_t)tlh * tlw;
                    for (size_t i = 0; i < n; ++i)
                        dp[i] = sp[i] * kScalingFactor;
                }
                return true;
            }

            std::vector<float> wy, wx;
            build_boundary_window(
                tlh, tlw,
                y0 == 0, y0 + th == H,
                x0 == 0, x0 + tw == W,
                wy, wx
            );

            for (int r = 0; r < tlh; ++r)
            {
                const float wy_r = wy[r];
                float* wrow = weights.data() + (size_t)(ly0 + r) * LW + lx0;
                for (int col = 0; col < tlw; ++col)
                    wrow[col] += wy_r * wx[col];
            }
            for (int c = 0; c < 16; ++c)
            {
                const ncnn::Mat sc = tile_lat.channel(c);
                ncnn::Mat dc = out_latent.channel(c);
                for (int r = 0; r < tlh; ++r)
                {
                    const float wy_r = wy[r] * kScalingFactor;
                    const float* sp = sc.row(r);
                    float* dp = dc.row(ly0 + r) + lx0;
                    for (int col = 0; col < tlw; ++col)
                        dp[col] += sp[col] * (wy_r * wx[col]);
                }
            }
        }
    }

    for (int c = 0; c < 16; ++c)
    {
        float* dp = out_latent.channel(c);
        for (size_t i = 0; i < weights.size(); ++i)
            dp[i] /= std::max(weights[i], 1e-8f);
    }
    return true;
}

bool KsrVae::decode_tiled(
    const ncnn::Mat& latent,
    ncnn::Mat& out_rgb_f32,
    int tile_size,
    float overlap,
    std::string& err
)
{
    if (!dec_loaded_)
    {
        err = "VAE decoder not loaded";
        return false;
    }
    const int LH = latent.h;
    const int LW = latent.w;
    if (latent.c != 16)
    {
        err = "VAE decode latent must have 16 channels";
        return false;
    }
    const int H = LH * 8;
    const int W = LW * 8;

    std::vector<int> ys, xs;
    int th = 0, tw = 0;
    compute_vae_grid(H, tile_size, overlap, ys, th);
    compute_vae_grid(W, tile_size, overlap, xs, tw);

    out_rgb_f32.create(W, H, 3);
    out_rgb_f32.fill(0.0f);
    std::vector<float> weights((size_t)H * W, 0.0f);

#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> staging_alloc;
    if (const ncnn::VulkanDevice* vkdev = decoder_.vulkan_device())
    {
        blob_alloc.reset(new ncnn::VkBlobAllocator(vkdev));
        staging_alloc.reset(new ncnn::VkStagingAllocator(vkdev));
    }
#endif

    const float inv_scale = 1.0f / kScalingFactor;
    for (int y0 : ys)
    {
        for (int x0 : xs)
        {
            const int tlh = th / 8;
            const int tlw = tw / 8;
            const int ly0 = y0 / 8;
            const int lx0 = x0 / 8;

            ncnn::Mat tile_in(tlw, tlh, 16);
            for (int c = 0; c < 16; ++c)
            {
                const ncnn::Mat sc = latent.channel(c);
                ncnn::Mat dc = tile_in.channel(c);
                for (int r = 0; r < tlh; ++r)
                {
                    const float* sp = sc.row(ly0 + r) + lx0;
                    float* dp = dc.row(r);
                    for (int col = 0; col < tlw; ++col)
                        dp[col] = sp[col] * inv_scale;
                }
            }

            ncnn::Mat tile_rgb;
            {
                ncnn::Extractor ex = decoder_.create_extractor();
#if NCNN_VULKAN
                if (blob_alloc && staging_alloc)
                {
                    ex.set_blob_vkallocator(blob_alloc.get());
                    ex.set_workspace_vkallocator(blob_alloc.get());
                    ex.set_staging_vkallocator(staging_alloc.get());
                }
#endif
                if (ex.input("in0", tile_in) != 0 || ex.extract("out0", tile_rgb) != 0)
                {
                    err = "VAE decoder tile inference failed";
                    return false;
                }
            }

            if (ys.size() == 1 && xs.size() == 1)
            {
                for (int c = 0; c < 3; ++c)
                {
                    const float* sp = tile_rgb.channel(c);
                    float* dp = out_rgb_f32.channel(c);
                    const size_t n = (size_t)th * tw;
                    for (size_t i = 0; i < n; ++i)
                    {
                        float v = std::max(-1.0f, std::min(1.0f, sp[i]));
                        dp[i] = (v + 1.0f) * 0.5f;
                    }
                }
                return true;
            }

            std::vector<float> wy, wx;
            build_boundary_window(
                th, tw,
                y0 == 0, y0 + th == H,
                x0 == 0, x0 + tw == W,
                wy, wx
            );

            for (int r = 0; r < th; ++r)
            {
                const float wy_r = wy[r];
                float* wrow = weights.data() + (size_t)(y0 + r) * W + x0;
                for (int col = 0; col < tw; ++col)
                    wrow[col] += wy_r * wx[col];
            }
            for (int c = 0; c < 3; ++c)
            {
                const ncnn::Mat sc = tile_rgb.channel(c);
                ncnn::Mat dc = out_rgb_f32.channel(c);
                for (int r = 0; r < th; ++r)
                {
                    const float wy_r = wy[r];
                    const float* sp = sc.row(r);
                    float* dp = dc.row(y0 + r) + x0;
                    for (int col = 0; col < tw; ++col)
                    {
                        const float v = (std::max(-1.0f, std::min(1.0f, sp[col])) + 1.0f) * 0.5f;
                        dp[col] += v * (wy_r * wx[col]);
                    }
                }
            }
        }
    }

    for (int c = 0; c < 3; ++c)
    {
        float* dp = out_rgb_f32.channel(c);
        for (size_t i = 0; i < weights.size(); ++i)
            dp[i] /= std::max(weights[i], 1e-8f);
    }
    return true;
}

} // namespace ksr
