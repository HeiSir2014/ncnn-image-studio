#include "ksr_pipeline.h"
#include "quant_gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>

#if NCNN_VULKAN
#include "gpu.h"
#endif

namespace ksr {

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Exact CREATIVITY_TIMESTEPS from kandinsky_image_sr/pipeline.py
static constexpr float kCreativityTimesteps[3][9] = {
    // x1
    { 0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.10f, 0.118f },
    // x2
    { 0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.30f },
    // x4
    { 0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f },
};

static constexpr int kSubgraphStarts[4] = { 0, 12, 24, 35 };
static constexpr int kSubgraphEnds[4] = { 12, 24, 35, 47 };

// PyTorch F.interpolate(mode="bicubic", align_corners=False) uses Keys cubic kernel with a = -0.75
static inline float cubic_weight_m075(float x)
{
    const float ax = std::fabs(x);
    if (ax < 1.0f)
        return ((1.25f * ax - 2.25f) * ax) * ax + 1.0f;
    if (ax < 2.0f)
        return ((-0.75f * ax + 3.75f) * ax - 6.0f) * ax + 3.0f;
    return 0.0f;
}

static ncnn::Mat rgb_u8_to_planar_f32(const ncnn::Mat& u8)
{
    const int W = u8.w;
    const int H = u8.h;
    const int stride = (u8.elempack >= 3) ? u8.elempack : 3;
    ncnn::Mat out(W, H, 3);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(u8.data);
    float* r_dst = out.channel(0);
    float* g_dst = out.channel(1);
    float* b_dst = out.channel(2);
    const float inv255 = 1.0f / 255.0f;
    const size_t n = (size_t)W * H;
    for (size_t i = 0; i < n; ++i)
    {
        const unsigned char* p = src + i * (size_t)stride;
        r_dst[i] = p[0] * inv255;
        g_dst[i] = p[1] * inv255;
        b_dst[i] = p[2] * inv255;
    }
    return out;
}

static ncnn::Mat planar_f32_to_rgb_u8(const ncnn::Mat& f32)
{
    const int W = f32.w;
    const int H = f32.h;
    ncnn::Mat out(W, H, (size_t)3u, 3);
    unsigned char* dst = reinterpret_cast<unsigned char*>(out.data);
    const float* r_src = f32.channel(0);
    const float* g_src = f32.channel(1);
    const float* b_src = f32.channel(2);
    const size_t n = (size_t)W * H;
    for (size_t i = 0; i < n; ++i)
    {
        auto to_u8 = [](float v) -> unsigned char {
            float c = std::max(0.0f, std::min(1.0f, v)) * 255.0f + 0.5f;
            if (c < 0.0f) c = 0.0f;
            if (c > 255.0f) c = 255.0f;
            return static_cast<unsigned char>(c);
        };
        dst[i * 3 + 0] = to_u8(r_src[i]);
        dst[i * 3 + 1] = to_u8(g_src[i]);
        dst[i * 3 + 2] = to_u8(b_src[i]);
    }
    return out;
}

static ncnn::Mat resize_bicubic_f32(const ncnn::Mat& src, int dst_w, int dst_h)
{
    const int sw = src.w;
    const int sh = src.h;
    if (sw == dst_w && sh == dst_h)
        return src.clone();

    const float scale_x = static_cast<float>(sw) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(sh) / static_cast<float>(dst_h);

    // Precompute horizontal taps & weights
    std::vector<int> x_idx((size_t)dst_w * 4);
    std::vector<float> x_w((size_t)dst_w * 4);
    for (int x = 0; x < dst_w; ++x)
    {
        const float fx = (x + 0.5f) * scale_x - 0.5f;
        const int ix = static_cast<int>(std::floor(fx));
        const float tx = fx - ix;
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k)
        {
            x_idx[(size_t)x * 4 + k] = std::max(0, std::min(sw - 1, ix - 1 + k));
            const float w = cubic_weight_m075(static_cast<float>(k - 1) - tx);
            x_w[(size_t)x * 4 + k] = w;
            sum += w;
        }
        const float inv = (sum != 0.0f) ? (1.0f / sum) : 1.0f;
        for (int k = 0; k < 4; ++k) x_w[(size_t)x * 4 + k] *= inv;
    }

    ncnn::Mat tmp(dst_w, sh, 3);
    for (int c = 0; c < 3; ++c)
    {
        const ncnn::Mat sc = src.channel(c);
        ncnn::Mat tc = tmp.channel(c);
        for (int y = 0; y < sh; ++y)
        {
            const float* sp = sc.row(y);
            float* tp = tc.row(y);
            for (int x = 0; x < dst_w; ++x)
            {
                const int* xi = x_idx.data() + (size_t)x * 4;
                const float* xw = x_w.data() + (size_t)x * 4;
                tp[x] = sp[xi[0]] * xw[0] + sp[xi[1]] * xw[1] + sp[xi[2]] * xw[2] + sp[xi[3]] * xw[3];
            }
        }
    }

    ncnn::Mat dst(dst_w, dst_h, 3);
    for (int y = 0; y < dst_h; ++y)
    {
        const float fy = (y + 0.5f) * scale_y - 0.5f;
        const int iy = static_cast<int>(std::floor(fy));
        const float ty = fy - iy;
        int yi[4];
        float yw[4];
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k)
        {
            yi[k] = std::max(0, std::min(sh - 1, iy - 1 + k));
            yw[k] = cubic_weight_m075(static_cast<float>(k - 1) - ty);
            sum += yw[k];
        }
        const float inv = (sum != 0.0f) ? (1.0f / sum) : 1.0f;
        for (int k = 0; k < 4; ++k) yw[k] *= inv;

        for (int c = 0; c < 3; ++c)
        {
            const ncnn::Mat tc = tmp.channel(c);
            const float* r0 = tc.row(yi[0]);
            const float* r1 = tc.row(yi[1]);
            const float* r2 = tc.row(yi[2]);
            const float* r3 = tc.row(yi[3]);
            float* dp = dst.channel(c).row(y);
            for (int x = 0; x < dst_w; ++x)
            {
                float v = r0[x] * yw[0] + r1[x] * yw[1] + r2[x] * yw[2] + r3[x] * yw[3];
                dp[x] = std::max(0.0f, std::min(1.0f, v));
            }
        }
    }
    return dst;
}

static ncnn::Mat replicate_pad_bottom_right(const ncnn::Mat& src, int pad_right, int pad_bottom)
{
    if (pad_right == 0 && pad_bottom == 0)
        return src.clone();
    const int sw = src.w;
    const int sh = src.h;
    const int dw = sw + pad_right;
    const int dh = sh + pad_bottom;
    ncnn::Mat dst(dw, dh, src.c);
    for (int c = 0; c < src.c; ++c)
    {
        const ncnn::Mat sc = src.channel(c);
        ncnn::Mat dc = dst.channel(c);
        for (int y = 0; y < dh; ++y)
        {
            const int sy = std::min(y, sh - 1);
            const float* sp = sc.row(sy);
            float* dp = dc.row(y);
            std::memcpy(dp, sp, (size_t)sw * sizeof(float));
            const float edge = sp[sw - 1];
            for (int x = sw; x < dw; ++x)
                dp[x] = edge;
        }
    }
    return dst;
}

static ncnn::Mat crop_top_left(const ncnn::Mat& src, int w, int h)
{
    if (src.w == w && src.h == h)
        return src.clone();
    ncnn::Mat dst(w, h, src.c);
    for (int c = 0; c < src.c; ++c)
    {
        const ncnn::Mat sc = src.channel(c);
        ncnn::Mat dc = dst.channel(c);
        for (int y = 0; y < h; ++y)
            std::memcpy(dc.row(y), sc.row(y), (size_t)w * sizeof(float));
    }
    return dst;
}

/// Exact port of kandinsky_image_sr/fast.py::wavelet:
/// 5 levels of undecimated separable [0.25, 0.5, 0.25] binomial filter (r = 1, 2, 4, 8, 16)
/// with replicate padding applied to (ref - sr), then clamped (sr + lowpass_delta).
static ncnn::Mat wavelet_color_correct(const ncnn::Mat& sr, const ncnn::Mat& ref)
{
    const int W = sr.w;
    const int H = sr.h;
    ncnn::Mat delta(W, H, 3);
    for (int c = 0; c < 3; ++c)
    {
        const float* s = sr.channel(c);
        const float* r = ref.channel(c);
        float* d = delta.channel(c);
        const size_t n = (size_t)W * H;
        for (size_t i = 0; i < n; ++i)
            d[i] = r[i] - s[i];
    }

    std::vector<float> tmp((size_t)W * H);
    static constexpr int kDilations[5] = { 1, 2, 4, 8, 16 };
    for (int c = 0; c < 3; ++c)
    {
        float* buf = delta.channel(c);
        for (int rad : kDilations)
        {
            // Horizontal pass: [0.25, 0.5, 0.25] at offsets (-rad, 0, +rad)
            for (int y = 0; y < H; ++y)
            {
                const float* row = buf + (size_t)y * W;
                float* trow = tmp.data() + (size_t)y * W;
                for (int x = 0; x < W; ++x)
                {
                    const int xl = std::max(0, x - rad);
                    const int xr = std::min(W - 1, x + rad);
                    trow[x] = 0.25f * row[xl] + 0.5f * row[x] + 0.25f * row[xr];
                }
            }
            // Vertical pass
            for (int y = 0; y < H; ++y)
            {
                const int yt = std::max(0, y - rad);
                const int yb = std::min(H - 1, y + rad);
                const float* rt = tmp.data() + (size_t)yt * W;
                const float* rm = tmp.data() + (size_t)y * W;
                const float* rb = tmp.data() + (size_t)yb * W;
                float* drow = buf + (size_t)y * W;
                for (int x = 0; x < W; ++x)
                    drow[x] = 0.25f * rt[x] + 0.5f * rm[x] + 0.25f * rb[x];
            }
        }
    }

    ncnn::Mat out(W, H, 3);
    for (int c = 0; c < 3; ++c)
    {
        const float* s = sr.channel(c);
        const float* d = delta.channel(c);
        float* o = out.channel(c);
        const size_t n = (size_t)W * H;
        for (size_t i = 0; i < n; ++i)
            o[i] = std::max(0.0f, std::min(1.0f, s[i] + d[i]));
    }
    return out;
}

KsrPipeline::~KsrPipeline()
{
    unload_all();
}

void KsrPipeline::configure_dit_net(ncnn::Net& net)
{
    qwenimage::register_quant_gemm_layer(net);
    register_ksr_ops(net, &grid_ctx_);
    net.opt.num_threads = cfg_.num_threads > 0 ? cfg_.num_threads : 4;
#if NCNN_VULKAN
    const bool has_gpu = (cfg_.gpu_id >= 0 && cfg_.gpu_id < ncnn::get_gpu_count());
    if (has_gpu)
    {
        net.set_vulkan_device(cfg_.gpu_id);
        net.opt.use_vulkan_compute = true;
    }
#endif
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
#if NCNN_VULKAN
    if (has_gpu && ncnn::get_gpu_info(cfg_.gpu_id).support_bf16_storage())
    {
        net.opt.use_bf16_packed = true;
        net.opt.use_bf16_storage = true;
        net.opt.use_cooperative_matrix = true;
    }
#endif
    net.opt.use_local_pool_allocator = false;
}

bool KsrPipeline::init(const EngineConfig& cfg, std::string& err)
{
    cfg_ = cfg;
#if NCNN_VULKAN
    if (cfg_.gpu_id >= 0 && cfg_.gpu_id >= ncnn::get_gpu_count())
        cfg_.gpu_id = -1;
#endif
    return load_tables(err);
}

bool KsrPipeline::load_tables(std::string& err)
{
    if (tables_loaded_) return true;
    const std::string path = cfg_.model_dir + "/transformer/tables.bin";
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        err = "failed to open " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t version = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&num_timesteps_), 4);
    in.read(reinterpret_cast<char*>(&num_blocks_), 4);
    in.read(reinterpret_cast<char*>(&model_dim_), 4);
    if (!in || std::memcmp(magic, "KSR1", 4) != 0 || version != 1 || num_blocks_ != 47 || model_dim_ != 2560)
    {
        err = "invalid KSR1 tables.bin header in " + path;
        return false;
    }

    baked_timesteps_.resize(num_timesteps_);
    in.read(reinterpret_cast<char*>(baked_timesteps_.data()), (std::streamsize)baked_timesteps_.size() * 4);

    block_mods_.resize((size_t)num_blocks_ * num_timesteps_ * 7 * model_dim_);
    in.read(reinterpret_cast<char*>(block_mods_.data()), (std::streamsize)block_mods_.size() * 4);

    bridge_bias_.resize(model_dim_);
    in.read(reinterpret_cast<char*>(bridge_bias_.data()), (std::streamsize)bridge_bias_.size() * 4);

    out_mods_.resize((size_t)num_timesteps_ * 2 * model_dim_);
    in.read(reinterpret_cast<char*>(out_mods_.data()), (std::streamsize)out_mods_.size() * 4);

    if (!in)
    {
        err = "truncated KSR1 tables.bin in " + path;
        return false;
    }
    tables_loaded_ = true;
    return true;
}

bool KsrPipeline::load_dit(std::string& err)
{
    if (dit_loaded_) return true;
    for (int i = 0; i < 4; ++i)
    {
        configure_dit_net(dit_[i]);
        const std::string p = cfg_.model_dir + "/transformer/dit_" + std::to_string(i) + ".ncnn.param";
        const std::string b = cfg_.model_dir + "/transformer/dit_" + std::to_string(i) + ".ncnn.bin";
        if (dit_[i].load_param(p.c_str()) != 0 || dit_[i].load_model(b.c_str()) != 0)
        {
            err = "failed to load DiT subgraph " + p;
            unload_dit();
            return false;
        }
    }
    dit_loaded_ = true;
    return true;
}

void KsrPipeline::unload_dit()
{
    for (int i = 0; i < 4; ++i)
        dit_[i].clear();
    dit_loaded_ = false;
}

void KsrPipeline::unload_all()
{
    unload_dit();
    vae_.unload_all();
}

bool KsrPipeline::is_loaded() const
{
    return dit_loaded_ || vae_.encoder_loaded() || vae_.decoder_loaded();
}

int KsrPipeline::resolve_timestep_index(int scale, int creativity, float& out_t, std::string& err) const
{
    int row = -1;
    if (scale == 1) row = 0;
    else if (scale == 2) row = 1;
    else if (scale == 4) row = 2;
    else
    {
        err = "scale must be 1, 2, or 4";
        return -1;
    }
    const int cr = std::max(0, std::min(8, creativity));
    const float target = kCreativityTimesteps[row][cr];
    int best_idx = -1;
    float best_diff = 1e9f;
    for (size_t i = 0; i < baked_timesteps_.size(); ++i)
    {
        const float d = std::fabs(baked_timesteps_[i] - target);
        if (d < best_diff)
        {
            best_diff = d;
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0 || best_diff > 1e-4f)
    {
        err = "requested timestep not found in baked_timesteps";
        return -1;
    }
    out_t = baked_timesteps_[best_idx];
    return best_idx;
}

bool KsrPipeline::run(
    const ncnn::Mat& input_rgb_u8,
    const UpscaleParams& params,
    ncnn::Mat& output_rgb_u8,
    Timings& timings,
    std::string& err
)
{
    timings = Timings{};
    const auto t_total = Clock::now();
    if (!load_tables(err)) return false;

    float timestep = 0.0f;
    const int t_idx = resolve_timestep_index(params.scale, params.creativity, timestep, err);
    if (t_idx < 0) return false;

    // 1. Preprocess: u8 -> f32 [0,1], bicubic upscale, replicate pad to >= 496 and %16 == 0
    ncnn::Mat ref_f32;
    ncnn::Mat padded_f32;
    int target_h = 0;
    int target_w = 0;
    {
        const auto t0 = Clock::now();
        ncnn::Mat src_f32 = rgb_u8_to_planar_f32(input_rgb_u8);
        target_w = src_f32.w * params.scale;
        target_h = src_f32.h * params.scale;
        ref_f32 = (params.scale == 1) ? std::move(src_f32) : resize_bicubic_f32(src_f32, target_w, target_h);

        const int mod_w = (16 - (target_w % 16)) % 16;
        const int mod_h = (16 - (target_h % 16)) % 16;
        const int pad_w = std::max(496 - target_w, mod_w);
        const int pad_h = std::max(496 - target_h, mod_h);
        padded_f32 = replicate_pad_bottom_right(ref_f32, pad_w, pad_h);
        timings.preprocess_ms = elapsed_ms(t0);
    }

    // 2. VAE Encode (tiled with boundary-aware Hann window)
    ncnn::Mat z_lq;
    {
        std::fprintf(stderr, "[ksr-progress] stage=vae_enc pct=10\n");
        std::fflush(stderr);
        const auto t0 = Clock::now();
        if (!vae_.load_encoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
            return false;
        if (!vae_.encode_tiled(padded_f32, z_lq, params.tile_size, params.overlap, err))
            return false;
        padded_f32.release();
        if (!cfg_.keep_resident)
            vae_.unload_encoder();
        timings.vae_encode_ms = elapsed_ms(t0);
    }

    // 3. Patchify (2x2): z_lq [LW, LH, 16] -> tokens [64, h_tok * w_tok]
    // Exact Kandinsky5VisualEmbeddings order: (ph * 2 + pw) * 16 + c
    const int lh = z_lq.h;
    const int lw = z_lq.w;
    const int h_tok = lh / 2;
    const int w_tok = lw / 2;
    const int seq = h_tok * w_tok;
    grid_ctx_.h_tok = h_tok;
    grid_ctx_.w_tok = w_tok;

    ncnn::Mat tokens_in(64, seq);
    for (int y = 0; y < h_tok; ++y)
    {
        for (int x = 0; x < w_tok; ++x)
        {
            float* dst = tokens_in.row(y * w_tok + x);
            for (int ph = 0; ph < 2; ++ph)
            {
                for (int pw = 0; pw < 2; ++pw)
                {
                    const int ly = y * 2 + ph;
                    const int lx = x * 2 + pw;
                    float* dsub = dst + (ph * 2 + pw) * 16;
                    for (int c = 0; c < 16; ++c)
                        dsub[c] = z_lq.channel(c).row(ly)[lx];
                }
            }
        }
    }

    // 4. Single-step 47-block Flash DiT across 4 subgraphs
    ncnn::Mat pred_tokens;
    {
        const auto tl0 = Clock::now();
        if (!load_dit(err))
            return false;
        timings.dit_load_ms = elapsed_ms(tl0);

        const auto td0 = Clock::now();
        ncnn::Mat cur = tokens_in;
        tokens_in.release();

#if NCNN_VULKAN
        const ncnn::VulkanDevice* vkdev = dit_[0].vulkan_device();
        ncnn::VkAllocator* scratch_alloc = vkdev ? vkdev->acquire_blob_allocator() : nullptr;
        ncnn::VkAllocator* staging_alloc = vkdev ? vkdev->acquire_staging_allocator() : nullptr;
        struct Guard {
            const ncnn::VulkanDevice* dev;
            ncnn::VkAllocator* sc;
            ncnn::VkAllocator* st;
            ~Guard() {
                if (dev && sc) { sc->clear(); dev->reclaim_blob_allocator(sc); }
                if (dev && st) { st->clear(); dev->reclaim_staging_allocator(st); }
            }
        } guard{ vkdev, scratch_alloc, staging_alloc };
#endif

        for (int sg = 0; sg < 4; ++sg)
        {
            static constexpr int kSgPct[4] = { 25, 40, 55, 68 };
            std::fprintf(stderr, "[ksr-progress] stage=dit_%d pct=%d\n", sg, kSgPct[sg]);
            std::fflush(stderr);
            const int b0 = kSubgraphStarts[sg];
            const int b1 = kSubgraphEnds[sg];
            const int nb = b1 - b0;
            const bool is_last = (sg == 3);
            const int rows = nb * 7 + (is_last ? 3 : 0);

            ncnn::Mat mod_table(static_cast<int>(model_dim_), rows);
            int r = 0;
            if (is_last)
            {
                std::memcpy(mod_table.row(r++), bridge_bias_.data(), model_dim_ * sizeof(float));
            }
            for (int b = b0; b < b1; ++b)
            {
                const size_t base = ((size_t)b * num_timesteps_ + (size_t)t_idx) * 7 * model_dim_;
                for (int k = 0; k < 7; ++k)
                {
                    std::memcpy(
                        mod_table.row(r++),
                        block_mods_.data() + base + (size_t)k * model_dim_,
                        model_dim_ * sizeof(float)
                    );
                }
            }
            if (is_last)
            {
                const size_t obase = (size_t)t_idx * 2 * model_dim_;
                std::memcpy(mod_table.row(r++), out_mods_.data() + obase, model_dim_ * sizeof(float));
                std::memcpy(mod_table.row(r++), out_mods_.data() + obase + model_dim_, model_dim_ * sizeof(float));
            }

            ncnn::Mat next;
            {
                ncnn::Extractor ex = dit_[sg].create_extractor();
#if NCNN_VULKAN
                if (scratch_alloc && staging_alloc)
                {
                    ex.set_blob_vkallocator(scratch_alloc);
                    ex.set_workspace_vkallocator(scratch_alloc);
                    ex.set_staging_vkallocator(staging_alloc);
                }
#endif
                if (ex.input("in0", cur) != 0 ||
                    ex.input("mod_table", mod_table) != 0 ||
                    ex.extract("out0", next) != 0)
                {
                    err = "DiT subgraph " + std::to_string(sg) + " inference failed";
                    return false;
                }
            }
            cur = std::move(next);
        }
        pred_tokens = std::move(cur);
        timings.dit_ms = elapsed_ms(td0);
        if (!cfg_.keep_resident)
            unload_dit();
    }

    // 5. Unpatchify (2x2) + 1-step Euler flow update: z_SR = z_LQ - t * pred
    // CRITICAL exact Kandinsky5OutLayer order: (c, ph, pw) -> idx = c * 4 + ph * 2 + pw!
    ncnn::Mat z_sr(lw, lh, 16);
    for (int y = 0; y < h_tok; ++y)
    {
        for (int x = 0; x < w_tok; ++x)
        {
            const float* src = pred_tokens.row(y * w_tok + x);
            for (int c = 0; c < 16; ++c)
            {
                const float* sc = src + c * 4;
                const ncnn::Mat lq_c = z_lq.channel(c);
                ncnn::Mat sr_c = z_sr.channel(c);
                sr_c.row(y * 2 + 0)[x * 2 + 0] = lq_c.row(y * 2 + 0)[x * 2 + 0] - timestep * sc[0];
                sr_c.row(y * 2 + 0)[x * 2 + 1] = lq_c.row(y * 2 + 0)[x * 2 + 1] - timestep * sc[1];
                sr_c.row(y * 2 + 1)[x * 2 + 0] = lq_c.row(y * 2 + 1)[x * 2 + 0] - timestep * sc[2];
                sr_c.row(y * 2 + 1)[x * 2 + 1] = lq_c.row(y * 2 + 1)[x * 2 + 1] - timestep * sc[3];
            }
        }
    }
    pred_tokens.release();
    z_lq.release();

    // 6. VAE Decode (tiled with boundary-aware Hann window) -> crop to (target_w, target_h)
    ncnn::Mat decoded_f32;
    {
        std::fprintf(stderr, "[ksr-progress] stage=vae_dec pct=80\n");
        std::fflush(stderr);
        const auto t0 = Clock::now();
        if (!vae_.load_decoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
            return false;
        ncnn::Mat full_rgb;
        if (!vae_.decode_tiled(z_sr, full_rgb, params.tile_size, params.overlap, err))
            return false;
        z_sr.release();
        decoded_f32 = crop_top_left(full_rgb, target_w, target_h);
        if (!cfg_.keep_resident)
            vae_.unload_decoder();
        timings.vae_decode_ms = elapsed_ms(t0);
    }

    // 7. Wavelet color correction + u8 output
    {
        std::fprintf(stderr, "[ksr-progress] stage=wavelet pct=96\n");
        std::fflush(stderr);
        const auto t0 = Clock::now();
        ncnn::Mat corrected = wavelet_color_correct(decoded_f32, ref_f32);
        output_rgb_u8 = planar_f32_to_rgb_u8(corrected);
        timings.wavelet_ms = elapsed_ms(t0);
    }

    timings.total_ms = elapsed_ms(t_total);
    return true;
}

} // namespace ksr
