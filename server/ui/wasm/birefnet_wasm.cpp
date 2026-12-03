#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <emscripten/emscripten.h>
#include "net.h"

namespace {

constexpr int W = 512;
constexpr int H = 512;
constexpr int WS = 7;

ncnn::Mat make_attn_mask(int h, int w, int ws)
{
    const int shift = ws / 2;
    const int Hp = ((h + ws - 1) / ws) * ws;
    const int Wp = ((w + ws - 1) / ws) * ws;
    std::vector<int> img_mask(static_cast<size_t>(Hp) * static_cast<size_t>(Wp), 0);

    const int hs[3][2] = {{0, Hp - ws}, {Hp - ws, Hp - shift}, {Hp - shift, Hp}};
    const int ws_r[3][2] = {{0, Wp - ws}, {Wp - ws, Wp - shift}, {Wp - shift, Wp}};
    int cnt = 0;
    for (int hi = 0; hi < 3; hi++)
    {
        for (int wi = 0; wi < 3; wi++)
        {
            for (int y = hs[hi][0]; y < hs[hi][1]; y++)
                for (int x = ws_r[wi][0]; x < ws_r[wi][1]; x++)
                    img_mask[static_cast<size_t>(y) * Wp + x] = cnt;
            cnt++;
        }
    }

    const int nH = Hp / ws;
    const int nW = Wp / ws;
    const int num_win = nH * nW;
    const int N = ws * ws;
    ncnn::Mat mask(N, N, num_win, static_cast<size_t>(4u));
    for (int wh = 0; wh < nH; wh++)
    {
        for (int ww = 0; ww < nW; ww++)
        {
            std::vector<int> win(static_cast<size_t>(N));
            for (int dy = 0; dy < ws; dy++)
                for (int dx = 0; dx < ws; dx++)
                    win[static_cast<size_t>(dy * ws + dx)] =
                        img_mask[static_cast<size_t>(wh * ws + dy) * Wp + (ww * ws + dx)];

            ncnn::Mat ch = mask.channel(wh * nW + ww);
            for (int i = 0; i < N; i++)
            {
                float* row = ch.row(i);
                for (int j = 0; j < N; j++)
                    row[j] = (win[static_cast<size_t>(i)] != win[static_cast<size_t>(j)]) ? -100.f : 0.f;
            }
        }
    }
    return mask;
}

ncnn::Mat resize_bilinear_align_corners(const ncnn::Mat& src, int out_w, int out_h)
{
    ncnn::Mat dst(out_w, out_h, src.c, static_cast<size_t>(4u));
    const float sy = (out_h > 1) ? static_cast<float>(src.h - 1) / static_cast<float>(out_h - 1) : 0.f;
    const float sx = (out_w > 1) ? static_cast<float>(src.w - 1) / static_cast<float>(out_w - 1) : 0.f;
    for (int c = 0; c < src.c; c++)
    {
        const ncnn::Mat s = src.channel(c);
        ncnn::Mat d = dst.channel(c);
        for (int y = 0; y < out_h; y++)
        {
            const float fy = y * sy;
            const int y0 = static_cast<int>(fy);
            const int y1 = std::min(y0 + 1, src.h - 1);
            const float wy = fy - static_cast<float>(y0);
            const float* r0 = s.row(y0);
            const float* r1 = s.row(y1);
            float* dr = d.row(y);
            for (int x = 0; x < out_w; x++)
            {
                const float fx = x * sx;
                const int x0 = static_cast<int>(fx);
                const int x1 = std::min(x0 + 1, src.w - 1);
                const float wx = fx - static_cast<float>(x0);
                const float v0 = r0[x0] * (1.f - wx) + r0[x1] * wx;
                const float v1 = r1[x0] * (1.f - wx) + r1[x1] * wx;
                dr[x] = v0 * (1.f - wy) + v1 * wy;
            }
        }
    }
    return dst;
}

struct BiRefNetWasmState
{
    bool loaded = false;
    int threads = 1;
    std::vector<unsigned char> bb_bin;
    std::vector<unsigned char> dec_bin;
    ncnn::Net net_bb_full;
    ncnn::Net net_bb_half;
    ncnn::Net net_dec;
    ncnn::Mat mf[4];
    ncnn::Mat mh[4];
};

BiRefNetWasmState g_state;

void init_masks()
{
    int hf = H / 4, wf = W / 4;
    int hh = (H / 2) / 4, wh = (W / 2) / 4;
    for (int s = 0; s < 4; s++)
    {
        g_state.mf[s] = make_attn_mask(hf, wf, WS);
        g_state.mh[s] = make_attn_mask(hh, wh, WS);
        hf = (hf + 1) / 2; wf = (wf + 1) / 2;
        hh = (hh + 1) / 2; wh = (wh + 1) / 2;
    }
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
uint8_t* birefnet_alloc_bb_buf(int len)
{
    if (len <= 0) return nullptr;
    g_state.net_bb_full.clear();
    g_state.net_bb_half.clear();
    g_state.loaded = false;
    g_state.bb_bin.resize(static_cast<size_t>(len));
    return g_state.bb_bin.data();
}

EMSCRIPTEN_KEEPALIVE
uint8_t* birefnet_alloc_dec_buf(int len)
{
    if (len <= 0) return nullptr;
    g_state.net_dec.clear();
    g_state.loaded = false;
    g_state.dec_bin.resize(static_cast<size_t>(len));
    return g_state.dec_bin.data();
}

EMSCRIPTEN_KEEPALIVE
int birefnet_init_inplace(const char* bb_full_param,
                          const char* bb_half_param,
                          const char* dec_param,
                          int num_threads)
{
    g_state.net_bb_full.clear();
    g_state.net_bb_half.clear();
    g_state.net_dec.clear();
    g_state.loaded = false;

    if (!bb_full_param || !bb_half_param || !dec_param || g_state.bb_bin.empty() || g_state.dec_bin.empty())
        return -1;

    g_state.threads = std::max(1, num_threads);

    auto cfg = [](ncnn::Net& net) {
        net.opt.num_threads = g_state.threads;
        net.opt.use_vulkan_compute = false;
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.lightmode = true;
        // CRITICAL for WASM/mobile: prevent PoolAllocator from hoarding multiple 200MB DeformableConv2D im2col buffers!
        net.opt.use_local_pool_allocator = false;
    };
    cfg(g_state.net_bb_full);
    cfg(g_state.net_bb_half);
    cfg(g_state.net_dec);

    const int r1 = g_state.net_bb_full.load_param_mem(bb_full_param);
    const int r2 = g_state.net_bb_full.load_model(g_state.bb_bin.data());
    const int r3 = g_state.net_bb_half.load_param_mem(bb_half_param);
    const int r4 = g_state.net_bb_half.load_model(g_state.bb_bin.data());
    const int r5 = g_state.net_dec.load_param_mem(dec_param);
    const int r6 = g_state.net_dec.load_model(g_state.dec_bin.data());

    if (r1 != 0 || r2 <= 0 || r3 != 0 || r4 <= 0 || r5 != 0 || r6 <= 0)
        return -2;

    init_masks();
    g_state.loaded = true;
    return 0;
}

EMSCRIPTEN_KEEPALIVE
int birefnet_init(const char* bb_full_param,
                  const char* bb_half_param,
                  const uint8_t* bb_bin,
                  int bb_bin_len,
                  const char* dec_param,
                  const uint8_t* dec_bin,
                  int dec_bin_len,
                  int num_threads)
{
    if (!bb_bin || bb_bin_len <= 0 || !dec_bin || dec_bin_len <= 0)
        return -1;
    uint8_t* bb_dst = birefnet_alloc_bb_buf(bb_bin_len);
    uint8_t* dec_dst = birefnet_alloc_dec_buf(dec_bin_len);
    std::memcpy(bb_dst, bb_bin, static_cast<size_t>(bb_bin_len));
    std::memcpy(dec_dst, dec_bin, static_cast<size_t>(dec_bin_len));
    return birefnet_init_inplace(bb_full_param, bb_half_param, dec_param, num_threads);
}

EMSCRIPTEN_KEEPALIVE
int birefnet_run(const uint8_t* rgba_512, uint8_t* alpha_512_out, float* fg_ratio_out)
{
    if (!g_state.loaded || !rgba_512 || !alpha_512_out)
        return -1;

    ncnn::Mat x_full = ncnn::Mat::from_pixels(rgba_512, ncnn::Mat::PIXEL_RGBA2RGB, W, H);
    const float mean_vals[3] = {123.675f, 116.28f, 103.53f};
    const float norm_vals[3] = {1.f / 58.395f, 1.f / 57.12f, 1.f / 57.375f};
    x_full.substract_mean_normalize(mean_vals, norm_vals);
    ncnn::Mat x_half = resize_bilinear_align_corners(x_full, W / 2, H / 2);

    ncnn::Mat f1, f2, f3, f4, h1, h2, h3, h4, logits;
    {
        ncnn::Extractor ex = g_state.net_bb_full.create_extractor();
        ex.input("in0", x_full);
        ex.input("in1", g_state.mf[0]);
        ex.input("in2", g_state.mf[1]);
        ex.input("in3", g_state.mf[2]);
        ex.input("in4", g_state.mf[3]);
        if (ex.extract("out0", f1) != 0 || ex.extract("out1", f2) != 0
            || ex.extract("out2", f3) != 0 || ex.extract("out3", f4) != 0)
            return -2;
    }
    {
        ncnn::Extractor ex = g_state.net_bb_half.create_extractor();
        ex.input("in0", x_half);
        ex.input("in1", g_state.mh[0]);
        ex.input("in2", g_state.mh[1]);
        ex.input("in3", g_state.mh[2]);
        ex.input("in4", g_state.mh[3]);
        if (ex.extract("out0", h1) != 0 || ex.extract("out1", h2) != 0
            || ex.extract("out2", h3) != 0 || ex.extract("out3", h4) != 0)
            return -3;
    }
    {
        ncnn::Extractor ex = g_state.net_dec.create_extractor();
        ex.input("in0", x_full);
        ex.input("in1", f1);
        ex.input("in2", f2);
        ex.input("in3", f3);
        ex.input("in4", f4);
        ex.input("in5", h1);
        ex.input("in6", h2);
        ex.input("in7", h3);
        ex.input("in8", h4);
        if (ex.extract("out0", logits) != 0 || logits.empty())
            return -4;
    }

    const int n = logits.w * logits.h;
    const float* p = logits.channel(0);
    double fg_sum = 0.0;
    for (int i = 0; i < n; i++)
    {
        const float a = 1.f / (1.f + std::exp(-p[i]));
        fg_sum += static_cast<double>(a);
        const int v = static_cast<int>(a * 255.f + 0.5f);
        alpha_512_out[i] = static_cast<uint8_t>(std::max(0, std::min(255, v)));
    }
    if (fg_ratio_out)
        *fg_ratio_out = (n > 0) ? static_cast<float>(fg_sum / static_cast<double>(n)) : 0.f;
    return 0;
}

EMSCRIPTEN_KEEPALIVE
void birefnet_destroy()
{
    g_state.net_bb_full.clear();
    g_state.net_bb_half.clear();
    g_state.net_dec.clear();
    std::vector<unsigned char>().swap(g_state.bb_bin);
    std::vector<unsigned char>().swap(g_state.dec_bin);
    g_state.loaded = false;
}

} // extern "C"
