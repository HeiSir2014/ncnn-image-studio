#include "ksr_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace ksr {

#if NCNN_VULKAN

static int compile_ksr_spirv_cached(const char* src, const ncnn::Option& opt, std::vector<uint32_t>& spirv)
{
    uint32_t flags = 0;
    if (opt.use_fp16_packed) flags |= (1u << 0);
    if (opt.use_fp16_storage) flags |= (1u << 1);
    if (opt.use_fp16_arithmetic) flags |= (1u << 2);
    if (opt.use_bf16_packed) flags |= (1u << 3);
    if (opt.use_bf16_storage) flags |= (1u << 4);
    if (opt.use_cooperative_matrix) flags |= (1u << 5);

    std::string key;
    key.append(reinterpret_cast<const char*>(&flags), sizeof(flags));
    key.append(src);

    static std::mutex s_mu;
    static std::unordered_map<std::string, std::vector<uint32_t>> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto it = s_cache.find(key);
        if (it != s_cache.end())
        {
            spirv = it->second;
            return 0;
        }
    }
    int ret = ncnn::compile_spirv_module(src, opt, spirv);
    if (ret == 0 && !spirv.empty())
    {
        std::lock_guard<std::mutex> lk(s_mu);
        s_cache.emplace(std::move(key), spirv);
    }
    return ret;
}

static const char* k_ksr_adaln_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer mod_blob { sfp mod_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfp y_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S;
    int row_shift;
    int row_scale1;
    float eps;
} p;

shared float s_buf[256];

void main()
{
    const int r = int(gl_WorkGroupID.x) + int(gl_WorkGroupID.y) * 32768;
    const int tid = int(gl_LocalInvocationID.x);
    if (r >= p.S)
        return;

    const int row_base = r * p.D;

    float sum = 0.0;
    for (int c = tid; c < p.D; c += 256)
        sum += float(buffer_ld1(x_data, row_base + c));
    s_buf[tid] = sum;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s_buf[tid] += s_buf[tid + stride];
        barrier();
    }
    const float mean = s_buf[0] / float(p.D);
    barrier();

    float vsum = 0.0;
    for (int c = tid; c < p.D; c += 256)
    {
        float d = float(buffer_ld1(x_data, row_base + c)) - mean;
        vsum += d * d;
    }
    s_buf[tid] = vsum;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s_buf[tid] += s_buf[tid + stride];
        barrier();
    }
    const float inv_std = inversesqrt(s_buf[0] / float(p.D) + p.eps);

    const int sh_base = p.row_shift * p.D;
    const int sc_base = p.row_scale1 * p.D;

    for (int c = tid; c < p.D; c += 256)
    {
        float x = float(buffer_ld1(x_data, row_base + c));
        float sh = float(buffer_ld1(mod_data, sh_base + c));
        float sc1 = float(buffer_ld1(mod_data, sc_base + c));
        float y = ((x - mean) * inv_std) * sc1 + sh;
        buffer_st1(y_data, row_base + c, afp(y));
    }
}
)GLSL";

static const char* k_ksr_gate_add_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer y_blob { sfp y_data[]; };
layout (binding = 2) readonly buffer mod_blob { sfp mod_data[]; };
layout (binding = 3) writeonly buffer o_blob { sfp o_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S;
    int row_gate;
    int row_bias;
} p;

void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r = int(gl_WorkGroupID.y) + int(gl_WorkGroupID.z) * 32768;
    if (c >= p.D || r >= p.S)
        return;

    const int idx = r * p.D + c;
    float x = float(buffer_ld1(x_data, idx));
    float y = float(buffer_ld1(y_data, idx));
    float g = (p.row_gate >= 0) ? float(buffer_ld1(mod_data, p.row_gate * p.D + c)) : 1.0;
    float b = (p.row_bias >= 0) ? float(buffer_ld1(mod_data, p.row_bias * p.D + c)) : 0.0;
    buffer_st1(o_data, idx, afp(x + g * y + b));
}
)GLSL";

// Exact erf-based GELU (Abramowitz & Stegun 7.1.26, max abs err < 1.5e-7) matching PyTorch nn.GELU()
static const char* k_ksr_gelu_shader = R"GLSL(
#version 450

layout (binding = 0) buffer data_blob { sfp data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S;
} p;

float approx_erf(float x)
{
    float s = sign(x);
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}

void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r = int(gl_WorkGroupID.y) + int(gl_WorkGroupID.z) * 32768;
    if (c >= p.D || r >= p.S)
        return;

    const int idx = r * p.D + c;
    float x = float(buffer_ld1(data, idx));
    float y = 0.5 * x * (1.0 + approx_erf(x * 0.7071067811865475));
    buffer_st1(data, idx, afp(y));
}
)GLSL";

// Pass 1 of KsrNeighborhoodAttn:
// Input:  qkv [3 * inner_dim, S] (where inner_dim = num_heads * 128)
// Weights: qkv_bias [3 * inner_dim] (FP32), q_norm_w [128] (FP32), k_norm_w [128] (FP32)
// Outputs: Q_out, K_out, V_out each [head][tok][128] (flat length = num_heads * S * 128, sfp)
// Dispatch: WorkGroup = (S, num_heads, 1), local_size = (64, 1, 1) (each thread owns pair (2k, 2k+1))
static const char* k_ksr_qkv_norm_rope_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer qkv_blob { sfp qkv_data[]; };
layout (binding = 1) readonly buffer bias_blob { float bias_data[]; };
layout (binding = 2) readonly buffer qn_blob { float qn_data[]; };
layout (binding = 3) readonly buffer kn_blob { float kn_data[]; };
layout (binding = 4) writeonly buffer q_out_blob { sfp q_out[]; };
layout (binding = 5) writeonly buffer k_out_blob { sfp k_out[]; };
layout (binding = 6) writeonly buffer v_out_blob { sfp v_out[]; };

layout (push_constant) uniform parameter
{
    int S;
    int H_tok;
    int W_tok;
    int num_heads;
    int inner_dim;
    float eps;
} p;

shared float s_q2[64];
shared float s_k2[64];

void main()
{
    const int x = int(gl_WorkGroupID.x);
    const int y = int(gl_WorkGroupID.y);
    const int head = int(gl_WorkGroupID.z);
    const int pair = int(gl_LocalInvocationID.x); // 0..63
    if (x >= p.W_tok || y >= p.H_tok || head >= p.num_heads)
        return;
    const int tok = y * p.W_tok + x;

    const int d0 = pair * 2;
    const int d1 = d0 + 1;
    const int col_base = head * 128;
    const int row_base = tok * (p.inner_dim * 3);

    const int q_off = col_base;
    const int k_off = p.inner_dim + col_base;
    const int v_off = p.inner_dim * 2 + col_base;

    float q0 = float(buffer_ld1(qkv_data, row_base + q_off + d0)) + bias_data[q_off + d0];
    float q1 = float(buffer_ld1(qkv_data, row_base + q_off + d1)) + bias_data[q_off + d1];
    float k0 = float(buffer_ld1(qkv_data, row_base + k_off + d0)) + bias_data[k_off + d0];
    float k1 = float(buffer_ld1(qkv_data, row_base + k_off + d1)) + bias_data[k_off + d1];
    float v0 = float(buffer_ld1(qkv_data, row_base + v_off + d0)) + bias_data[v_off + d0];
    float v1 = float(buffer_ld1(qkv_data, row_base + v_off + d1)) + bias_data[v_off + d1];

    s_q2[pair] = q0 * q0 + q1 * q1;
    s_k2[pair] = k0 * k0 + k1 * k1;
    barrier();

    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (pair < stride)
        {
            s_q2[pair] += s_q2[pair + stride];
            s_k2[pair] += s_k2[pair + stride];
        }
        barrier();
    }

    const float q_inv = inversesqrt(s_q2[0] * (1.0 / 128.0) + p.eps);
    const float k_inv = inversesqrt(s_k2[0] * (1.0 / 128.0) + p.eps);

    q0 = q0 * q_inv * qn_data[d0];
    q1 = q1 * q_inv * qn_data[d1];
    k0 = k0 * k_inv * kn_data[d0];
    k1 = k1 * k_inv * kn_data[d1];

    // Exact Kandinsky5 3D RoPE: axes_dims=[32, 48, 48] -> pairs 0..15: t=0 (angle=0),
    // pairs 16..39: y * exp(-ln(10000)/24 * (pair - 16)),
    // pairs 40..63: x * exp(-ln(10000)/24 * (pair - 40))
    float angle = 0.0;
    if (pair >= 16 && pair < 40)
    {
        const float freq = exp(-0.3837641821164575 * float(pair - 16));
        angle = float(y) * freq;
    }
    else if (pair >= 40)
    {
        const float freq = exp(-0.3837641821164575 * float(pair - 40));
        angle = float(x) * freq;
    }

    const float cs = cos(angle);
    const float sn = sin(angle);
    const float qr0 = q0 * cs - q1 * sn;
    const float qr1 = q0 * sn + q1 * cs;
    const float kr0 = k0 * cs - k1 * sn;
    const float kr1 = k0 * sn + k1 * cs;

    const int out_base = (head * p.S + tok) * 128;
    buffer_st1(q_out, out_base + d0, afp(qr0));
    buffer_st1(q_out, out_base + d1, afp(qr1));
    buffer_st1(k_out, out_base + d0, afp(kr0));
    buffer_st1(k_out, out_base + d1, afp(kr1));
    buffer_st1(v_out, out_base + d0, afp(v0));
    buffer_st1(v_out, out_base + d1, afp(v1));
}
)GLSL";

// Pass 2 of KsrNeighborhoodAttn:
// Exact 2D sliding window (31x31) shifted-edge Neighborhood FlashAttention.
// Subgroup-32 register-resident online softmax (zero N*N workspace, O(H*W*win^2) linear!).
// Dispatch: WorkGroup = (S, num_heads, 1), local_size = (32, 1, 1)
// Each lane l in 0..31 owns 4 dims: d = l*4 .. l*4+3 of head_dim=128.
static const char* k_ksr_na2d_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

layout (binding = 0) readonly buffer q_blob { sfp q_data[]; };
layout (binding = 1) readonly buffer k_blob { sfp k_data[]; };
layout (binding = 2) readonly buffer v_blob { sfp v_data[]; };
layout (binding = 3) writeonly buffer o_blob { sfp o_data[]; };

layout (push_constant) uniform parameter
{
    int S;
    int H_tok;
    int W_tok;
    int num_heads;
    int inner_dim;
    int win;
} p;

void main()
{
    const int qx = int(gl_WorkGroupID.x);
    const int qy = int(gl_WorkGroupID.y);
    const int head = int(gl_WorkGroupID.z);
    const int lane = int(gl_LocalInvocationID.x); // 0..31
    if (qx >= p.W_tok || qy >= p.H_tok || head >= p.num_heads)
        return;
    const int tok = qy * p.W_tok + qx;

    const int half_w = p.win / 2;
    const int ay = clamp(qy - half_w, 0, p.H_tok - p.win);
    const int ax = clamp(qx - half_w, 0, p.W_tok - p.win);

    const int head_base = head * p.S * 128;
    const int d0 = lane * 4;
    const int q_idx = head_base + tok * 128 + d0;

    // Pre-scale query by 1 / sqrt(128) = 0.08838834764831845
    const float sc = 0.08838834764831845;
    const float q0 = float(buffer_ld1(q_data, q_idx + 0)) * sc;
    const float q1 = float(buffer_ld1(q_data, q_idx + 1)) * sc;
    const float q2 = float(buffer_ld1(q_data, q_idx + 2)) * sc;
    const float q3 = float(buffer_ld1(q_data, q_idx + 3)) * sc;

    float m_max = -1e30;
    float l_sum = 0.0;
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;

    for (int dy = 0; dy < p.win; ++dy)
    {
        const int ky_row = (ay + dy) * p.W_tok + ax;
        for (int dx = 0; dx < p.win; ++dx)
        {
            const int k_idx = head_base + (ky_row + dx) * 128 + d0;
            const float k0 = float(buffer_ld1(k_data, k_idx + 0));
            const float k1 = float(buffer_ld1(k_data, k_idx + 1));
            const float k2 = float(buffer_ld1(k_data, k_idx + 2));
            const float k3 = float(buffer_ld1(k_data, k_idx + 3));

            const float partial = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
            const float score = subgroupAdd(partial);

            const float m_new = max(m_max, score);
            const float alpha = exp(m_max - m_new);
            const float prob = exp(score - m_new);
            l_sum = l_sum * alpha + prob;
            m_max = m_new;

            const float v0 = float(buffer_ld1(v_data, k_idx + 0));
            const float v1 = float(buffer_ld1(v_data, k_idx + 1));
            const float v2 = float(buffer_ld1(v_data, k_idx + 2));
            const float v3 = float(buffer_ld1(v_data, k_idx + 3));

            a0 = a0 * alpha + prob * v0;
            a1 = a1 * alpha + prob * v1;
            a2 = a2 * alpha + prob * v2;
            a3 = a3 * alpha + prob * v3;
        }
    }

    const float inv_l = 1.0 / max(l_sum, 1e-20);
    const int o_idx = tok * p.inner_dim + head * 128 + d0;
    buffer_st1(o_data, o_idx + 0, afp(a0 * inv_l));
    buffer_st1(o_data, o_idx + 1, afp(a1 * inv_l));
    buffer_st1(o_data, o_idx + 2, afp(a2 * inv_l));
    buffer_st1(o_data, o_idx + 3, afp(a3 * inv_l));
}
)GLSL";

// Portable shared-memory fallback for GPUs without subgroup_size==32 arithmetic
static const char* k_ksr_na2d_smem_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer q_blob { sfp q_data[]; };
layout (binding = 1) readonly buffer k_blob { sfp k_data[]; };
layout (binding = 2) readonly buffer v_blob { sfp v_data[]; };
layout (binding = 3) writeonly buffer o_blob { sfp o_data[]; };

layout (push_constant) uniform parameter
{
    int S;
    int H_tok;
    int W_tok;
    int num_heads;
    int inner_dim;
    int win;
} p;

shared float s_dot[32];

void main()
{
    const int qx = int(gl_WorkGroupID.x);
    const int qy = int(gl_WorkGroupID.y);
    const int head = int(gl_WorkGroupID.z);
    const int lane = int(gl_LocalInvocationID.x); // 0..31
    if (qx >= p.W_tok || qy >= p.H_tok || head >= p.num_heads)
        return;
    const int tok = qy * p.W_tok + qx;

    const int half_w = p.win / 2;
    const int ay = clamp(qy - half_w, 0, p.H_tok - p.win);
    const int ax = clamp(qx - half_w, 0, p.W_tok - p.win);

    const int head_base = head * p.S * 128;
    const int d0 = lane * 4;
    const int q_idx = head_base + tok * 128 + d0;

    const float sc = 0.08838834764831845;
    const float q0 = float(buffer_ld1(q_data, q_idx + 0)) * sc;
    const float q1 = float(buffer_ld1(q_data, q_idx + 1)) * sc;
    const float q2 = float(buffer_ld1(q_data, q_idx + 2)) * sc;
    const float q3 = float(buffer_ld1(q_data, q_idx + 3)) * sc;

    float m_max = -1e30;
    float l_sum = 0.0;
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;

    for (int dy = 0; dy < p.win; ++dy)
    {
        const int ky_row = (ay + dy) * p.W_tok + ax;
        for (int dx = 0; dx < p.win; ++dx)
        {
            const int k_idx = head_base + (ky_row + dx) * 128 + d0;
            const float k0 = float(buffer_ld1(k_data, k_idx + 0));
            const float k1 = float(buffer_ld1(k_data, k_idx + 1));
            const float k2 = float(buffer_ld1(k_data, k_idx + 2));
            const float k3 = float(buffer_ld1(k_data, k_idx + 3));

            s_dot[lane] = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
            barrier();
            for (int stride = 16; stride > 0; stride >>= 1)
            {
                if (lane < stride)
                    s_dot[lane] += s_dot[lane + stride];
                barrier();
            }
            const float score = s_dot[0];
            barrier();

            const float m_new = max(m_max, score);
            const float alpha = exp(m_max - m_new);
            const float prob = exp(score - m_new);
            l_sum = l_sum * alpha + prob;
            m_max = m_new;

            const float v0 = float(buffer_ld1(v_data, k_idx + 0));
            const float v1 = float(buffer_ld1(v_data, k_idx + 1));
            const float v2 = float(buffer_ld1(v_data, k_idx + 2));
            const float v3 = float(buffer_ld1(v_data, k_idx + 3));

            a0 = a0 * alpha + prob * v0;
            a1 = a1 * alpha + prob * v1;
            a2 = a2 * alpha + prob * v2;
            a3 = a3 * alpha + prob * v3;
        }
    }

    const float inv_l = 1.0 / max(l_sum, 1e-20);
    const int o_idx = tok * p.inner_dim + head * 128 + d0;
    buffer_st1(o_data, o_idx + 0, afp(a0 * inv_l));
    buffer_st1(o_data, o_idx + 1, afp(a1 * inv_l));
    buffer_st1(o_data, o_idx + 2, afp(a2 * inv_l));
    buffer_st1(o_data, o_idx + 3, afp(a3 * inv_l));
}
)GLSL";

#endif // NCNN_VULKAN

class KsrAdaLN : public ncnn::Layer {
public:
    KsrAdaLN()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        row_shift_ = pd.get(0, 0);
        row_scale1_ = pd.get(1, 1);
        eps_ = pd.get(2, 1e-5f);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& mod = bottom_blobs[1];
        const int D = x.w;
        const int S = x.h;
        ncnn::Mat& y = top_blobs[0];
        y.create(D, S, 4u, opt.blob_allocator);
        if (y.empty()) return -100;

        const float* sh = mod.row(row_shift_);
        const float* sc1 = mod.row(row_scale1_);
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int r = 0; r < S; ++r)
        {
            const float* xp = x.row(r);
            float* yp = y.row(r);
            double sum = 0.0;
            for (int c = 0; c < D; ++c) sum += xp[c];
            const float mean = static_cast<float>(sum / D);
            double vsum = 0.0;
            for (int c = 0; c < D; ++c)
            {
                const float d = xp[c] - mean;
                vsum += static_cast<double>(d) * d;
            }
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(vsum / D) + eps_);
            for (int c = 0; c < D; ++c)
                yp[c] = (xp[c] - mean) * inv_std * sc1[c] + sh[c];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        std::vector<uint32_t> spv;
        if (compile_ksr_spirv_cached(k_ksr_adaln_shader, opt, spv) != 0)
            return -1;
        pipe_ = new ncnn::Pipeline(vkdev);
        pipe_->set_local_size_xyz(256, 1, 1);
        return pipe_->create(spv.data(), spv.size() * 4, std::vector<ncnn::vk_specialization_type>());
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_;
        pipe_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& mod = bottom_blobs[1];
        ncnn::VkMat& y = top_blobs[0];
        y.create(x.w, x.h, x.elemsize, 1, opt.blob_vkallocator);
        if (y.empty()) return -100;

        std::vector<ncnn::VkMat> bindings = { x, mod, y };
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[0].i = x.w;
        constants[1].i = x.h;
        constants[2].i = row_shift_;
        constants[3].i = row_scale1_;
        constants[4].f = eps_;

        ncnn::VkMat dispatcher;
        dispatcher.w = std::min(x.h, 32768) * 256;
        dispatcher.h = (x.h + 32767) / 32768;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe_, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    int row_shift_ = 0;
    int row_scale1_ = 1;
    float eps_ = 1e-5f;
#if NCNN_VULKAN
    ncnn::Pipeline* pipe_ = nullptr;
#endif
};

class KsrGateAdd : public ncnn::Layer {
public:
    KsrGateAdd()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        row_gate_ = pd.get(0, -1);
        row_bias_ = pd.get(1, -1);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& y = bottom_blobs[1];
        const ncnn::Mat& mod = bottom_blobs[2];
        const int D = x.w;
        const int S = x.h;
        ncnn::Mat& out = top_blobs[0];
        out.create(D, S, 4u, opt.blob_allocator);
        if (out.empty()) return -100;

        const float* gp = row_gate_ >= 0 ? mod.row(row_gate_) : nullptr;
        const float* bp = row_bias_ >= 0 ? mod.row(row_bias_) : nullptr;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int r = 0; r < S; ++r)
        {
            const float* xp = x.row(r);
            const float* yp = y.row(r);
            float* op = out.row(r);
            for (int c = 0; c < D; ++c)
            {
                const float g = gp ? gp[c] : 1.0f;
                const float b = bp ? bp[c] : 0.0f;
                op[c] = xp[c] + g * yp[c] + b;
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        std::vector<uint32_t> spv;
        if (compile_ksr_spirv_cached(k_ksr_gate_add_shader, opt, spv) != 0)
            return -1;
        pipe_ = new ncnn::Pipeline(vkdev);
        pipe_->set_local_size_xyz(256, 1, 1);
        return pipe_->create(spv.data(), spv.size() * 4, std::vector<ncnn::vk_specialization_type>());
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_;
        pipe_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& y = bottom_blobs[1];
        const ncnn::VkMat& mod = bottom_blobs[2];
        ncnn::VkMat& out = top_blobs[0];
        out.create(x.w, x.h, x.elemsize, 1, opt.blob_vkallocator);
        if (out.empty()) return -100;

        std::vector<ncnn::VkMat> bindings = { x, y, mod, out };
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = x.w;
        constants[1].i = x.h;
        constants[2].i = row_gate_;
        constants[3].i = row_bias_;

        ncnn::VkMat dispatcher;
        dispatcher.w = x.w;
        dispatcher.h = std::min(x.h, 32768);
        dispatcher.c = (x.h + 32767) / 32768;
        cmd.record_pipeline(pipe_, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    int row_gate_ = -1;
    int row_bias_ = -1;
#if NCNN_VULKAN
    ncnn::Pipeline* pipe_ = nullptr;
#endif
};

class KsrGelu : public ncnn::Layer {
public:
    KsrGelu()
    {
        one_blob_only = true;
        support_inplace = true;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int forward_inplace(ncnn::Mat& blob, const ncnn::Option& opt) const override
    {
        const int n = static_cast<int>(blob.total());
        float* ptr = blob;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < n; ++i)
        {
            const float x = ptr[i];
            ptr[i] = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        std::vector<uint32_t> spv;
        if (compile_ksr_spirv_cached(k_ksr_gelu_shader, opt, spv) != 0)
            return -1;
        pipe_ = new ncnn::Pipeline(vkdev);
        pipe_->set_local_size_xyz(256, 1, 1);
        return pipe_->create(spv.data(), spv.size() * 4, std::vector<ncnn::vk_specialization_type>());
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_;
        pipe_ = nullptr;
        return 0;
    }

    int forward_inplace(ncnn::VkMat& blob, ncnn::VkCompute& cmd, const ncnn::Option&) const override
    {
        const int D = blob.w;
        const int S = blob.h;
        std::vector<ncnn::VkMat> bindings = { blob };
        std::vector<ncnn::vk_constant_type> constants(2);
        constants[0].i = D;
        constants[1].i = S;

        ncnn::VkMat dispatcher;
        dispatcher.w = D;
        dispatcher.h = std::min(S, 32768);
        dispatcher.c = (S + 32767) / 32768;
        cmd.record_pipeline(pipe_, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipe_ = nullptr;
#endif
};

class KsrNeighborhoodAttn : public ncnn::Layer {
public:
    explicit KsrNeighborhoodAttn(const KsrGridContext* grid_ctx)
        : grid_ctx_(grid_ctx)
    {
        one_blob_only = true;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        num_heads_ = pd.get(0, 12);
        head_dim_ = pd.get(1, 128);
        window_ = pd.get(2, 31);
        eps_ = pd.get(3, 1.1920929e-7f);
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        const int inner = num_heads_ * head_dim_;
        qkv_bias_ = mb.load(inner * 3, 1);
        q_norm_w_ = mb.load(head_dim_, 1);
        k_norm_w_ = mb.load(head_dim_, 1);
        if (qkv_bias_.empty() || q_norm_w_.empty() || k_norm_w_.empty())
            return -100;
        return 0;
    }

    int forward(const ncnn::Mat& qkv, ncnn::Mat& out, const ncnn::Option& opt) const override
    {
        const int S = qkv.h;
        const int inner = num_heads_ * head_dim_;
        const int H = grid_ctx_ ? grid_ctx_->h_tok : 0;
        const int W = grid_ctx_ ? grid_ctx_->w_tok : 0;
        if (H <= 0 || W <= 0 || H * W != S || head_dim_ != 128)
        {
            std::fprintf(stderr, "[KsrNA2D] shape mismatch: qkv=(w=%d,h=%d,c=%d) grid=(H=%d,W=%d) head_dim=%d\n",
                qkv.w, qkv.h, qkv.c, H, W, head_dim_);
            return -1;
        }

        int win = std::min({ window_, H, W });
        win -= (1 - (win % 2));

        out.create(inner, S, 4u, opt.blob_allocator);
        if (out.empty()) return -100;

        // Precompute RoPE cos/sin for y in 0..H-1 and x in 0..W-1
        float freq[24];
        for (int i = 0; i < 24; ++i)
            freq[i] = std::exp(-0.3837641821164575f * static_cast<float>(i));

        std::vector<float> Q((size_t)num_heads_ * S * 128);
        std::vector<float> K((size_t)num_heads_ * S * 128);
        std::vector<float> V((size_t)num_heads_ * S * 128);

        const float* qb = qkv_bias_;
        const float* qnw = q_norm_w_;
        const float* knw = k_norm_w_;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int tok = 0; tok < S; ++tok)
        {
            const int y = tok / W;
            const int x = tok % W;
            const float* row = qkv.row(tok);
            for (int h = 0; h < num_heads_; ++h)
            {
                const int cb = h * 128;
                float qtmp[128], ktmp[128];
                float* vd = V.data() + ((size_t)h * S + tok) * 128;
                double q2 = 0.0, k2 = 0.0;
                for (int d = 0; d < 128; ++d)
                {
                    qtmp[d] = row[cb + d] + qb[cb + d];
                    ktmp[d] = row[inner + cb + d] + qb[inner + cb + d];
                    vd[d] = row[inner * 2 + cb + d] + qb[inner * 2 + cb + d];
                    q2 += (double)qtmp[d] * qtmp[d];
                    k2 += (double)ktmp[d] * ktmp[d];
                }
                const float q_inv = 1.0f / std::sqrt(static_cast<float>(q2 / 128.0) + eps_);
                const float k_inv = 1.0f / std::sqrt(static_cast<float>(k2 / 128.0) + eps_);
                for (int d = 0; d < 128; ++d)
                {
                    qtmp[d] = qtmp[d] * q_inv * qnw[d];
                    ktmp[d] = ktmp[d] * k_inv * knw[d];
                }
                float* qd = Q.data() + ((size_t)h * S + tok) * 128;
                float* kd = K.data() + ((size_t)h * S + tok) * 128;
                for (int pair = 0; pair < 64; ++pair)
                {
                    float ang = 0.0f;
                    if (pair >= 16 && pair < 40) ang = y * freq[pair - 16];
                    else if (pair >= 40) ang = x * freq[pair - 40];
                    const float cs = std::cos(ang);
                    const float sn = std::sin(ang);
                    const int d0 = pair * 2, d1 = d0 + 1;
                    qd[d0] = qtmp[d0] * cs - qtmp[d1] * sn;
                    qd[d1] = qtmp[d0] * sn + qtmp[d1] * cs;
                    kd[d0] = ktmp[d0] * cs - ktmp[d1] * sn;
                    kd[d1] = ktmp[d0] * sn + ktmp[d1] * cs;
                }
            }
        }

        const float scale = 1.0f / std::sqrt(128.0f);
        const int half_w = win / 2;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int tok = 0; tok < S; ++tok)
        {
            const int qy = tok / W;
            const int qx = tok % W;
            const int ay = std::max(0, std::min(H - win, qy - half_w));
            const int ax = std::max(0, std::min(W - win, qx - half_w));
            float* out_row = out.row(tok);

            for (int h = 0; h < num_heads_; ++h)
            {
                const float* qp = Q.data() + ((size_t)h * S + tok) * 128;
                const float* kh_base = K.data() + (size_t)h * S * 128;
                const float* vh_base = V.data() + (size_t)h * S * 128;

                float m_max = -1e30f;
                float l_sum = 0.0f;
                float acc[128] = {};

                for (int dy = 0; dy < win; ++dy)
                {
                    const int row_k = (ay + dy) * W + ax;
                    for (int dx = 0; dx < win; ++dx)
                    {
                        const float* kp = kh_base + (size_t)(row_k + dx) * 128;
                        const float* vp = vh_base + (size_t)(row_k + dx) * 128;
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) dot += qp[d] * kp[d];
                        const float sc = dot * scale;
                        const float m_new = std::max(m_max, sc);
                        const float alpha = std::exp(m_max - m_new);
                        const float prob = std::exp(sc - m_new);
                        l_sum = l_sum * alpha + prob;
                        m_max = m_new;
                        for (int d = 0; d < 128; ++d)
                            acc[d] = acc[d] * alpha + prob * vp[d];
                    }
                }
                const float inv_l = 1.0f / std::max(l_sum, 1e-20f);
                float* od = out_row + h * 128;
                for (int d = 0; d < 128; ++d)
                    od[d] = acc[d] * inv_l;
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        ncnn::Option opt_f32 = opt;
        opt_f32.use_fp16_storage = false;
        opt_f32.use_fp16_packed = false;
        opt_f32.use_bf16_storage = false;
        opt_f32.use_bf16_packed = false;
        opt_f32.use_packing_layout = false;
        cmd.record_upload(qkv_bias_, qkv_bias_vk_, opt_f32);
        cmd.record_upload(q_norm_w_, q_norm_w_vk_, opt_f32);
        cmd.record_upload(k_norm_w_, k_norm_w_vk_, opt_f32);
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        if (head_dim_ != 128)
        {
            support_vulkan = false;
            return 0;
        }
        const bool ok_sg = (vkdev->info.subgroup_size() == 32)
            && ((vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);

        std::vector<uint32_t> spv1, spv2;
        if (compile_ksr_spirv_cached(k_ksr_qkv_norm_rope_shader, opt, spv1) != 0)
            return -1;
        const char* na2d_src = ok_sg ? k_ksr_na2d_shader : k_ksr_na2d_smem_shader;
        if (compile_ksr_spirv_cached(na2d_src, opt, spv2) != 0)
        {
            if (ok_sg)
            {
                if (compile_ksr_spirv_cached(k_ksr_na2d_smem_shader, opt, spv2) != 0)
                    return -1;
            }
            else
            {
                return -1;
            }
        }

        pipe_prep_ = new ncnn::Pipeline(vkdev);
        pipe_prep_->set_local_size_xyz(64, 1, 1);
        if (pipe_prep_->create(spv1.data(), spv1.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
            return -1;

        pipe_na2d_ = new ncnn::Pipeline(vkdev);
        pipe_na2d_->set_local_size_xyz(32, 1, 1);
        if (pipe_na2d_->create(spv2.data(), spv2.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
            return -1;

        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_prep_; pipe_prep_ = nullptr;
        delete pipe_na2d_; pipe_na2d_ = nullptr;
        qkv_bias_vk_.release();
        q_norm_w_vk_.release();
        k_norm_w_vk_.release();
        return 0;
    }

    int forward(const ncnn::VkMat& qkv, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const int S = qkv.h;
        const int inner = num_heads_ * head_dim_;
        const int H = grid_ctx_ ? grid_ctx_->h_tok : 0;
        const int W = grid_ctx_ ? grid_ctx_->w_tok : 0;
        if (H <= 0 || W <= 0 || H * W != S || head_dim_ != 128)
        {
            std::fprintf(stderr, "[KsrNA2D] shape mismatch: qkv=(w=%d,h=%d,c=%d) grid=(H=%d,W=%d) head_dim=%d\n",
                qkv.w, qkv.h, qkv.c, H, W, head_dim_);
            return -1;
        }

        int win = std::min({ window_, H, W });
        win -= (1 - (win % 2));

        out.create(inner, S, qkv.elemsize, 1, opt.blob_vkallocator);
        if (out.empty()) return -100;

        ncnn::VkMat q_buf, k_buf, v_buf;
        q_buf.create(128, S * num_heads_, qkv.elemsize, 1, opt.workspace_vkallocator);
        k_buf.create(128, S * num_heads_, qkv.elemsize, 1, opt.workspace_vkallocator);
        v_buf.create(128, S * num_heads_, qkv.elemsize, 1, opt.workspace_vkallocator);
        if (q_buf.empty() || k_buf.empty() || v_buf.empty()) return -100;

        {
            std::vector<ncnn::VkMat> bindings = { qkv, qkv_bias_vk_, q_norm_w_vk_, k_norm_w_vk_, q_buf, k_buf, v_buf };
            std::vector<ncnn::vk_constant_type> constants(6);
            constants[0].i = S;
            constants[1].i = H;
            constants[2].i = W;
            constants[3].i = num_heads_;
            constants[4].i = inner;
            constants[5].f = eps_;

            ncnn::VkMat dispatcher;
            dispatcher.w = W * 64;
            dispatcher.h = H;
            dispatcher.c = num_heads_;
            cmd.record_pipeline(pipe_prep_, bindings, constants, dispatcher);
        }
        {
            std::vector<ncnn::VkMat> bindings = { q_buf, k_buf, v_buf, out };
            std::vector<ncnn::vk_constant_type> constants(6);
            constants[0].i = S;
            constants[1].i = H;
            constants[2].i = W;
            constants[3].i = num_heads_;
            constants[4].i = inner;
            constants[5].i = win;

            ncnn::VkMat dispatcher;
            dispatcher.w = W * 32;
            dispatcher.h = H;
            dispatcher.c = num_heads_;
            cmd.record_pipeline(pipe_na2d_, bindings, constants, dispatcher);
        }
        return 0;
    }
#endif

private:
    const KsrGridContext* grid_ctx_ = nullptr;
    int num_heads_ = 12;
    int head_dim_ = 128;
    int window_ = 31;
    float eps_ = 1.1920929e-7f;
    ncnn::Mat qkv_bias_;
    ncnn::Mat q_norm_w_;
    ncnn::Mat k_norm_w_;
#if NCNN_VULKAN
    ncnn::VkMat qkv_bias_vk_;
    ncnn::VkMat q_norm_w_vk_;
    ncnn::VkMat k_norm_w_vk_;
    ncnn::Pipeline* pipe_prep_ = nullptr;
    ncnn::Pipeline* pipe_na2d_ = nullptr;
#endif
};

void register_ksr_ops(ncnn::Net& net, const KsrGridContext* grid_ctx)
{
    net.register_custom_layer("KsrAdaLN", [](void*) -> ncnn::Layer* { return new KsrAdaLN(); });
    net.register_custom_layer("KsrGateAdd", [](void*) -> ncnn::Layer* { return new KsrGateAdd(); });
    net.register_custom_layer("KsrGelu", [](void*) -> ncnn::Layer* { return new KsrGelu(); });
    net.register_custom_layer(
        "KsrNeighborhoodAttn",
        [](void* ud) -> ncnn::Layer* {
            return new KsrNeighborhoodAttn(static_cast<const KsrGridContext*>(ud));
        },
        nullptr,
        const_cast<KsrGridContext*>(grid_ctx)
    );
}

} // namespace ksr
