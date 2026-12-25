#include "image_io.h"
#include "ksr_pipeline.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#if NCNN_VULKAN
#include "gpu.h"
#endif

static void print_usage()
{
    std::fprintf(stderr,
        "Usage: kandinsky-sr-ncnn-vulkan -m <model_dir> -i <input> -o <output> [options]\n"
        "Options:\n"
        "  -m <dir>         Converted Kandinsky-ImageSR-2.0-Flash directory\n"
        "  -i <path>        Input image (.png / .jpg / .webp)\n"
        "  -o <path>        Output image (.png / .jpg / .webp)\n"
        "  -s, --scale <n>  Upscale factor: 1, 2, or 4 (default: 2)\n"
        "  -c, --creativity <0..8>  Detail creativity 0..8 (default: 4)\n"
        "  -g <gpu_id>      Vulkan GPU index (-1 for CPU, default: 0)\n"
        "  -j <threads>     CPU threads (default: 4)\n"
    );
}

int main(int argc, char** argv)
{
    std::string model_dir;
    std::string input_path;
    std::string output_path;
    ksr::UpscaleParams params;
    ksr::EngineConfig cfg;

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc)
            {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "-m" || arg == "--model") model_dir = need("-m");
        else if (arg == "-i" || arg == "--input") input_path = need("-i");
        else if (arg == "-o" || arg == "--output") output_path = need("-o");
        else if (arg == "-s" || arg == "--scale") params.scale = std::atoi(need("-s"));
        else if (arg == "-c" || arg == "--creativity") params.creativity = std::atoi(need("-c"));
        else if (arg == "-g" || arg == "--gpu") cfg.gpu_id = std::atoi(need("-g"));
        else if (arg == "-j" || arg == "--threads") cfg.num_threads = std::atoi(need("-j"));
        else if (arg == "-h" || arg == "--help") { print_usage(); return 0; }
        else { std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str()); print_usage(); return 1; }
    }

    if (model_dir.empty() || input_path.empty() || output_path.empty())
    {
        print_usage();
        return 1;
    }

#if NCNN_VULKAN
    if (cfg.gpu_id >= 0)
        ncnn::create_gpu_instance();
#endif

    ncnn::Mat input_rgb;
#if defined(_WIN32)
    std::wstring w_in(input_path.begin(), input_path.end());
    if (ImageIO::load_image(w_in, input_rgb) != 0 || input_rgb.empty())
#else
    if (ImageIO::load_image(input_path, input_rgb) != 0 || input_rgb.empty())
#endif
    {
        std::fprintf(stderr, "Failed to load input image: %s\n", input_path.c_str());
        return 1;
    }

    cfg.model_dir = model_dir;
    cfg.keep_resident = false;

    ksr::KsrPipeline pipe;
    std::string err;
    if (!pipe.init(cfg, err))
    {
        std::fprintf(stderr, "Init failed: %s\n", err.c_str());
        return 1;
    }

    ncnn::Mat output_rgb;
    ksr::Timings t;
    if (!pipe.run(input_rgb, params, output_rgb, t, err))
    {
        std::fprintf(stderr, "SR failed: %s\n", err.c_str());
        return 1;
    }

#if defined(_WIN32)
    std::wstring w_out(output_path.begin(), output_path.end());
    int saved = ImageIO::save_image(w_out, output_rgb, 0, 1);
#else
    int saved = ImageIO::save_image(output_path, output_rgb, 0, 1);
#endif
    if (saved == 0)
    {
        std::fprintf(stderr, "Failed to save output image: %s\n", output_path.c_str());
        return 1;
    }

    std::fprintf(stderr,
        "[Kandinsky-SR-2B] %dx%d -> %dx%d (x%d, creativity=%d) | pre=%.0fms vae_enc=%.0fms dit_load=%.0fms dit=%.0fms vae_dec=%.0fms wav=%.0fms total=%.0fms\n",
        input_rgb.w, input_rgb.h, output_rgb.w, output_rgb.h,
        params.scale, params.creativity,
        t.preprocess_ms, t.vae_encode_ms, t.dit_load_ms, t.dit_ms, t.vae_decode_ms, t.wavelet_ms, t.total_ms
    );

    pipe.unload_all();
#if NCNN_VULKAN
    if (cfg.gpu_id >= 0)
        ncnn::destroy_gpu_instance();
#endif
    return 0;
}
