// tools/vision/own/own_reader.cpp - see own_reader.h
#include "own_reader.h"

#include "cpu_caps.h"
#include "vit_cpu.h"
#include "vit_ref.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif
#ifdef STRATA_VIT_NVJPEG
#include "gpu_jpeg.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace strata_vit {

namespace {

// "ENC <image> <out>": the image path ends at the last space before the output path (a path of the image may hold spaces)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// "ENCV <frame> <frame2 or -> <out>": three words, none with a space (the server names its files itself)
bool parse_encv(const std::string& line, std::string& a, std::string& b, std::string& out) {
    if (line.rfind("ENCV ", 0) != 0) return false;
    const std::string rest = line.substr(5);
    const size_t s1 = rest.find(' ');
    if (s1 == std::string::npos || s1 == 0) return false;
    const size_t s2 = rest.find(' ', s1 + 1);
    if (s2 == std::string::npos || s2 == s1 + 1) return false;
    a = rest.substr(0, s1);
    b = rest.substr(s1 + 1, s2 - s1 - 1);
    out = rest.substr(s2 + 1);
    return !out.empty() && out.find(' ') == std::string::npos;
}

// The most image tokens one group of a video may be (the app allows up to 16,384 for a picture): the server's budget keeps a group far under it
constexpr int kVideoGroupMaxTokens = 16384;

#ifdef STRATA_VIT_GPU
bool read_file_bytes(const std::string& path, std::vector<uint8_t>& buf) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    buf.clear();
    uint8_t tmp[1 << 16];
    size_t k;
    while ((k = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + k);
    std::fclose(f);
    return true;
}

#ifdef STRATA_VIT_NVJPEG
using GpuJpegPtr = GpuJpeg*;
#else
struct GpuJpeg;
using GpuJpegPtr = GpuJpeg*;
#endif

// One frame onto the device in `slot`: decoded by nvJPEG when it takes the picture, else by stb_image on the CPU and uploaded.
bool frame_to_device(VitGpu& gpu, GpuJpegPtr gj, const std::string& path, int slot, VitGpu::DeviceFrame& out, std::string& err) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes)) { err = "cannot read the image " + path; return false; }
#ifdef STRATA_VIT_NVJPEG
    if (gj) {
        int w = 0, h = 0;
        std::string e;
        if (gj->size(bytes.data(), bytes.size(), w, h, e)) {
            uint8_t* d = gpu.frame_buffer(slot, (size_t) w * h * 3, e);
            if (d && gj->decode(bytes.data(), bytes.size(), d, (size_t) w * 3, e)) {
                out.rgb = d; out.w = w; out.h = h; out.pitch = (size_t) w * 3;
                return true;
            }
        }
        // a picture nvJPEG does not take (a progressive or a PNG frame, ...): the CPU decodes it, below
    }
#else
    (void) gj;
#endif
    ImageU8 img;
    if (!image_decode(bytes.data(), bytes.size(), img, err)) return false;
    return gpu.put_frame(img.rgb.data(), img.w, img.h, slot, out, err);
}

// Reads a frame or a pair of a video with the GPU: the decoded pictures stay on the device and the tower builds its patch matrix from them there.
// 1: done (`rows`, `nx`, `ny`); 0: not for this one (it needs resizing, or is too big: the CPU path takes it, with its messages); -1: failed, `err` says why.
int encode_frames_on_gpu(VitGpu& gpu, GpuJpegPtr gj, const VitGeometry& geo, const std::string& pa, const std::string& pb, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpu::DeviceFrame a, b;
    if (!frame_to_device(gpu, gj, pa, 0, a, err)) return -1;
    const bool second = pb != "-";
    if (second) {
        if (!frame_to_device(gpu, gj, pb, 1, b, err)) return -1;
        if (b.w != a.w || b.h != a.h) return 0;
    }
    const Size2 t = smart_resize(a.w, a.h, geo.align(), 0, 0);
    if (t.w <= 0 || t.h <= 0) return 0;
    // the picture is the frame centred on a black canvas of the target's size: only when the frame needs no resizing (resize_pad_ceil's scale is 1)
    const double r = std::min((double) t.w / a.w, (double) t.h / a.h);
    const int nw = std::min(t.w, (int) std::ceil((double) a.w * r)), nh = std::min(t.h, (int) std::ceil((double) a.h * r));
    if (nw != a.w || nh != a.h) return 0;
    if ((t.w / geo.align()) * (t.h / geo.align()) > kVideoGroupMaxTokens) return 0;
    return gpu.encode_device(a, second ? &b : nullptr, t.w, t.h, rows, nx, ny, err) ? 1 : -1;
}
#endif


}  // namespace

bool own_reader_inject_failure(const char* point) {
    const char* v = std::getenv("STRATA_VIT_TEST_FAIL");
    return v && point && std::string(v) == point;
}

int own_reader_run(const OwnReaderOptions& o) {
    using clock = std::chrono::steady_clock;
    const auto load_t0 = clock::now();
    // every return before READY goes through here: an "ERR ..." line (the server then starts the CPU reader where this was the GPU one)
    auto fail = [](const std::string& msg, int code) {
        std::printf("ERR %s\n", msg.c_str());
        std::fflush(stdout);
        return code;
    };
    const std::string injected = " (injected for a test: STRATA_VIT_TEST_FAIL)";
#ifndef STRATA_VIT_GPU
    if (o.gpu) return fail("this build has no GPU backend for the own tower", 3);
#endif
    Gguf gg;
    VitGeometry geo;
    std::string err;
#if defined(STRATA_VIT_CUDA) || defined(STRATA_VIT_HIP)
    const bool deepstack = o.gpu;
#else
    const bool deepstack = false;
#endif
    if (!gg.open(o.mmproj, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err, deepstack))
        return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
    int threads = o.threads;
    std::unique_ptr<VitRef> cpu;
    std::unique_ptr<VitCpu> fast;
#ifdef STRATA_VIT_GPU
    std::unique_ptr<VitGpu> gpu;
    if (o.gpu) {
        std::string why;
        if (geo.head_dim > kVitGpuMaxHeadDim)
            return fail("this picture reader file has attention heads of size " + std::to_string(geo.head_dim) + "; the GPU picture reader handles up to " +
                            std::to_string(kVitGpuMaxHeadDim) + " (the CPU picture reader reads it)", 1);
        if (own_reader_inject_failure("gpu")) return fail("this picture reader found no GPU" + injected, 3);
        if (!VitGpu::available(why)) return fail("this picture reader found no GPU (" + why + ")", 3);
        gpu.reset(new VitGpu());
        // buffers for the warm-up picture below (2048 x 2048: 4,096 tokens at most, fewer under a lower limit): claimed now, before READY.  A larger limit
        // (the app allows up to 16,384 image tokens) grows them when such a picture comes: slower for that picture, never an error.
        const int tokens = std::min(o.max_tokens > 0 ? o.max_tokens : geo.max_tokens, 4096);
        if (!gpu->load(gg, geo, 0, tokens * 4, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);   // after the load: its memory is freed on return
    }
#endif
    if (!o.gpu) {
        // the CPU path of the own tower is the fast tower (VitCpu); STRATA_VIT_CPU=ref selects the float32 reference (VitRef: the oracle, for tests)
        const char* sel = std::getenv("STRATA_VIT_CPU");
        if (!(sel && std::string(sel) == "ref")) {
            fast.reset(new VitCpu());
            if (!fast->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        } else {
            cpu.reset(new VitRef());
            if (!cpu->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        }
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);
        if (threads <= 0) threads = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    }
    std::fprintf(stderr, "strata-vision: own tower (%s, %d layers, width %d) loaded in %.1f s, %s\n", geo.projector.c_str(), geo.layers, geo.width,
                 std::chrono::duration<double>(clock::now() - load_t0).count(), o.gpu ? "on the GPU" : ("on the CPU, " + std::to_string(threads) + " threads").c_str());
    // Whether this reader takes a temporal pair of frames.  The CPU towers do when the file has the two taps; the CUDA and HIP tower likewise.  The SYCL and Metal
    // towers read `chw` alone, so they must never be handed a pair: it would be read as its first frame, silently.
    bool pairs = false;
    if (!o.gpu) {
        pairs = fast ? fast->reads_pairs() : cpu->reads_pairs();
    } else {
#if defined(STRATA_VIT_CUDA) || defined(STRATA_VIT_HIP)
        pairs = geo.patch_taps == 2;
#endif
    }
    auto encode = [&](const PreparedImage& prep, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
#ifdef STRATA_VIT_GPU
        if (gpu) return gpu->encode(prep, rows, nx, ny, e);
#endif
        if (fast) return fast->encode(prep, threads, rows, nx, ny, e);
        return cpu->encode(prep, threads, rows, nx, ny, e);
    };
#ifdef STRATA_VIT_GPU
    if (gpu) {   // warm up at the largest picture before READY: the work buffers are taken now, not at the first real picture
        const auto w0 = clock::now();
        ImageU8 gray;
        gray.w = gray.h = 2048;
        gray.rgb.assign((size_t) 2048 * 2048 * 3, 128);
        PreparedImage wp;
        std::vector<float> rows;
        int nx = 0, ny = 0;
        err.clear();
        if (own_reader_inject_failure("warmup")) err = "out of GPU memory" + injected;
        if (err.empty() && prepare_image(gray, geo, o.min_tokens, o.max_tokens, wp, err) && encode(wp, rows, nx, ny, err))
            std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s, %.0f MiB of GPU memory\n", nx * ny,
                         std::chrono::duration<double>(clock::now() - w0).count(), (double) gpu->device_bytes() / 1048576.0);
        else
            return fail("the vision encoder failed its warm-up (" + err + ")", 1);
    }
#endif
#ifdef STRATA_VIT_GPU
    // Frames of a video are decoded on the GPU (nvJPEG, when this build has it) and their patch matrix built there: the picture never goes through the host.
    // STRATA_VIT_GPU_FRAMES=0 turns it off (the frames then take the CPU path of a still picture, as before).
    GpuJpegPtr gj = nullptr;
#ifdef STRATA_VIT_NVJPEG
    std::unique_ptr<GpuJpeg> gj_own;
#endif
    bool gpu_frames = false;
    if (gpu && pairs) {
        const char* sel = std::getenv("STRATA_VIT_GPU_FRAMES");
        gpu_frames = !(sel && std::string(sel) == "0");
#ifdef STRATA_VIT_NVJPEG
        if (gpu_frames) {
            std::string why;
            gj_own.reset(new GpuJpeg());
            if (gj_own->init(why)) {
                gj = gj_own.get();
            } else {
                std::fprintf(stderr, "strata-vision: nvJPEG is not used (%s); frames are decoded on the CPU and the patch matrix is built on the GPU\n", why.c_str());
                gj_own.reset();
            }
        }
#endif
        if (gpu_frames)
            std::fprintf(stderr, "strata-vision: video frames: %s, patch matrix built on the GPU\n",
#ifdef STRATA_VIT_NVJPEG
                         gj ? (std::string("decoded on the GPU (nvJPEG, ") + gj->backend() + ")").c_str() :
#endif
                         "decoded on the CPU");
    }
#endif
    std::printf("READY %d own%s\n", geo.row_dim(), pairs ? " video" : "");   // the third word names the reader, the fourth says it reads video (a server that does not look reads only "READY")
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, img2, out;
        const bool video = line.rfind("ENCV ", 0) == 0;
        if (video ? !parse_encv(line, img, img2, out) : !parse_enc(line, img, out)) {
            std::printf(video ? "ERR expected: ENCV <frame> <frame2 or -> <output>\n" : "ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        if (video && !pairs) {
            std::printf("ERR this picture reader does not read video (its file has one temporal tap, or this build's GPU reader reads pictures only)\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = clock::now();
        std::vector<float> rows;
        int nx = 0, ny = 0;
        bool encoded = false;
#ifdef STRATA_VIT_GPU
        if (video && gpu && gpu_frames) {
            // the whole of a frame pair on the GPU (decode, patch matrix, tower); 0 = this pair needs the CPU's resizing, -1 = something failed: either way the CPU path below
            err.clear();
            const int r = encode_frames_on_gpu(*gpu, gj, geo, img, img2, rows, nx, ny, err);
            if (r < 0) {
                std::fprintf(stderr, "strata-vision: the GPU frame path failed (%s); this pair goes the CPU way\n", err.c_str());
                err.clear();
            }
            encoded = r > 0;
            if (encoded && std::getenv("STRATA_VIT_PROF"))
                std::fprintf(stderr, "vit-prof: GPU frames: decode + patch matrix + tower %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
        }
#endif
        ImageU8 src, src2;
        PreparedImage prep;
        if (!encoded) {
        if (!image_load_file(img, src, err)) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
        if (video) {
            const bool second = img2 != "-";
            if (second && !image_load_file(img2, src2, err)) { std::printf("ERR cannot read the image %s\n", img2.c_str()); std::fflush(stdout); continue; }
            if (!prepare_frames(src, second ? &src2 : nullptr, geo, prep, err)) { std::printf("ERR the frames could not be preprocessed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        } else if (!prepare_image(src, geo, o.min_tokens, o.max_tokens, prep, err)) {
            std::printf("ERR the image could not be preprocessed (%s)\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        const int n_expect = (prep.w / geo.align()) * (prep.h / geo.align());
        if (video && n_expect > kVideoGroupMaxTokens) {
            std::printf("ERR a group of the video became %d image tokens, over the limit of %d; send smaller frames\n", n_expect, kVideoGroupMaxTokens);
            std::fflush(stdout);
            continue;
        }
        // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth) the picture is refused
        if (!video && o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
            std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n", n_expect,
                        o.max_tokens);
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("STRATA_VIT_PROF"))
            std::fprintf(stderr, "vit-prof: read + decode + prepare %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
        if (!encode(prep, rows, nx, ny, err)) { std::printf("ERR the vision encoder failed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        }
        const int n = nx * ny;
        FILE* f = std::fopen(out.c_str(), "wb");
        if (!f) { std::printf("ERR cannot write %s\n", out.c_str()); std::fflush(stdout); continue; }
        const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.row_dim()};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(rows.data(), sizeof(float) * (size_t) geo.row_dim(), (size_t) n, f) == (size_t) n;
        std::fclose(f);
        if (!ok) { std::printf("ERR short write to %s\n", out.c_str()); std::fflush(stdout); continue; }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace strata_vit
