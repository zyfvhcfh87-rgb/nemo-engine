// Image preprocessing for the vision encoder (vision round, REPORT-vision.md §3): a C++ port
// of mistral_common tokens/tokenizers/image.py (the reference serving pipeline):
//
//   _convert_to_rgb   RGB passes through; anything else -> RGBA -> pasted over an opaque
//                     WHITE RGBA canvas with its own alpha as the mask -> RGB. PIL's paste
//                     blend is integer: out = DIV255(bg*(255-a) + src*a), DIV255(v) =
//                     ((v+128) >> 8 + v + 128) >> 8 (Paste.c BLEND / DIV255).
//   transform_image   cv2.resize(np.float32 RGB, (W, H), INTER_CUBIC): the generic float
//                     path -- Keys cubic, A = -0.75, half-pixel centres
//                     (fx = float((dx + 0.5) * scale - 0.5)), replicated borders, no
//                     antialiasing; same size = plain copy.
//   normalize         x / 255 (float32) then (x - mean) / std (float64: the mean / std tuples
//                     promote), HWC -> CHW.
//   pack patches      row-major over the (H/p) x (W/p) patch grid, each patch (C, p, p)
//                     flattened (ref_pixtral.py pack_image_patches / the patch_conv weight).
//
// The target size comes from chat::ChatTemplate::image_grid (MC _image_to_num_tokens):
// width_tokens * patch * merge pixels wide, etc. Decoding (decode_file) uses ImageIO
// (image_io.mm, -framework ImageIO -framework CoreGraphics); everything else here is plain C++.
// No EXIF orientation is applied (MC / PIL Image.open does not either).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nemo {
namespace image {

constexpr double kMean[3] = {0.48145466, 0.4578275, 0.40821073};   // MC DATASET_MEAN
constexpr double kStd[3] = {0.26862954, 0.26130258, 0.27577711};   // MC DATASET_STD

struct Rgb8 {                 // 8-bit RGB, row-major HWC, already composited over white
    int width = 0, height = 0;
    std::vector<uint8_t> px;  // [height * width * 3]
};

// PIL's paste blend of one 8-bit sample over `bg` with mask a (Paste.c BLEND).
inline uint8_t pil_blend(uint8_t bg, uint8_t src, uint8_t a) {
    const unsigned v = unsigned(bg) * (255u - a) + unsigned(src) * a + 128u;
    return uint8_t(((v >> 8) + v) >> 8);
}
// Straight (non-premultiplied) RGBA -> RGB over white (MC _convert_to_rgb for RGBA).
Rgb8 rgba_over_white(const uint8_t* rgba, int width, int height);

// cv2.resize(src, (dw, dh), interpolation=INTER_CUBIC) of a float32 HWC image with `ch` channels.
std::vector<float> resize_bicubic(const float* src, int sw, int sh, int dw, int dh, int ch = 3);
// HWC RGB float32 (0..255) -> CHW float32 ((x/255 - mean) / std).
std::vector<float> normalize_chw(const float* hwc, int width, int height);
// CHW [3, h, w] -> [(h/p) * (w/p), 3*p*p] (h, w multiples of p).
std::vector<float> patchify(const float* chw, int width, int height, int patch);

// Composited 8-bit RGB -> patches of the (dw, dh) resize (dw, dh multiples of patch):
// uint8 -> float32 -> resize -> normalize -> patchify.
std::vector<float> preprocess_rgb(const Rgb8& img, int dw, int dh, int patch);
// Straight RGBA bytes -> rgba_over_white -> preprocess_rgb.
std::vector<float> preprocess_rgba(const uint8_t* rgba, int width, int height, int dw, int dh, int patch);

// Decodes the first frame of an image file (PNG, JPEG, GIF, BMP, TIFF, HEIC, WebP, ... --
// whatever ImageIO reads) into composited 8-bit RGB the way PIL + _convert_to_rgb would see
// it (see image_io.mm for the exact rules and the known differences). Throws std::runtime_error.
Rgb8 decode_file(const std::string& path);
// Test helper: writes straight-alpha 8-bit RGBA as a PNG. Returns false on failure.
bool write_png_rgba(const std::string& path, const uint8_t* rgba, int width, int height);

}  // namespace image
}  // namespace nemo
