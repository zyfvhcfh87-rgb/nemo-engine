// ImageIO / CoreGraphics decoding for core/image_io.hpp (vision round). Link with
// -framework ImageIO -framework CoreGraphics -framework Foundation.
//
// Goal: the 8-bit RGB that PIL (Image.open + MC _convert_to_rgb) produces for the same file.
//   Raw path (exact for PNG / TIFF / BMP and most images): the decoded samples are read
//     straight from the CGImage's data provider -- no colour management, no premultiplication
//     -- for 8- / 16-bit RGB, RGBA (straight alpha), gray and gray+alpha layouts in any
//     byte order ImageIO hands out. 16-bit samples keep their high byte (PIL's "RGB;16B" /
//     "RGBA;16B" / "LA;16B" unpackers), except plain 16-bit gray, which PIL opens as "I;16"
//     and converts to RGB by clipping to 255 (Convert.c I16_RGB: high byte != 0 -> 255).
//     Alpha is then composited over white with PIL's integer paste blend.
//   Drawn path (everything else: palette, CMYK, Lab, float, premultiplied alpha): the image
//     is drawn by CoreGraphics into an RGBA8 context filled with white, in the image's own
//     RGB colour space (no conversion) or sRGB for non-RGB models. Close to PIL but not
//     exact (premultiplied rounding +-1; CMYK / Lab are colour-managed here, naive in PIL).
// JPEG decoding itself (Apple's decoder vs libjpeg-turbo in Pillow) can differ by a few
// levels per pixel; see REPORT-vision.md §3. No EXIF orientation is applied (PIL does not).
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "core/image_io.hpp"

namespace nemo {
namespace image {

namespace {
template <class T>
struct CF {   // CFRelease on scope exit
    T ref = nullptr;
    explicit CF(T r) : ref(r) {}
    ~CF() {
        if (ref) CFRelease(ref);
    }
    CF(const CF&) = delete;
    CF& operator=(const CF&) = delete;
};

// Raw samples -> composited RGB8. Returns false when the layout is not one the raw path takes.
bool decode_raw(CGImageRef img, Rgb8& out) {
    const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    const size_t bpc = CGImageGetBitsPerComponent(img), bpp = CGImageGetBitsPerPixel(img), bpr = CGImageGetBytesPerRow(img);
    const CGBitmapInfo bi = CGImageGetBitmapInfo(img);
    const CGImageAlphaInfo ai = CGImageGetAlphaInfo(img);
    CGColorSpaceRef cs = CGImageGetColorSpace(img);
    if (!cs || (bi & kCGBitmapFloatComponents) || (bpc != 8 && bpc != 16)) return false;
    const CGColorSpaceModel model = CGColorSpaceGetModel(cs);
    if (model != kCGColorSpaceModelRGB && model != kCGColorSpaceModelMonochrome) return false;
    const size_t ncolor = model == kCGColorSpaceModelRGB ? 3 : 1;
    bool alpha = false, first = false;
    switch (ai) {
        case kCGImageAlphaNone: break;
        case kCGImageAlphaLast: alpha = true; break;
        case kCGImageAlphaFirst: alpha = first = true; break;
        case kCGImageAlphaNoneSkipLast: break;
        case kCGImageAlphaNoneSkipFirst: first = true; break;
        default: return false;   // premultiplied / alpha-only: drawn path
    }
    const size_t ncomp = bpp / bpc;
    if (bpp % bpc || ncomp < ncolor + (alpha ? 1 : 0) || ncomp > 4) return false;
    const uint32_t order = bi & kCGBitmapByteOrderMask;
    // Byte position of logical component k (8-bit) / endianness (16-bit).
    bool rev8 = false, little16 = false;
    if (bpc == 8) {
        if (order == kCGBitmapByteOrder32Little) {
            if (bpp != 32) return false;
            rev8 = true;
        } else if (order == kCGBitmapByteOrder16Little) {
            if (bpp != 16) return false;
            rev8 = true;
        } else if (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder32Big && order != kCGBitmapByteOrder16Big) {
            return false;
        }
    } else {
        if (order == kCGBitmapByteOrder16Little) little16 = true;
        else if (order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder16Big) return false;
    }
    CF<CFDataRef> data(CGDataProviderCopyData(CGImageGetDataProvider(img)));
    if (!data.ref) return false;
    const uint8_t* base = CFDataGetBytePtr(data.ref);
    if (size_t(CFDataGetLength(data.ref)) < (h ? (h - 1) * bpr + w * bpp / 8 : 0)) return false;
    // Logical component index of colour channel c / alpha.
    const size_t skip0 = first ? 1 : 0;   // alpha or padding first
    const bool gray16 = bpc == 16 && ncolor == 1 && !alpha;
    out.width = int(w);
    out.height = int(h);
    out.px.resize(w * h * 3);
    for (size_t y = 0; y < h; ++y) {
        const uint8_t* row = base + y * bpr;
        for (size_t x = 0; x < w; ++x) {
            const uint8_t* p = row + x * (bpp / 8);
            auto comp = [&](size_t k) -> unsigned {   // 8-bit value (16-bit: high byte, or the I;16 clip)
                if (bpc == 8) return p[rev8 ? (ncomp - 1 - k) : k];
                const unsigned v = little16 ? unsigned(p[2 * k]) | unsigned(p[2 * k + 1]) << 8
                                            : unsigned(p[2 * k]) << 8 | unsigned(p[2 * k + 1]);
                return gray16 ? (v > 255 ? 255u : v) : v >> 8;
            };
            unsigned rgb[3];
            for (size_t c = 0; c < 3; ++c) rgb[c] = comp(skip0 + (ncolor == 3 ? c : 0));
            const unsigned a = alpha ? comp(first ? 0 : ncolor) : 255u;
            uint8_t* o = &out.px[(y * w + x) * 3];
            for (size_t c = 0; c < 3; ++c) o[c] = alpha ? pil_blend(255, uint8_t(rgb[c]), uint8_t(a)) : uint8_t(rgb[c]);
        }
    }
    return true;
}

void decode_drawn(CGImageRef img, Rgb8& out) {
    const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    CGColorSpaceRef ics = CGImageGetColorSpace(img);
    CF<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    CGColorSpaceRef cs = ics && CGColorSpaceGetModel(ics) == kCGColorSpaceModelRGB ? ics : srgb.ref;
    std::vector<uint8_t> buf(w * h * 4);
    CF<CGContextRef> ctx(CGBitmapContextCreate(buf.data(), w, h, 8, w * 4, cs,
                                               uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big)));
    if (!ctx.ref) throw std::runtime_error("image: cannot create a drawing context");
    CGContextSetRGBFillColor(ctx.ref, 1, 1, 1, 1);
    CGContextFillRect(ctx.ref, CGRectMake(0, 0, CGFloat(w), CGFloat(h)));
    CGContextSetInterpolationQuality(ctx.ref, kCGInterpolationNone);
    CGContextDrawImage(ctx.ref, CGRectMake(0, 0, CGFloat(w), CGFloat(h)), img);
    out.width = int(w);
    out.height = int(h);
    out.px.resize(w * h * 3);
    for (size_t i = 0; i < w * h; ++i)
        for (size_t c = 0; c < 3; ++c) out.px[3 * i + c] = buf[4 * i + c];   // opaque after the white fill
}
}  // namespace

Rgb8 decode_file(const std::string& path) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
        CF<CGImageSourceRef> src(CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr));
        if (!src.ref || CGImageSourceGetCount(src.ref) < 1) throw std::runtime_error("image: cannot read " + path);
        NSDictionary* opts = @{(__bridge NSString*)kCGImageSourceShouldCache : @NO};
        CF<CGImageRef> img(CGImageSourceCreateImageAtIndex(src.ref, 0, (__bridge CFDictionaryRef)opts));
        if (!img.ref) throw std::runtime_error("image: cannot decode " + path);
        const size_t w = CGImageGetWidth(img.ref), h = CGImageGetHeight(img.ref);
        if (w == 0 || h == 0 || w > 65535 || h > 65535) throw std::runtime_error("image: unsupported size in " + path);
        Rgb8 out;
        if (!decode_raw(img.ref, out)) decode_drawn(img.ref, out);
        return out;
    }
}

bool write_png_rgba(const std::string& path, const uint8_t* rgba, int width, int height) {
    if (width <= 0 || height <= 0) return false;
    @autoreleasepool {
        const size_t w = size_t(width), h = size_t(height);
        CF<CFDataRef> data(CFDataCreate(nullptr, rgba, CFIndex(w * h * 4)));
        CF<CGDataProviderRef> prov(CGDataProviderCreateWithCFData(data.ref));
        CF<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        CF<CGImageRef> img(CGImageCreate(w, h, 8, 32, w * 4, srgb.ref,
                                         uint32_t(kCGImageAlphaLast) | uint32_t(kCGBitmapByteOrderDefault), prov.ref, nullptr,
                                         false, kCGRenderingIntentDefault));
        if (!img.ref) return false;
        NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
        CF<CGImageDestinationRef> dst(CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr));
        if (!dst.ref) return false;
        CGImageDestinationAddImage(dst.ref, img.ref, nullptr);
        return CGImageDestinationFinalize(dst.ref);
    }
}

}  // namespace image
}  // namespace nemo
