#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <cassert>

#ifdef _OPENMP
#include <omp.h>
#endif

// -------------------- vec2 / vec4 / ops --------------------
struct vec2
{
    float x, y;
    vec2(float x_ = 0.f, float y_ = 0.f) : x(x_), y(y_) {}
    vec2 yx() const { return vec2(y, x); }
};
struct vec4
{
    float x, y, z, w;
    vec4(float x_ = 0.f, float y_ = 0.f, float z_ = 0.f, float w_ = 0.f) : x(x_), y(y_), z(z_), w(w_) {}
    vec4(float s) : x(s), y(s), z(s), w(s) {}
    vec4(const vec2 &a, float b, float c) : x(a.x), y(a.y), z(b), w(c) {}
};

// Convenience constructors
inline vec4 vec4_from_vec2_and_scalar(const vec2 &a, float b, float c) { return vec4(a.x, a.y, b, c); }

// basic ops
inline vec2 operator+(const vec2 &a, const vec2 &b) { return vec2(a.x + b.x, a.y + b.y); }
inline vec2 operator-(const vec2 &a, const vec2 &b) { return vec2(a.x - b.x, a.y - b.y); }
inline vec2 operator*(const vec2 &a, const vec2 &b) { return vec2(a.x * b.x, a.y * b.y); }
inline vec2 operator*(const vec2 &a, float s) { return vec2(a.x * s, a.y * s); }
inline vec2 operator*(float s, const vec2 &a) { return a * s; }
inline vec2 operator/(const vec2 &a, float s) { return vec2(a.x / s, a.y / s); }
inline vec2 operator+(const vec2 &a, float s) { return vec2(a.x + s, a.y + s); }
inline vec2 &operator+=(vec2 &a, const vec2 &b)
{
    a = a + b;
    return a;
}

inline vec4 operator+(const vec4 &a, const vec4 &b) { return vec4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline vec4 operator+(const vec4 &a, float s) { return vec4(a.x + s, a.y + s, a.z + s, a.w + s); }
inline vec4 operator*(const vec4 &a, float s) { return vec4(a.x * s, a.y * s, a.z * s, a.w * s); }
inline vec4 operator*(float s, const vec4 &a) { return a * s; }
inline vec4 operator-(float s, const vec4 &a) { return vec4(s - a.x, s - a.y, s - a.z, s - a.w); }
inline vec4 operator/(const vec4 &a, const vec4 &b) { return vec4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
inline vec4 &operator+=(vec4 &a, const vec4 &b)
{
    a = a + b;
    return a;
}

// math helpers
inline float dot(const vec2 &a, const vec2 &b) { return a.x * b.x + a.y * b.y; }
inline vec2 abs2(const vec2 &a) { return vec2(fabsf(a.x), fabsf(a.y)); }
inline vec2 cos2(const vec2 &a) { return vec2(cosf(a.x), cosf(a.y)); }
inline vec2 sin2(const vec2 &a) { return vec2(sinf(a.x), sinf(a.y)); }
inline vec4 sin4(const vec4 &a) { return vec4(sinf(a.x), sinf(a.y), sinf(a.z), sinf(a.w)); }
inline vec4 exp4(const vec4 &a) { return vec4(expf(a.x), expf(a.y), expf(a.z), expf(a.w)); }
inline vec4 tanh4(const vec4 &a) { return vec4(tanhf(a.x), tanhf(a.y), tanhf(a.z), tanhf(a.w)); }

// clamp helper
inline float clamp01(float v)
{
    if (v < 0.f)
        return 0.f;
    if (v > 1.f)
        return 1.f;
    return v;
}

// convert vec4 -> RGB clamp
inline unsigned char to_byte(float v)
{
    float c = clamp01(v);
    int iv = (int)floorf(c * 255.0f + 0.5f);
    if (iv < 0)
        iv = 0;
    if (iv > 255)
        iv = 255;
    return (unsigned char)iv;
}

// -------------------- shader core (safe, readable) --------------------
vec4 shader_at_point(const vec2 &p_in, float time, int iterations)
{
    // keep input unchanged
    vec2 p = p_in;

    // l acts as per-pixel parameter derived from radius
    float radial = dot(p, p); // r^2
    float base = 4.0f - 4.0f * fabsf(0.7f - radial);
    vec2 l = vec2(base, base);

    // initial v
    vec2 v = p * l; // elementwise

    // i is a small seed vector (use zero - deterministic)
    vec2 I = vec2(0.0f, 0.0f);

    vec4 o = vec4(0.0f, 0.0f, 0.0f, 0.0f);

    // accumulate over iterations (1..iterations)
    for (int j = 1; j <= iterations; ++j)
    {
        float fj = (float)j;

        // angle-like vector
        vec2 angle = v.yx() * fj + I + time;

        // cos(angle) -> vec2
        vec2 c = cos2(angle);

        // update v (divide by fj to reduce influence progressively)
        v += c / fj + vec2(0.7f, 0.7f);

        // compute contribution:
        // sin(v.xyyx()) + 1  -> vec4
        vec4 s = sin4(vec4(v.x, v.y, v.y, v.x));
        s = s + 1.0f; // shift to [0,2]

        float diff = fabsf(v.x - v.y);

        o += s * diff; // broadcast diff across channels via multiplication
    }

    // prevent division-by-zero by ensuring minimum
    const float eps = 1e-6f;
    vec4 o_safe = vec4((fabsf(o.x) < eps) ? eps : o.x,
                       (fabsf(o.y) < eps) ? eps : o.y,
                       (fabsf(o.z) < eps) ? eps : o.z,
                       (fabsf(o.w) < eps) ? eps : o.w);

    // final tone mapping: emulate original formula safely
    vec4 modifier = vec4(l.x - 4.0f - p.y * -1.0f,
                         l.x - 4.0f - p.y * 1.0f,
                         l.x - 4.0f - p.y * 2.0f,
                         l.x - 4.0f - p.y * 0.0f);

    vec4 e = exp4(modifier);
    vec4 mapped = tanh4(5.0f * (e / o_safe));

    // clamp to [0,1] before returning
    mapped.x = clamp01(mapped.x);
    mapped.y = clamp01(mapped.y);
    mapped.z = clamp01(mapped.z);
    mapped.w = clamp01(mapped.w);
    return mapped;
}

// -------------------- main: rendering + SSAA --------------------
int main()
{
    const int FRAMES = 240;
    const int W = 1920;   // 16 * 120
    const int H = 1080;   // 9 * 120
    const int SSAA_N = 2; // 2x2 supersampling -> 4 samples per pixel
    const int ITER = 12;  // iterations in shader core
    const float TWO_PI = 2.0f * 3.14159265358979323846f;

    char buf[256];

    // Pre-allocate one row buffer to reduce allocations
    std::vector<unsigned char> rowbuf(W * 3);

    for (int frame = 0; frame < FRAMES; ++frame)
    {
        // filename like output-000.ppm
        std::snprintf(buf, sizeof(buf), "output-%03d.ppm", frame);
        const char *output_path = buf;

        FILE *f = std::fopen(output_path, "wb");
        if (!f)
        {
            std::perror("fopen");
            return 1;
        }

        int w = W, h = H;
        std::fprintf(f, "P6\n%d %d\n255\n", w, h);

        // time parameter (frames -> 0..2PI)
        float t = ((float)frame / (float)FRAMES) * TWO_PI;

// Render scanlines
// We parallelize over y if OpenMP enabled
#pragma omp parallel for schedule(dynamic) private(rowbuf) if (false) // dummy to keep syntax highlighting friendly
        for (int y = 0; y < h; ++y)
        {
            // Build row into a local buffer
            std::vector<unsigned char> local_row;
            local_row.resize(w * 3);

            for (int x = 0; x < w; ++x)
            {
                // accumulate color with SSAA_N x SSAA_N sampling
                vec4 accum(0.0f, 0.0f, 0.0f, 0.0f);
                for (int sy = 0; sy < SSAA_N; ++sy)
                {
                    for (int sx = 0; sx < SSAA_N; ++sx)
                    {
                        // sample position (centered subpixel)
                        float subx = x + ((sx + 0.5f) / (float)SSAA_N);
                        float suby = y + ((sy + 0.5f) / (float)SSAA_N);

                        // map to fragCoord style and normalize like original:
                        // vec2 r = {(float)w, (float)h};
                        // p = (FC * 2. - r) / r.y
                        vec2 r((float)w, (float)h);
                        vec2 FC(subx, suby);
                        vec2 p = (FC * 2.0f - r) / r.y;

                        // Shader compute
                        vec4 col = shader_at_point(p, t, ITER);
                        accum += col;
                    }
                }
                // average samples
                float invSamples = 1.0f / (float)(SSAA_N * SSAA_N);
                accum = accum * invSamples;

                // write into local_row
                size_t idx = (size_t)x * 3;
                local_row[idx + 0] = to_byte(accum.x);
                local_row[idx + 1] = to_byte(accum.y);
                local_row[idx + 2] = to_byte(accum.z);
            }

            // write the row to file (not thread-safe). If parallel, collect and write after.
            // For simplicity (and because typical builds are single-threaded here), write directly.
            std::fwrite(local_row.data(), 1, local_row.size(), f);
        }

        std::fclose(f);
        std::printf("Generated %s (%3d/%3d)\n", output_path, frame + 1, FRAMES);
    }
    return 0;
}