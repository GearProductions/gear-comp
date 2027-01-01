/*
 * gear_raw.h - C ABI of gear_raw.dll (camera RAW decoding, LGPL-2.1-or-later).
 *
 * ABI version 1. Any incompatible change to GearRawImage or to the functions below bumps
 * GEAR_RAW_ABI_VERSION; callers must check gear_raw_abi_version() before anything else and
 * GearRawImage.struct_size after a decode.
 *
 * Ownership: every pointer inside a GearRawImage is owned by the library until gear_raw_free().
 * Threading: gear_raw_decode() may be called from several threads at once; the error text is
 * per thread.
 */
#ifndef GEAR_RAW_H
#define GEAR_RAW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GEAR_RAW_ABI_VERSION 1u
#define GEAR_RAW_STR_LEN 64

/* GearRawImage.layout */
#define GEAR_RAW_LAYOUT_CFA        0u /* mosaic as decoded: full sensor, 1 sample per photosite, not normalised */
#define GEAR_RAW_LAYOUT_LINEAR_RGB 1u /* camera RGB, 3 interleaved f32, normalised 0..1, demosaiced */

/* GearRawImage.sample_type */
#define GEAR_RAW_SAMPLE_U16 0u
#define GEAR_RAW_SAMPLE_F32 1u

/* Return codes */
#define GEAR_RAW_OK              0
#define GEAR_RAW_ERR_ARGUMENT    1 /* null pointer, invalid UTF-8 path */
#define GEAR_RAW_ERR_DECODE      2 /* unreadable / unknown file */
#define GEAR_RAW_ERR_UNSUPPORTED 3 /* sensor layout not handled ("unsupported sensor") */
#define GEAR_RAW_ERR_PANIC       4 /* internal decoder failure (caught) */

/*
 * Layouts:
 *  - 2x2 CFA (Bayer and 4-colour 2x2): GEAR_RAW_LAYOUT_CFA, u16 (or f32 for float DNGs),
 *    width x height = raw_width x raw_height, uncropped. Normalise with
 *    (v - black(x, y, c)) / (white_level[c] - black(x, y, c)); crop with crop_area or
 *    active_area (or the caller's own crop table).
 *  - Linear DNG (raw_cpp == 3): GEAR_RAW_LAYOUT_LINEAR_RGB, black/white levels applied,
 *    full raw size, buffer_x = buffer_y = 0.
 *  - X-Trans (6x6 CFA): GEAR_RAW_LAYOUT_LINEAR_RGB, black/white levels applied, Markesteijn
 *    1-pass demosaic over crop_area (else active_area, else full sensor); the buffer starts at
 *    (buffer_x, buffer_y) in sensor coordinates.
 *  - Anything else: GEAR_RAW_ERR_UNSUPPORTED.
 */
typedef struct GearRawImage {
    uint32_t struct_size;        /* sizeof(GearRawImage) in the library */
    uint32_t layout;             /* GEAR_RAW_LAYOUT_* */
    uint32_t sample_type;        /* GEAR_RAW_SAMPLE_*: element type of pixels */
    uint32_t cpp;                /* components per pixel in pixels (1 or 3) */
    uint32_t width;              /* pixel buffer size */
    uint32_t height;
    uint32_t buffer_x;           /* buffer origin in sensor coordinates */
    uint32_t buffer_y;
    uint32_t raw_width;          /* full sensor size as decoded */
    uint32_t raw_height;
    uint32_t raw_cpp;            /* 1 = CFA, 3 = linear DNG */
    uint32_t bits_per_sample;
    uint32_t cfa_width;          /* CFA pattern, origin at sensor (0,0); 0x0 when none */
    uint32_t cfa_height;
    uint8_t  cfa_colors[36];     /* row-major; 0 = R, 1 = G, 2 = B, other = extra colour */
    uint32_t white_count;        /* valid entries in white_level */
    float    white_level[4];     /* per channel; 1.0 for the linear layout */
    uint32_t black_width;        /* black table: black_height rows x black_width columns */
    uint32_t black_height;       /*   x black_cpp values, repeating over the sensor */
    uint32_t black_cpp;
    uint32_t black_count;        /* number of floats at black_levels */
    const float *black_levels;   /* index ((y % h) * w + (x % w)) * cpp + c; zeros for linear */
    int32_t  crop_area[4];       /* recommended crop x, y, w, h (sensor coords); -1 when absent */
    int32_t  active_area[4];     /* active area x, y, w, h; -1 when absent */
    int32_t  fuji_rotation_width;/* Fuji rotated sensors; -1 when absent */
    float    wb_coeffs[4];       /* as shot, R G B E; may be NaN */
    uint32_t has_color_matrix;   /* 1 = xyz_to_cam from the file, 0 = identity fallback */
    uint32_t color_matrix_illuminant; /* EXIF code (21 = D65; else lowest code present), 0 = none */
    float    xyz_to_cam[9];      /* XYZ -> camera RGB, row-major 3x3 */
    char     make[GEAR_RAW_STR_LEN];        /* UTF-8, NUL-terminated */
    char     model[GEAR_RAW_STR_LEN];
    char     clean_make[GEAR_RAW_STR_LEN];
    char     clean_model[GEAR_RAW_STR_LEN];
    uint32_t orientation;        /* EXIF orientation 1..8, 1 when absent */
    uint32_t iso;                /* 0 when absent */
    uint32_t exposure_num;       /* exposure time (s) = num / den; 0/0 when absent */
    uint32_t exposure_den;
    uint32_t fnumber_num;        /* f-number = num / den; 0/0 when absent */
    uint32_t fnumber_den;
    const void *pixels;          /* pixel_count elements of sample_type */
    size_t   pixel_count;        /* width * height * cpp */
    void    *owner;              /* private */
} GearRawImage;

/* ABI version implemented by the library (GEAR_RAW_ABI_VERSION). */
uint32_t gear_raw_abi_version(void);

/* Decodes the file at path_utf8 (path_len bytes, no NUL required) into *out.
 * Returns GEAR_RAW_OK, or an error code with *out zeroed (except struct_size). */
int32_t gear_raw_decode(const uint8_t *path_utf8, size_t path_len, GearRawImage *out);

/* Like gear_raw_decode(), but a 6x6 CFA (X-Trans) is returned as GEAR_RAW_LAYOUT_CFA (the mosaic as
 * decoded, with its levels and cfa_colors), for the caller to demosaic. Other files: as gear_raw_decode().
 * Added without an ABI change: a caller must accept that an older library does not export it. */
int32_t gear_raw_decode_mosaic(const uint8_t *path_utf8, size_t path_len, GearRawImage *out);

/* Releases the buffers of *img and zeroes it; no-op on NULL or a zeroed struct. */
void gear_raw_free(GearRawImage *img);

/* Copies the calling thread's last error into buf (NUL-terminated, truncated to len - 1 bytes).
 * Returns the full message length in bytes, without NUL. buf may be NULL to query the length. */
size_t gear_raw_last_error(char *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* GEAR_RAW_H */
