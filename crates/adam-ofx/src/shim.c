/* The host's C variadic functions of the OpenFX suites (parameter values, messages).
 *
 * Stable Rust cannot define a C variadic function: these read the variadic arguments the
 * plug-in passes (pointers to fill for the getters, values for the setters, a printf format's
 * arguments for the messages) and call the Rust functions given to adam_ofx_shim_init, with
 * plain arrays. Written from the public OpenFX specification (ofxParam.h, ofxMessage.h,
 * BSD-3-Clause). */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

typedef int OfxStatus;
typedef void *Handle;

/* kOfxStatErrUnsupported, kOfxStatErrMemory, kOfxStatFailed */
#define STAT_FAILED 1
#define STAT_ERR_UNSUPPORTED 5
#define STAT_ERR_MEMORY 8

/* What a parameter's values are, by its type: kind 1 doubles, 2 ints, 3 a string; count the
 * number of values (1 to 4). */
typedef OfxStatus (*shape_fn)(Handle param, int *kind, int *count);
/* mode: 0 the current value, 1 at time t1, 2 the derivative at t1, 3 the integral from t1 to
 * t2. out: the plug-in's pointers (double *, int * or const char **), count of them. */
typedef OfxStatus (*get_fn)(Handle param, int mode, double t1, double t2, void **out, int count);
/* at_time 0: the current value, 1: a key at t. Values in d (doubles), i (ints) or s (string). */
typedef OfxStatus (*set_fn)(Handle param, int at_time, double t, const double *d, const int *i, const char *s, int count);
/* persistent 0: message, 1: setPersistentMessage. text: the format with its arguments. */
typedef OfxStatus (*message_fn)(void *handle, int persistent, const char *type, const char *id, const char *text);

static shape_fn g_shape;
static get_fn g_get;
static set_fn g_set;
static message_fn g_message;

void adam_ofx_shim_init(shape_fn shape, get_fn get, set_fn set, message_fn message)
{
    g_shape = shape;
    g_get = get;
    g_set = set;
    g_message = message;
}

static OfxStatus get_va(Handle param, int mode, double t1, double t2, va_list ap)
{
    int kind = 0, count = 0, k;
    void *out[4] = {0, 0, 0, 0};
    OfxStatus s;
    if (!g_shape || !g_get)
        return STAT_ERR_UNSUPPORTED;
    s = g_shape(param, &kind, &count);
    if (s != 0)
        return s;
    if (count < 0 || count > 4)
        return STAT_ERR_UNSUPPORTED;
    /* the derivative and the integral are defined for doubles only */
    if (mode >= 2 && kind != 1)
        return STAT_ERR_UNSUPPORTED;
    for (k = 0; k < count; k++)
        out[k] = va_arg(ap, void *);
    return g_get(param, mode, t1, t2, out, count);
}

static OfxStatus set_va(Handle param, int at_time, double t, va_list ap)
{
    int kind = 0, count = 0, k;
    double d[4] = {0, 0, 0, 0};
    int i[4] = {0, 0, 0, 0};
    const char *str = 0;
    OfxStatus s;
    if (!g_shape || !g_set)
        return STAT_ERR_UNSUPPORTED;
    s = g_shape(param, &kind, &count);
    if (s != 0)
        return s;
    if (count < 0 || count > 4)
        return STAT_ERR_UNSUPPORTED;
    for (k = 0; k < count; k++) {
        if (kind == 1)
            d[k] = va_arg(ap, double);
        else if (kind == 2)
            i[k] = va_arg(ap, int);
        else if (kind == 3)
            str = va_arg(ap, const char *);
    }
    return g_set(param, at_time, t, d, i, str, count);
}

OfxStatus adam_ofx_shim_param_get_value(Handle param, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, param);
    s = get_va(param, 0, 0.0, 0.0, ap);
    va_end(ap);
    return s;
}

OfxStatus adam_ofx_shim_param_get_value_at_time(Handle param, double time, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, time);
    s = get_va(param, 1, time, 0.0, ap);
    va_end(ap);
    return s;
}

OfxStatus adam_ofx_shim_param_get_derivative(Handle param, double time, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, time);
    s = get_va(param, 2, time, 0.0, ap);
    va_end(ap);
    return s;
}

OfxStatus adam_ofx_shim_param_get_integral(Handle param, double time1, double time2, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, time2);
    s = get_va(param, 3, time1, time2, ap);
    va_end(ap);
    return s;
}

OfxStatus adam_ofx_shim_param_set_value(Handle param, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, param);
    s = set_va(param, 0, 0.0, ap);
    va_end(ap);
    return s;
}

OfxStatus adam_ofx_shim_param_set_value_at_time(Handle param, double time, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, time);
    s = set_va(param, 1, time, ap);
    va_end(ap);
    return s;
}

static OfxStatus message_va(void *handle, int persistent, const char *type, const char *id, const char *format, va_list ap)
{
    char small[512];
    char *text = small;
    int n;
    OfxStatus s;
    va_list again;
    if (!g_message)
        return STAT_FAILED;
    if (!format)
        return g_message(handle, persistent, type, id, "");
    va_copy(again, ap);
    n = vsnprintf(small, sizeof small, format, ap);
    if (n < 0) {
        va_end(again);
        return g_message(handle, persistent, type, id, format);
    }
    if ((size_t)n >= sizeof small) {
        text = (char *)malloc((size_t)n + 1);
        if (!text) {
            va_end(again);
            return STAT_ERR_MEMORY;
        }
        vsnprintf(text, (size_t)n + 1, format, again);
    }
    va_end(again);
    s = g_message(handle, persistent, type, id, text);
    if (text != small)
        free(text);
    return s;
}

OfxStatus adam_ofx_shim_message(void *handle, const char *type, const char *id, const char *format, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, format);
    s = message_va(handle, 0, type, id, format, ap);
    va_end(ap);
    return s;
}

OfxStatus adam_ofx_shim_set_persistent_message(void *handle, const char *type, const char *id, const char *format, ...)
{
    OfxStatus s;
    va_list ap;
    va_start(ap, format);
    s = message_va(handle, 1, type, id, format, ap);
    va_end(ap);
    return s;
}
