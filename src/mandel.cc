#include <config.h>

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <SDL.h>

// With this macro defined... 
#define GLOBAL
// ...common.h defines (instead of just declaring) the global variables.
#include "common.h"

// Auto-generated from ac-macros/revision_utils.m4 (autoconf)
#include "version.h"

// XaoS algorithm implemenation
#include "xaos.h"

// Perturbation-based deep zoom
#include "perturbation.h"

// SSE algorithm implemenation
#include "sse.h"

// For getopt (command-line argument processing)
#include <unistd.h>

static bool parseLongStrict(const char *str, long *out)
{
    if (!str || *str == '\0')
        return false;
    char *end = NULL;
    errno = 0;
    long val = strtol(str, &end, 10);
    if (errno == ERANGE || end == str || *end != '\0')
        return false;
    *out = val;
    return true;
}

static bool parseDoubleStrict(const char *str, double *out)
{
    if (!str || *str == '\0')
        return false;
    char *end = NULL;
    errno = 0;
    double val = strtod(str, &end);
    if (errno == ERANGE || end == str || *end != '\0' || !isfinite(val))
        return false;
    *out = val;
    return true;
}

void usage(char *argv[])
{
    printf("Usage: %s [-a|-m] [-h] [-b] [-D] "
#ifdef __x86_64__
           "[-v|-s|-d] "
#endif
           "[-i iter] [-p pct] [-f rate] [WIDTH HEIGHT]\n", argv[0]);
    puts("Where:");
    puts("\t-h\tShow this help message");
    puts("\t-m\tRun in mouse-driven mode");
    puts("\t-a\tRun in autopilot mode (default)");
    puts("\t-b\tRun in benchmark mode (implies autopilot)");
    puts("\t-D\tDeep-zoom autopilot (perturbation; zooms past the double-precision limit)");
#ifdef __x86_64__
    puts("\t-v\tForce use of AVX");
    puts("\t-s\tForce use of SSE");
    puts("\t-d\tForce use of non-AVX, non-SSE code");
#endif
    puts("\t-i iter\tThe maximum number of iterations of the Mandelbrot loop (default: 2048)");
    puts("\t-p pct\tThe percentage of pixels computed per frame (default: 0.75)");
    puts("\t      \t(the rest are copied from the previous frame)");
    puts("\t-f fps\tEnforce upper bound of frames per second (default: 60)");
    puts("\t      \t(use 0 to run at full possible speed)\n");
    puts("If WIDTH and HEIGHT are not provided, they default to: 1024 768");
    exit(1);
}

int main(int argc, char *argv[])
{
    int opt, fps = 60;
    bool autoPilot = true, benchmark = false, deepZoom = false;
#ifdef __x86_64__
    bool forceAVX = false, forceSSE = false, forceDefault = false;
#endif
    double percent = 0.75;
    bool percentSet = false;

    iterations = 2048;

#ifdef __x86_64__
    const char *optstr = "hmabvsdDi:p:f:";
#else
    const char *optstr = "hmabDi:p:f:";
#endif
    while ((opt = getopt(argc, argv, optstr)) != -1) {
        switch (opt) {
            case 'h':
                usage(argv);
                break;
            case 'm':
                autoPilot = false;
                break;
            case 'D':
                deepZoom = true;
                break;
            case 'a':
                autoPilot = true;
                break;
            case 'b':
                autoPilot = true;
                benchmark = true;
                break;
#ifdef __x86_64__
            case 'v':
                forceAVX = true;
                break;
            case 's':
                forceSSE = true;
                break;
            case 'd':
                forceDefault = true;
                break;
#endif
            case 'i': {
                long val = 0;
                if (!parseLongStrict(optarg, &val) || val < 1 || val > INT_MAX - 1)
                    panic("[x] Invalid number of iterations: '%s' (1 <= iter <= %d)\n",
                          optarg, INT_MAX - 1);
                iterations = (int)val;
                break;
            }
            case 'f': {
                long val = 0;
                if (!parseLongStrict(optarg, &val) || val < 0 || val > INT_MAX)
                    panic("[x] Invalid frame rate: '%s' (0 <= fps <= %d)\n",
                          optarg, INT_MAX);
                fps = (int)val;
                break;
            }
            case 'p':
                if (!parseDoubleStrict(optarg, &percent) ||
                    !(percent >= 0.05 && percent <= 100.0))
                    panic("[x] Invalid percentage: '%s' (0.05 <= percent <= 100.0)\n", optarg);
                percentSet = true;
                break;
            default: /* '?' */
                usage(argv);
        }
    }
    if (optind == argc) {
        MAXX = 1024;
        MAXY = 768;
    } else if (optind == argc-1) {
        puts("[x] You didn't pass the MAXY argument!\n");
        usage(argv);
    } else if (optind == argc-2) {
        long w = 0, h = 0;
        if (!parseLongStrict(argv[optind], &w) || !parseLongStrict(argv[optind+1], &h)) {
            panic(
                "[x] Failed to parse integer values for "
                "WIDTH(%s) and HEIGHT(%s)\n", argv[optind], argv[optind+1]);
        }
        if (w < 16 || h < 16 || w > INT_MAX || h > INT_MAX ||
            w > (long)(INT_MAX / 4) / h) {
            panic(
                "[x] Invalid dimensions WIDTH(%s) and HEIGHT(%s) "
                "(must be >= 16 and fit within texture limits)\n",
                argv[optind], argv[optind+1]);
        }
        MAXX = 16 * (w / 16);
        MAXY = 16 * (h / 16);
    } else {
        puts("[x] Too many parameters... Only MAXX and MAXY expected.\n\n");
        usage(argv);
    }
    if (!fps || benchmark)
        // run with no brakes!
        minimum_ms_per_frame = 0;
    else {
        // enforce upper boundary of frame rate
        minimum_ms_per_frame = 1000/fps;
        if (minimum_ms_per_frame < 10) {
            minimum_ms_per_frame = 10; // SDL_Delay granularity
            fps = 100;
        }
    }

    printf("\n[-] Mandelbrot Zoomer by Thanassis, version: %s\n", version);
        puts("[-] NOTE: you can launch with option '-h' to see available options.");
    if (!autoPilot)
        puts("[-] e.g. you can use '-a' to enable autopilot.");
    else
        puts("[-] e.g. you can use '-m' to pilot with your mouse.");
    printf("[-]\n[-] Autopilot:  %s\n", autoPilot ? "On" : "Off");
    printf("[-] Benchmark:  %s\n", benchmark ? "On" : "Off");
    printf("[-] Dimensions: %ld x %ld\n", MAXX, MAXY);
    if (!minimum_ms_per_frame)
        puts("[-] FPS Limit:  unlimited");
    else
        printf("[-] FPS Limit:  %d frames/sec\n", fps);
#ifdef __x86_64__
    if (forceAVX)
        CoreLoopDouble = CoreLoopDoubleAVX;
    else if (forceSSE)
        CoreLoopDouble = CoreLoopDoubleSSE;
    else if (forceDefault)
        CoreLoopDouble = CoreLoopDoubleDefault;
    else
        CoreLoopDouble =
            // CoreLoopDoubleAVX uses FMA3 instructions, so it needs both
            // AVX and FMA (Sandy/Ivy Bridge have AVX but no FMA3).
            (__builtin_cpu_supports("avx") && __builtin_cpu_supports("fma")) ?  CoreLoopDoubleAVX
            : __builtin_cpu_supports("sse2") ?  CoreLoopDoubleSSE
            : CoreLoopDoubleDefault;
    // The single-precision fast path exists only for AVX (it also uses FMA3).
    // Enabled whenever the double core loop is the AVX one.
    CoreLoopFloat =
        (CoreLoopDouble == CoreLoopDoubleAVX) ? CoreLoopFloatAVX : NULL;
    printf("[-] Mode:       %s\n",
        CoreLoopDouble == CoreLoopDoubleAVX ? "AVX"
        : CoreLoopDouble == CoreLoopDoubleSSE ? "SSE"
        : "non-AVX/non-SSE");
    printf("[-] Iterations: %d\n", iterations);
#else
    CoreLoopDouble = CoreLoopDoubleDefault;
    CoreLoopFloat = NULL;
    printf("[-] Mode: %s\n", "non-AVX/non-SSE");
#endif

    const char *windowTitle;
    if (autoPilot)
        windowTitle = "ESC to quit...";
    else
        windowTitle = "Left click/hold zooms-in, right zooms-out, ESC quits.";
    init256colorsMode(windowTitle);

    double fps_reported;
    if (deepZoom) {
        srand(time(NULL));
        // The deep renderer's partial redraw makes contours look dotted, and
        // measurements show reuse buys almost nothing here (the per-frame fixed
        // cost dominates). So default to a full redraw every frame - crisp, no
        // dots - unless the user explicitly asks for a lower percentage.
        double deepPercent = percentSet ? percent : 100.0;
        if (!autoPilot)
            // -D -m : interactive deep zoom (idle frames are full quality)
            fps_reported = deepMousedriven(deepPercent);
        else
            fps_reported = deepAutopilot(deepPercent, benchmark);
    } else if (autoPilot) {
        srand(time(NULL));
        fps_reported = autopilot(percent, benchmark);
    } else
        fps_reported = mousedriven(percent);
    SDL_Quit();
    printf("[-] Frames/sec: %5.2f\n\n", fps_reported);
    fflush(stdout);
    return 0;
}
