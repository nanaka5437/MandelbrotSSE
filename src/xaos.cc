#include <math.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <algorithm>
#include <vector>

#include "common.h"
#include "xaos.h"
#include "sse.h"
#include "perturbation.h"

// Beyond this, things get shaky...
#define ZOOM_LIMIT 1e295*MAXX*DBL_MIN

// Single precision (~7 significant digits) is good enough while the
// per-pixel step on the complex plane stays above this; below it we switch
// to the double-precision core loop. Conservative, with plenty of margin
// over the float resolution (~1e-7) near coordinates of magnitude ~2.
#define FLOAT_STEP_LIMIT 1e-5

// Structure used to sort the coordinate distances from the previous frame.
// Keep reading further below to understand how this is used.
typedef struct tagPoint {
    double distance;
    int idx_original;
    int idx_best;
} Point;

// Sorting function for quicksort.
int compare_points(const void *p1, const void *p2)
{
    double d1 = ((const Point*)p1)->distance;
    double d2 = ((const Point*)p2)->distance;
    bool n1 = isnan(d1);
    bool n2 = isnan(d2);
    if (n1 || n2)
        return (n1 && n2) ? 0 : (n1 ? -1 : 1);
    return
        (d2 < d1) ? -1 :
        (d2 > d1) ?  1 :
        0;
}

#if defined(__x86_64__) && !defined(__WIN64__)
#define AUTO_DISPATCH __attribute__((target_clones("default","sse","avx")))
#else
#define AUTO_DISPATCH
#endif

AUTO_DISPATCH
void mandel(
    double xld, double yld, double xru, double yru,
    double percentageOfPixelsToRedraw)
{
    if (MAXX <= 0 || MAXY <= 0)
        return;
    const size_t W = (size_t)MAXX;
    const size_t H = (size_t)MAXY;
    if (W > SIZE_MAX / H)
        panic("Image dimensions overflow buffer size\n");

    // Helper counters
    long i, j;

    // The steps we move per each iteration of the loop (at x and y directions)
    // as well as the current X and Y coordinate on the complex plane.
    double xstep, ystep, xcur, ycur;

    // The buffer index we draw in; 0 -> 1 -> 0 -> 1 ...
    static int bufIdx = 0;
    static long allocW = 0, allocH = 0;

    static std::vector<double> xcoords[2];
    static std::vector<double> ycoords[2];
    static std::vector<int> xlookup;
    static std::vector<int> ylookup;
    static std::vector<Uint8> bufferMem[2];
    static std::vector<Point> points;

    bool bFirstFrameEver = (allocW != MAXX || allocH != MAXY);

    if (bFirstFrameEver) {
        const size_t maxDim = std::max(W, H);
        for (int b = 0; b < 2; b++) {
            xcoords[b].assign(W, 0.0);
            ycoords[b].assign(H, 0.0);
            bufferMem[b].assign(W * H, 0);
        }
        xlookup.resize(W);
        ylookup.resize(H);
        points.resize(maxDim);
        allocW = MAXX;
        allocH = MAXY;
    }

    // Move to the next buffer
    bufIdx ^= 1;

    // Steps from each pixel to the next
    xstep = (xru - xld) / MAXX;
    ystep = (yru - yld) / MAXY;

    xcur = xld;
    for (i = 0; i < MAXX; i++) {
        int idx_best = -1;
        double diff = DBL_MAX;
        xcoords[bufIdx][i] = xcur;
        for (j = i - 30; j < i + 30; j++) {
            if (j < 0 || j >= MAXX) continue;
            double ndiff = fabs(xcur - xcoords[bufIdx^1][j]);
            if (ndiff < diff) {
                diff = ndiff;
                idx_best = (int)j;
            }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = (int)i;
        xcur += xstep;
    }
    qsort(points.data(), W, sizeof(Point), compare_points);
    for (i = 0; i < MAXX; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (bFirstFrameEver || idx_best < 0 || !isfinite(points[i].distance) ||
            (i < MAXX * percentageOfPixelsToRedraw / 100.0))
            xlookup[orig_idx] = -1;
        else {
            xlookup[orig_idx] = idx_best;
            xcoords[bufIdx][orig_idx] = xcoords[bufIdx^1][idx_best];
        }
    }

    ycur = yru;
    for (i = 0; i < MAXY; i++) {
        int idx_best = -1;
        double diff = DBL_MAX;
        ycoords[bufIdx][i] = ycur;
        for (j = i - 30; j < i + 30; j++) {
            if (j < 0 || j >= MAXY) continue;
            double ndiff = fabs(ycur - ycoords[bufIdx^1][j]);
            if (ndiff < diff) {
                diff = ndiff;
                idx_best = (int)j;
            }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = (int)i;
        ycur -= ystep;
    }
    qsort(points.data(), H, sizeof(Point), compare_points);
    for (i = 0; i < MAXY; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (bFirstFrameEver || idx_best < 0 || !isfinite(points[i].distance) ||
            (i < MAXY * percentageOfPixelsToRedraw / 100.0))
            ylookup[orig_idx] = -1;
        else {
            ylookup[orig_idx] = idx_best;
            ycoords[bufIdx][orig_idx] = ycoords[bufIdx^1][idx_best];
        }
    }

    bool useFloat = CoreLoopFloat && (MAXX % 8 == 0) &&
                    (xstep > FLOAT_STEP_LIMIT);
    const long maxx4 = MAXX & ~3L;

#pragma omp parallel for private(xcur, j) schedule(dynamic,1)
    for (long row = 0; row < MAXY; row++) {
        double rowY = yru - row * ystep;
        unsigned char *p = &bufferMem[bufIdx][(size_t)row * W];
        int yclose = ylookup[row];
        const size_t yOff = (yclose != -1) ? (size_t)yclose * W : 0;
        xcur = xld;
        if (useFloat) {
            for (j = 0; j < MAXX; j += 8) {
                bool reuse = (yclose != -1);
                for (int t = 0; t < 8 && reuse; t++)
                    if (xlookup[j + t] == -1) reuse = false;
                if (reuse) {
                    for (int t = 0; t < 8; t++)
                        *p++ = bufferMem[bufIdx^1][yOff + (size_t)xlookup[j + t]];
                } else {
                    CoreLoopFloat(xcur, rowY, xstep, &p);
                }
                xcur += 8 * xstep;
            }
        } else {
            for (j = 0; j < maxx4; j += 4) {
                int xclose  = xlookup[j];
                int xclose2 = xlookup[j + 1];
                int xclose3 = xlookup[j + 2];
                int xclose4 = xlookup[j + 3];
                if (xclose  != -1 && xclose2 != -1 &&
                    xclose3 != -1 && xclose4 != -1 && yclose != -1)
                {
                    *p++ = bufferMem[bufIdx^1][yOff + (size_t)xclose];
                    *p++ = bufferMem[bufIdx^1][yOff + (size_t)xclose2];
                    *p++ = bufferMem[bufIdx^1][yOff + (size_t)xclose3];
                    *p++ = bufferMem[bufIdx^1][yOff + (size_t)xclose4];
                } else {
                    CoreLoopDouble(xcur, rowY, xstep, &p);
                }
                xcur += 4 * xstep;
            }
            if (maxx4 < MAXX) {
                unsigned char tail[4];
                unsigned char *tp = tail;
                CoreLoopDouble(xcur, rowY, xstep, &tp);
                for (long k = 0; k < MAXX - maxx4; k++) {
                    int xc = xlookup[maxx4 + k];
                    if (xc != -1 && yclose != -1)
                        *p++ = bufferMem[bufIdx^1][yOff + (size_t)xc];
                    else
                        *p++ = tail[k];
                }
            }
        }
    }
    presentIndexBuffer(bufferMem[bufIdx].data());
}

AUTO_DISPATCH
double autopilot(double percent, bool benchmark)
{
    static double interesting_points[][2] = {
        {-0.72996052273553402312, -0.24047620199671820851},
        {-0.73162093699311890000, -0.25655927868100719680},
        {-1.03178026025649338671, -0.36035584735925418887},
        {-0.73174633145360257203,  0.21761907852168510535},
        {-1.25616009010536688884,  0.39944527454476780326},
        {-0.03804043691413014350, -0.98541408335385771711}
    };
    const int total_interesting_points =
        sizeof(interesting_points) / sizeof(interesting_points[0]);
    int start_idx =
        benchmark ? 0 : (rand() % total_interesting_points);

    int frames = 0;
    unsigned long ticks = 0;
    while(1) {
        // Where shall we zoom this time?
        int rand_idx = start_idx % total_interesting_points;
        double targetx = interesting_points[rand_idx][0];
        double targety = interesting_points[rand_idx][1];
        start_idx++;

        // Re-initialize the window location...
        double xld = -2.2, yld=-1.1, xru=-2+(MAXX/MAXY)*3., yru=1.1;

        // Start by drawing everything...
        double percentage_of_pixels = 100.0;

        // Go!
        while(1) {
            unsigned st = SDL_GetTicks();
            mandel(xld, yld, xru, yru, percentage_of_pixels);
            unsigned en = SDL_GetTicks();
            ticks += en-st;

            // After the 1st frame, compute only 'percent' pixels
            // Copy the others from the previous frame
            percentage_of_pixels = percent;

            // Limit frame rate to 60 fps.
            if (en - st < minimum_ms_per_frame)
                SDL_Delay(minimum_ms_per_frame - en + st);

            int x,y;
            int result = kbhit(&x, &y);
            if (result == SDL_QUIT)
                return ((double)frames)*1000.0/ticks;
                
            // Did we zoom too much?
            double xrange = xru-xld;
            if (xrange < ZOOM_LIMIT)
                break;
            xld += (targetx - xld)/100.;
            xru += (targetx - xru)/100.;
            yld += (targety - yld)/100.;
            yru += (targety - yru)/100.;
            frames++;
        }
        if (benchmark)
            break;
    }
    printf("[-] Rendered  : %d frames\n", frames);
    return ((double)frames)*1000.0/ticks;
}

AUTO_DISPATCH
double mousedriven(double percent)
{
    int x,y;
    double xld = -2.2, yld=-1.1, xru=-2+(MAXX/MAXY)*3., yru=1.1;
    unsigned time_since_we_moved = SDL_GetTicks();
    bool drawn_full = false, moved = false;
    int frames = 0;
    unsigned long ticks = 0;

    while(1) {
        if (!moved && (SDL_GetTicks() - time_since_we_moved > 200)) {
            // if we haven't moved for more than 200ms
            // then draw an accurate frame (0% reuse from previous frame)
            if (!drawn_full) {
                // But only do this ONCE.
                drawn_full = true;
                unsigned st = SDL_GetTicks();
                mandel(xld, yld, xru, yru, 100.0);
                unsigned en = SDL_GetTicks();
                ticks += en-st;
                frames++;
                if (en - st < minimum_ms_per_frame)
                    SDL_Delay(minimum_ms_per_frame - en + st);
            } else
                SDL_Delay(minimum_ms_per_frame);
        } else if (moved) {
            // Otherwise, if we moved, draw a low-accuracy frame: reuse pixels
            // from previous frame, and only compute 'percent' new ones
            drawn_full = false;
            unsigned st = SDL_GetTicks();
            mandel(xld, yld, xru, yru, percent);
            unsigned en = SDL_GetTicks();
            ticks += en-st;
            frames++;
            // Limit frame rate to desired one (default: 60 fps)
            if (en - st < minimum_ms_per_frame)
                SDL_Delay(minimum_ms_per_frame - en + st);
            moved = false;
        }
        int result = kbhit(&x, &y);
        if (result == SDL_QUIT)
            break;
        else if (result == SDL_BUTTON_LEFT || result == SDL_BUTTON_RIGHT) {
            moved = true;
            time_since_we_moved = SDL_GetTicks();
            double ratiox = ((double)x)/window_width;
            double ratioy = ((double)y)/window_height;
            double xrange = xru-xld;
            double yrange = yru-yld;
            double direction = result==SDL_BUTTON_LEFT ? 1. : -1.;
            // Don't zoom beyond the level allowed by IEEE754
            if (result == SDL_BUTTON_LEFT && xrange < ZOOM_LIMIT)
                continue;
            xld += direction*0.01*ratiox*xrange;
            xru -= direction*0.01*(1.-ratiox)*xrange;
            yld += direction*0.01*(1.-ratioy)*yrange;
            yru -= direction*0.01*ratioy*yrange;
        } else if (result == SDL_WINDOWEVENT) {
            // force a redraw - e.g. the user just resized the window
            moved = true;
            time_since_we_moved = SDL_GetTicks();
            SDL_GetWindowSize(window, &window_width, &window_height);
        }
    }
    // Inform point reached, for potential autopilot target
    printf("[-] Rendered  : %d frames\n", frames);
    return ((double)frames)*1000.0/ticks;
}

// Deep-zoom renderer with XaoS-style temporal reuse, in the delta-c domain.
// Identical coordinate-matching to mandel(), except the "coordinates" are
// offsets from the frame center (so they stay representable in double no
// matter how deep we are), and pixels that must be recomputed go through the
// perturbation algorithm rather than CoreLoopDouble. The center is constant
// while zooming, so matching deltas across frames is equivalent to matching
// absolute coordinates. On a location change the deltas no longer match and
// every pixel is recomputed automatically (self-healing full redraw).
static void deepMandel(
    double cx, double cy, double width, double height,
    double percentageOfPixelsToRedraw)
{
    if (MAXX <= 0 || MAXY <= 0 || iterations <= 0 || iterations > INT_MAX - 1)
        return;
    const size_t W = (size_t)MAXX;
    const size_t H = (size_t)MAXY;
    if (W > SIZE_MAX / H)
        panic("Image dimensions overflow buffer size\n");

    long i, j;
    double xstep, ystep, xcur, ycur;

    static int bufIdx = 0;
    static long allocW = 0, allocH = 0;
    static int allocIter = 0;
    static std::vector<double> xcoords[2];
    static std::vector<double> ycoords[2];
    static std::vector<int> xlookup;
    static std::vector<int> ylookup;
    static std::vector<Uint8> bufferMem[2];
    static std::vector<Point> points;
    static std::vector<double> drefx, drefy;

    bool bFirstFrameEver = (allocW != MAXX || allocH != MAXY);
    if (bFirstFrameEver) {
        const size_t maxDim = std::max(W, H);
        for (int b = 0; b < 2; b++) {
            xcoords[b].assign(W, 0.0);
            ycoords[b].assign(H, 0.0);
            bufferMem[b].assign(W * H, 0);
        }
        xlookup.resize(W);
        ylookup.resize(H);
        points.resize(maxDim);
        allocW = MAXX;
        allocH = MAXY;
    }
    if (allocIter < iterations) {
        size_t refCap = (size_t)iterations + 1;
        drefx.resize(refCap);
        drefy.resize(refCap);
        allocIter = iterations;
    }

    bufIdx ^= 1;

    // Delta-c bounds: symmetric around the center (delta = 0).
    double xld = -0.5 * width, xru = 0.5 * width;
    double yld = -0.5 * height, yru = 0.5 * height;
    xstep = (xru - xld) / MAXX;
    ystep = (yru - yld) / MAXY;

    // --- X coordinate matching against the previous frame (see mandel()) ---
    xcur = xld;
    for (i = 0; i < MAXX; i++) {
        int idx_best = -1;
        double diff = DBL_MAX;
        xcoords[bufIdx][i] = xcur;
        for (j = i - 30; j < i + 30; j++) {
            if (j < 0 || j >= MAXX) continue;
            double ndiff = fabs(xcur - xcoords[bufIdx^1][j]);
            if (ndiff < diff) { diff = ndiff; idx_best = (int)j; }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = (int)i;
        xcur += xstep;
    }
    qsort(points.data(), W, sizeof(Point), compare_points);
    for (i = 0; i < MAXX; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (bFirstFrameEver || idx_best < 0 || !isfinite(points[i].distance) ||
            (i < MAXX * percentageOfPixelsToRedraw / 100.0))
            xlookup[orig_idx] = -1;
        else {
            xlookup[orig_idx] = idx_best;
            xcoords[bufIdx][orig_idx] = xcoords[bufIdx^1][idx_best];
        }
    }

    // --- Y coordinate matching ---
    ycur = yru;
    for (i = 0; i < MAXY; i++) {
        int idx_best = -1;
        double diff = DBL_MAX;
        ycoords[bufIdx][i] = ycur;
        for (j = i - 30; j < i + 30; j++) {
            if (j < 0 || j >= MAXY) continue;
            double ndiff = fabs(ycur - ycoords[bufIdx^1][j]);
            if (ndiff < diff) { diff = ndiff; idx_best = (int)j; }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = (int)i;
        ycur -= ystep;
    }
    qsort(points.data(), H, sizeof(Point), compare_points);
    for (i = 0; i < MAXY; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (bFirstFrameEver || idx_best < 0 || !isfinite(points[i].distance) ||
            (i < MAXY * percentageOfPixelsToRedraw / 100.0))
            ylookup[orig_idx] = -1;
        else {
            ylookup[orig_idx] = idx_best;
            ycoords[bufIdx][orig_idx] = ycoords[bufIdx^1][idx_best];
        }
    }

    // The reference orbit (shared by every recomputed pixel) - computed once.
    int reflen = perturbComputeReference(cx, cy, drefx.data(), drefy.data(), iterations);

    // --- Render: reuse from the previous frame where possible, else perturb ---
#pragma omp parallel for schedule(dynamic,1)
    for (long row = 0; row < MAXY; row++) {
        unsigned char *p = &bufferMem[bufIdx][(size_t)row * W];
        int yclose = ylookup[row];
        const size_t yOff = (yclose != -1) ? (size_t)yclose * W : 0;
        double dcy = ycoords[bufIdx][row];
        for (long col = 0; col < MAXX; col++) {
            int xclose = xlookup[col];
            if (xclose != -1 && yclose != -1)
                p[col] = bufferMem[bufIdx^1][yOff + (size_t)xclose];
            else
                p[col] = (unsigned char)perturbPixelDelta(
                    drefx.data(), drefy.data(), reflen,
                    xcoords[bufIdx][col], dcy, iterations);
        }
    }

    presentIndexBuffer(bufferMem[bufIdx].data());
}

// Deep-zoom autopilot. Unlike the normal autopilot (which stops at ZOOM_LIMIT,
// where double precision runs out), this keeps going far deeper. Each frame is
// rendered by deepMandel (perturbation + XaoS temporal reuse). The window is
// tracked as a center plus a (shrinking) width, never as xld/xru, so it never
// suffers the catastrophic cancellation that breaks the double path.
double deepAutopilot(double percent, bool benchmark)
{
    // Well-known points with rich, deep structure. Double precision is enough
    // to *name* the point; we then zoom into that exact point far past where
    // ordinary double rendering would turn to mush.
    static double deep_points[][2] = {
        {-0.7436438870371587,  0.13182590420531197},  // seahorse valley
        {-0.74364409961490197, 0.13182604688481990},  // nearby spiral
        {-0.10109636384562218, 0.95628651080914582},  // "scepter" valley
        { 0.42884026803526225, 0.23139131125325058},  // double-spiral
    };
    const int N = sizeof(deep_points)/sizeof(deep_points[0]);
    int idx = benchmark ? 0 : (rand() % N);

    const double aspect = (double)MAXY / MAXX;
    const double DEEP_LIMIT = 1e-22;   // far beyond the ~1e-13 double-precision wall

    int frames = 0;
    unsigned long ticks = 0;
    double width = 3.0;
    double cx = deep_points[idx][0], cy = deep_points[idx][1];

    while (1) {
        unsigned st = SDL_GetTicks();
        deepMandel(cx, cy, width, width*aspect, percent);
        unsigned en = SDL_GetTicks();
        ticks += en - st;
        frames++;

        if (en - st < minimum_ms_per_frame)
            SDL_Delay(minimum_ms_per_frame - en + st);

        int x, y;
        if (kbhit(&x, &y) == SDL_QUIT)
            break;

        width *= 0.97;                 // zoom in a little each frame
        if (width < DEEP_LIMIT) {
            if (benchmark)
                break;
            // Reached the bottom - pick the next location and zoom back out.
            width = 3.0;
            idx = (idx + 1) % N;
            cx = deep_points[idx][0];
            cy = deep_points[idx][1];
        }
    }

    printf("[-] Rendered  : %d frames\n", frames);
    return ticks ? ((double)frames)*1000.0/ticks : 0.0;
}

// Interactive deep zoom (perturbation). Like mousedriven, but tracks a center
// plus width (so it zooms far past the double limit) and renders via deepMandel.
// When idle it draws one full-quality frame and holds it - handy for grabbing a
// screenshot of a deep location. Left click/hold zooms in toward the cursor,
// right click/hold zooms out.
double deepMousedriven(double percent)
{
    int x, y;
    const double aspect = (double)MAXY / MAXX;
    double cx = -0.5, cy = 0.0;          // start on the whole set
    double width = 3.0, height = width * aspect;
    const double DEEP_LIMIT = 1e-22;

    unsigned time_since_we_moved = SDL_GetTicks();
    bool drawn_full = false, moved = false;
    int frames = 0;
    unsigned long ticks = 0;

    while (1) {
        if (!moved && (SDL_GetTicks() - time_since_we_moved > 200)) {
            if (!drawn_full) {
                drawn_full = true;
                deepMandel(cx, cy, width, height, 100.0);  // crisp, no reuse
                frames++;
            } else
                SDL_Delay(minimum_ms_per_frame);
        } else if (moved) {
            drawn_full = false;
            unsigned st = SDL_GetTicks();
            deepMandel(cx, cy, width, height, percent);
            unsigned en = SDL_GetTicks();
            ticks += en - st;
            frames++;
            if (en - st < minimum_ms_per_frame)
                SDL_Delay(minimum_ms_per_frame - en + st);
            moved = false;
        }

        int result = kbhit(&x, &y);
        if (result == SDL_QUIT)
            break;
        else if (result == SDL_BUTTON_LEFT || result == SDL_BUTTON_RIGHT) {
            moved = true;
            time_since_we_moved = SDL_GetTicks();
            double ratiox = ((double)x) / window_width;
            double ratioy = ((double)y) / window_height;
            double direction = result == SDL_BUTTON_LEFT ? 1. : -1.;
            if (result == SDL_BUTTON_LEFT && width < DEEP_LIMIT)
                continue;
            // pan toward the cursor while zooming
            cx += direction * 0.03 * (ratiox - 0.5) * width;
            cy += direction * 0.03 * (0.5 - ratioy) * height;
            width  *= (1.0 - direction * 0.03);
            height  = width * aspect;
        } else if (result == SDL_WINDOWEVENT) {
            moved = true;
            time_since_we_moved = SDL_GetTicks();
            SDL_GetWindowSize(window, &window_width, &window_height);
        }
    }
    printf("[-] Rendered  : %d frames\n", frames);
    return frames ? ((double)frames)*1000.0/ (ticks?ticks:1) : 0.0;
}

