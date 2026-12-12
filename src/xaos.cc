#include <math.h>
#include <float.h>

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
    double d1 = ((Point*)p1)->distance;
    double d2 = ((Point*)p2)->distance;
    return \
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
    // Helper counters
    int i, j;

    // The steps we move per each iteration of the loop (at x and y directions)
    // as well as the current X and Y coordinate on the complex plane.
    double xstep, ystep, xcur, ycur;

    // The buffer index we draw in; 0 -> 1 -> 0 -> 1 ...
    static int bufIdx = 0;

    // The double-buffered X and Y coordinates
    static double *xcoords[2] = {NULL, NULL}, *ycoords[2] = {NULL, NULL};

    // The lookup tables telling us where a close enough pixel can be found
    static int *xlookup, *ylookup;

    // For Xaos algorithm to work, I need two screen buffers;
    // one to draw in, and one with the previous frame.
    // XaoS algorithm will try to reuse as many of the pixels
    // from the old frame as possible.
    static Uint8 *bufferMem[2];

    // As we zoom deeper and deeper, the reused pixels lie further and
    // further away from the one we are drawing. Inevitably, we end up
    // needing to recalculate. When that happens, if it impacts many
    // pixels, we get a sudden - and very noticeable - drop in framerate.
    // To avoid this, we need to strike a balance between reusing old
    // pixels and recomputing new ones. If we constantly use old pixels,
    // we will go...
    //
    //      fast/fast/fast/SLOW/fast/fast/fast/SLOW...
    //
    // It's much better - visually - to be fast_but_not_fast_as we_could,
    // but to do this consistently - with a near constant frame rate.
    //
    // To that end, after we compute the distances from the new coordinates
    // to those in the old frame, we will sort them - and the topmost pixels
    // in the list (based on percentageOfPixelsToRedraw)
    // will be forced to update.
    static Point *points;

    int bFirstFrameEver = !xcoords[0];

    // In the first execution of this function, allocate the buffers
    if (bFirstFrameEver) {
        // We need to store the X and Y coordinates of the pixels in both
        // horizontal and vertical directions.
        // And we need to do it for this frame, and the previous frame.
        // Ergo, allocate two buffers for each.
        for (i=0; i<2; i++) {
            xcoords[i] = new double[MAXX];
            ycoords[i] = new double[MAXY];
	    if (!xcoords[i] || !ycoords[i])
	       panic("Out of memory");
            memset(xcoords[i], 0, MAXX*sizeof(double));
            memset(ycoords[i], 0, MAXY*sizeof(double));

            // We also need two screen buffers - one to draw in,
            // and one with the old frame.
            bufferMem[i] = new Uint8[MAXX*MAXY];
	    if (!bufferMem[i])
	       panic("Out of memory");
        }

        // In this frame, we will compute a lookup for each X and Y;
        // it will be -1 if the xcoords/ycoords are too different
        // from those of the previous frame (forcing a recalculation).
        // Otherwise, it will be an index into the "close enough" pixel.
        xlookup = new int[MAXX];
        ylookup = new int[MAXY];
        if (!xlookup || !ylookup)
           panic("Out of memory");

        // To determine the pixels whose coordinates are close enough to
        // those of the previous frame, MAXX slots will suffice;
        // for both X and Y directions, since MAXX > MAXY.
        points = new Point[MAXX];
	if (!points)
           panic("Out of memory");
    }

    // Move to the next buffer
    bufIdx ^= 1;

    // Steps from each pixel to the next
    xstep = (xru - xld)/MAXX;
    ystep = (yru - yld)/MAXY;

    xcur = xld;
    for (i=0; i<MAXX; i++) {
        int idx_best = -1;
        double diff = 1e10;
        // we compute xcoords with a linear step from xld to xru.
        xcoords[bufIdx][i] = xcur;
        // We then scan the xcoords of the previous frame, to find
        // the one with the closest coordinate.
        for (j=i-30; j<i+30; j++) {
            if(j<0) continue;
            if(j>MAXX-1) continue;
            double ndiff = fabs(xcur - xcoords[bufIdx^1][j]);
            if (ndiff < diff) {
                diff = ndiff;
                idx_best = j;
            }
        }
        // ...and store the data with computed distances for all X pixels
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = i;
        xcur += xstep;
    }
    // We then sort based on distance. The pixels that have the 
    // greatest distances will be in the front of the array.
    qsort(points, MAXX, sizeof(Point), compare_points);
    // We scan the array, starting from the pixels with the largest distance
    // and moving to better ones
    for(i=0; i<MAXX; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (bFirstFrameEver || (i<MAXX*percentageOfPixelsToRedraw/100))
            // we force a redraw for the requested percentage of pixels
            xlookup[orig_idx] = -1;
        else {
            // For the rest, we store the index into the best approximation
            xlookup[orig_idx] = idx_best;
            // But also update the xcoord, to indicate we didn't
            // really compute an accurate one; we re-used the old one!
            xcoords[bufIdx][orig_idx] = xcoords[bufIdx^1][idx_best];
        }
    }

    // The same code, but for the Y coordinates.
    // See comments above to understand how this works.
    ycur = yru;
    for (i=0; i<MAXY; i++) {
        int idx_best = -1;
        double diff = 1e10;
        ycoords[bufIdx][i] = ycur;
        for (j=i-30; j<i+30; j++) {
            if(j<0) continue;
            if(j>MAXY-1) continue;
            double ndiff = fabs(ycur - ycoords[bufIdx^1][j]);
            if (ndiff < diff) {
                diff = ndiff;
                idx_best = j;
            }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = i;
        ycur -= ystep;
    }
    qsort(points, MAXY, sizeof(Point), compare_points);
    for(i=0; i<MAXY; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (bFirstFrameEver || (i<MAXY*percentageOfPixelsToRedraw/100))
            ylookup[orig_idx] = -1;
        else {
            ylookup[orig_idx] = idx_best;
            ycoords[bufIdx][orig_idx] = ycoords[bufIdx^1][idx_best];
        }
    }

    // For shallow zooms, single precision is accurate enough; use the
    // 8-wide float core loop (twice the pixels per call) when it is
    // available and the window width divides into groups of 8. Once the
    // per-pixel step gets too small for floats, fall back to doubles.
    bool useFloat = CoreLoopFloat && (MAXX % 8 == 0) &&
                    (xstep > FLOAT_STEP_LIMIT);

    // Armed now with the xlookup and ylookup, we can render the frame.
#pragma omp parallel for private(xcur, j) schedule(dynamic,1)
    for (int i=0; i<MAXY; i++) {
        // ...and start descending scanlines, from yru down to yld,
        // one ystep at a time.
        double ycur = yru - i*ystep;
        // Set the output pointer to the proper buffer
        unsigned char *p = &bufferMem[bufIdx][i*MAXX];
        int yclose = ylookup[i];
        // Start moving from xld to xru, one xstep at a time
        xcur = xld;
        if (useFloat) {
            // 8 pixels per group (single precision).
            for (j=0; j<MAXX; j+=8) {
                bool reuse = (yclose != -1);
                for (int t=0; t<8 && reuse; t++)
                    if (xlookup[j+t] == -1) reuse = false;
                if (reuse) {
                    for (int t=0; t<8; t++)
                        *p++ = bufferMem[bufIdx^1][yclose*MAXX + xlookup[j+t]];
                } else {
                    CoreLoopFloat(xcur, ycur, xstep, &p);
                }
                xcur += 8*xstep;
            }
        } else {
            // 4 pixels per group (double precision).
            for (j=0; j<MAXX; j+=4) {
                // if both the xlookup and ylookup indicate that we can
                // lookup a pixel from the old frame...
                int xclose  = xlookup[j];
                int xclose2 = xlookup[j+1];
                int xclose3 = xlookup[j+2];
                int xclose4 = xlookup[j+3];
                if (xclose  != -1 && xclose2 != -1 &&
                    xclose3 != -1 && xclose4 != -1 && yclose != -1)
                {
                    // ...then just re-use it!
                    *p++ = bufferMem[bufIdx^1][yclose*MAXX + xclose];
                    *p++ = bufferMem[bufIdx^1][yclose*MAXX + xclose2];
                    *p++ = bufferMem[bufIdx^1][yclose*MAXX + xclose3];
                    *p++ = bufferMem[bufIdx^1][yclose*MAXX + xclose4];
                } else {
                    // Otherwise, perform a full computation.
                    CoreLoopDouble(xcur, ycur, xstep, &p);
                }
                xcur += 4*xstep;
            }
        }
    }
    // Translate the 8-bit index buffer into the streaming texture and present.
    presentIndexBuffer(bufferMem[bufIdx]);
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
// perturbation algorithm rather than CoreLoopDouble. When the center moves
// (panning toward the cursor), the previous frame's deltas are shifted by the
// center displacement first, so matching deltas across frames stays
// equivalent to matching absolute coordinates. A large jump (new location or
// zoom reset) forces a full redraw.
static void deepMandel(
    dd cx, dd cy, double width, double height,
    double percentageOfPixelsToRedraw)
{
    int i, j;
    double xstep, ystep, xcur, ycur;

    static int bufIdx = 0;
    static double *xcoords[2] = {NULL, NULL}, *ycoords[2] = {NULL, NULL};
    static int *xlookup, *ylookup;
    static Uint8 *bufferMem[2];
    static Point *points;
    static double *drefx = NULL, *drefy = NULL;   // reference orbit
    static dd prev_cx = {0.0, 0.0}, prev_cy = {0.0, 0.0};
    static double prev_width = 0.0;

    int bFirstFrameEver = !xcoords[0];
    // How far the center moved since the previous frame. Computed in
    // double-double, so it is exact even when cx/cy carry more digits than
    // a double; the result itself is small (a fraction of the frame width).
    double shiftx = dd_to_double(dd_sub(cx, prev_cx));
    double shifty = dd_to_double(dd_sub(cy, prev_cy));
    // A jump (new location, or a reset of the zoom level) leaves nothing
    // worth reusing, so redraw everything. Ordinary panning while zooming
    // is handled below by re-expressing the old deltas around the new center.
    bool forceFullRedraw = bFirstFrameEver ||
        fabs(shiftx) > 0.25*width || fabs(shifty) > 0.25*height ||
        width > 2.0*prev_width || width < 0.5*prev_width;
    prev_cx = cx;
    prev_cy = cy;
    prev_width = width;
    if (bFirstFrameEver) {
        for (i=0; i<2; i++) {
            xcoords[i] = new double[MAXX];
            ycoords[i] = new double[MAXY];
            bufferMem[i] = new Uint8[MAXX*MAXY];
            if (!xcoords[i] || !ycoords[i] || !bufferMem[i]) panic("Out of memory");
            memset(xcoords[i], 0, MAXX*sizeof(double));
            memset(ycoords[i], 0, MAXY*sizeof(double));
        }
        xlookup = new int[MAXX];
        ylookup = new int[MAXY];
        points  = new Point[MAXX];
        drefx   = new double[iterations+1];
        drefy   = new double[iterations+1];
        if (!xlookup || !ylookup || !points || !drefx || !drefy)
            panic("Out of memory");
    }

    bufIdx ^= 1;

    // The previous frame's deltas are relative to the previous center.
    // Re-express them around the current one (old pixel at prev_c + d is at
    // c + (d - shift)), so that matching deltas below is again equivalent to
    // matching absolute coordinates.
    if (!forceFullRedraw && (shiftx != 0.0 || shifty != 0.0)) {
        for (i=0; i<MAXX; i++) xcoords[bufIdx^1][i] -= shiftx;
        for (i=0; i<MAXY; i++) ycoords[bufIdx^1][i] -= shifty;
    }

    // Delta-c bounds: symmetric around the center (delta = 0).
    double xld = -0.5*width, xru = 0.5*width;
    double yld = -0.5*height, yru = 0.5*height;
    xstep = (xru - xld)/MAXX;
    ystep = (yru - yld)/MAXY;

    // --- X coordinate matching against the previous frame (see mandel()) ---
    xcur = xld;
    for (i=0; i<MAXX; i++) {
        int idx_best = -1;
        double diff = 1e10;
        xcoords[bufIdx][i] = xcur;
        for (j=i-30; j<i+30; j++) {
            if (j<0 || j>MAXX-1) continue;
            double ndiff = fabs(xcur - xcoords[bufIdx^1][j]);
            if (ndiff < diff) { diff = ndiff; idx_best = j; }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = i;
        xcur += xstep;
    }
    qsort(points, MAXX, sizeof(Point), compare_points);
    for (i=0; i<MAXX; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (forceFullRedraw || (i < MAXX*percentageOfPixelsToRedraw/100))
            xlookup[orig_idx] = -1;
        else {
            xlookup[orig_idx] = idx_best;
            xcoords[bufIdx][orig_idx] = xcoords[bufIdx^1][idx_best];
        }
    }

    // --- Y coordinate matching ---
    ycur = yru;
    for (i=0; i<MAXY; i++) {
        int idx_best = -1;
        double diff = 1e10;
        ycoords[bufIdx][i] = ycur;
        for (j=i-30; j<i+30; j++) {
            if (j<0 || j>MAXY-1) continue;
            double ndiff = fabs(ycur - ycoords[bufIdx^1][j]);
            if (ndiff < diff) { diff = ndiff; idx_best = j; }
        }
        points[i].distance = diff;
        points[i].idx_best = idx_best;
        points[i].idx_original = i;
        ycur -= ystep;
    }
    qsort(points, MAXY, sizeof(Point), compare_points);
    for (i=0; i<MAXY; i++) {
        int orig_idx = points[i].idx_original;
        int idx_best = points[i].idx_best;
        if (forceFullRedraw || (i < MAXY*percentageOfPixelsToRedraw/100))
            ylookup[orig_idx] = -1;
        else {
            ylookup[orig_idx] = idx_best;
            ycoords[bufIdx][orig_idx] = ycoords[bufIdx^1][idx_best];
        }
    }

    // The reference orbit (shared by every recomputed pixel) - computed once.
    int reflen = perturbComputeReferenceDD(cx, cy, drefx, drefy, iterations);

    // --- Render: reuse from the previous frame where possible, else perturb ---
#pragma omp parallel for schedule(dynamic,1)
    for (int row=0; row<MAXY; row++) {
        unsigned char *p = &bufferMem[bufIdx][row*MAXX];
        int yclose = ylookup[row];
        double dcy = ycoords[bufIdx][row];
        for (int col=0; col<MAXX; col++) {
            int xclose = xlookup[col];
            if (xclose != -1 && yclose != -1)
                p[col] = bufferMem[bufIdx^1][yclose*MAXX + xclose];
            else
                p[col] = (unsigned char)perturbPixelDelta(
                    drefx, drefy, reflen, xcoords[bufIdx][col], dcy, iterations);
        }
    }

    presentIndexBuffer(bufferMem[bufIdx]);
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
    dd cx = dd_from(deep_points[idx][0]), cy = dd_from(deep_points[idx][1]);
    double frame_percent = 100.0;

    while (1) {
        unsigned st = SDL_GetTicks();
        deepMandel(cx, cy, width, width*aspect, frame_percent);
        unsigned en = SDL_GetTicks();
        ticks += en - st;
        frames++;
        frame_percent = percent;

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
            cx = dd_from(deep_points[idx][0]);
            cy = dd_from(deep_points[idx][1]);
            frame_percent = 100.0;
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
    dd cx = dd_from(-0.5), cy = dd_from(0.0); // start on the whole set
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
            // pan toward the cursor while zooming (in double-double precision)
            cx = dd_add_d(cx, direction * 0.03 * (ratiox - 0.5) * width);
            cy = dd_add_d(cy, direction * 0.03 * (0.5 - ratioy) * height);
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

