// Differential / sanity test for the SIMD core loops.
// Compares AVX vs SSE vs scalar over a grid covering the whole set,
// and prints a checksum of the AVX output so the FMA rewrite can be
// compared against the pre-FMA build.
#include <cstdio>
#include <cstdlib>
#include <chrono>

int iterations = 2048;   // global read by the core loops

#include "sse.h"
#include "perturbation.h"
#include "dd.h"
#include <cmath>

// Direct double-precision reference (no periodicity), matching the escape
// semantics of the core loops: z_0 = 0; the iteration index where |z_k|^2 > 4
// first holds is returned (0 = never escaped within maxiter).
static int directIter(double cx, double cy, int maxiter)
{
    double zx = 0.0, zy = 0.0;
    for (int k = 0; k < maxiter; k++) {
        if (zx*zx + zy*zy > 4.0) return k;
        double nx = zx*zx - zy*zy + cx;
        double ny = 2.0*zx*zy + cy;
        zx = nx; zy = ny;
    }
    return 0;
}

int main()
{
    const double xmin = -2.2, xmax = 0.8;
    const double ymin = -1.2, ymax = 1.2;
    const int W = 400, H = 320;          // W divisible by 4
    const double xstep = (xmax - xmin) / W;

    long total = 0, mm_avx_sse = 0, mm_avx_def = 0;
    long ftotal = 0, mm_flt = 0;
    bool tested_sse = false, tested_avx = false;

#ifdef __x86_64__
    const bool has_sse2 = __builtin_cpu_supports("sse2");
    const bool has_avx_fma = __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
    tested_sse = has_sse2;
    tested_avx = has_avx_fma;

    if (has_avx_fma) {
        unsigned long long avx_sum = 0;
        int max_avx_sse = 0, max_avx_def = 0;

        for (int j = 0; j < H; j++) {
            double y = ymin + j * (ymax - ymin) / H;
            for (int i = 0; i < W; i += 4) {
                double x = xmin + i * xstep;
                unsigned char d[4], s[4], a[4];
                unsigned char *pd = d, *ps = s, *pa = a;
                CoreLoopDoubleDefault(x, y, xstep, &pd);
                if (has_sse2) CoreLoopDoubleSSE(x, y, xstep, &ps);
                CoreLoopDoubleAVX(x, y, xstep, &pa);
                for (int k = 0; k < 4; k++) {
                    total++;
                    avx_sum += a[k];
                    if (has_sse2) {
                        int e1 = abs((int)a[k] - (int)s[k]);
                        if (e1) mm_avx_sse++;
                        if (e1 > max_avx_sse) max_avx_sse = e1;
                    }
                    int e2 = abs((int)a[k] - (int)d[k]);
                    if (e2) mm_avx_def++;
                    if (e2 > max_avx_def) max_avx_def = e2;
                }
            }
        }
        printf("pixels        = %ld\n", total);
        printf("AVX checksum  = %llu\n", avx_sum);
        if (has_sse2) {
            printf("AVX vs SSE    : mismatches=%ld (%.3f%%) maxdiff=%d\n",
                   mm_avx_sse, 100.0 * mm_avx_sse / total, max_avx_sse);
        }
        printf("AVX vs scalar : mismatches=%ld (%.3f%%) maxdiff=%d\n",
               mm_avx_def, 100.0 * mm_avx_def / total, max_avx_def);

        // ---- single-precision 8-wide path vs scalar, at this (shallow) scale ----
        int max_flt = 0;
        unsigned long long flt_sum = 0;
        for (int j = 0; j < H; j++) {
            double y = ymin + j * (ymax - ymin) / H;
            for (int i = 0; i < W; i += 8) {       // W divisible by 8
                double x = xmin + i * xstep;
                unsigned char f[8], d[8];
                unsigned char *pf = f, *pd = d;
                CoreLoopFloatAVX(x, y, xstep, &pf);
                CoreLoopDoubleDefault(x,            y, xstep, &pd);
                CoreLoopDoubleDefault(x + 4*xstep,  y, xstep, &pd);
                for (int k = 0; k < 8; k++) {
                    ftotal++;
                    flt_sum += f[k];
                    int e = abs((int)f[k] - (int)d[k]);
                    if (e) mm_flt++;
                    if (e > max_flt) max_flt = e;
                }
            }
        }
        printf("FLOAT checksum= %llu\n", flt_sum);
        printf("FLOAT vs scalar: mismatches=%ld (%.3f%%) maxdiff=%d\n",
               mm_flt, 100.0 * mm_flt / ftotal, max_flt);

        // ---- throughput: float 8-wide vs double-AVX 4-wide over the grid ----
        using clk = std::chrono::high_resolution_clock;
        const int REP = 20;
        volatile unsigned long long sink = 0;
        unsigned char buf[8];

        auto t0 = clk::now();
        for (int r = 0; r < REP; r++)
          for (int jj = 0; jj < H; jj++) {
            double y = ymin + jj * (ymax - ymin) / H;
            for (int i = 0; i < W; i += 4) {
                double x = xmin + i * xstep;
                unsigned char *pd = buf;
                CoreLoopDoubleAVX(x, y, xstep, &pd);
                sink += buf[0];
            }
          }
        auto t1 = clk::now();
        for (int r = 0; r < REP; r++)
          for (int jj = 0; jj < H; jj++) {
            double y = ymin + jj * (ymax - ymin) / H;
            for (int i = 0; i < W; i += 8) {
                double x = xmin + i * xstep;
                unsigned char *pf = buf;
                CoreLoopFloatAVX(x, y, xstep, &pf);
                sink += buf[0];
            }
          }
        auto t2 = clk::now();
        double ms_d = std::chrono::duration<double,std::milli>(t1-t0).count();
        double ms_f = std::chrono::duration<double,std::milli>(t2-t1).count();
        printf("throughput (%d reps over the shallow grid):\n", REP);
        printf("  double-AVX (4-wide) : %.1f ms\n", ms_d);
        printf("  float-AVX  (8-wide) : %.1f ms  (%.2fx)\n", ms_f, ms_d/ms_f);
        (void)sink;
    } else if (has_sse2) {
        int max_sse_def = 0;
        for (int j = 0; j < H; j++) {
            double y = ymin + j * (ymax - ymin) / H;
            for (int i = 0; i < W; i += 4) {
                double x = xmin + i * xstep;
                unsigned char d[4], s[4];
                unsigned char *pd = d, *ps = s;
                CoreLoopDoubleDefault(x, y, xstep, &pd);
                CoreLoopDoubleSSE(x, y, xstep, &ps);
                for (int k = 0; k < 4; k++) {
                    total++;
                    int e1 = abs((int)s[k] - (int)d[k]);
                    if (e1) mm_avx_sse++;
                    if (e1 > max_sse_def) max_sse_def = e1;
                }
            }
        }
        printf("AVX+FMA not supported on this CPU; tested SSE2 vs scalar: mismatches=%ld (%.3f%%) maxdiff=%d\n",
               mm_avx_sse, 100.0 * mm_avx_sse / total, max_sse_def);
    } else {
        printf("SSE2/AVX not supported on this CPU; skipping SIMD core loop tests.\n");
    }
#else
    printf("Non-x86_64 target; skipping x86 SIMD core loop tests.\n");
    (void)xmin; (void)xmax; (void)ymin; (void)ymax; (void)W; (void)H; (void)xstep;
#endif

    // ---- perturbation vs direct double, at a moderate (double-valid) zoom ----
    // Both must agree where double precision is still fine; this validates the
    // perturbation recurrence + rebasing independently of the deep-zoom regime.
    const int PW = 256, PH = 256, PMAX = 1000;
    const double pcx = -0.743643887, pcy = 0.131825904;
    const double pwidth = 3e-3, pheight = pwidth * (double)PH / PW;
    unsigned char *pbuf = (unsigned char*)malloc(PW * PH);
    mandelPerturbation(pcx, pcy, pwidth, pheight, pbuf, PW, PH, PMAX);

    const double pstepx = pwidth / PW,  pstepy = pheight / PH;
    const double pcx0 = -0.5*(PW-1)*pstepx, pcy0 = 0.5*(PH-1)*pstepy;
    long ptotal = 0, mm_pert = 0; int max_pert = 0;
    for (int py = 0; py < PH; py++) {
        for (int px = 0; px < PW; px++) {
            double c_re = pcx + (pcx0 + px*pstepx);
            double c_im = pcy + (pcy0 - py*pstepy);
            int ref = directIter(c_re, c_im, PMAX) & 0xFF;
            int got = pbuf[py*PW + px];
            int e = abs(got - ref);
            ptotal++;
            if (e) mm_pert++;
            if (e > max_pert) max_pert = e;
        }
    }
    free(pbuf);
    printf("PERTURB vs direct double: mismatches=%ld (%.3f%%) maxdiff=%d\n",
           mm_pert, 100.0 * mm_pert / ptotal, max_pert);

    // ---- pass/fail bounds (catch a broken SIMD core loop) ----
    // The SIMD loops differ from scalar only at the chaotic boundary, due to
    // the periodicity approximation and (for float) reduced precision. A real
    // register/operand bug would move thousands of pixels, far past these.
    int rc = 0;
    if (tested_avx && total > 0) {
        double p_avx_def = 100.0 * mm_avx_def / total;
        if (p_avx_def > 0.1) { printf("FAIL: AVX vs scalar %.3f%% > 0.1%%\n", p_avx_def); rc = 1; }
    }
    if (tested_sse && total > 0) {
        double p_avx_sse = 100.0 * mm_avx_sse / total;
        if (p_avx_sse > 0.5) { printf("FAIL: SIMD vs reference %.3f%% > 0.5%%\n", p_avx_sse); rc = 1; }
    }
    if (tested_avx && ftotal > 0) {
        double p_flt = 100.0 * mm_flt / ftotal;
        if (p_flt > 1.0) { printf("FAIL: FLOAT vs scalar %.3f%% > 1.0%%\n", p_flt); rc = 1; }
    }
    double p_pert = 100.0 * mm_pert / ptotal;
    if (p_pert    > 1.0) { printf("FAIL: PERTURB vs double %.3f%% > 1.0%%\n", p_pert); rc = 1; }
    // ---- double-double accuracy & deep-zoom regression test ----
    dd ts = two_sum(1.0, 1e-17);
    if (!(ts.hi == 1.0 && fabs(ts.lo - 1e-17) < 1e-30)) {
        printf("FAIL: dd two_sum lost low-order term (hi=%.17g, lo=%.17g)\n", ts.hi, ts.lo);
        rc = 1;
    }
    dd tp = two_prod(1.0 + 1e-8, 1.0 - 1e-8);
    if (!(fabs(tp.lo) > 0.0)) {
        printf("FAIL: dd two_prod lost low-order term (hi=%.17g, lo=%.17g)\n", tp.hi, tp.lo);
        rc = 1;
    }
    {
        const int DW = 64, DH = 64, DMAX = 2048;
        unsigned char *dbuf = (unsigned char*)malloc(DW * DH);
        mandelPerturbation(-0.10109636384562218, 0.95628651080914582,
                           1e-15, 1e-15, dbuf, DW, DH, DMAX);
        int non_const = 0;
        for (int idx = 1; idx < DW * DH; idx++) {
            if (dbuf[idx] != dbuf[0]) { non_const = 1; break; }
        }
        free(dbuf);
        if (!non_const) {
            printf("FAIL: deep-zoom perturbation output is degenerate/constant\n");
            rc = 1;
        }
    }

    printf(rc ? "RESULT: FAIL\n" : "RESULT: PASS\n");
    return rc;
}
