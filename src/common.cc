#include "common.h"

// Helper to report a fatal error
void panic(const char *fmt, ...)
{
    va_list arg;

    va_start(arg, fmt);
    vfprintf(stderr, fmt, arg);
    va_end(arg);
    exit(1);
}

// Creates the window and sets up the palette of colors.
void init256colorsMode(const char *windowTitle)
{
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
        panic("[x] Couldn't initialize SDL: %s\n", SDL_GetError());
    atexit(SDL_Quit);

    window = SDL_CreateWindow(
        windowTitle,
        SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED,
        MAXX, MAXY, SDL_WINDOW_RESIZABLE);
    if (!window)
        panic("[x] Couldn't create window: %s\n", SDL_GetError());
    SDL_GetWindowSize(window, &window_width, &window_height);

    if (!minimum_ms_per_frame)
        renderer = SDL_CreateRenderer(window, -1, 0);
    else
        renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_PRESENTVSYNC);
    if (!renderer)
        panic("[x] Couldn't create renderer: %s\n", SDL_GetError());

    // A palette for Mandelbrot zooms...
    {
        SDL_Color palette[256];
        for (int value = 0; value<256; value++) {
            unsigned char red, green, blue;
            unsigned char quadrant = value / 32;
            if (quadrant == 0) {
                blue = 0;
                green = 8 * (value % 32);
                red = 0;
            } else if (quadrant == 1) {
                blue = 8*(value % 32);
                green = 248;
                red = 0;
            } else if (quadrant == 2) {
                blue = 248;
                green = 248;
                red = 8*(value % 32);
            } else if (quadrant == 3) {
                blue = 8*(31 - (value % 32));
                green = 248;
                red = 248;
            } else if (quadrant == 4) {
                blue = 0;
                green = 8*(31 - (value % 32));
                red = 248;
            } else if (quadrant == 5) {
                blue = 8*(value % 32);
                green = 0;
                red = 8*(31 - (value % 32));
            } else if (quadrant == 6) {
                blue = 248;
                green = 8*(value % 32);
                red = 0;
            } else {
                blue = 8*(31 - (value % 32));
                green = 8*(31 - (value % 32));
                red = 0;
            }
            palette[value].r = red;
            palette[value].g = green;
            palette[value].b = blue;
            palette[value].a = 255;
        }
        palette[0].r = 0;
        palette[0].g = 0;
        palette[0].b = 0;
        palette[0].a = 255;
        // Pre-pack the same palette into an ARGB8888 lookup table, so the
        // per-frame blit is a plain index -> 32-bit pixel translation.
        for (int value = 0; value < 256; value++)
            paletteLUT[value] =
                  (Uint32(palette[value].a) << 24)
                | (Uint32(palette[value].r) << 16)
                | (Uint32(palette[value].g) << 8)
                |  Uint32(palette[value].b);
    }

    // One persistent streaming texture, updated in place every frame
    // (instead of creating/destroying a texture per frame).
    streamTexture = SDL_CreateTexture(
        renderer, SDL_PIXELFORMAT_ARGB8888,
        SDL_TEXTUREACCESS_STREAMING, MAXX, MAXY);
    if (!streamTexture)
        panic("[x] Couldn't create streaming texture: %s\n", SDL_GetError());
}

// Translate an 8-bit index buffer into the persistent streaming texture
// (index -> ARGB8888 via paletteLUT) and present it.
void presentIndexBuffer(const Uint8 *buf)
{
    void *texPixels = NULL;
    int texPitch = 0;
    if (SDL_LockTexture(streamTexture, NULL, &texPixels, &texPitch) != 0)
        return;
    for (long i = 0; i < MAXY; i++) {
        Uint32 *dst = (Uint32*)((Uint8*)texPixels + (size_t)i * (size_t)texPitch);
        const Uint8 *src = &buf[(size_t)i * (size_t)MAXX];
        for (long j = 0; j < MAXX; j++)
            dst[j] = paletteLUT[src[j]];
    }
    SDL_UnlockTexture(streamTexture);
    SDL_RenderCopy(renderer, streamTexture, NULL, NULL);
    SDL_RenderPresent(renderer);
}

// returns SDL_QUIT if ESC is hit or the user closes the window
// returns SDL_BUTTON_LEFT if left click (and updates xx and yy with mouse coord)
// returns SDL_BUTTON_RIGHT if right click (and updates xx and yy with mouse coord)
// returns SDL_WINDOWEVENT if we need to repaint (e.g. resize)
int kbhit(int *xx, int *yy)
{
    SDL_Event event;
    static bool lBtnDown, rBtnDown;

    const Uint8 *keystate = SDL_GetKeyboardState(NULL);
    if ( keystate[SDL_SCANCODE_ESCAPE] )
        return SDL_QUIT;

    while(SDL_PollEvent(&event)) {
        switch(event.type) {
        case SDL_QUIT:
            return SDL_QUIT;
            break;
        case SDL_WINDOWEVENT:
            if (event.window.event == SDL_WINDOWEVENT_RESIZED ||
                event.window.event == SDL_WINDOWEVENT_SIZE_CHANGED)
            {
                if (event.window.data1 > 0 && event.window.data2 > 0) {
                    window_width = event.window.data1;
                    window_height = event.window.data2;
                }
                return SDL_WINDOWEVENT;
            }
            break;
        case SDL_MOUSEBUTTONDOWN:
            if (event.button.button == SDL_BUTTON_LEFT) {
                lBtnDown = true;
                *xx = event.button.x;
                *yy = event.button.y;
            } else if (event.button.button == SDL_BUTTON_RIGHT) {
                rBtnDown = true;
                *xx = event.button.x;
                *yy = event.button.y;
            }
            break;
        case SDL_MOUSEBUTTONUP:
            if (event.button.button == SDL_BUTTON_LEFT)
                lBtnDown = false;
            else if (event.button.button == SDL_BUTTON_RIGHT)
                rBtnDown = false;
            break;
        case SDL_MOUSEMOTION:
            *xx = event.motion.x;
            *yy = event.motion.y;
            break;
        default:
            break;
        }
    }
    if (lBtnDown)
        return SDL_BUTTON_LEFT;
    if (rBtnDown)
        return SDL_BUTTON_RIGHT;
    return 0;
}
