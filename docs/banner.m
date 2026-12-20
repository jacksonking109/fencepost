// fencepost banner (README top and GitHub social preview), 1280x640. Coordinates are y-down.
// Rebuild: clang -fobjc-arc -framework Cocoa -o /tmp/banner docs/banner.m && /tmp/banner docs/banner.png
#import <Cocoa/Cocoa.h>

static NSColor *hex(unsigned v, CGFloat a) {
    return [NSColor colorWithSRGBRed:((v >> 16) & 255) / 255.0 green:((v >> 8) & 255) / 255.0 blue:(v & 255) / 255.0 alpha:a];
}
static void rrect(CGFloat x, CGFloat y, CGFloat w, CGFloat h, CGFloat r, NSColor *c) {
    [c set]; [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x, y, w, h) xRadius:r yRadius:r] fill];
}

int main(int argc, char **argv) { @autoreleasepool {
    const CGFloat W = 1280, H = 640, scale = argc > 2 ? atof(argv[2]) : 1;
    NSImage *img = [NSImage imageWithSize:NSMakeSize(W, H) flipped:YES drawingHandler:^BOOL(NSRect r) {
        // background and a soft blue glow behind the fence
        [[[NSGradient alloc] initWithStartingColor:hex(0x0d1219, 1) endingColor:hex(0x080b10, 1)] drawInRect:r angle:90];
        [[[NSGradient alloc] initWithStartingColor:hex(0x0a6cff, 0.20) endingColor:hex(0x0a6cff, 0)]
            drawFromCenter:NSMakePoint(250, 320) radius:0 toCenter:NSMakePoint(250, 320) radius:340 options:0];

        // fence geometry: the app icon's 18-unit glyph, scaled 17x, centred at (250, 320)
        const CGFloat s = 17, tx = 250 - 9 * s, ty = 320 - 9.25 * s;
        CGFloat lane[2] = {ty + 7.3 * s, ty + 12.3 * s};   // rail centres
        CGFloat right = tx + 17 * s;              // right end of the rails

        // two queue timelines along the rails: grey work arriving from the left, blue after the fence
        for (int i = 0; i < 2; i++) {
            rrect(0, lane[i] - 1, right + 60, 2, 1, hex(0xffffff, 0.06));
            CGFloat gx[2][3] = {{14, 74, 0}, {-10, 40, 96}}, gw[2][3] = {{48, 56, 0}, {36, 44, 30}};
            for (int k = 0; k < 3; k++) if (gw[i][k]) rrect(gx[i][k], lane[i] - 5, gw[i][k], 10, 3, hex(0x5b6574, 1));
            rrect(right + 12 + 10 * i, lane[i] - 5, 34 - 6 * i, 10, 3, hex(0x1a80ff, 0.9));
            rrect(right + 54 + 6 * i, lane[i] - 5, 12, 10, 3, hex(0x1a80ff, 0.4));
        }

        // fence
        [NSGraphicsContext saveGraphicsState];
        NSBezierPath *fence = [NSBezierPath bezierPath];
        for (int i = 0; i < 3; i++) {
            CGFloat mid = tx + (3.75 + 5.25 * i) * s, half = 1.4 * s, bot = ty + 16 * s, rr = 0.5 * s;
            [fence moveToPoint:NSMakePoint(mid - half, bot - rr)];
            [fence lineToPoint:NSMakePoint(mid - half, ty + 4.2 * s)];
            [fence lineToPoint:NSMakePoint(mid, ty + 2.5 * s)];
            [fence lineToPoint:NSMakePoint(mid + half, ty + 4.2 * s)];
            [fence lineToPoint:NSMakePoint(mid + half, bot - rr)];
            [fence appendBezierPathWithArcFromPoint:NSMakePoint(mid + half, bot) toPoint:NSMakePoint(mid + half - rr, bot) radius:rr];
            [fence appendBezierPathWithArcFromPoint:NSMakePoint(mid - half, bot) toPoint:NSMakePoint(mid - half, bot - rr) radius:rr];
            [fence closePath];
        }
        for (int i = 0; i < 2; i++)
            [fence appendBezierPath:[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(tx + s, ty + (6.5 + 5 * i) * s, 16 * s, 1.6 * s) xRadius:0.4 * s yRadius:0.4 * s]];
        fence.windingRule = NSWindingRuleNonZero;
        [fence addClip];
        [[[NSGradient alloc] initWithStartingColor:hex(0x2a8cff, 1) endingColor:hex(0x0063e6, 1)]
            drawInRect:NSMakeRect(tx, ty + 2.5 * s, 18 * s, 13.5 * s) angle:90];
        [NSGraphicsContext restoreGraphicsState];

        // wordmark and tagline
        NSFont *big = [NSFont systemFontOfSize:112 weight:NSFontWeightBold];
        NSFont *small = [NSFont systemFontOfSize:30 weight:NSFontWeightRegular];
        [@"fencepost" drawAtPoint:NSMakePoint(498, 196) withAttributes:@{NSFontAttributeName: big,
            NSForegroundColorAttributeName: hex(0xf4f6f9, 1), NSKernAttributeName: @(-2)}];
        [@"A race detector for Metal GPU synchronisation" drawAtPoint:NSMakePoint(502, 352) withAttributes:@{
            NSFontAttributeName: small, NSForegroundColorAttributeName: hex(0x9aa5b4, 1)}];
        return YES;
    }];
    int pw = (int)(W * scale), ph = (int)(H * scale);
    NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL pixelsWide:pw pixelsHigh:ph bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:0 bitsPerPixel:0];
    [NSGraphicsContext saveGraphicsState];
    NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:rep];
    [img drawInRect:NSMakeRect(0, 0, pw, ph)];
    [NSGraphicsContext restoreGraphicsState];
    [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:@(argv[1]) atomically:YES];
}}
