// Renders AppIcon.svg into an .iconset folder for iconutil, at every size macOS asks for.
// Uses AppKit's own SVG support, so the build needs no extra tools.
// usage: make_iconset AppIcon.svg out/AppIcon.iconset
#import <Cocoa/Cocoa.h>

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "usage: make_iconset ICON.svg OUT.iconset\n");
            return 2;
        }
        NSImage *image = [[NSImage alloc] initWithContentsOfFile:@(argv[1])];
        if (!image) {
            fprintf(stderr, "make_iconset: cannot load %s\n", argv[1]);
            return 1;
        }
        NSString *dir = @(argv[2]);
        [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:NULL];
        static const int points[] = {16, 32, 128, 256, 512};
        for (int i = 0; i < 5; i++) {
            for (int scale = 1; scale <= 2; scale++) {
                int px = points[i] * scale;
                NSBitmapImageRep *rep = [[NSBitmapImageRep alloc]
                    initWithBitmapDataPlanes:NULL pixelsWide:px pixelsHigh:px bitsPerSample:8 samplesPerPixel:4
                                    hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:0
                                bitsPerPixel:0];
                [NSGraphicsContext saveGraphicsState];
                NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:rep];
                NSGraphicsContext.currentContext.imageInterpolation = NSImageInterpolationHigh;
                [image drawInRect:NSMakeRect(0, 0, px, px)];
                [NSGraphicsContext restoreGraphicsState];
                NSString *name = [NSString stringWithFormat:@"icon_%dx%d%@.png", points[i], points[i],
                                                            scale == 2 ? @"@2x" : @""];
                NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
                if (![png writeToFile:[dir stringByAppendingPathComponent:name] atomically:YES]) {
                    fprintf(stderr, "make_iconset: cannot write %s\n", name.UTF8String);
                    return 1;
                }
            }
        }
    }
    return 0;
}
