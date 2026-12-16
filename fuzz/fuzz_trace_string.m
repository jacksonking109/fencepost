/* Fuzzes trace_string: writes a host-controlled Metal label as a JSON string. The output must
 * parse as JSON, and valid UTF-8 must come back unchanged. */
#define FENCEPOST_FUZZ
#include "../src/fencepost.m"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    @autoreleasepool {
        size_t length = strnlen((const char *)data, size);
        char *label = malloc(length + 1);          /* exact size: ASan sees any read past the NUL */
        memcpy(label, data, length);
        label[length] = 0;

        char *out = NULL;
        size_t out_size = 0;
        FILE *f = open_memstream(&out, &out_size);
        fputc('[', f);
        trace_string(f, label);
        fputc(']', f);
        fclose(f);

        NSData *json = [NSData dataWithBytesNoCopy:out length:out_size freeWhenDone:NO];
        NSError *error = nil;
        NSArray *parsed = [NSJSONSerialization JSONObjectWithData:json options:0 error:&error];
        if (![parsed isKindOfClass:[NSArray class]] || parsed.count != 1 || ![parsed[0] isKindOfClass:[NSString class]]) {
            fprintf(stderr, "not one JSON string: %.*s\n", (int)MIN(out_size, (size_t)200), out);
            abort();
        }
        NSString *input = [[[NSString alloc] initWithBytes:label length:length encoding:NSUTF8StringEncoding] autorelease];
        if (input && ![input isEqualToString:parsed[0]]) {
            fprintf(stderr, "valid UTF-8 changed: %.*s\n", (int)MIN(out_size, (size_t)200), out);
            abort();
        }
        free(out);
        free(label);
    }
    return 0;
}
