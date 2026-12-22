import java.awt.image.BufferedImage;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.StructuredTaskScope;

/** Renders an image in horizontal strips: one subtask per strip, all of them finished when render() returns. */
final class Tiles {

    interface Shader { Vec3 colour(double x, double y, int sample); }

    private static final int STRIP = 8;

    static BufferedImage render(int width, int height, int samples, Shader shader)
            throws ExecutionException, InterruptedException {
        var image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        try (var scope = StructuredTaskScope.open()) {
            for (int top = 0; top < height; top += STRIP) {
                int from = top, to = Math.min(height, top + STRIP);
                scope.fork(() -> strip(image, from, to, samples, shader));
            }
            scope.join();
        }
        return image;
    }

    private static void strip(BufferedImage image, int from, int to, int samples, Shader shader) {
        for (int y = from; y < to; y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                Vec3 sum = Vec3.ZERO;
                for (int s = 0; s < samples; s++) {
                    // R2 low-discrepancy sequence: evenly spread sub-pixel positions
                    double u = (0.5 + s * 0.7548776662466927) % 1, v = (0.5 + s * 0.5698402909980532) % 1;
                    sum = sum.plus(shader.colour(x + u, y + v, s));
                }
                image.setRGB(x, y, sum.times(1.0 / samples).toPixel());
            }
        }
    }
}
