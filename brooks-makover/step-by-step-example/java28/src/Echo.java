import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import jdk.incubator.json.Json;
import jdk.incubator.json.JsonValue;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Turns the vibration frequencies of a surface into echoes.
 *
 * Clap your hands on the surface: the sound that comes back after the time t is the sum of cos(r t) over all
 * frequencies r. By Selberg's trace formula it peaks exactly when t is the length of a closed loop.
 */
record Echo(double[] frequencies, double[] weights, double[] bass) {

    /** Width of a peak. Small enough to separate neighbouring echoes, large enough to fade out before r = 100. */
    static final double BLUR = 0.035;

    static Echo of(Path spectrum) throws IOException {
        JsonValue json = Json.parse(Files.readString(spectrum));
        if (!json.get("certified").asBoolean()) throw new IOException("spectrum has gaps: " + spectrum);
        double[] eigenvalues = json.get("eigenvalues").asList().stream().mapToDouble(JsonValue::asDouble).toArray();
        return of(eigenvalues);
    }

    /** lambda = 1/4 + r^2. The few eigenvalues below 1/4 do not oscillate; they are kept apart as bass notes. */
    static Echo of(double[] eigenvalues) {
        double[] r = Arrays.stream(eigenvalues).filter(l -> l >= 0.25).map(l -> Math.sqrt(l - 0.25)).toArray();
        double[] w = Arrays.stream(r).map(x -> Math.exp(-x * x * BLUR * BLUR / 2)).toArray();
        double[] bass = Arrays.stream(eigenvalues).filter(l -> l < 0.25).map(l -> Math.sqrt(0.25 - l)).toArray();
        int lanes = LANES.length(), padded = LANES.loopBound(r.length + lanes - 1);
        return new Echo(Arrays.copyOf(r, padded), Arrays.copyOf(w, padded), bass);      // padding has weight zero
    }

    // ------------------------------------------------------------------ the hot loop

    private static final VectorSpecies<Double> LANES = DoubleVector.SPECIES_PREFERRED;

    /**
     * The sum of w cos(r t) at t = from, from + step, ...
     * Every frequency is a clock hand (x, y). A time step rotates all hands; no cosine is computed in the loop.
     */
    double[] listen(double from, double step, int count) {
        int n = frequencies.length;
        double[] x = new double[n], y = new double[n], c = new double[n], s = new double[n];
        for (int j = 0; j < n; j++) {
            x[j] = weights[j] * Math.cos(frequencies[j] * from);
            y[j] = weights[j] * Math.sin(frequencies[j] * from);
            c[j] = Math.cos(frequencies[j] * step);
            s[j] = Math.sin(frequencies[j] * step);
        }
        double[] sound = new double[count];
        for (int k = 0; k < count; k++) {
            var sum = DoubleVector.zero(LANES);
            for (int j = 0; j < n; j += LANES.length()) {
                var vx = DoubleVector.fromArray(LANES, x, j);
                var vy = DoubleVector.fromArray(LANES, y, j);
                var vc = DoubleVector.fromArray(LANES, c, j);
                var vs = DoubleVector.fromArray(LANES, s, j);
                sum = sum.add(vx);
                vx.mul(vc).sub(vy.mul(vs)).intoArray(x, j);
                vx.mul(vs).add(vy.mul(vc)).intoArray(y, j);
            }
            sound[k] = sum.reduceLanes(VectorOperators.ADD) + bass(from + k * step);
        }
        return sound;
    }

    private double bass(double t) {
        double sum = 0;
        for (double b : bass) sum += Math.cosh(b * t) * Math.exp(b * b * BLUR * BLUR / 2);
        return sum;
    }

    // ------------------------------------------------------------------ from sound to integers

    /** Length of a closed loop with trace m. */
    static double length(double m) { return 2 * Math.log((m + Math.sqrt(m * m - 4)) / 2); }

    private static double bell(double u) { return Math.exp(-u * u / (2 * BLUR * BLUR)); }

    /** Scales a sound so that one simple loop of length t produces a peak of height one. */
    private static double loudness(double t) { return Math.sinh(t / 2) / t * 2 * BLUR * Math.sqrt(2 * Math.PI); }

    /** The echogram that a graph with these loop counts must produce; repeated laps count 1/2, 1/3, ... */
    static double predicted(int[] loops, double t) {
        double sum = 0;
        for (int m = 3; m < loops.length; m++) {
            for (int lap = 1; lap * length(m) < t + 1; lap++) {
                double at = lap * length(m);
                sum += loops[m] * bell(t - at) * length(m) / t * Math.sinh(t / 2) / Math.sinh(at / 2);
            }
        }
        return sum;
    }

    /** What the unknown surface sounds like: difference to the reference surface plus the known reference echoes. */
    static double[] echogram(Echo unknown, Echo reference, int[] referenceLoops, double from, double step, int count) {
        double[] a = unknown.listen(from, step, count), b = reference.listen(from, step, count);
        for (int k = 0; k < count; k++) {
            double t = from + k * step;
            a[k] = (a[k] - b[k]) * loudness(t) + predicted(referenceLoops, t);
        }
        return a;
    }

    /** Reads the peak heights at the only possible lengths, 2 arcosh(m/2), and removes second and third laps. */
    static double[] heights(Echo unknown, Echo reference, int[] referenceLoops, int maxTrace) {
        double[] height = new double[maxTrace + 1];
        for (int m = 3; m <= maxTrace; m++) {
            height[m] += echogram(unknown, reference, referenceLoops, length(m), 0, 1)[0];
            long loops = Math.round(height[m]);
            long before = m, power = (long) m * m - 2;                // trace of the second lap
            for (int lap = 2; power <= maxTrace; lap++) {
                height[(int) power] -= (double) loops / lap;
                long next = m * power - before;
                before = power;
                power = next;
            }
        }
        return height;
    }
}
