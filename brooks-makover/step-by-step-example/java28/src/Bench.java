import java.lang.management.ManagementFactory;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.function.DoubleSupplier;

/**
 * Three small experiments behind the numbers in the article. Single thread, median of several rounds after warm-up.
 * Not JMH: the allocation figures are robust, the times depend on the machine.
 */
final class Bench {

    // The same walk three times: identity records, value records, and doubles unrolled by hand.

    record Point(double re, double im) {                              // an ordinary record, with identity
        Point times(Point o) { return new Point(re * o.re - im * o.im, re * o.im + im * o.re); }
        Point halfTurn() {                                            // (1 - 2z) / (2 - z)
            double a = 1 - 2 * re, b = -2 * im, c = 2 - re, d = -im, n = c * c + d * d;
            return new Point((a * c + b * d) / n, (b * c - a * d) / n);
        }
        boolean beyond() { return re * re + im * im - 4 * re + 1 < 0; }
    }

    value record Value(double re, double im) {                        // one keyword more
        Value times(Value o) { return new Value(re * o.re - im * o.im, re * o.im + im * o.re); }
        Value halfTurn() {
            double a = 1 - 2 * re, b = -2 * im, c = 2 - re, d = -im, n = c * c + d * d;
            return new Value((a * c + b * d) / n, (b * c - a * d) / n);
        }
        boolean beyond() { return re * re + im * im - 4 * re + 1 < 0; }
    }

    static final int[] WIRE = RibbonGraph.SEED_12.wire();
    static final double[] COS = {1, -0.5, -0.5}, SIN = {0, Math.sqrt(3) / 2, -Math.sqrt(3) / 2};
    static final Point[] P_IN = {new Point(1, 0), new Point(COS[1], -SIN[1]), new Point(COS[2], -SIN[2])};
    static final Point[] P_OUT = {new Point(1, 0), new Point(COS[1], SIN[1]), new Point(COS[2], SIN[2])};
    static final Value[] V_IN = {new Value(1, 0), new Value(COS[1], -SIN[1]), new Value(COS[2], -SIN[2])};
    static final Value[] V_OUT = {new Value(1, 0), new Value(COS[1], SIN[1]), new Value(COS[2], SIN[2])};

    static int walkIdentity(double x, double y) {
        Point z = new Point(x, y);
        int v = 0;
        for (int step = 0; step < 400; step++) {
            int exit = z.beyond() ? 0 : z.times(P_OUT[1]).beyond() ? 1 : z.times(P_OUT[2]).beyond() ? 2 : -1;
            if (exit < 0) break;
            int entry = WIRE[3 * v + exit];
            z = z.times(P_OUT[exit]).halfTurn().times(P_IN[entry % 3]);
            v = entry / 3;
        }
        return v;
    }

    static int walkValue(double x, double y) {
        Value z = new Value(x, y);
        int v = 0;
        for (int step = 0; step < 400; step++) {
            int exit = z.beyond() ? 0 : z.times(V_OUT[1]).beyond() ? 1 : z.times(V_OUT[2]).beyond() ? 2 : -1;
            if (exit < 0) break;
            int entry = WIRE[3 * v + exit];
            z = z.times(V_OUT[exit]).halfTurn().times(V_IN[entry % 3]);
            v = entry / 3;
        }
        return v;
    }

    static int walkByHand(double re, double im) {
        int v = 0;
        for (int step = 0; step < 400; step++) {
            int exit = -1;
            double r = 0, i = 0;
            for (int s = 0; s < 3 && exit < 0; s++) {
                r = re * COS[s] - im * SIN[s];
                i = re * SIN[s] + im * COS[s];
                if (r * r + i * i - 4 * r + 1 < 0) exit = s;
            }
            if (exit < 0) break;
            double a = 1 - 2 * r, b = -2 * i, c = 2 - r, d = -i, n = c * c + d * d;
            r = (a * c + b * d) / n;
            i = (b * c - a * d) / n;
            int entry = WIRE[3 * v + exit], t = entry % 3;
            re = r * COS[t] + i * SIN[t];
            im = i * COS[t] - r * SIN[t];
            v = entry / 3;
        }
        return v;
    }

    interface Walk { int from(double x, double y); }

    static double picture(Walk walk) {
        int n = 800;
        long sum = 0;
        for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
            double u = (2 * x + 1.0) / n - 1, w = (2 * y + 1.0) / n - 1;
            if (u * u + w * w < 0.999) sum += walk.from(u, w);
        }
        return sum;
    }

    // The clock hands of Echo.listen, once with Math.cos and once as a plain loop.

    static double[] cosines(double[] r, double[] w, double from, double step, int count) {
        double[] out = new double[count];
        for (int k = 0; k < count; k++) {
            double t = from + k * step, sum = 0;
            for (int j = 0; j < r.length; j++) sum += w[j] * Math.cos(r[j] * t);
            out[k] = sum;
        }
        return out;
    }

    static double[] plainHands(double[] r, double[] w, double from, double step, int count) {
        int n = r.length;
        double[] x = new double[n], y = new double[n], c = new double[n], s = new double[n], out = new double[count];
        for (int j = 0; j < n; j++) {
            x[j] = w[j] * Math.cos(r[j] * from);
            y[j] = w[j] * Math.sin(r[j] * from);
            c[j] = Math.cos(r[j] * step);
            s[j] = Math.sin(r[j] * step);
        }
        for (int k = 0; k < count; k++) {
            double sum = 0;
            for (int j = 0; j < n; j++) {
                sum += x[j];
                double turned = x[j] * c[j] - y[j] * s[j];
                y[j] = x[j] * s[j] + y[j] * c[j];
                x[j] = turned;
            }
            out[k] = sum;
        }
        return out;
    }

    // ------------------------------------------------------------------ measuring

    private static final com.sun.management.ThreadMXBean THREADS =
            (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();

    static void measure(String name, int rounds, DoubleSupplier task) {
        double[] ms = new double[rounds];
        double check = 0;
        long bytes = 0;
        for (int i = 0; i < 2 * rounds; i++) {
            long b = THREADS.getCurrentThreadAllocatedBytes(), t = System.nanoTime();
            check = task.getAsDouble();
            t = System.nanoTime() - t;
            bytes = THREADS.getCurrentThreadAllocatedBytes() - b;
            if (i >= rounds) ms[i - rounds] = t / 1e6;
        }
        Arrays.sort(ms);
        System.out.printf("%-34s %9.1f ms  %12s allocated   (check %.6g)%n", name, ms[rounds / 2], size(bytes), check);
    }

    static String size(long bytes) {
        return bytes < 100_000 ? bytes + " B" : bytes < 1e9 ? "%.1f MB".formatted(bytes / 1e6) : "%.2f GB".formatted(bytes / 1e9);
    }

    /** Bytes per element that stay on the heap; the second of two runs, so that earlier garbage does not count. */
    static double perElement(int n, java.util.function.Supplier<Object> make) {
        var memory = ManagementFactory.getMemoryMXBean();
        long used = 0;
        for (int round = 0; round < 2; round++) {
            for (int i = 0; i < 3; i++) System.gc();
            long before = memory.getHeapMemoryUsage().getUsed();
            Object keep = make.get();
            for (int i = 0; i < 3; i++) System.gc();
            used = memory.getHeapMemoryUsage().getUsed() - before;
            java.lang.ref.Reference.reachabilityFence(keep);
        }
        return used / (double) n;
    }

    value record FloatPair(float re, float im) { }
    value record ShortPair(short re, short im) { }

    static void run(Path spectra) throws Exception {
        System.out.println("1. One picture, 800 x 800 pixels, one thread: every pixel walks through the graph");
        measure("   record (identity)", 9, () -> picture(Bench::walkIdentity));
        measure("   value record", 9, () -> picture(Bench::walkValue));
        measure("   doubles, unrolled by hand", 9, () -> picture(Bench::walkByHand));

        System.out.println("2. 1000 time steps, 35,029 frequencies, one thread");
        Echo all = Echo.of(spectra.resolve("n7_s12_P2_h0.015_d7.0_L10000_slepc.json"));
        Echo echo = new Echo(all.frequencies(), all.weights(), new double[0]);
        measure("   Math.cos in a loop", 5, () -> cosines(echo.frequencies(), echo.weights(), 1.5, 0.005, 1000)[500]);
        measure("   clock hands, plain loop", 9, () -> plainHands(echo.frequencies(), echo.weights(), 1.5, 0.005, 1000)[500]);
        measure("   clock hands, Vector API", 9, () -> echo.listen(1.5, 0.005, 1000)[500]);

        int n = 5_000_000;
        System.out.println("3. Memory of an array with 5 million different elements, bytes per element");
        System.out.printf("   record (two doubles)        %5.1f%n", perElement(n, () -> { var a = new Point[n]; Arrays.setAll(a, i -> new Point(i, -i)); return a; }));
        System.out.printf("   value record (two doubles)  %5.1f%n", perElement(n, () -> { var a = new Value[n]; Arrays.setAll(a, i -> new Value(i, -i)); return a; }));
        System.out.printf("   value record (two floats)   %5.1f%n", perElement(n, () -> { var a = new FloatPair[n]; Arrays.setAll(a, i -> new FloatPair(i, -i)); return a; }));
        System.out.printf("   value record (two shorts)   %5.1f%n", perElement(n, () -> { var a = new ShortPair[n]; Arrays.setAll(a, i -> new ShortPair((short) i, (short) -i)); return a; }));
    }
}
