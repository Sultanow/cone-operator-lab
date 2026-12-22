import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * A cubic ribbon graph: node v owns the three sockets 3v, 3v+1, 3v+2 in cyclic order, and
 * wire[s] is the socket at the other end of the wire plugged into socket s.
 * In the paper, sockets are darts, wire is the involution tau, left() is sigma.
 */
record RibbonGraph(int... wire) {

    /** The worked example of "Hearing the Graph?": n = 7, seed 12. */
    static final RibbonGraph SEED_12 = of(0,29, 1,6, 2,4, 3,17, 5,21, 7,15, 8,23, 9,14, 10,27, 11,33, 12,41,
            13,39, 16,35, 18,32, 19,30, 20,37, 22,36, 24,31, 25,38, 26,34, 28,40);

    /** The reference graph: n = 7, seed 5946. Same cusps, same area, different wiring. */
    static final RibbonGraph SEED_5946 = of(0,16, 1,18, 2,22, 3,13, 4,41, 5,7, 6,36, 8,27, 9,17, 10,29, 11,40,
            12,25, 14,28, 15,32, 19,31, 20,38, 21,24, 23,34, 26,30, 33,37, 35,39);

    static RibbonGraph of(int... pairs) {
        int[] wire = new int[pairs.length];
        for (int i = 0; i < pairs.length; i += 2) {
            wire[pairs[i]] = pairs[i + 1];
            wire[pairs[i + 1]] = pairs[i];
        }
        return new RibbonGraph(wire);
    }

    static int left(int s)  { return s % 3 == 2 ? s - 2 : s + 1; }
    static int right(int s) { return s % 3 == 0 ? s + 2 : s - 1; }

    /** cuspOf[s]: which always-turn-left tour passes the corner between sockets s and left(s). */
    int[] cuspOf() {
        int[] cusp = new int[wire.length];
        Arrays.fill(cusp, -1);
        int id = 0;
        for (int s = 0; s < wire.length; s++) {
            if (cusp[s] >= 0) continue;
            for (int x = s; cusp[x] < 0; x = wire[left(x)]) cusp[x] = id;
            id++;
        }
        return cusp;
    }

    /** Lengths of the always-turn-left tours, longest first. Each tour closes up to one cusp. */
    List<Integer> cusps() {
        int[] cusp = cuspOf(), length = new int[wire.length];
        for (int id : cusp) length[id]++;
        return Arrays.stream(length).filter(k -> k > 0).boxed().sorted((x, y) -> y - x).toList();
    }

    /** Euler: V - E + F = 2 - 2g with V cusps, E wires and F triangles. */
    int genus() {
        int v = cusps().size(), e = wire.length / 2, f = wire.length / 3;
        return (2 - (v - e + f)) / 2;
    }

    // ------------------------------------------------------------------ closed walks = echoes

    /** echoes(M)[m] is the number of closed loops with trace m, for 3 <= m <= M. Exact integer arithmetic. */
    int[] echoes(int maxTrace) {
        int[] count = new int[maxTrace + 1], path = new int[maxTrace];
        for (int s = 0; s < wire.length; s++) walk(s, s, Mat2.ONE, path, 0, count);
        for (int m = 0; m <= maxTrace; m++) count[m] /= 2;            // every loop is found in both directions
        return count;
    }

    private void walk(int start, int exit, Mat2 word, int[] path, int length, int[] count) {
        path[length++] = exit;
        int entry = wire[exit];
        turn(start, left(entry), word.times(Mat2.LEFT), path, length, count);
        turn(start, right(entry), word.times(Mat2.RIGHT), path, length, count);
    }

    private void turn(int start, int next, Mat2 word, int[] path, int length, int[] count) {
        int trace = (int) word.trace();
        if (trace >= count.length) return;                            // too long: traces never shrink again
        if (next == start && trace > 2 && isCanonical(path, length)) count[trace]++;
        if (next >= start && length < count.length - 2) walk(start, next, word, path, length, count);
    }

    /** True if the walk is its own smallest rotation and not a repetition of a shorter walk. */
    private static boolean isCanonical(int[] path, int n) {
        for (int r = 1; r < n; r++) {
            int i = 0;
            while (i < n && path[i] == path[(r + i) % n]) i++;
            if (i == n || path[(r + i) % n] < path[i]) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------ comparing graphs

    /** The same graph with the cyclic order at every node reversed. */
    RibbonGraph mirrored() {
        int[] w = new int[wire.length];
        for (int s = 0; s < w.length; s++) w[flip(s)] = flip(wire[s]);
        return new RibbonGraph(w);
    }

    private static int flip(int s) { return s - s % 3 + 2 - s % 3; }

    /** Renumbers nodes and sockets by a walk from every possible start and keeps the smallest result. */
    RibbonGraph canonical() {
        int n = wire.length;
        int[] best = null, code = new int[n], label = new int[n], order = new int[n];
        for (int start = 0; start < n; start++) {
            Arrays.fill(label, -1);
            int used = visit(start, 0, label, order);
            int verdict = best == null ? -1 : 0;
            for (int i = 0; i < n && verdict <= 0; i++) {
                int other = wire[order[i]];
                if (label[other] < 0) used = visit(other, used, label, order);
                code[i] = label[other];
                if (verdict == 0) verdict = Integer.compare(code[i], best[i]);
            }
            if (verdict < 0) best = code.clone();
        }
        return new RibbonGraph(best);
    }

    private static int visit(int s, int used, int[] label, int[] order) {
        for (int i = 0; i < 3; i++, s = left(s)) {
            label[s] = used;
            order[used++] = s;
        }
        return used;
    }

    @Override public boolean equals(Object o) { return o instanceof RibbonGraph(int[] w) && Arrays.equals(wire, w); }
    @Override public int hashCode() { return Arrays.hashCode(wire); }

    @Override public String toString() {
        var pairs = new ArrayList<String>();
        for (int s = 0; s < wire.length; s++) if (s < wire[s]) pairs.add(s + "-" + wire[s]);
        return String.join(" ", pairs);
    }
}
