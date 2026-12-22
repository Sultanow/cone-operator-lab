import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.StructuredTaskScope;
import java.util.concurrent.StructuredTaskScope.Joiner;

/**
 * Builds every cubic ribbon graph with prescribed cusp lengths.
 *
 * The cusps are known, so the always-turn-left tours are known: face[] is a fixed permutation of the sockets.
 * What is missing is the wiring. A partial wiring is extended wire by wire; whenever two corners of a triangle
 * are known, the third wire is forced. Start: the shortest cusp. A cusp that is met for the first time
 * is entered at its first socket, because its numbering is arbitrary.
 */
final class Detective {

    private final int[] face, faceBack, cuspOf, firstOf;

    Detective(int... cusps) {
        cusps = Arrays.stream(cusps).sorted().toArray();
        int n = Arrays.stream(cusps).sum();
        face = new int[n];
        faceBack = new int[n];
        cuspOf = new int[n];
        firstOf = new int[cusps.length];
        for (int c = 0, first = 0; c < cusps.length; first += cusps[c++]) {
            firstOf[c] = first;
            for (int i = 0; i < cusps[c]; i++) {
                int s = first + i, t = first + (i + 1) % cusps[c];
                face[s] = t;
                faceBack[t] = s;
                cuspOf[s] = c;
            }
        }
    }

    /** All graphs with these cusps, up to renumbering. One subtask per choice of the first wire. */
    Set<RibbonGraph> suspects() throws ExecutionException, InterruptedException {
        try (var scope = StructuredTaskScope.open(Joiner.<Set<RibbonGraph>>allSuccessfulOrThrow())) {
            for (int s = 1; s < face.length; s++) {
                int partner = s;
                scope.fork(() -> new Search().startingWith(partner));
            }
            var all = new HashSet<RibbonGraph>();
            scope.join().forEach(all::addAll);
            return all;
        }
    }

    private final class Search {
        final int[] wire = new int[face.length], trail = new int[face.length];
        final Set<RibbonGraph> found = new HashSet<>();
        int glued;

        Set<RibbonGraph> startingWith(int partner) {
            Arrays.fill(wire, -1);
            tryWire(0, partner, 1);
            return found;
        }

        void tryWire(int p, int q, int touched) {
            int cusp = 1 << cuspOf[q], mark = glued;
            boolean fresh = (touched & cusp) == 0;
            if (fresh && q != firstOf[cuspOf[q]]) return;
            if (glue(p, q)) extend(touched | cusp);
            while (glued > mark) {                                    // backtrack
                int s = trail[--glued];
                wire[wire[s]] = -1;
                wire[s] = -1;
            }
        }

        void extend(int touched) {
            for (int p = 0; p < wire.length; p++) {
                if (wire[p] >= 0 || (touched >> cuspOf[p] & 1) == 0) continue;
                for (int q = 0; q < wire.length; q++) if (wire[q] < 0 && q != p) tryWire(p, q, touched);
                return;
            }
            if (2 * glued == wire.length) found.add(toRibbonGraph().canonical());
        }

        /** Plugs in one wire and everything it forces; false on a contradiction. */
        boolean glue(int p, int q) {
            if (wire[p] == q) return true;
            if (p == q || wire[p] >= 0 || wire[q] >= 0) return false;
            wire[p] = q;
            wire[q] = p;
            trail[glued++] = p;
            return closeTriangle(faceBack[p]) && closeTriangle(faceBack[q]);
        }

        /** next(x) = wire[face[x]] must run around a triangle: x -> y -> z -> x. */
        boolean closeTriangle(int x) {
            int y = wire[face[x]];
            if (y == x) return false;
            int z = wire[face[y]];
            if (z >= 0) return z != x && glue(face[z], x);
            return wire[x] < 0 || glue(face[y], faceBack[wire[x]]);
        }

        RibbonGraph toRibbonGraph() {
            int n = wire.length, used = 0;
            int[] label = new int[n], result = new int[n];
            Arrays.fill(label, -1);
            for (int s = 0; s < n; s++) {
                for (int x = s; label[x] < 0; x = wire[face[x]]) label[x] = used++;
            }
            for (int s = 0; s < n; s++) result[label[s]] = label[wire[s]];
            return new RibbonGraph(result);
        }
    }

    /** Crosses out every suspect whose number of loops differs from what was heard, one echo at a time. */
    static List<RibbonGraph> interrogate(Set<RibbonGraph> suspects, int[] heard, List<Integer> remaining) {
        List<RibbonGraph> left = new ArrayList<>(suspects);
        remaining.add(left.size());
        for (int m = 3; m < heard.length; m++) {
            int trace = m;
            left = left.parallelStream().filter(g -> g.echoes(trace)[trace] == heard[trace]).toList();
            remaining.add(left.size());
        }
        return left;
    }
}
