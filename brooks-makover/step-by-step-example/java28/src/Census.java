import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;

/**
 * Do the loop counts always give the graph away? An exact check of all graphs with given cusps, without any sound.
 *
 * A graph and its mirror image always have the same counts, so they form one class. Classes with equal counts
 * are compared up to longer and longer loops, until every class is alone.
 */
final class Census {

    record Case(RibbonGraph graph, int size) {}

    static void run(int... cusps) throws Exception {
        var suspects = new Detective(cusps).suspects();
        List<Case> open = suspects.parallelStream().map(g -> {
            RibbonGraph mirror = g.mirrored().canonical();
            int order = java.util.Arrays.compare(g.wire(), mirror.wire());
            return order > 0 ? null : new Case(g, order == 0 ? 1 : 2);
        }).filter(c -> c != null).toList();
        IO.println("%,d graphs, %,d up to mirror image".formatted(suspects.size(), open.size()));

        for (int trace : new int[] {18, 26, 40, 60, 61}) {
            var groups = new HashMap<List<Integer>, List<Case>>();
            var counts = open.parallelStream().map(c -> java.util.Arrays.stream(c.graph.echoes(trace)).boxed().toList()).toList();
            for (int i = 0; i < open.size(); i++) groups.computeIfAbsent(counts.get(i), k -> new ArrayList<>()).add(open.get(i));
            open = groups.values().stream().filter(g -> g.size() > 1).flatMap(List::stream).toList();
            int left = open.stream().mapToInt(Case::size).sum();
            IO.println("traces up to %2d: %,6d graphs determined, %,5d open".formatted(trace, suspects.size() - left, left));
            if (trace == 60) for (Case c : open) IO.println("   trace 61: " + c.graph.echoes(61)[61] + " loops   " + c.graph);
        }
    }
}
