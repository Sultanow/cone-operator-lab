import java.util.Map;

/**
 * What an inhabitant of the surface sees: the hyperbolic plane, tiled by endless copies of the 14 triangles.
 * Every pixel is a walk through the ribbon graph.
 */
final class Atlas {

    /** A geodesic of the disk model: the arc of a circle that meets the unit circle at right angles. */
    value record Geodesic(Cx centre, double radius) {
        static Geodesic between(Cx u, Cx v) {
            Cx c = u.times(v).times(2).over(u.plus(v));
            return new Geodesic(c, Math.sqrt(c.norm2() - 1));
        }
        /** sinh of the signed distance of z from this geodesic; negative on the far side. */
        double side(Cx z) {
            double dot = z.re() * centre.re() + z.im() * centre.im();
            return (z.norm2() - 2 * dot + 1) / (radius * (1 - z.norm2()));
        }
    }

    private static final double SQRT3 = Math.sqrt(3);
    private static final Cx[] TURN = {Cx.ONE, Cx.cis(-2 * Math.PI / 3), Cx.cis(-4 * Math.PI / 3)};
    private static final Cx[] TURN_BACK = {TURN[0].conj(), TURN[1].conj(), TURN[2].conj()};
    private static final Cx[] CORNER = {Cx.cis(-Math.PI / 3), Cx.cis(-Math.PI), Cx.cis(-5 * Math.PI / 3)};
    private static final Geodesic SIDE = new Geodesic(new Cx(2, 0), SQRT3);

    private static final Map<Integer, Vec3> COLOUR = Map.of(
            24, Vec3.rgb(0x2F7FE0), 14, Vec3.rgb(0xF08A24), 4, Vec3.rgb(0x27B36A));
    private static final Vec3 CORE = Vec3.rgb(0xFFF6DF), INK = Vec3.rgb(0x06101F), GOLD = Vec3.rgb(0xFFE27A);

    private final int[] wire;
    private final Vec3[] cornerColour;
    private final Geodesic[] loop;                     // the short closed geodesic through triangle v, if any

    Atlas(RibbonGraph graph) {
        wire = graph.wire();
        int[] cusp = graph.cuspOf(), length = new int[wire.length];
        for (int c : cusp) length[c]++;
        cornerColour = new Vec3[wire.length];
        for (int s = 0; s < wire.length; s++) cornerColour[s] = COLOUR.getOrDefault(length[cusp[s]], CORE);
        loop = new Geodesic[wire.length / 3];
    }

    /** The change of coordinates when we leave a triangle through socket s and enter its neighbour. */
    Moebius crossing(int s) {
        return Moebius.rotation(TURN_BACK[s % 3]).then(Moebius.HALF_TURN).then(Moebius.rotation(TURN[wire[s] % 3]));
    }

    /** Marks the closed geodesic that leaves two triangles through these sockets in turn; returns its axis. */
    Cx[] markLoop(int s, int t) {
        Cx[] axis = crossing(s).then(crossing(t)).fixedPoints();
        Cx[] next = crossing(t).then(crossing(s)).fixedPoints();
        loop[s / 3] = Geodesic.between(axis[0], axis[1]);
        loop[t / 3] = Geodesic.between(next[0], next[1]);
        return axis;
    }

    /** The heart of the picture: cross sides until the point lies in the current triangle, then look around. */
    Vec3 colour(int triangle, Cx z) {
        int v = triangle;
        for (int step = 0; step < 400; step++) {
            int exit = -1;
            for (int s = 0; s < 3; s++) if (SIDE.side(z.times(TURN_BACK[s])) < 0) exit = s;
            if (exit < 0) break;                                      // home at last
            int entry = wire[3 * v + exit];
            z = Moebius.HALF_TURN.apply(z.times(TURN_BACK[exit])).times(TURN[entry % 3]);
            v = entry / 3;
        }
        return paint(v, z);
    }

    private Vec3 paint(int v, Cx z) {
        double height = 0, wireDistance = 1e9;
        int corner = 0;
        for (int s = 0; s < 3; s++) {
            double h = SQRT3 / 2 * (1 - z.norm2()) / z.minus(CORNER[s]).norm2();
            if (h > height) { height = h; corner = s; }
            wireDistance = Math.min(wireDistance, Math.abs(SIDE.side(z.times(TURN_BACK[s]))));
        }
        Vec3 colour;
        if (height < 1) {
            colour = CORE.times(0.62 + 0.42 * smooth((1 - height) / 0.13));
        } else {
            double depth = Math.log(height) / Math.log(2), ring = depth - Math.floor(depth);
            colour = cornerColour[3 * v + corner].times((0.50 + 0.58 * ring) * Math.exp(-0.13 * depth));
            colour = colour.mix(CORE, 0.35 * smooth(1 - (height - 1) / 0.05));
        }
        double ink = 0.008 / Math.max(1, height / 2.5);                // wires crowd together in the cusp: draw them finer
        colour = INK.mix(colour, smooth((wireDistance - ink) / (1.5 * ink)));
        if (loop[v] != null) {
            double d = Math.abs(loop[v].side(z));
            colour = colour.plus(GOLD.times(0.55 * Math.exp(-d * d / 0.006)));
            colour = GOLD.times(1.25).mix(colour, smooth((d - 0.022) / 0.012));
        }
        return colour;
    }

    private static double smooth(double t) {
        t = Math.clamp(t, 0, 1);
        return t * t * (3 - 2 * t);
    }

    /** A camera that has flown the distance t along an axis; the flight direction points up. */
    static Moebius camera(Cx[] axis, double t) {
        Cx middle = axis[0].plus(axis[1]);
        double half = Math.acos(Math.clamp(middle.abs() / 2, 0, 1));
        Cx foot = middle.times(1 / middle.abs()).times((1 - Math.sin(half)) / Math.cos(half));
        Cx heading = new Moebius(Cx.ONE, foot.times(-1), foot.conj().times(-1), Cx.ONE).apply(axis[1]);
        return Moebius.rotation(new Cx(0, -1))
                .then(Moebius.moveCentreTo(new Cx(Math.tanh(t / 2), 0)))
                .then(Moebius.rotation(heading.times(1 / heading.abs())))
                .then(Moebius.moveCentreTo(foot));
    }

    /** A round view of the whole plane, seen from triangle v through the given camera. */
    Tiles.Shader disk(int width, int height, int v, Moebius camera) {
        double scale = 2.08 / Math.min(width, height);
        return (x, y, _) -> {
            Cx w = new Cx((x - width / 2.0) * scale, (height / 2.0 - y) * scale);
            double r = w.abs();
            if (r >= 0.9999) return INK.times(1 + 2 * Math.exp(-(r - 1) * 60));
            return INK.mix(colour(v, camera.apply(w)), smooth((1 - r) / 0.004));
        };
    }
}
