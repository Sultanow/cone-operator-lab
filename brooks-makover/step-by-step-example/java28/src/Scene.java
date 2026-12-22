import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** A triangle soup with smooth normals, one material per triangle and a bounding-volume tree on top. */
final class Scene {

    enum Material {
        PORCELAIN(0xF4EEE2, 0.05), BLUE(0x1F6FD8, 0.06), ORANGE(0xF07E16, 0.06), GREEN(0x17A35C, 0.06),
        WIRE(0x1A1D26, 0.05), GOLD(0xFFC23D, 0.55), CUT(0xD8232A, 0.05), FLOOR(0x0C1626, 0.05);

        final Vec3 colour;
        final double mirror;                                          // reflectance at normal incidence

        Material(int hex, double mirror) {
            this.colour = Vec3.rgb(hex);
            this.mirror = mirror;
        }

        static Material of(String group) {
            return switch (group.split("_")[0]) {
                case "cusp24" -> BLUE;
                case "cusp14" -> ORANGE;
                case "cusp4"  -> GREEN;
                case "ideal"  -> WIRE;
                case "loop"   -> GOLD;
                case "cut"    -> CUT;
                default       -> PORCELAIN;
            };
        }
    }

    /** Where a ray hit the surface: distance, smooth normal, material. */
    value record Hit(double distance, Vec3 normal, Material material) { }

    private final List<Vec3> points = new ArrayList<>();
    private final List<int[]> triangles = new ArrayList<>();
    private final List<Material> materials = new ArrayList<>();

    private double[] corner;                                          // 9 doubles per triangle: a, b - a, c - a
    private Vec3[] normals;
    private int[] order, left, first, count;
    private double[] box;                                             // 6 doubles per tree node
    private int nodes;

    // ------------------------------------------------------------------ building the scene

    static Scene load(Path obj) throws IOException {
        var scene = new Scene();
        var material = Material.PORCELAIN;
        var curve = 0.0;
        var sphere = false;
        for (String line : Files.readAllLines(obj)) {
            String[] f = line.split(" ");
            switch (f[0]) {
                case "v" -> scene.points.add(new Vec3(Double.parseDouble(f[1]), Double.parseDouble(f[2]),
                                                      Double.parseDouble(f[3])));
                case "g" -> {
                    material = Material.of(f[1]);
                    sphere = f[1].equals("core");
                    curve = material == Material.GOLD ? 0.016 : material == Material.CUT ? 0.008 : 0.0055;
                }
                case "f" -> {
                    if (sphere) scene.patch(index(f[1]), index(f[2]), index(f[3]));
                    else scene.triangle(index(f[1]), index(f[2]), index(f[3]), material);
                }
                case "l" -> scene.tube(f, curve, material);
                default  -> { }
            }
        }
        return scene.finish();
    }

    private static int index(String s) { return Integer.parseInt(s) - 1; }

    private void triangle(int a, int b, int c, Material m) {
        triangles.add(new int[] {a, b, c});
        materials.add(m);
    }

    /** A piece of the core: bisect the longest edge until the flat triangle is indistinguishable from the sphere. */
    private void patch(int a, int b, int c) {
        double ab = gap(a, b), bc = gap(b, c), ca = gap(c, a), longest = Math.max(ab, Math.max(bc, ca));
        if (longest < 0.02) triangle(a, b, c, Material.PORCELAIN);
        else if (longest == bc) patch(b, c, a);
        else if (longest == ca) patch(c, a, b);
        else {
            points.add(points.get(a).plus(points.get(b)).unit());
            int m = points.size() - 1;
            patch(a, m, c);
            patch(m, b, c);
        }
    }

    private double gap(int a, int b) { return points.get(a).minus(points.get(b)).length(); }

    /** Sweeps an octagon along a polyline. */
    private void tube(String[] ids, double radius, Material m) {
        int n = ids.length - 1, sides = 8, base = points.size();
        boolean closed = ids[1].equals(ids[n]);
        Vec3 u = null;
        for (int i = 1; i <= n; i++) {
            Vec3 p = points.get(index(ids[i]));
            Vec3 before = points.get(index(ids[i > 1 ? i - 1 : closed ? n - 1 : 1]));
            Vec3 after = points.get(index(ids[i < n ? i + 1 : closed ? 2 : n]));
            Vec3 along = after.minus(before).unit();
            Vec3 seed = u != null ? u : Math.abs(along.x()) < 0.8 ? new Vec3(1, 0, 0) : new Vec3(0, 1, 0);
            u = seed.minus(along.times(seed.dot(along))).unit();
            Vec3 v = along.cross(u);
            for (int k = 0; k < sides; k++) {
                double t = 2 * Math.PI * k / sides;
                points.add(p.plus(u.times(radius * Math.cos(t))).plus(v.times(radius * Math.sin(t))));
            }
            if (i == 1) continue;
            for (int k = 0; k < sides; k++) {
                int a = base + (i - 2) * sides + k, b = base + (i - 2) * sides + (k + 1) % sides;
                triangle(a, b, b + sides, m);
                triangle(a, b + sides, a + sides, m);
            }
        }
    }

    private Scene finish() {
        int n = triangles.size();
        corner = new double[9 * n];
        var sums = new Vec3[points.size()];
        java.util.Arrays.fill(sums, Vec3.ZERO);
        for (int i = 0; i < n; i++) {
            int[] t = triangles.get(i);
            Vec3 a = points.get(t[0]), e = points.get(t[1]).minus(a), f = points.get(t[2]).minus(a);
            put(9 * i, a); put(9 * i + 3, e); put(9 * i + 6, f);
            Vec3 normal = e.cross(f);
            for (int v : t) sums[v] = sums[v].plus(normal);
        }
        normals = sums;
        for (int v = 0; v < sums.length; v++) {
            Vec3 p = points.get(v);
            boolean onSphere = Math.abs(p.length() - 1) < 2e-5;       // the core is a perfect sphere
            normals[v] = onSphere ? p : sums[v].length() > 0 ? sums[v].unit() : new Vec3(0, 0, 1);
        }
        order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        left = new int[2 * n]; first = new int[2 * n]; count = new int[2 * n]; box = new double[12 * n];
        split(nodes++, 0, n);
        return this;
    }

    private void put(int at, Vec3 v) { corner[at] = v.x(); corner[at + 1] = v.y(); corner[at + 2] = v.z(); }

    private double centre(int t, int axis) {
        return corner[9 * t + axis] + (corner[9 * t + 3 + axis] + corner[9 * t + 6 + axis]) / 3;
    }

    /** Median split along the longest axis: simple, balanced, good enough for a surface. */
    private void split(int node, int from, int to) {
        for (int axis = 0; axis < 3; axis++) {
            double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
            for (int i = from; i < to; i++) {
                int t = 9 * order[i] + axis;
                double a = corner[t], b = a + corner[t + 3], c = a + corner[t + 6];
                lo = Math.min(lo, Math.min(a, Math.min(b, c)));
                hi = Math.max(hi, Math.max(a, Math.max(b, c)));
            }
            box[6 * node + axis] = lo - 1e-9;
            box[6 * node + 3 + axis] = hi + 1e-9;
        }
        first[node] = from;
        count[node] = to - from;
        if (to - from <= 4) return;
        int longest = 0;
        for (int axis = 1; axis < 3; axis++) if (extent(node, axis) > extent(node, longest)) longest = axis;
        select(from, to - 1, (from + to) / 2, longest);
        int child = nodes;
        nodes += 2;
        left[node] = child;
        count[node] = 0;
        split(child, from, (from + to) / 2);
        split(child + 1, (from + to) / 2, to);
    }

    private double extent(int node, int axis) { return box[6 * node + 3 + axis] - box[6 * node + axis]; }

    private void select(int lo, int hi, int k, int axis) {
        while (lo < hi) {
            double pivot = centre(order[(lo + hi) / 2], axis);
            int i = lo, j = hi;
            while (i <= j) {
                while (centre(order[i], axis) < pivot) i++;
                while (centre(order[j], axis) > pivot) j--;
                if (i <= j) { int t = order[i]; order[i++] = order[j]; order[j--] = t; }
            }
            if (k <= j) hi = j; else if (k >= i) lo = i; else return;
        }
    }

    // ------------------------------------------------------------------ shooting rays

    /** Distance at which the ray enters the box of a node, MAX_VALUE if it misses. */
    private double enter(int node, double ox, double oy, double oz, double ix, double iy, double iz, double best) {
        int b = 6 * node;
        double x0 = (box[b] - ox) * ix, x1 = (box[b + 3] - ox) * ix;
        double y0 = (box[b + 1] - oy) * iy, y1 = (box[b + 4] - oy) * iy;
        double z0 = (box[b + 2] - oz) * iz, z1 = (box[b + 5] - oz) * iz;
        double near = Math.max(Math.max(Math.min(x0, x1), Math.min(y0, y1)), Math.max(Math.min(z0, z1), 0));
        double far = Math.min(Math.min(Math.max(x0, x1), Math.max(y0, y1)), Math.min(Math.max(z0, z1), best));
        return near <= far ? near : Double.MAX_VALUE;
    }

    /** The closest hit, or a hit at infinity. With anyHit the search stops at the first obstacle before limit. */
    Hit trace(Vec3 origin, Vec3 direction, double limit, boolean anyHit) {
        double ox = origin.x(), oy = origin.y(), oz = origin.z();
        double dx = direction.x(), dy = direction.y(), dz = direction.z();
        double ix = 1 / dx, iy = 1 / dy, iz = 1 / dz, best = limit, bestU = 0, bestV = 0;
        int hit = -1, top = 0;
        int[] stack = new int[64];
        stack[top++] = 0;
        while (top > 0) {
            int node = stack[--top];
            if (enter(node, ox, oy, oz, ix, iy, iz, best) == Double.MAX_VALUE) continue;
            if (count[node] == 0) {                                   // inner node: visit the nearer child first
                int l = left[node], r = l + 1;
                double dl = enter(l, ox, oy, oz, ix, iy, iz, best), dr = enter(r, ox, oy, oz, ix, iy, iz, best);
                if (dl > dr) { int s = l; l = r; r = s; double d = dl; dl = dr; dr = d; }
                if (dr < Double.MAX_VALUE) stack[top++] = r;
                if (dl < Double.MAX_VALUE) stack[top++] = l;
                continue;
            }
            for (int i = first[node], end = i + count[node]; i < end; i++) {
                int t = 9 * order[i];                                 // Moeller-Trumbore
                double ex = corner[t + 3], ey = corner[t + 4], ez = corner[t + 5];
                double fx = corner[t + 6], fy = corner[t + 7], fz = corner[t + 8];
                double px = dy * fz - dz * fy, py = dz * fx - dx * fz, pz = dx * fy - dy * fx;
                double det = ex * px + ey * py + ez * pz;
                if (Math.abs(det) < 1e-18) continue;
                double sx = ox - corner[t], sy = oy - corner[t + 1], sz = oz - corner[t + 2];
                double u = (sx * px + sy * py + sz * pz) / det;
                if (u < 0 || u > 1) continue;
                double qx = sy * ez - sz * ey, qy = sz * ex - sx * ez, qz = sx * ey - sy * ex;
                double v = (dx * qx + dy * qy + dz * qz) / det;
                if (v < 0 || u + v > 1) continue;
                double d = (fx * qx + fy * qy + fz * qz) / det;
                if (d > 1e-5 && d < best) { best = d; hit = order[i]; bestU = u; bestV = v; if (anyHit) break; }
            }
            if (anyHit && hit >= 0) break;
        }
        if (hit < 0) return new Hit(Double.POSITIVE_INFINITY, Vec3.ZERO, Material.FLOOR);
        int[] t = triangles.get(hit);
        Vec3 normal = normals[t[0]].times(1 - bestU - bestV).plus(normals[t[1]].times(bestU))
                                   .plus(normals[t[2]].times(bestV)).unit();
        return new Hit(best, normal.dot(direction) > 0 ? normal.times(-1) : normal, materials.get(hit));
    }
}
