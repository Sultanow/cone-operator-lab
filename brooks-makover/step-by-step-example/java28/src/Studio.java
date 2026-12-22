import java.util.SplittableRandom;

/** A small path tracer: two soft boxes, a dim dome, diffuse bounces and a glossy coat. */
record Studio(Scene scene, Vec3 eye, Vec3 target, Vec3 up, double zoom, int width, int height) {

    /** A square lamp that faces the origin. */
    value record Lamp(Vec3 centre, double size, Vec3 light) {
        Vec3 normal() { return centre.times(-1).unit(); }
        Vec3 side()   { return normal().cross(new Vec3(0.1, 1, 0.2)).unit(); }
        Vec3 point(double u, double v) {
            Vec3 s = side(), t = normal().cross(s);
            return centre.plus(s.times((u - 0.5) * size)).plus(t.times((v - 0.5) * size));
        }
        boolean seenFrom(Vec3 o, Vec3 d) {
            double facing = d.dot(normal());
            if (facing > -1e-6) return false;
            Vec3 p = o.plus(d.times(centre.minus(o).dot(normal()) / facing)).minus(centre);
            return centre.minus(o).dot(d) > 0 && Math.abs(p.dot(side())) < size / 2
                    && Math.abs(p.dot(normal().cross(side()))) < size / 2;
        }
    }

    private static final Vec3 DOME = Vec3.rgb(0x9DB4DC).times(0.42), DARK = Vec3.rgb(0x0A1424);

    Tiles.Shader shader() {
        Vec3 forward = target.minus(eye).unit(), right = forward.cross(up).unit(), top = right.cross(forward);
        Vec3 key = right.times(-3.2).plus(top.times(4.2)).plus(forward.times(-3.4));
        Vec3 rim = right.times(4.6).plus(top.times(1.2)).plus(forward.times(1.6));
        Lamp[] lamps = {new Lamp(key, 3.2, new Vec3(1, 0.95, 0.87).times(13)),
                        new Lamp(rim, 2.6, new Vec3(0.55, 0.72, 1).times(8))};
        double scale = 1 / (zoom * Math.min(width, height));
        return (x, y, sample) -> {
            var random = new SplittableRandom(((long) (y * 4096) << 32) ^ (long) (x * 4096) ^ sample * 0x9E3779B97F4A7C15L);
            Vec3 direction = forward.plus(right.times((x - width / 2.0) * scale)).plus(top.times((height / 2.0 - y) * scale));
            return radiance(eye, direction.unit(), lamps, random);
        };
    }

    private Vec3 radiance(Vec3 origin, Vec3 direction, Lamp[] lamps, SplittableRandom random) {
        Vec3 light = Vec3.ZERO, throughput = new Vec3(1, 1, 1);
        boolean mirrored = false;
        for (int bounce = 0; bounce < 5; bounce++) {
            Scene.Hit hit = scene.trace(origin, direction, Double.POSITIVE_INFINITY, false);
            if (hit.distance() == Double.POSITIVE_INFINITY) {
                Vec3 sky = bounce == 0 ? DARK : DOME;
                if (mirrored) for (Lamp l : lamps) if (l.seenFrom(origin, direction)) sky = l.light().times(0.55);
                return light.plus(throughput.times(sky));
            }
            Vec3 p = origin.plus(direction.times(hit.distance())), n = hit.normal();
            double cosine = Math.max(0, -direction.dot(n));
            double fresnel = hit.material().mirror + (1 - hit.material().mirror) * Math.pow(1 - cosine, 5);
            p = p.plus(n.times(1e-4));
            mirrored = random.nextDouble() < fresnel;
            if (mirrored) {
                boolean metal = hit.material() == Scene.Material.GOLD;
                if (metal) throughput = throughput.times(hit.material().colour.mix(new Vec3(1, 1, 1), Math.pow(1 - cosine, 5)));
                Vec3 glossy = direction.plus(n.times(2 * cosine)).plus(onSphere(random).times(metal ? 0.12 : 0.03)).unit();
                direction = glossy.dot(n) > 0 ? glossy : direction.plus(n.times(2 * cosine));
            } else {
                throughput = throughput.times(hit.material().colour);
                for (Lamp l : lamps) light = light.plus(throughput.times(direct(l, p, n, random)));
                direction = n.plus(onSphere(random).times(0.9999)).unit();     // cosine-weighted
            }
            origin = p;
        }
        return light;
    }

    private Vec3 direct(Lamp lamp, Vec3 p, Vec3 n, SplittableRandom random) {
        Vec3 to = lamp.point(random.nextDouble(), random.nextDouble()).minus(p);
        double d2 = to.dot(to), d = Math.sqrt(d2);
        Vec3 w = to.times(1 / d);
        double form = Math.max(0, w.dot(n)) * Math.max(0, -w.dot(lamp.normal())) * lamp.size() * lamp.size() / (Math.PI * d2);
        if (form <= 0 || scene.trace(p, w, d, true).distance() < d) return Vec3.ZERO;
        return lamp.light().times(form);
    }

    private static Vec3 onSphere(SplittableRandom random) {
        double z = 2 * random.nextDouble() - 1, t = 2 * Math.PI * random.nextDouble(), r = Math.sqrt(1 - z * z);
        return new Vec3(r * Math.cos(t), r * Math.sin(t), z);
    }
}
