/** z -> (az + b) / (cz + d): every rigid motion of the hyperbolic plane is one of these. */
value record Moebius(Cx a, Cx b, Cx c, Cx d) {

    /** The half-turn about the midpoint of side 0 of the central ideal triangle: z -> (1 - 2z) / (2 - z). */
    static final Moebius HALF_TURN =
            new Moebius(new Cx(-2, 0), Cx.ONE, new Cx(-1, 0), new Cx(2, 0));

    static Moebius rotation(Cx unit) { return new Moebius(unit, Cx.ZERO, Cx.ZERO, Cx.ONE); }

    /** The translation that moves the centre of the disk to p. */
    static Moebius moveCentreTo(Cx p) { return new Moebius(Cx.ONE, p, p.conj(), Cx.ONE); }

    Cx apply(Cx z) { return a.times(z).plus(b).over(c.times(z).plus(d)); }

    /** First this map, then the other one. */
    Moebius then(Moebius o) {
        return new Moebius(o.a.times(a).plus(o.b.times(c)), o.a.times(b).plus(o.b.times(d)),
                           o.c.times(a).plus(o.d.times(c)), o.c.times(b).plus(o.d.times(d)));
    }

    /** |trace| after normalising the determinant to one; 2 arcosh(trace / 2) is the translation length. */
    double trace() {
        Cx det = a.times(d).minus(b.times(c));
        return a.plus(d).over(det.sqrt()).abs();
    }

    /** The two fixed points on the unit circle, repelling one first. */
    Cx[] fixedPoints() {
        Cx p = a.minus(d), root = p.times(p).plus(b.times(c).times(4)).sqrt(), twoC = c.times(2);
        Cx z = p.plus(root).over(twoC), w = p.minus(root).over(twoC);
        double speed = c.times(z).plus(d).norm2() / a.times(d).minus(b.times(c)).abs();   // 1 / |derivative at z|
        return speed > 1 ? new Cx[] {w, z} : new Cx[] {z, w};
    }
}
