/** A complex number. No identity, no header, no pointer: just two doubles with a name. */
value record Cx(double re, double im) {

    static final Cx ZERO = new Cx(0, 0), ONE = new Cx(1, 0);

    static Cx cis(double angle) { return new Cx(Math.cos(angle), Math.sin(angle)); }

    Cx plus(Cx o)      { return new Cx(re + o.re, im + o.im); }
    Cx minus(Cx o)     { return new Cx(re - o.re, im - o.im); }
    Cx times(Cx o)     { return new Cx(re * o.re - im * o.im, re * o.im + im * o.re); }
    Cx times(double f) { return new Cx(re * f, im * f); }
    Cx conj()          { return new Cx(re, -im); }
    double norm2()     { return re * re + im * im; }
    double abs()       { return Math.sqrt(norm2()); }

    Cx over(Cx o) {
        double n = o.norm2();
        return new Cx((re * o.re + im * o.im) / n, (im * o.re - re * o.im) / n);
    }

    Cx sqrt() {
        double r = abs(), a = Math.sqrt(Math.max(0, (r + re) / 2)), b = Math.sqrt(Math.max(0, (r - re) / 2));
        return new Cx(a, im < 0 ? -b : b);
    }
}
