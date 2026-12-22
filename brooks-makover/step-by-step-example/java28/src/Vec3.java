/** A point, a direction or a colour. */
value record Vec3(double x, double y, double z) {

    static final Vec3 ZERO = new Vec3(0, 0, 0);

    /** An sRGB hex colour converted to linear light. */
    static Vec3 rgb(int hex) {
        return new Vec3(linear(hex >> 16 & 255), linear(hex >> 8 & 255), linear(hex & 255));
    }

    private static double linear(int c) { return Math.pow(c / 255.0, 2.2); }

    Vec3 plus(Vec3 o)      { return new Vec3(x + o.x, y + o.y, z + o.z); }
    Vec3 minus(Vec3 o)     { return new Vec3(x - o.x, y - o.y, z - o.z); }
    Vec3 times(double f)   { return new Vec3(x * f, y * f, z * f); }
    Vec3 times(Vec3 o)     { return new Vec3(x * o.x, y * o.y, z * o.z); }
    Vec3 cross(Vec3 o)     { return new Vec3(y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x); }
    double dot(Vec3 o)     { return x * o.x + y * o.y + z * o.z; }
    double length()        { return Math.sqrt(dot(this)); }
    Vec3 unit()            { return times(1 / length()); }
    Vec3 mix(Vec3 o, double t) { return times(1 - t).plus(o.times(t)); }

    /** Linear light to a packed sRGB pixel, with a soft shoulder instead of hard clipping. */
    int toPixel() { return channel(x) << 16 | channel(y) << 8 | channel(z); }

    private static int channel(double v) {
        double t = v < 0.7 ? Math.max(0, v) : 1 - 0.3 * Math.exp(-(v - 0.7) / 0.3);
        return (int) Math.min(255, 255 * Math.pow(t, 1 / 2.2) + 0.5);
    }
}
