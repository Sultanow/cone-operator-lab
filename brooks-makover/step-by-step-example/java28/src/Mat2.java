/** A 2x2 integer matrix. Products of LEFT and RIGHT spell out closed walks through the graph. */
value record Mat2(long a, long b, long c, long d) {

    static final Mat2 ONE   = new Mat2(1, 0, 0, 1);
    static final Mat2 LEFT  = new Mat2(1, 1, 0, 1);
    static final Mat2 RIGHT = new Mat2(1, 0, 1, 1);

    Mat2 times(Mat2 o) {
        return new Mat2(a * o.a + b * o.c, a * o.b + b * o.d, c * o.a + d * o.c, c * o.b + d * o.d);
    }

    long trace() { return a + d; }
}
