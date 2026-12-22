import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.GradientPaint;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Line2D;
import java.awt.geom.Path2D;
import java.awt.image.BufferedImage;
import java.util.List;
import java.util.Locale;

/** Two panels over one time axis: what was heard, and how many graphs are still possible after each echo. */
final class EchoChart {

    private static final Color NIGHT = new Color(0x0A1424), GRID = new Color(0x24344F), DIM = new Color(0x8FA3C2),
            TEXT = new Color(0xEEF3FB), GOLD = new Color(0xFFC94D), CYAN = new Color(0x5CC8FF);
    private static final int WIDTH = 2400, HEIGHT = 1560, LEFT = 190, RIGHT = 2330;
    private static final int TOP_1 = 190, BASE_1 = 890, TOP_2 = 1080, BASE_2 = 1460;
    private static final double T0 = 1.62, T1 = 5.86;

    private final BufferedImage image = new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_INT_RGB);
    private final Graphics2D g = image.createGraphics();

    static BufferedImage draw(double[] curve, double from, double step, int[] loops, List<Integer> suspects) {
        var chart = new EchoChart();
        chart.echoes(curve, from, step, loops);
        chart.suspects(suspects);
        chart.g.dispose();
        return chart.image;
    }

    private EchoChart() {
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_STROKE_CONTROL, RenderingHints.VALUE_STROKE_PURE);
        g.setColor(NIGHT);
        g.fillRect(0, 0, WIDTH, HEIGHT);
    }

    private static final boolean GERMAN = "de".equals(System.getProperty("lang"));     // labels: -Dlang=de

    private static String say(String english, String german) { return GERMAN ? german : english; }

    private static String number(double value, int digits) {
        return String.format(GERMAN ? Locale.GERMANY : Locale.US, "%,." + digits + "f", value);
    }

    private static double x(double t) { return LEFT + (t - T0) / (T1 - T0) * (RIGHT - LEFT); }
    private static double y1(double v) { return BASE_1 - v / 8.2 * (BASE_1 - TOP_1); }
    private static double y2(double n) { return BASE_2 - Math.log10(n) / 5 * (BASE_2 - TOP_2); }

    private void echoes(double[] curve, double from, double step, int[] loops) {
        text(say("Echo strength", "Echostärke"), LEFT - 130, 92, 46, Font.BOLD, TEXT, 0);
        text(say("the peak height is the number of closed loops of that length",
                "die Höhe des Ausschlags ist die Zahl der geschlossenen Schleifen dieser Länge"), LEFT + (GERMAN ? 155 : 235), 92, 38, Font.PLAIN, DIM, 0);
        g.setStroke(new BasicStroke(2));
        for (int v = 0; v <= 8; v += 2) {
            line(LEFT, y1(v), RIGHT, y1(v), GRID);
            text("" + v, LEFT - 28, y1(v) + 13, 36, Font.PLAIN, DIM, 1);
        }
        var path = new Path2D.Double();
        path.moveTo(x(from), y1(curve[0]));
        for (int k = 1; k < curve.length; k++) path.lineTo(x(from + k * step), y1(curve[k]));
        var area = new Path2D.Double(path);
        area.lineTo(x(from + (curve.length - 1) * step), y1(0));
        area.lineTo(x(from), y1(0));
        g.setPaint(new GradientPaint(0, TOP_1, new Color(0xB0FFC94D, true), 0, BASE_1, new Color(0x18FFC94D, true)));
        g.fill(area);
        g.setStroke(new BasicStroke(5, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
        g.setColor(GOLD);
        g.draw(path);
        for (int m = 3; m < loops.length; m++) {
            double t = Echo.length(m), top = curve[(int) Math.round((t - from) / step)];
            boolean silent = loops[m] == 0;
            text("" + loops[m], x(t), y1(Math.max(top, 0)) - 24, silent ? 38 : 58, Font.BOLD, silent ? DIM : TEXT, 0.5);
        }
        text(say("+1: second lap of", "+1: zweite Runde der"), x(Echo.length(7)) + 40, y1(4.62), 32, Font.PLAIN, CYAN, 0);
        text(say("the shortest loops", "kürzesten Schleifen"), x(Echo.length(7)) + 40, y1(4.62) + 40, 32, Font.PLAIN, CYAN, 0);
        text(say("+2/3: third lap", "+2/3: dritte Runde"), x(Echo.length(18)) + 40, y1(6.2), 32, Font.PLAIN, CYAN, 1);
        for (double t = 2; t < T1; t += 0.5) {
            line(x(t), BASE_1, x(t), BASE_1 + 14, DIM);
            text(number(t, 1), x(t), BASE_1 + 58, 36, Font.PLAIN, DIM, 0.5);
        }
        text(say("time until the echo returns = length of the loop", "Zeit bis zum Echo = Länge der Schleife"), RIGHT, BASE_1 + 104, 36, Font.PLAIN, DIM, 1);
    }

    private void suspects(List<Integer> left) {
        text(say("Suspects", "Verdächtige"), LEFT - 130, TOP_2 - 22, 46, Font.BOLD, TEXT, 0);
        text(number(left.getFirst(), 0) + say(" graphs share these cusps, and the echoes narrow them down",
                " Graphen haben dieselben Cusps, die Echos engen sie ein"), LEFT + (GERMAN ? 185 : 130), TOP_2 - 22, 38, Font.PLAIN, DIM, 0);
        g.setStroke(new BasicStroke(2));
        for (int n = 1; n <= 100_000; n *= 10) line(LEFT, y2(n), RIGHT, y2(n), GRID);
        for (int n : new int[] {1, 100, 10_000}) text(number(n, 0), LEFT - 24, y2(n) + 13, 34, Font.PLAIN, DIM, 1);
        var step = new Path2D.Double();
        step.moveTo(LEFT, y2(left.getFirst()));
        for (int i = 1; i < left.size(); i++) {
            double x = x(Echo.length(i + 2));
            step.lineTo(x, y2(left.get(i - 1)));
            step.lineTo(x, y2(left.get(i)));
        }
        step.lineTo(RIGHT, y2(left.getLast()));
        g.setStroke(new BasicStroke(7, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
        g.setColor(CYAN);
        g.draw(step);
        for (int i = 1; i < left.size(); i++) {
            if (left.get(i).equals(left.get(i - 1))) continue;
            String s = number(left.get(i), 0);
            boolean end = left.get(i) == 2;
            text(s, x(Echo.length(i + 2)) + 16, y2(left.get(i)) - 18, end ? 58 : 38, Font.BOLD, end ? GOLD : TEXT, 0);
        }
        text(say("our graph and its mirror image", "unser Graph und sein Spiegelbild"), RIGHT, BASE_2 + 62, 38, Font.BOLD, GOLD, 1);
    }

    private void line(double x0, double y0, double x1, double y1, Color c) {
        g.setColor(c);
        g.draw(new Line2D.Double(x0, y0, x1, y1));
    }

    private void text(String s, double x, double y, int size, int style, Color c, double anchor) {
        g.setFont(new Font(Font.SANS_SERIF, style, size));
        g.setColor(c);
        g.drawString(s, (float) (x - anchor * g.getFontMetrics().stringWidth(s)), (float) y);
    }
}
