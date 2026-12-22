import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;

/*
 * Can you hear a graph? The round trip of the article, in pure Java 28 without a single library:
 *
 *     java @java28.args src/HearTheGraph.java            graph -> surface -> frequencies -> echoes -> graph
 *     java @java28.args src/HearTheGraph.java atlas      the plane as seen by an inhabitant of the surface
 *     java @java28.args src/HearTheGraph.java surface    the surface itself, path traced
 *     java @java28.args src/HearTheGraph.java flight     frames of a flight along the shortest loop
 *     java @java28.args src/HearTheGraph.java census     all graphs with these cusps, compared by exact loop counts
 *     java @java28.args src/HearTheGraph.java bench      the measurements
 *
 * In PowerShell, quote the argument file: java "@java28.args" src/HearTheGraph.java
 */

final Path SPECTRA = Path.of(System.getProperty("spectra", "../../bm_cusps/inverse/cluster_results_slepc"));
final Path IMAGES = Path.of("images");
final RibbonGraph SECRET = RibbonGraph.SEED_12, REFERENCE = RibbonGraph.SEED_5946;
final int LAST_TRACE = 18;

void main(String... args) throws Exception {
    Files.createDirectories(IMAGES);
    switch (args.length == 0 ? "listen" : args[0]) {
        case "listen"  -> listen();
        case "atlas"   -> save(atlas(3000, 16), "atlas.png");
        case "surface" -> surface(args.length > 1 ? Integer.parseInt(args[1]) : 64);
        case "flight"  -> flight(120);
        case "census"  -> Census.run(4, 14, 24);
        case "bench"   -> Bench.run(SPECTRA);
        default        -> IO.println("listen | atlas | surface [samples] | flight | census | bench");
    }
}

void listen() throws Exception {
    IO.println("The wiring         " + SECRET);
    IO.println("Cusps, genus       " + SECRET.cusps() + ", genus " + SECRET.genus());
    IO.println("Reference          cusps " + REFERENCE.cusps() + ", genus " + REFERENCE.genus());

    // From here on, the wiring is a secret. We only know the cusps and the sound.
    long t = System.nanoTime();
    Echo unknown = Echo.of(SPECTRA.resolve("n7_s12_P2_h0.015_d7.0_L10000_slepc.json"));
    Echo reference = Echo.of(SPECTRA.resolve("n7_s5946_P2_h0.015_d7.0_L10000_slepc.json"));
    int[] known = REFERENCE.echoes(LAST_TRACE + 12);
    t = lap("Reading 70,057 frequencies", t);

    double[] heights = Echo.heights(unknown, reference, known, LAST_TRACE);
    int[] heard = new int[LAST_TRACE + 1];
    for (int m = 3; m <= LAST_TRACE; m++) heard[m] = (int) Math.round(heights[m]);
    t = lap("Listening", t);

    var suspects = new Detective(4, 14, 24).suspects();
    t = lap("Building %,d suspects".formatted(suspects.size()), t);
    var remaining = new ArrayList<Integer>();
    List<RibbonGraph> culprits = Detective.interrogate(suspects, heard, remaining);
    lap("Interrogation", t);

    IO.println("\n trace   echo at   strength   loops   truth   suspects left");
    int[] truth = SECRET.echoes(LAST_TRACE);
    for (int m = 3; m <= LAST_TRACE; m++) {
        IO.println("%6d %9.4f %10.3f %7d %7d %15d".formatted(m, Echo.length(m), heights[m], heard[m], truth[m], remaining.get(m - 2)));
    }
    for (RibbonGraph g : culprits) {
        String verdict = g.equals(SECRET.canonical()) ? "our graph" : g.equals(SECRET.mirrored().canonical()) ? "its mirror image" : "somebody else";
        IO.println("\nCulprit: " + verdict + "\n" + g);
    }

    double from = 1.62, step = 0.005;
    double[] curve = Echo.echogram(unknown, reference, known, from, step, 843);
    save(EchoChart.draw(curve, from, step, heard, remaining), "de".equals(System.getProperty("lang")) ? "echogram_de.png" : "echogram.png");
}

long lap(String what, long since) {
    long now = System.nanoTime();
    IO.println("%-34s %6.0f ms".formatted(what, (now - since) / 1e6));
    return now;
}

/** A place near triangle 3 from which all three cusps and several copies of the shortest loop are in view. */
BufferedImage atlas(int size, int samples) throws Exception {
    var atlas = new Atlas(SECRET);
    atlas.markLoop(12, 39);
    atlas.markLoop(18, 30);
    var camera = Moebius.rotation(Cx.cis(0.4)).then(Moebius.moveCentreTo(new Cx(0.15, -0.05)));
    return Tiles.render(size, size, samples, atlas.disk(size, size, 3, camera));
}

/** One lap around the shortest loop. The last frame is the first frame: the film never ends. */
void flight(int frames) throws Exception {
    var atlas = new Atlas(SECRET);
    var axis = atlas.markLoop(12, 39);
    atlas.markLoop(18, 30);
    Files.createDirectories(IMAGES.resolve("flight"));
    for (int i = 0; i < frames; i++) {
        var camera = Atlas.camera(axis, Echo.length(3) * i / frames);
        save(Tiles.render(1080, 1080, 9, atlas.disk(1080, 1080, 4, camera)), "flight/%03d.png".formatted(i));
    }
}

/** The surface from two sides, side by side. */
void surface(int samples) throws Exception {
    var scene = Scene.load(Path.of("data/surface.obj"));
    var centre = new Vec3(0, -0.12, 0);
    var up = new Vec3(0.3, 1, -0.3);
    var both = new BufferedImage(2700, 1500, BufferedImage.TYPE_INT_RGB);
    int x = 0;
    for (Vec3 from : List.of(new Vec3(0.25, 0.55, 0.80), new Vec3(0.93, 0.12, 0.35))) {
        var studio = new Studio(scene, from.unit().times(9), centre, up, 2.2, 1350, 1500);
        both.createGraphics().drawImage(Tiles.render(1350, 1500, samples, studio.shader()), x, 0, null);
        x += 1350;
    }
    save(both, "surface.png");
}

void save(BufferedImage image, String name) throws IOException {
    ImageIO.write(image, "png", IMAGES.resolve(name).toFile());
    IO.println("-> images/" + name);
}
