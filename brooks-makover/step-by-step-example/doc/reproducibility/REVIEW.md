# Brooks–Makover review, pinned commit f133d5833080756c6c7be2bdf64e90db19b50f23

## Ergebnis

Der kleine Scan→FEM-Pfad und die neue unabhängige Validierung funktionieren in der getesteten Umgebung. Der Code ist damit **nicht insgesamt fehlerfrei oder zertifiziert**. Die neuen Paper-Ergänzungen trennen diese Aussagen ausdrücklich.

## Verbleibende Befunde

1. **Produktions-Selbsttest rot wegen veralteter Textabfrage.** `bm_cusps/selftest.py:110` erwartet `c0 - F(k)`. `analyze.py:295` gibt inzwischen `H4 diagnostic: c0 = F(k-bin) + A_n + beta ...` aus. Der H4-Aufruf läuft, die Textprüfung scheitert. Der vollständige frische Selbsttest meldet genau einen Fehler; Log beigefügt. Korrektur: Erwartung anpassen, besser strukturierte Ergebnisse prüfen.
2. **Quarantäne landet im Ergebnis-Glob.** `bm_cusps/slurm_bm.sbatch:33` benennt abgelehnte Resultate in `*.invalid.<timestamp>.json` im Ergebnisordner um. Das übliche `results/*.json` erfasst diese Dateien weiter; eine nachfolgende Analyse kann deshalb trotz neu berechnetem gültigem Ergebnis abbrechen. Korrektur: Quarantäne in einen separaten Ordner verschieben oder explizit beim Einlesen ausschließen. Für die Manuskripttabellen wird ein kontrollierter Ordner mit den 15 ausgewählten gültigen Beispieldateien verwendet.
3. **Resume-Prüfung unvollständig.** `bm_cusps/validate_result.py` prüft Schema, Graph-Version, n, seed, h und bestimmte Pflichtfelder, jedoch nicht die vollständige Rechenkonfiguration (unter anderem L0, T_ext, W, neig) und keinen durchgängigen numerischen Konvergenz-/Endlichkeitsstatus. Daher ist `VALID` keine Aussage, dass eine Datei für jede neue Konfiguration wiederverwendbar oder numerisch zuverlässig ist.
4. **Numerische Referenzen sind keine Zertifizierung.** Die unabhängige Suite besteht. Der Bolza-Wert beträgt 3.83568 gegenüber der verwendeten Referenz 3.838887. Der Test prüft hier erfolgreiche Ausführung; die beobachteten 0,08 % sind keine bewiesene Fehlerschranke. Auch das Durchlaufen eines FEM-Beispiels liefert keine rigorose Ausschlussaussage zu fehlenden Eigenwerten.
5. **Datenumfang begrenzt.** Die 15 archivierten Läufe sind 14 Flächen. Bei n=64 und n=128 liegt jeweils nur eine Fläche vor. Das reicht für illustrative Tabellen, nicht für Ensemble-Konfidenzintervalle oder eine universelle Verteilung.
6. **Ältere 3D-Visualisierung.** Die vorhandene Grafik zeigt konsistente Zuordnungen desselben abstrakten Netzes, aber eine spektrale Abbildung mit 440 detektierten Dreieckspaar-Überschneidungen. Sie wurde für das Paper englisch beschriftet, nicht mit dem neuen Solver neu gerechnet.

## Eingebaut

Drei Abbildungen (Vier-Panel-Fläche, kompakte Eigenwerte, Cusp-Dichte), drei Tabellen (unabhängige Validierung, Beispieldatensatz, Netzverfeinerung), ausführbare Codebeispiele und Methoden-/Ergebnistext. Keine dreidimensionalen Ellipsoid-Weylformeln oder dortige Testresultate wurden als Evidenz für Brooks–Makover übernommen. Die Datenherkunft ist in README und Manifest dokumentiert.
