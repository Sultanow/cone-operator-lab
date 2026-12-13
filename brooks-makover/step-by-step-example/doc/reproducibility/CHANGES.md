# Änderungen gegenüber Hearing_the_Graph.zip

## Einordnung

Überwiegend Ergänzungen: Das ursprüngliche Manuskript enthielt Abstract und Einleitung sowie Platzhalter für weitere Abschnitte. Die Abschnitte 2–8 in methods-results.tex wurden ergänzt, einschließlich drei Abbildungen, drei Tabellen und drei Code-Listings.

## Farbmarkierung

- Blau: hinzugefügter Text, neue Abschnitte, Tabellen und Bildunterschriften.
- Violett: überarbeitete ursprüngliche Formulierungen.
- Schwarz: unveränderter ursprünglicher Text.
- Links behalten die bestehenden Hyperlinkfarben; ihre Farbe kennzeichnet keine Änderung. Abbildungen behalten ihre wissenschaftlichen Farbskalen.

In main.tex schaltet `\showchangestrue` die Markierung ein. Für eine normale Fassung diese Zeile durch `\showchangesfalse` ersetzen. Auch die Legende verschwindet dann. Die Markierung wird im kompilierten PDF sichtbar; sie ist keine native Overleaf-Änderungsverfolgung.

## Drei Änderungen am bestehenden Inhalt

1. Abstract: „uncertainty is assessed by surface-level, size-stratified resampling“ wurde durch „the planned inferential design uses surface-level, size-stratified resampling“ ersetzt. Ein zusätzlicher Satz grenzt die 14 archivierten Beispielflächen, Netzverfeinerung und frischen Referenztests von Ensemblegesetzen und zertifizierten Eigenwertschranken ab.
2. Einleitung: Die pauschale Aussage „A closed non-backtracking walk ... and hence ... a hyperbolic translation length“ wurde präzisiert: Eine positive Translationslänge wird nur bei hyperbolischem Matrixprodukt behauptet.
3. Gliederungsabsatz: „reports the finite-size, graph-to-surface, and locality experiments“ wurde durch „presents illustrative archived computations and refinement diagnostics“ ersetzt. Das beschreibt die tatsächlich vorhandenen Ergebnisse.

Die ersetzten Formulierungen werden hier dokumentiert, nicht im PDF durchgestrichen.

## Technische und bibliografische Änderungen

Der Abstract wurde für amsart vor maketitle gestellt. Listings ersetzt das ungenutzte minted-Paket; placeins steuert die Platzierung der Abbildungen. Kleine Satzanpassungen vermeiden überlange Zeilen und gestreckte Seiten. Der Platzhalterkommentar wurde durch die Einbindung von methods-results.tex ersetzt. Diese technischen Änderungen sind nicht als Manuskripttext eingefärbt.

Die Literaturangabe ShenWu2025 wurde auf die verwendete Version 3 von 2026 aktualisiert; BMCodeSnapshot wurde ergänzt. Bibliografische Metadaten sind nicht eingefärbt. Daten, Generatoren, Testprotokolle, Prüfbericht und Manifest wurden ergänzt. Das ursprüngliche ZIP ist unverändert.
