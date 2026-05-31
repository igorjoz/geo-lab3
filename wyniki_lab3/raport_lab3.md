# Laboratorium 3: Klasyfikacja pikselowa z informacją z pikseli sąsiednich

**Imię i nazwisko:** Igor Józefowicz  
**Numer indeksu:** 193257  
**Data:** 31.05.2026

## 1. Przetwarzanie kanału zielonego

Na początku z ortofotomapy wybrałem kanał zielony. Następnie wykonałem wyrównanie histogramu i podzieliłem obraz na 10 poziomów tonalnych. Taki podział upraszcza dane wejściowe do GLCM, ale dalej zostawia widoczne różnice tekstury między koronami drzew, drogami i wodą.

![Rysunek 1. Kanał zielony surowy, po wyrównaniu histogramu i po progowaniu.](rysunki/01_kanal_zielony_przetwarzanie.png)

## 2. Tekstury GLCM

Tekstury policzyłem w oknie 33 x 33 piksele, dla odległości 1 piksela oraz kątów 0° i 90°. Wykorzystane cechy to contrast, dissimilarity, homogeneity, ASM oraz correlation. Na rysunku poniżej porównałem dwie z nich, żeby pokazać wpływ kierunku obliczeń.

![Rysunek 2. Porównanie tekstur contrast i homogeneity dla kątów 0° i 90°.](rysunki/02_porownanie_tekstur.png)

## 3. Klasyfikacja i weryfikacja

Klasyfikację wykonałem metodą Random Forest dla trzech wariantów predyktorów. W każdym wariancie wykorzystałem te same 400 pikseli uczących, czyli po 100 pikseli z każdej klasy. Wyniki sprawdziłem na całym rastrze etykiet.

| Wariant | Klasa | Czułość | Precyzja | Dokładność całkowita |
|---|---:|---:|---:|---:|
| Tylko kanał zielony | dęby | 34.57% | 54.08% | 44.29% |
| Tylko kanał zielony | sosna | 44.75% | 61.56% | 44.29% |
| Tylko kanał zielony | drogi | 63.57% | 8.65% | 44.29% |
| Tylko kanał zielony | woda | 87.14% | 36.29% | 44.29% |
| Tylko tekstury GLCM | dęby | 62.85% | 74.38% | 72.92% |
| Tylko tekstury GLCM | sosna | 76.84% | 82.29% | 72.92% |
| Tylko tekstury GLCM | drogi | 78.63% | 18.95% | 72.92% |
| Tylko tekstury GLCM | woda | 99.61% | 90.86% | 72.92% |
| Kanał zielony i tekstury GLCM | dęby | 68.62% | 77.46% | 75.88% |
| Kanał zielony i tekstury GLCM | sosna | 78.01% | 83.40% | 75.88% |
| Kanał zielony i tekstury GLCM | drogi | 80.48% | 22.55% | 75.88% |
| Kanał zielony i tekstury GLCM | woda | 99.58% | 92.02% | 75.88% |

![Rysunek 3. Macierz błędów dla wariantu: tylko kanał zielony.](rysunki/03_macierz_green_liczby.png)

![Rysunek 4. Macierz błędów dla wariantu: tylko tekstury GLCM.](rysunki/03_macierz_textures_liczby.png)

![Rysunek 5. Macierz błędów dla wariantu: kanał zielony i tekstury GLCM.](rysunki/03_macierz_all_liczby.png)

## 4. Wyniki przestrzenne klasyfikacji

Na mapach wynikowych widać klasyfikację z nałożonymi granicami obiektów powierzchniowych z pliku `etykiety.shp` oraz legendą klas.

![Rysunek 6. Wynik klasyfikacji dla wariantu: tylko kanał zielony.](rysunki/04_klasyfikacja_green.png)

![Rysunek 7. Wynik klasyfikacji dla wariantu: tylko tekstury GLCM.](rysunki/04_klasyfikacja_textures.png)

![Rysunek 8. Wynik klasyfikacji dla wariantu: kanał zielony i tekstury GLCM.](rysunki/04_klasyfikacja_all.png)

## 5. Podsumowanie

Najwyższą dokładność całkowitą uzyskał wariant **Kanał zielony i tekstury GLCM**. Widać, że tekstury bardzo pomagają tam, gdzie sama jasność piksela nie wystarcza, szczególnie przy rozróżnianiu klas leśnych. Kanał zielony nadal wnosi informację spektralną, która jest przydatna dla obiektów o wyraźnie innym poziomie jasności, na przykład wody i części dróg. Najlepszy wynik daje połączenie obu źródeł informacji: tonalnej i przestrzennej.