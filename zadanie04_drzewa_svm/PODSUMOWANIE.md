# Podsumowanie

## Wyniki: drzewo decyzyjne vs SVM (trafność na danych testowych)

| Zbiór | Drzewo decyzyjne | SVM (kernel rbf) |
|---|---|---|
| Banknote | 93,5% | 100% |
| Rice | 92,5% | 93,7% |

Na obu zbiorach SVM wypadł lepiej niż drzewo. Na Banknote SVM nie pomylił się ani razu.

## Wpływ kerneli SVM (trafność: trening / test)

| Kernel i parametry | Banknote | Rice |
|---|---|---|
| linear, C=1 | 98,8% / 98,5% | 93,1% / 92,9% |
| poly, degree=2 | 77,4% / 79,6% | 73,5% / 69,7% |
| poly, degree=3 | 99,2% / 98,9% | 91,2% / 90,7% |
| rbf, C=1 | 100% / 100% | 92,9% / 93,7% |
| rbf, C=100 | 100% / 100% | 93,9% / 92,8% |
| rbf, gamma=10 | 100% / 100% | 96,3% / 90,2% |
| sigmoid | 77,5% / 75,6% | 86,4% / 86,2% |

## Wnioski

- **rbf** dał najlepsze wyniki, bo granica między klasami może się dowolnie wyginać.
- **linear** też jest dobry. Na Rice daje prawie tyle co rbf, więc tam klasy da się rozdzielić prawie prostą linią.
- **poly, degree=2** wypadł najsłabiej. Parabola to zły kształt granicy dla tych danych. Przy degree=3 wynik jest już dobry.
- **sigmoid** jest słaby na obu zbiorach.
- **Duże C (100)** sprawia, że model mocniej dopasowuje się do danych treningowych. Na Rice trening poszedł w górę, a test w dół.
- **Duża gamma (10)** to przeuczenie: na Rice trening wynosi 96,3%, a test tylko 90,2%. Model „uczy się na pamięć” zamiast ogólnej zasady.

**Krótko:** wybór kernela ma duży wpływ na wynik. Najlepiej sprawdza się rbf z domyślnymi ustawieniami. Zbyt duże C albo gamma prowadzą do przeuczenia.
