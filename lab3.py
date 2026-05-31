#skrypt do laboratorium 3 z przedmiotu "Uczenie maszynowe w badaniach ziemi"
#autor: Tomasz Berezowski: tomberez@eti.pg.edu.pl

from osgeo import gdal
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage import util, exposure
#Można użyć innego klasyfikatora niż Random Forest:
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, plot_confusion_matrix
import matplotlib.pyplot as plt

#wczytanie funkcji write_array_template
#funkcja ta pozwala zapisać raster GDAL
#z jednoczesnym skopiowaniem parametrów
#z innego rastra o tych samych rozmiarach X i Y
#użycie:
#write_array_template(template, outFile, data, noData=-9999)
#template - string, nazwa (ścieżka) pliku do skopiowania parametrów
#outFile - string, nazwa pliku wyjściowego
#data - numpy.array w trzec wymiarach (bands, rows, cols)
#noData - można zmienić domyślną wartość kodowania noData
exec(open("write_array_template.py").read()) 

#wczytanie rastrów:
tmp = "ortofotomapa_RGB.tif"
ds = gdal.Open(tmp)
data = ds.ReadAsArray()
del ds

ds = gdal.Open("etykiety.tif")
labs = ds.ReadAsArray()
del ds

#jako band wybierz kanał zielony z data
band = 
rows, cols = band.shape


#wykonaj wyrównanie histogramu
bandEq = 

#obraz podzielimy na 10 odcieni tonalnych
#ktorych granice definiujemy za pomocą linspace
nbins=10
bins = np.linspace(0,1,nbins+1)[1:nbins]

#wykonaj progowanie z użyciem granic bins
bandScaled = 

#zapisuje wyniki cząstkowe: 
write_array_template(tmp,"bandEq.tif",bandEq.reshape(1,band.shape[0],band.shape[1]))
write_array_template(tmp,"bandScaled.tif",bandScaled.reshape(1,band.shape[0],band.shape[1]))

#parametry GLCM:
#definicja okna tekstury 33x33 px
filterRange = 16
filterSize = 2*filterRange + 1
#distances najczęściej jest równe 1
distances = [1]
#kąty 0 i 90 stopni
angles = [0, np.pi/2]
#wybierz wszystkie tekstury (5) wg instrukcji:
props = [ ]

#wymiary danych wyjściowych
#otrzymamy liczbę tekstur zgodną z:
outDim = len(angles)*len(props)

#poniżej przedstawiony jest sposób na 
#utworzenie zbioru okien o określonych rozmiarach
#wokół każdego piksela
#do obliczeń macierzy P w GLCM
bandPad = np.pad(bandScaled, filterRange, mode='reflect')
bandWindows = util.view_as_windows(bandPad[:, :].copy(), (filterSize, filterSize))

#w tym obiekcie zachowane zostaną wyniki obliczeń GLCM
textures = np.zeros(shape=(outDim, rows, cols))

#uwaga - obliczenia w pętli for mogą zająć kilka minut
#wykonaj testy np na range(10) zamiast range(rows) i range(cols)
#upewnij się, że działa prawidłowo
#i dopiero wtedy oblicz dla całości
#po obliczeniu wszystkich tekstur użyj np.save aby zapisać textures do pliku
#zaoszczędzisz czas na ponownym liczeniu
for row in range(rows):
    for col in range(cols):
        pixel_textures = []
        #jaka powinna być wartość levels?
        glcm = graycomatrix(bandWindows[row,col,:,:], distances=distances,angles=angles,levels=)
        #co należy podstawić jako macierz P - pierwszy parametr greycoprops?
        pixel_textures.extend([graycoprops( , prop).ravel() for prop in props])
        textures[:,row, col] = np.concatenate(pixel_textures)
    print(str(round((row/rows)*100,1))+"%",end="\r")

#zapisuje wyniki cząstkowe: 
write_array_template(tmp,"textures.tif",textures)


#poniższe działania pozwalają dodać etykiety do rastra z obliczonymi teksturami
#oraz zmienić wymiary rastra (reshape) z 3D: (b, x, y) na tablicę 2D: (x*y, b)
dataTextures = np.vstack((textures,labs.reshape(1,labs.shape[0],labs.shape[1])))
dataTextures = dataTextures.reshape(dataTextures.shape[0],dataTextures.shape[1]*dataTextures.shape[2]).transpose()
#powtórz powyższe działania aby uzyskać analogiczną tablicę 2D tylko dla obiektu band (pierwsza kolumna) i labs (druga kolumna); Użyj odpowiednio metody reshape obiektu band. 
dataGreen = np.vstack()
dataGreen = dataGreen.reshape().transpose()
#połączenie kolumny z kanałem zielonym z dataGreen (bez etykiet) z całym zbiorem dataTextures
#etykiety z dataTextures powinny się znaleźć w ostatniej kolumnie dataAll
#ponadto dataAll.shape powinien wynosić (704544, 12)
#12 ponieważ 10 tekstur + kanał zielony + etykiety
#704544 jest iloczynem kolumn i wierszy rastra wejściowego:
dataAll = np.hstack((dataGreen[:,:-1],dataTextures))

#teraz dataTextures, dataGreen i dataAll to dane, które wykorzystasz do trzech wariantów klasyfikacji
#najpierw musisz wybrać losową próbkę 100 pikseli na klasę
#dla ułatwienia zostało to zaimplementowane poniżej i nie wymaga zmian o ile poprzedni krok został wykonany prawidłowo
subsetClassSize = 100
dataTexturesDownsample = np.array([])
dataGreenDownsample = np.array([])
print("powinny byc 4 klasy, obecnie są: "+str(np.unique(dataTextures[:,-1])))
for classId in np.unique(dataTextures[:,-1]):
    iClass = np.where(dataTextures[:,-1]==classId)[0]
    subData = dataTextures[np.random.choice(iClass, size=subsetClassSize, replace=False),:]
    subGreen = dataGreen[np.random.choice(iClass, size=subsetClassSize, replace=False),:]
    dataTexturesDownsample = np.vstack((dataTexturesDownsample, subData)) if dataTexturesDownsample.shape[0]>0 else subData
    dataGreenDownsample = np.vstack((dataGreenDownsample, subGreen)) if dataGreenDownsample.shape[0]>0 else subGreen

dataAllDownsample = np.hstack((dataGreenDownsample[:,:-1],dataTexturesDownsample))
#teraz dataTexturesDownsample, dataGreenDownsample i dataAllDownsample to Twoje losowe podzbiory uczące

#poniżej schemat według którego możesz wykonać klasyfikację i weryfikację dla pierwszego wariantu
#parametry i odpowiednie dane musisz wypełnić samodzielnie
clfTextures = RandomForestClassifier(n_estimators=, max_features=)
#zbiór uczący
clfTextures.fit()
#wszystkie dane
outTextures = clfTextures.predict()
#poniżej weryfikacja za pomocą macierzy błędów
#weryfikujemy na całym zbiorze, gdyż punków uczących było proporcjonalnie bardzo mało: 0.05%
#i nie będą one miały wpływu na obliczony błąd
#normalnie należy upewnić się że punktów uczących nie ma w zbiorze testowym
#wykorzystaj confusion_matrix aby policzyć błędy
print(confusion_matrix(dataTextures[:,-1], outTextures))
#możesz także zrobić obrazek macierzy błędów upewnij się, że prawidłowo stosujesz parametr normalize
plot_confusion_matrix(clfTextures,dataTextures[:,:-1],dataTextures[:,-1],normalize= )
plt.show()
#zapisuje wyniki cząstkowe: 
write_array_template(tmp,"outTextures.tif",outTextures.reshape(1,band.shape[0],band.shape[1]))

#powtórz powyższe koroki klasyfikacji i weryfikacji dla pozostałych dwóch wariantów
