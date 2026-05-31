#funkcja do laboratorium z przedmiotu "Uczenie maszynowe w badaniach ziemi"
#autor: Tomasz Berezowski: tomberez@eti.pg.edu.pl

# funkcja ta pozwala zapisać raster GDAL
# z jednoczesnym skopiowaniem parametrów
# z innego rastra o tych samych rozmiarach X i Y
# użycie:
# write_array_template(template, outFile, data, noData=-9999)
# template - string, nazwa (ścieżka) pliku do skopiowania parametrów
# outFile - string, nazwa pliku wyjściowego
# data - numpy.array w trzec wymiarach (bands, rows, cols)
# noData - można zmienić domyślną wartość kodowania noData

def write_array_template(template, outfile, data, noData = -9999):
    import numpy
    from osgeo import gdal, gdalconst
    
    #wczytaj dane "template" i parametry
    gdal.AllRegister()
    templateDs = gdal.Open(template)
    band = templateDs.GetRasterBand(1)
    rows = templateDs.RasterYSize
    cols = templateDs.RasterXSize
    driver = templateDs.GetDriver()
    
    #utwórz plik wyjściowy
    outDs = driver.Create(outfile, cols, rows, data.shape[0], gdalconst.GDT_Float32)
    
    #zapisz każą tablicę z pierwszego wymiaru data
    #do oddzielnego kanału danych wyjściowych
    for b in range(data.shape[0]):
        outBand = outDs.GetRasterBand(b+1)
        outBand.WriteArray(data[b,:,:], 0, 0)
        outBand.FlushCache()
        outBand.SetNoDataValue(noData)

    #kopiowanie pozostałych parametrów
    outDs.SetGeoTransform(templateDs.GetGeoTransform())
    outDs.SetProjection(templateDs.GetProjection())

    del data
    del outDs
    del templateDs
