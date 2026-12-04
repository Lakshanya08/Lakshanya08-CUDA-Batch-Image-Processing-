NVCC = nvcc
TARGET = batch_sobel
SOURCE = src/batch_sobel.cu

all:
	$(NVCC) -O3 -std=c++17 $(SOURCE) -o $(TARGET)

clean:
	rm -f $(TARGET)

run: all
	./$(TARGET) --input-dir dataset --output-dir processed
