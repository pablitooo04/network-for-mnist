extract:
	mkdir -p dataset/csv/
	unzip -p dataset/raw/mnist_test.csv.zip mnist_test.csv > dataset/csv/mnist_test.csv
	unzip -p dataset/raw/mnist_train.csv.zip mnist_train.csv > dataset/csv/mnist_train.csv

clean:
	rm -rf dataset/csv
	rm -rf .venv
	find . -type d -name "__pycache__" -exec rm -rf {} \;
	uv clean