import pandas as pd

def read_oscilloscope_csv(csv_name: str) -> pd.DataFrame:
	csv = pd.read_csv(csv_name, skiprows=20, index_col='TIME')
	return csv

def calculate_sample_rate(csv: pd.DataFrame) -> float:
	sample_rate = csv.index[1] - csv.index[0]
	return sample_rate

def main():
	csv = read_oscilloscope_csv('oscope0.csv')
	print(csv)
	fps = 1 / calculate_sample_rate(csv)
	print(fps)
	print(csv[(csv.index > 0.01) & (csv.index < 0.01 + 0.001)])

if __name__ == '__main__':
	main()
