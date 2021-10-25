from dataclasses import dataclass
from typing import List


@dataclass
class ODASOutputSource:
	x: float
	y: float
	z: float
	E: float

@dataclass
class ODASOutputFrame:
	timeStamp: float
	src: List[ODASOutputSource]

import json
import re

odas_output_split = re.compile(r'(?<=\})[\n\r]{1,2}(?=\{)')

def parse_odas_output_string(s: str):
	parts = re.split(odas_output_split, s)
	parts = (json.loads(part) for part in parts)
	return [ODASOutputFrame(timeStamp=part['timeStamp'], src=[
		ODASOutputSource(**src) for src in part['src']
	]) for part in parts]

def main():
	with open("./out.json", "r") as output_file:
		frames = parse_odas_output_string(output_file.read())
		print(len(frames))
		print(frames[0])

if __name__ == '__main__':
	main()
