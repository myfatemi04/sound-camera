import json
import re
import socket

import numpy as np
# import cv2

HOST = '127.0.0.1'
PORT = 9001

image_size = 500
image = np.zeros((image_size, image_size))

def display_sound_source_localization(localization):
	"""
	Data format:
	{
		timeStamp: (timestamp, integer),
		src: {
			x: float,
			y: float,
			z: float,
			E: float, (energy)
		}[],
	}
	"""
	
	image.fill(0)
	
	for src in localization['src']:
		# we will use X and Y when displaying a sound on the screen
		x = src['x']
		y = src['y']
		energy = src['E']
		x_int = int((1 + x) * image_size / 2)
		y_int = int((1 + y) * image_size / 2)
		
		cv2.circle(image, (x_int, y_int), 5, int(energy * 255))
	
	cv2.imshow("localization", image)

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
	s.bind((HOST, PORT))
	s.listen()
	conn, addr = s.accept()
	with conn:
		print('Connected by', addr)
		while True:
			byte_data = conn.recv(10240)
			if not byte_data:
				break
			
			string_data = byte_data.decode()
				
			packets = re.split("(?<=\})\n(?=\{)", string_data)
			
			for packet in packets:
				try:
					data = json.loads(packet)
					display_sound_source_localization(data)
				except Exception as e:
					print("Exception:", e)
					print("Packet:", packet)
					print("Raw byte data:", byte_data)
					break

