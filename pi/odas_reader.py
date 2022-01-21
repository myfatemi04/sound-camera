import json
import re
import socket

import numpy as np
import cv2

HOST = '127.0.0.1'
PORT = 9000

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
		
		if energy > 0.2:
			cv2.circle(image, (x_int, y_int), int(energy * 10), int(energy * 255))
	
	cv2.imshow("localization", image)
	if cv2.waitKey(1) == ord('q'):
		exit(0)

def display_sound_source_tracking(tracking):
	"""
	Data format:
	{
		timeStamp: (timestamp, integer),
		src: {
			id: number,
			tag: string,
			x: number,
			y: number,
			z: number,
			activity: number
		}[]
	}
	"""
	
	image.fill(0)
	
	seen_ids = set()
	for src in tracking['src']:
		# we will use X and Y when displaying a sound on the screen
		x = src['x']
		y = src['y']
		energy = src['activity']
		x_int = int((1 + x) * image_size / 2)
		y_int = int((1 + y) * image_size / 2)
		
		cv2.circle(image, (x_int, y_int), int(energy * 10), int(energy * 255))
		
	cv2.imshow("tracking", image)
	if cv2.waitKey(1) == ord('q'):
		exit(0)
		

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
	s.bind((HOST, PORT))
	s.listen()
	conn, addr = s.accept()
	with conn:
		print('Connected by', addr)
		unfinished_packet = ''
		while True:
			byte_data = conn.recv(1024)
			if not byte_data:
				break
			
			string_data = unfinished_packet + byte_data.decode()
			unfinished_packet = ''
				
			packets = re.split("(?<=\})\n(?=\{)", string_data)
			
			for packet in packets:
				try:
					data = json.loads(packet)
					display_sound_source_tracking(data)
				except json.decoder.JSONDecodeError as e:
					# assumes the packet was unfinished
					unfinished_packet = packet

